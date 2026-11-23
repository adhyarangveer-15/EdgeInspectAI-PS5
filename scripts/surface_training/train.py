"""Train domain heads and a normal-patch anomaly score on a frozen EfficientDet pyramid."""
from pathlib import Path
import json
import hashlib
import zipfile
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from effdet import create_model

ROOT = Path(__file__).resolve().parent
DOMAINS = ("textile", "packaging", "automotive", "pharma")
torch.set_num_threads(4)
torch.manual_seed(162)
rng = np.random.default_rng(162)
categories = {
    "color":"discoloration", "thread":"thread irregularity", "broken":"broken strand",
    "metal_contamination":"foreign material", "broken_large":"broken wall", "broken_small":"broken wall",
    "broken_teeth":"closure damage", "split_teeth":"closure damage", "squeezed_teeth":"closure damage",
    "fabric_border":"closure edge damage", "fabric_interior":"closure fabric damage",
    "flip":"orientation mismatch", "squeeze":"deformation", "poke":"puncture",
    "combined":"mixed surface damage", "pill_type":"appearance mismatch",
    "faulty_imprint":"imprint defect", "scratch":"scratch", "component_crack":"surface crack"
}

def add_kolektor(rows):
    with zipfile.ZipFile(ROOT/"kolektor.zip") as archive:
        for name in sorted(archive.namelist()):
            if not name.lower().endswith(".jpg"): continue
            mask_name = name[:-4] + "_label.bmp"
            mask = cv2.imdecode(np.frombuffer(archive.read(mask_name),np.uint8), cv2.IMREAD_GRAYSCALE)
            image = cv2.imdecode(np.frombuffer(archive.read(name),np.uint8), cv2.IMREAD_COLOR)
            component = int(name.split("/")[0][3:])
            subset = "holdout" if component % 4 == 0 else "train"
            file = ROOT/"samples"/("ksdd-" + name.replace("/","-") + ".npz")
            np.savez_compressed(file, image=cv2.cvtColor(cv2.resize(image,(256,256),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB),
                                mask=cv2.resize(mask,(256,256),interpolation=cv2.INTER_AREA))
            rows.append(dict(domain="automotive",category="kolektor",kind="component_crack" if mask.any() else "good",
                             key="KolektorSDD/"+name,subset=subset,file=str(file)))

class Pyramid(nn.Module):
    def __init__(self):
        super().__init__()
        detector = create_model("tf_efficientdet_d0",pretrained=False,pretrained_backbone=False,image_size=(256,256))
        detector.load_state_dict(torch.load(ROOT/"efficientdet.pth",map_location="cpu",weights_only=True))
        self.backbone, self.fpn = detector.backbone, detector.fpn
        self.register_buffer("mean",torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer("std",torch.tensor([.229,.224,.225])[None,:,None,None])

    def forward(self,image):
        p3,p4,*_ = self.fpn(self.backbone((image-self.mean)/self.std))
        return torch.cat((p3,F.interpolate(p4,size=(32,32),mode="nearest")),dim=1)

class SurfaceHead(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.classifier = nn.Sequential(nn.Conv2d(128,64,1), nn.ReLU(), nn.Conv2d(64,classes+1,1))
        self.register_buffer("mean",torch.zeros(1,128,1,1))
        self.register_buffer("scale",torch.ones(1,128,1,1))
        self.register_buffer("anomaly_cut",torch.ones(()))

    def distance(self, features):
        return ((features-self.mean)/self.scale).square().mean(dim=1,keepdim=True)

    def forward(self,features):
        typed = self.classifier(features).softmax(dim=1)[:,1:]
        dist = self.distance(features)
        novelty = dist / (dist + self.anomaly_cut)
        return torch.cat((typed,novelty),dim=1)

class Inspector(nn.Module):
    def __init__(self, pyramid, heads):
        super().__init__()
        self.pyramid = pyramid
        self.heads = nn.ModuleList(heads)
    def forward(self,image):
        feat=self.pyramid(image)
        return torch.cat([head(feat) for head in self.heads],dim=1)

def train_head(x, labels, masks, fit, clean, nclass):
    head = SurfaceHead(nclass)
    with torch.no_grad():
        head.mean.copy_(x[clean].mean(dim=(0,2,3),keepdim=True))
        head.scale.copy_(x[clean].std(dim=(0,2,3),keepdim=True).clamp_min(.05))
        # Threshold on normal images only. No held-out defect labels affect training or calibration.
        distance = head.distance(x[clean]).flatten(1).amax(1)
        head.anomaly_cut.copy_(torch.quantile(distance,.97).clamp_min(.1))
    pixels = x[fit].permute(0,2,3,1).reshape(-1,128)
    targets = (masks[fit] * labels[fit,None,None]).reshape(-1)
    pools = [torch.nonzero(targets==c).flatten() for c in range(nclass+1)]
    optimizer=torch.optim.AdamW(head.classifier.parameters(),lr=.003)
    for step in range(420):
        inds=[p[torch.randint(len(p),(640 if i==0 else 96,))] for i,p in enumerate(pools) if len(p)]
        inds=torch.cat(inds)
        loss=F.cross_entropy(head.classifier(pixels[inds,:,None,None]).flatten(1),targets[inds])
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    return head.eval()

def highest_region_score(maps,thresholds):
    best=0.
    for score,t in zip(maps,thresholds):
        n,ids,stats,_=cv2.connectedComponentsWithStats((score>=t).astype(np.uint8), connectivity=4)
        for i in range(1,n):
            if stats[i,cv2.CC_STAT_AREA]>=2: best=max(best,float(score[ids==i].max()))
    return best

def main():
    rows=json.loads((ROOT/"manifest.json").read_text())
    add_kolektor(rows)
    pyramid=Pyramid().eval()
    heads=[]; spec={}; report={}; start=0
    for domain in DOMAINS:
        items=[r for r in rows if r['domain']==domain]
        names=sorted({categories.get(r['kind'],r['kind'].replace("_"," ")) for r in items if r['kind']!='good'})
        imgs=[]; masks=[]; labels=[]
        for r in items:
            with np.load(r['file']) as data:
                imgs.append(data['image']); masks.append(cv2.resize((data['mask']>0).astype(np.float32),(32,32),interpolation=cv2.INTER_AREA) >= .035)
            labels.append(0 if r['kind']=='good' else 1+names.index(categories.get(r['kind'],r['kind'].replace("_"," "))))
        with torch.no_grad():
            x=torch.cat([pyramid(torch.tensor(np.array(imgs[i:i+8])).permute(0,3,1,2).float()/255.) for i in range(0,len(imgs),8)])
        labels=torch.tensor(labels)
        fit=torch.tensor([r['subset']=='train' for r in items])
        clean=fit & (labels==0)
        head=train_head(x,labels,torch.tensor(np.array(masks)),fit,clean,len(names))
        with torch.no_grad():
            probs=head(x).numpy()
        # Set class thresholds from the normal training examples, with a minimum evidence score.
        th=np.maximum(.52,np.quantile(probs[clean.numpy(),:-1].max(axis=(2,3)),.90,axis=0)).clip(0, .995)
        thresholds=np.r_[th,.5].tolist()
        found=np.array([highest_region_score(m,thresholds)>0 for m in probs])
        test=~fit.numpy(); actual=labels.numpy()!=0
        report[domain]=dict(fit=int(fit.sum()),holdout=int(test.sum()),
                            TP=int((test&actual&found).sum()),FN=int((test&actual&~found).sum()),
                            TN=int((test&~actual&~found).sum()),FP=int((test&~actual&found).sum()))
        spec[domain]=dict(start=start,labels=names+["unclassified surface anomaly"],thresholds=thresholds)
        start+=len(names)+1;heads.append(head)
        print(domain,report[domain],flush=True)
    combined=Inspector(pyramid,heads).eval()
    torch.onnx.export(combined,torch.zeros(1,3,256,256),str(ROOT/"surface.onnx"),dynamo=False,
                      input_names=["image"],output_names=["scores"],opset_version=17)
    (ROOT/"surface.json").write_text(json.dumps(spec,indent=2))
    (ROOT/"holdout.json").write_text(json.dumps(report,indent=2))
    (ROOT/"split.json").write_text(json.dumps([{k:r[k] for k in ('domain','category','kind','key','subset')} for r in rows],indent=1))
    import onnxruntime as ort
    sess=ort.InferenceSession(str(ROOT/"surface.onnx"),providers=["CPUExecutionProvider"])
    test=torch.rand(1,3,256,256)
    np.testing.assert_allclose(sess.run(None,{"image":test.numpy()})[0],combined(test).detach().numpy(),atol=2e-4,rtol=2e-4)
    print("ONNX parity passed", flush=True)

if __name__=="__main__": main()
