"""Measure fixed operating-point results and class-wise AP50 on the actual ONNX export."""
import argparse
from collections import defaultdict,Counter
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort

class Detector:
    def __init__(self,path, nms_iou=.45):
        self.nms_iou = nms_iou
        opts=ort.SessionOptions();opts.intra_op_num_threads=3
        self.s=ort.InferenceSession(str(path),opts,providers=["CPUExecutionProvider"])
        self.name=self.s.get_inputs()[0].name
        self.size=self.s.get_inputs()[0].shape[-1]
    def __call__(self,image):
        h,w=image.shape[:2]; scale=self.size/max(h,w)
        nw,nh=max(1,int(w*scale+.5)),max(1,int(h*scale+.5));left=(self.size-nw)//2;top=(self.size-nh)//2
        mat=np.full((self.size,self.size,3),114,dtype="uint8")
        mat[top:top+nh,left:left+nw]=cv2.resize(image,(nw,nh))
        t=np.ascontiguousarray(mat[:,:,::-1].transpose(2,0,1)[None],dtype="f")/255
        raw=self.s.run(None,{self.name:t})[0][0].T
        cls=raw[:,4:].argmax(1);conf=raw[:,4:].max(1)
        xx=(raw[:,0]-raw[:,2]/2-left)/nw; yy=(raw[:,1]-raw[:,3]/2-top)/nh
        rect=np.stack([xx,yy,xx+raw[:,2]/nw,yy+raw[:,3]/nh],1).clip(0,1)
        output=[]
        for c in range(6):
            sel=np.flatnonzero((cls==c)&(conf>.001)&(rect[:,2]>rect[:,0])&(rect[:,3]>rect[:,1]))
            if len(sel)==0:continue
            xywh=rect[sel].copy();xywh[:,2:]-=xywh[:,:2]
            keep=cv2.dnn.NMSBoxes(xywh.tolist(),conf[sel].tolist(),.001,self.nms_iou)
            for i in sel[np.asarray(keep,dtype=int).ravel()]:
                output.append((float(conf[i]),c,rect[i]))
        return sorted(output,key=lambda p:-p[0])[:300]

def ratio(n,d):return n/d if d else None
def evaluate(weights,images,labels,external=None,detector=None,confidence=.45,files=None):
    if detector is None:
        detector=Detector(weights)
    pr=defaultdict(list);gt=Counter()
    im=Counter();num=0
    for f in sorted(images.glob("*.jpg")) if files is None else files:
        num+=1
        expected={c:[] for c in range(6)}
        for line in (labels/(f.stem+".txt")).read_text().splitlines():
            if not line.strip():continue
            c,x,y,w,h=map(float,line.split());c=int(c)
            gt[c]+=1;expected[c].append([x-w/2,y-h/2,x+w/2,y+h/2])
        preds=detector(cv2.imread(str(f)))
        pos=any(expected.values());found=bool(preds and preds[0][0]>=confidence)
        im["TP" if pos and found else "FN" if pos else "FP" if found else "TN"]+=1
        for conf,c,b in preds:
            boxes=np.array(expected[c]).reshape(-1,4)
            good=False
            if len(boxes):
                inter=np.maximum(np.minimum(boxes[:,2:],b[2:])-np.maximum(boxes[:,:2],b[:2]),0).prod(1)
                union=(boxes[:,2:]-boxes[:,:2]).prod(1)+(b[2:]-b[:2]).prod()-inter
                iou=inter/np.maximum(union,1e-10);idx=int(iou.argmax())
                if iou[idx]>=.50:good=True;expected[c].pop(idx)
            pr[c].append((conf,good))
    tp=fp=0;ap=[]
    for c,ng in sorted(gt.items()):
        scores=sorted(pr[c],key=lambda p:-p[0])
        tp+=sum(ok for conf,ok in scores if conf>=confidence)
        fp+=sum(not ok for conf,ok in scores if conf>=confidence)
        flags=np.array([ok for _,ok in scores]);cum=np.cumsum(flags)
        precision=cum/np.arange(1,len(scores)+1)
        recall=cum/ng
        ap.append(float(np.mean([max(precision[recall>=r],default=0) for r in np.linspace(0,1,101)])))
    fp+=sum(1 for c,records in pr.items() if c not in gt for score,_ in records if score>=confidence)
    fn=sum(gt.values())-tp
    result=dict(onnx_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),size=detector.size,images=num,
                confidence=confidence,nms_iou=getattr(detector,'nms_iou',.45),match_iou=.50,TP=tp,FP=fp,FN=fn,precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),
                F1=ratio(2*tp,2*tp+fp+fn),map50=float(np.mean(ap)),image_counts=dict(im),
                sensitivity=ratio(im["TP"],im["TP"]+im["FN"]),specificity=ratio(im["TN"],im["TN"]+im["FP"]))
    if external:
        cm=Counter()
        for r in json.loads((external/"manifest.json").read_text()):
            pred=detector(cv2.imread(str(external/r["file"])))
            hit=bool(pred and pred[0][0]>=confidence)
            cm["TP" if hit and r["defective"] else "FN" if r["defective"] else "FP" if hit else "TN"]+=1
        result["external_steel_binary"]=dict(counts=dict(cm),sensitivity=ratio(cm["TP"],cm["TP"]+cm["FN"]),
                                              specificity=ratio(cm["TN"],cm["TN"]+cm["FP"]))
    return result
if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("weights","images","labels","output"):ap.add_argument(k,type=Path)
    ap.add_argument("--external",type=Path)
    a=ap.parse_args()
    report=evaluate(a.weights,a.images,a.labels,a.external)
    a.output.write_text(json.dumps(report,indent=2))
    print(json.dumps(report))
