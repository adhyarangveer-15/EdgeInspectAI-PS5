"""Fit the reference-assisted PCB patch classifier on DeepPCB's training split.

Use already registered 640px binary scans. The classifier gets the same test and
reference crop at inference. Author annotations are used only for fitting and scoring.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import cv2
import numpy as np
import torch
from torch import nn
from check_deep_pcb import fetch, REV

ORDER = ["mouse_bite","spur","missing_hole","short","open_circuit","spurious_copper","pin hole","background"]
CLASS = {1:4,2:3,3:0,4:1,5:5,6:6}


def proposals(test, ref):
    t=(test>=128).astype("uint8")
    r=(ref>=128).astype("uint8")
    k=np.ones((5,5),"uint8")
    diff=(t & (1-cv2.dilate(r,k))) | (r & (1-cv2.dilate(t,k)))
    blob=cv2.dilate(diff,k)
    _,_,stats,_=cv2.connectedComponentsWithStats(blob,connectivity=8)
    boxes=[]
    for x,y,w,h,area in stats[1:]:
        if area>=36 and max(w,h)<=160:
            boxes.append([max(0,x-1),max(0,y-1),min(640,x+w+1),min(640,y+h+1)])
    return np.array(boxes,dtype="int32").reshape(-1,4)


def crop(t,r,box):
    x,y,u,v=box
    margin=max(5,max(u-x,v-y)//2)
    left=max(0,x-margin); right=min(640,u+margin)
    top=max(0,y-margin); bottom=min(640,v+margin)
    xx=left+np.arange(32)*(right-left)//32
    yy=top+np.arange(32)*(bottom-top)//32
    return np.stack([im[yy[:,None],xx[None,:]]>=128 for im in (t,r)]).astype("uint8")


def ious(b,rects):
    inter=np.maximum(0,np.minimum(b[2:],rects[:,2:])-np.maximum(b[:2],rects[:,:2])).prod(1)
    return inter/np.maximum(1e-12, (b[2:]-b[:2]).prod()+(rects[:,2:]-rects[:,:2]).prod(1)-inter)


def get_pair(row,folder):
    img,ann=row.split()
    key=Path(img).stem
    paths=[img.replace(".jpg","_test.jpg"),img.replace(".jpg","_temp.jpg"),ann]
    for path in paths:
        file=folder/Path(path).name
        if not file.exists():file.write_bytes(fetch(path))
    return key


def examples(row,folder):
    key=get_pair(row,folder)
    t,r=[cv2.imread(str(folder/(key+suffix)),0) for suffix in ("_test.jpg","_temp.jpg")]
    labels=np.loadtxt(folder/(key+".txt"),dtype=int,ndmin=2)
    boxes=proposals(t,r)
    crops=[]; classes=[]; shifts=[]
    for box in boxes:
        overlap=ious(box,labels[:,:4])
        best=overlap.argmax()
        if overlap[best] < .12 and overlap[best] > .02: continue
        foreground=overlap[best]>=.12
        cls=CLASS[labels[best,4]] if foreground else 7
        scale=np.tile(np.maximum(1,box[2:]-box[:2]),2)
        delta=np.clip((labels[best,:4]-box)/scale,-1,1) if foreground else np.zeros(4)
        crops.append(crop(t,r,box));classes.append(cls);shifts.append(delta)
    return crops,classes,shifts


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(nn.Conv2d(2,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                                    nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                                    nn.Conv2d(32,48,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d(4),
                                    nn.Flatten(),nn.Linear(768,64),nn.ReLU())
        self.classes=nn.Linear(64,8)
        self.offsets=nn.Linear(64,4)
    def forward(self,x):
        z=self.features(x)
        return self.classes(z), self.offsets(z).clamp(-1,1)


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("cache",type=Path);arg.add_argument("output",type=Path)
    a=arg.parse_args();a.cache.mkdir(exist_ok=True,parents=True)
    train=fetch("trainval.txt").decode().splitlines()
    test=fetch("test.txt").decode().splitlines()
    assert not set(train)&set(test)
    rows=sorted(train,key=lambda s:hashlib.sha256(("ref-fit-v1/"+s).encode()).digest())[:200]
    torch.manual_seed(215);torch.set_num_threads(3)
    with ThreadPoolExecutor(8) as pool:
        sets=list(pool.map(lambda row:examples(row,a.cache),rows))
    x=torch.from_numpy(np.vstack([np.array(q[0]) for q in sets if q[0]])).float()
    y=torch.tensor(np.concatenate([q[1] for q in sets if q[0]])).long()
    offsets=torch.tensor(np.vstack([q[2] for q in sets if q[0]])).float()
    model=Head(); optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
    for epoch in range(40):
        for ids in torch.randperm(len(x)).split(64):
            inp=x[ids]; target=offsets[ids].clone()
            if torch.rand(())<.5:
                inp=inp.flip(-1); target[:,[0,2]]=-target[:,[2,0]]
            if torch.rand(())<.5:
                inp=inp.flip(-2); target[:,[1,3]]=-target[:,[3,1]]
            logits,boxes=model(inp)
            foreground=y[ids]!=7
            loss=nn.functional.cross_entropy(logits,y[ids])
            if foreground.any(): loss+=nn.functional.smooth_l1_loss(boxes[foreground],target[foreground])
            optimizer.zero_grad();loss.backward();optimizer.step()
    model.eval()
    torch.onnx.export(model,torch.zeros(1,2,32,32),str(a.output),opset_version=17,dynamo=False,
                      input_names=["patch"],output_names=["logits","offsets"],dynamic_axes={k:{0:"regions"} for k in ("patch","logits","offsets")})
    (a.cache/"reference-training.json").write_text(json.dumps(dict(revision=REV,train=rows,counts=torch.bincount(y,minlength=8).tolist(),
               model_sha256=hashlib.sha256(a.output.read_bytes()).hexdigest()),indent=2))


if __name__=="__main__":
    main()
