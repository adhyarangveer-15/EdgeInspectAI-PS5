"""Fit a defect-balanced patch classifier to pill and capsule features, then score a locked operating point."""
import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
import torch
from torch import nn
from torch.nn import functional as F

EARLY="/pyramid/backbone/blocks.2/blocks.2.1/Add_output_0"
MID="/pyramid/backbone/blocks.4/blocks.4.2/Add_output_0"

def members(old,extra):
    rows=[]
    for r in json.loads((old/"manifest.json").read_text()):
        if r["domain"]=="pharma":
            rows.append((r["key"],r["kind"],"train" if r["subset"]=="train" else "historical",Path(r["file"])))
    for r in json.loads((extra/"surface-membership.json").read_text()):
        if r["domain"]=="pharma":
            digest=hashlib.sha256(r["key"].encode()).hexdigest()
            split="test" if r["split"]=="test" else ("train" if int(digest[:8],16)%2==0 else "cal")
            rows.append((r["key"],r["kind"],split,extra/"pixels"/(digest+".npy")))
    assert len({row[0] for row in rows})==len(rows)
    return rows

def pixels(path):
    if path.suffix==".npz":
        with np.load(path) as f:return f["image"],f["mask"]
    return np.load(path),None

def session(graph):
    opts=ort.SessionOptions();opts.intra_op_num_threads=2
    return ort.InferenceSession(graph.SerializeToString(),opts,providers=["CPUExecutionProvider"])

def features(graph,rows):
    probe=copy.deepcopy(graph)
    for name in (EARLY,MID):
        probe.graph.output.append(helper.make_tensor_value_info(name,TensorProto.FLOAT,[1,None,None,None]))
    engine=session(probe);data=[];masks=[]
    for _,kind,_,path in rows:
        img,mask=pixels(path)
        a,b=engine.run([EARLY,MID],{"image":img.transpose(2,0,1)[None].astype("f")/255})
        b=np.repeat(np.repeat(b,2,axis=2),2,axis=3)
        data.append(np.concatenate((a,b),axis=1)[0])
        if mask is None and kind!="good":masks.append(np.full((32,32),-1,dtype="f"))
        else:masks.append(np.zeros((32,32),dtype="f") if mask is None else (cv2.resize(mask,(32,32),interpolation=cv2.INTER_AREA)>3).astype("f"))
    return torch.tensor(np.stack(data)),torch.tensor(np.stack(masks))

def counts(score,y,t):
    p=score>=t
    return dict(TP=int(sum(p&y)),FN=int(sum(~p&y)),TN=int(sum(~p&~y)),FP=int(sum(p&~y)))

def fit(x,m,rows):
    torch.manual_seed(1108); rng=np.random.default_rng(1108)
    train=np.array([s=="train" for _,_,s,_ in rows]);cal=np.array([s=="cal" for _,_,s,_ in rows])
    y=np.array([k!="good" for _,k,_,_ in rows])
    groups=[(key.split("/")[0],k) for key,k,_,_ in rows]
    freq=Counter(groups[i] for i in np.flatnonzero(train))
    positive_groups=sum(k!="good" for _,k in freq);negative_groups=len(freq)-positive_groups
    weights=np.array([1/(freq[g]*(positive_groups if g[1]!="good" else negative_groups)) if train[i] else 0 for i,g in enumerate(groups)])
    mean=x[train].mean((0,2,3));scale=x[train].std((0,2,3)).clamp_min(.025)
    x=(x-mean[None,:,None,None])/scale[None,:,None,None]
    net=nn.Sequential(nn.Conv2d(x.shape[1],48,1),nn.ReLU(),nn.Conv2d(48,1,1))
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    best=None
    for step in range(601):
        ids=rng.choice(len(rows),12,p=weights/weights.sum()); mask=m[ids]
        logits=net(x[ids])[:,0]; bag=logits.flatten(1).topk(3,dim=1).values.mean(1)
        loss=F.binary_cross_entropy_with_logits(bag,torch.tensor(y[ids]).float())
        pos=mask>0; neg=mask==0
        if pos.any():loss=loss+.4*F.softplus(-logits[pos]).mean()
        if neg.any():loss=loss+.4*F.softplus(logits[neg]).mean()
        opt.zero_grad();loss.backward();opt.step()
        if step in (100,200,400,600):
            with torch.no_grad():
                z=net(x[cal])[:,0].sigmoid().flatten(1).topk(3,dim=1).values.mean(1).numpy()
            # Spend the calibration false-alarm budget on sensitivity for operator triage.
            normals=np.sort(z[~y[cal]])[::-1]
            t=float(np.nextafter(normals[int(len(normals)*.15)],np.float32(np.inf)))
            c=counts(z,y[cal],t)
            auc=float((z[y[cal],None]>z[~y[cal]][None,:]).mean())
            rank=(c["TP"]/(c["TP"]+c["FN"]),auc)
            if best is None or rank>best[0]:best=(rank,t,copy.deepcopy(net.state_dict()),step)
    if best is None:raise ValueError("No calibration point retained 85% specificity")
    net.load_state_dict(best[2]);first=net[0]
    with torch.no_grad():
        first.weight.div_(scale[None,:,None,None])
        first.bias.sub_((first.weight[:,:,0,0]*mean).sum(1))
    return net,best[1],best[3]

def append(graph,net):
    nodes=graph.graph.node; init=graph.graph.initializer
    def const(name,a):init.append(numpy_helper.from_array(np.asarray(a),name))
    def op(kind,inputs,name,**attrs):nodes.append(helper.make_node(kind,inputs,[name],**attrs))
    const("phScales",np.array([1,1,2,2],"f"))
    op("Resize",[MID,"","phScales"],"phMid",mode="nearest",coordinate_transformation_mode="asymmetric",nearest_mode="floor")
    op("Concat",[EARLY,"phMid"],"phInput",axis=1)
    for layer,src,dst in ((net[0],"phInput","phHidden"),(net[2],"phRelu","phLogit")):
        const(dst+"W",layer.weight.detach().numpy());const(dst+"B",layer.bias.detach().numpy())
        op("Conv",[src,dst+"W",dst+"B"],dst,kernel_shape=[1,1])
        if dst=="phHidden":op("Relu",[dst],"phRelu")
    op("Sigmoid",["phLogit"],"phMap")
    prev=graph.graph.output[0].name
    const("phKeep",np.arange(34,dtype=np.int64))
    op("Gather",[prev,"phKeep"],"phOriginal",axis=1)
    op("Concat",["phOriginal","phMap"],"triageScores",axis=1)
    graph.graph.output[0].name="triageScores"
    onnx.checker.check_model(graph)

def main():
    arg=argparse.ArgumentParser(description=__doc__)
    for k in ("assets","old","extra","out"):arg.add_argument(k,type=Path)
    a=arg.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(3)
    graph=onnx.load(a.assets/"surface.onnx");rows=members(a.old,a.extra)
    x,m=features(graph,rows);net,t,step=fit(x,m,rows)
    append(graph,net);engine=session(graph);values=[]
    for i,(_,_,_,path) in enumerate(rows):
        img,_=pixels(path)
        val=engine.run(None,{"image":img.transpose(2,0,1)[None].astype("f")/255})[0][0,34]
        if i<4:
            with torch.no_grad():np.testing.assert_allclose(val,net(x[i:i+1]).sigmoid()[0,0].numpy(),atol=1e-4)
        values.append(np.partition(val.ravel(),-3)[-3:].mean())
    y=np.array([r[1]!="good" for r in rows]);scores=np.array(values)
    report=dict(step=step,threshold=t)
    for phase in ("cal","test","historical"):
        which=np.array([r[2]==phase for r in rows]);report[phase]=counts(scores[which],y[which],t)
    onnx.save(graph,a.out/"surface.onnx");spec=json.loads((a.assets/"surface.json").read_text())
    spec["pharma"].update(review_threshold=t,review_reduction="top3")
    (a.out/"surface.json").write_text(json.dumps(spec,indent=2))
    (a.out/"pharma-validation.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)
if __name__=="__main__":main()

