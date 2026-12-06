"""Fit an imprint patch classifier on the shipped feature graph. Write a separate Android candidate."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
import torch
from torch.nn import functional as F

from inspect_edge import surface_pixels, surface_hits


def session(graph):
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 3
    return ort.InferenceSession(graph.SerializeToString(), opt, providers=["CPUExecutionProvider"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets","train","audit","out"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError("Choose an empty candidate directory")
    torch.manual_seed(5106)
    torch.set_num_threads(2)
    spec=json.loads((args.assets/"surface.json").read_text())
    pharma=spec["pharma"]
    cls=pharma["labels"].index("imprint defect")
    ch=pharma["start"]+cls
    graph=onnx.load(args.assets/"surface.onnx")
    graph.graph.output.append(helper.make_tensor_value_info("phInput",TensorProto.FLOAT,[1,None,32,32]))
    engine=session(graph)
    train=json.loads((args.train/"imprint-train.json").read_text())
    audit=[r for r in json.loads((args.audit/"manifest.json").read_text()) if r["domain"]=="pharma"]
    if {r["key"] for r in train} & {r["key"] for r in audit} or {r["sha256"] for r in train} & {r["sha256"] for r in audit}:
        raise ValueError("Training/evaluation overlap")
    def inputs(path):
        mat=surface_pixels(cv2.imread(str(path)),pharma)
        return {"image":mat.transpose(2,0,1)[None].astype(np.float32)/255}
    positive,negative=[],[]
    rng=np.random.default_rng(5106)
    for row in train:
        path=args.train/row["key"]
        if hashlib.sha256(path.read_bytes()).hexdigest()!=row["sha256"]:
            raise ValueError(path)
        maps,features=engine.run(None,inputs(path))
        x=features[0].reshape(features.shape[1],-1).T
        if row["mask"]:
            path=args.train/row["mask"]
            if hashlib.sha256(path.read_bytes()).hexdigest()!=row["mask_sha256"]:
                raise ValueError(path)
            mask=cv2.imread(str(path),0).astype(np.float32)/255
            target=cv2.resize(mask,(32,32),interpolation=cv2.INTER_AREA).ravel()
            positive.extend(x[target>=.05])
            allowed=np.flatnonzero(target==0)
        else:
            allowed=np.arange(len(x))
        # Revisit high-scoring false patches plus a fixed random background sample per training image.
        hardest=allowed[np.argsort(maps[0,ch].ravel()[allowed])[-32:]]
        random=rng.choice(allowed,min(64,len(allowed)),replace=False)
        negative.extend(x[np.unique(np.r_[hardest,random])])
    pos,neg=map(lambda v:torch.tensor(np.stack(v)),(positive,negative))
    mean=neg.mean(0)
    scale=neg.std(0).clamp_min(.02)
    head=torch.nn.Linear(len(mean),1)
    optim=torch.optim.AdamW(head.parameters(),lr=.01,weight_decay=.03)
    for _ in range(240):
        pbatch=pos[torch.randint(len(pos),(64,))]
        nbatch=neg[torch.randint(len(neg),(192,))]
        loss=F.softplus(-head((pbatch-mean)/scale)).mean()+F.softplus(head((nbatch-mean)/scale)).mean()
        optim.zero_grad()
        loss.backward()
        optim.step()
    w=(head.weight.detach()/scale).numpy()
    b=head.bias.detach().numpy()-w@mean.numpy()
    del graph.graph.output[-1]
    old=graph.graph.output[0].name
    def const(name,v):
        graph.graph.initializer.append(numpy_helper.from_array(np.asarray(v),name))
    const("imprintW",w[:,:,None,None])
    const("imprintB",b)
    const("imprintBefore",np.arange(ch,dtype=np.int64))
    const("imprintAfter",np.arange(ch+1,35,dtype=np.int64))
    graph.graph.node.extend([helper.make_node("Conv",["phInput","imprintW","imprintB"],["imprintLogits"]),
        helper.make_node("Sigmoid",["imprintLogits"],["imprintMap"]),
        helper.make_node("Gather",[old,"imprintBefore"],["lowerMaps"],axis=1),
        helper.make_node("Gather",[old,"imprintAfter"],["upperMaps"],axis=1),
        helper.make_node("Concat",["lowerMaps","imprintMap","upperMaps"],["revisedScores"],axis=1)])
    graph.graph.output[0].name="revisedScores"
    onnx.checker.check_model(graph)
    fitted=session(graph)
    def evaluate(split, thresholds):
        rows=[]
        for row in audit:
            if row["split"]!=split:
                continue
            data=inputs(args.audit/row["key"])
            prior,features=engine.run(None,data)
            maps=fitted.run(None,data)[0]
            np.testing.assert_allclose(maps[:,:ch],prior[:,:ch],atol=1e-5,rtol=1e-5)
            np.testing.assert_allclose(maps[:,ch+1:],prior[:,ch+1:],atol=1e-5,rtol=1e-5)
            ref=torch.tensor(features[0].transpose(1,2,0))
            expected=head((ref-mean)/scale).sigmoid().detach().numpy()[:,:,0]
            np.testing.assert_allclose(maps[0,ch],expected,atol=2e-5)
            rows.append((row,prior[0],maps[0]))
        results=[]
        for t in [None,*thresholds]:
            d=dict(pharma,thresholds=list(pharma["thresholds"]))
            if t is not None:
                d["thresholds"][cls]=t
            tp=fp=fn=normal_fp=0
            for r,before,after in rows:
                hits=surface_hits(before if t is None else after,"pharma",{"pharma":d},256,256)
                hit=any(h["label"]=="imprint defect" for h in hits)
                pos=r["kind"]=="faulty_imprint"
                tp+=int(pos and hit)
                fp+=int(not pos and hit)
                fn+=int(pos and not hit)
                normal_fp+=int(r["kind"]=="good" and hit)
            results.append(dict(threshold=t,TP=tp,FP=fp,FN=fn,normal_fp=normal_fp,F1=2*tp/max(1,2*tp+fp+fn)))
        return results
    val=evaluate("val",[.50,.65,.80,.90,.95,.98,.99])
    choice=max(val[1:],key=lambda r:(r["F1"],-r["normal_fp"],-r["FP"],r["threshold"]))
    test=evaluate("test",[choice["threshold"]])
    pharma["thresholds"][cls]=choice["threshold"]
    args.out.mkdir(exist_ok=True,parents=True)
    onnx.save(graph,args.out/"surface.onnx")
    (args.out/"surface.json").write_text(json.dumps(spec,indent=2))
    report=dict(seed=5106,positive_patches=len(pos),negative_patches=len(neg),train_images=len(train),
                parent_sha256=hashlib.sha256((args.assets/"surface.onnx").read_bytes()).hexdigest(),
                candidate_sha256=hashlib.sha256((args.out/"surface.onnx").read_bytes()).hexdigest(),
                validation=val,test=test,selected=choice)
    (args.out/"fit.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report))

if __name__=="__main__":
    main()
