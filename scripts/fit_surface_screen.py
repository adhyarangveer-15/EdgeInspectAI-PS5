"""Fit image-level review heads on frozen patch features and validate their exported ONNX graph."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto
import onnxruntime as ort
import torch

def expit(z):return 1/(1+np.exp(-np.clip(z,-60,60)))

def counts(p,y):
    return dict(TP=int(sum(p&y)),FN=int(sum(~p&y)),TN=int(sum(~p&~y)),FP=int(sum(p&~y)))

def train(features,labels):
    mean=features.mean(0)
    scale=np.maximum(features.std(0),.015)
    x=(features-mean)/scale
    y=labels.astype(float)
    weight=np.where(labels,.5/y.sum(),.5/(len(y)-y.sum()))
    tx=torch.from_numpy(x).double();ty=torch.from_numpy(y);tw=torch.from_numpy(weight)
    v=torch.zeros(x.shape[1]+1,dtype=torch.float64,requires_grad=True)
    optimizer=torch.optim.LBFGS([v],max_iter=100,line_search_fn="strong_wolfe")
    def loss():
        optimizer.zero_grad()
        z=tx@v[:-1]+v[-1]
        result=(tw*(torch.nn.functional.softplus(z)-ty*z)).sum()+.045*v[:-1].square().sum()
        result.backward()
        return result
    optimizer.step(loss)
    v=v.detach().numpy()
    w=(v[:-1]/scale).astype("f")
    return w,np.float32(v[-1]-mean@w)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ("assets","prior","calibration","output"):ap.add_argument(n,type=Path)
    a=ap.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    base=onnx.load(a.assets/"surface.onnx")
    pyramid="/pyramid/Concat_1_output_0"
    score=base.graph.output[0].name
    for source,prefix in [(pyramid,"pyramid"),(score,"patch")]:
        for op in ("Max","Mean"):
            base.graph.node.append(helper.make_node("Reduce"+op,[source],[prefix+op],axes=[2,3],keepdims=0))
    base.graph.node.append(helper.make_node("Concat",["pyramidMax","pyramidMean","patchMax","patchMean"],["reviewFeatures"],axis=1))
    reader=copy.deepcopy(base)
    reader.graph.output.append(helper.make_tensor_value_info("reviewFeatures",TensorProto.FLOAT,[1,322]))
    opts=ort.SessionOptions();opts.intra_op_num_threads=2
    session=ort.InferenceSession(reader.SerializeToString(),opts,providers=["CPUExecutionProvider"])
    spec=json.loads((a.assets/"surface.json").read_text())
    old=json.loads((a.prior/"manifest.json").read_text())
    recent=json.loads((a.calibration/"surface-membership.json").read_text())
    datasets={}
    for domain in ("textile","pharma"):
        rows=[]
        for r in old:
            if r["domain"]==domain:
                rows.append((r["key"],"train" if r["subset"]=="train" else "historical",r["kind"],Path(r["file"])))
        for r in recent:
            if r["domain"]!=domain:continue
            h=hashlib.sha256(r["key"].encode()).hexdigest()
            phase="test" if r["split"]=="test" else ("train" if int(h[:8],16)%2==0 else "cal")
            rows.append((r["key"],phase,r["kind"],a.calibration/"pixels"/(h+".npy")))
        X=[];y=[];phases=[];check=None
        for key,phase,kind,path in rows:
            if path.suffix==".npz":
                with np.load(path) as f:img=f["image"]
            else:img=np.load(path)
            tensor=img.transpose(2,0,1)[None].astype("f")/255
            vec=session.run(["reviewFeatures"],{"image":tensor})[0][0]
            X.append(vec); y.append(kind!="good");phases.append(phase)
            if check is None:check=tensor
        X=np.stack(X); y=np.array(y); phases=np.array(phases)
        w,b=train(X[phases=="train"],y[phases=="train"])
        probability=expit(X@w+b)
        # Select a high-specificity operating point using calibration normals only.
        threshold=float(np.nextafter(np.quantile(probability[(phases=="cal")&~y],.97),np.inf))
        pred=probability>=threshold
        stats={p:counts(pred[phases==p],y[phases==p]) for p in ("cal","test","historical")}
        datasets[domain]={"weights":w,"bias":b,"threshold":threshold,"stats":stats,"check":check,"prob":float(probability[0])}
    # Attach only the two learned scalars, leaving the original localization maps intact.
    W=np.stack([v["weights"] for v in datasets.values()],axis=1)
    B=np.array([v["bias"] for v in datasets.values()],dtype="f")
    for name,array in [("reviewW",W),("reviewB",B)]:
        base.graph.initializer.append(numpy_helper.from_array(array,name))
    base.graph.node.extend([helper.make_node("Gemm",["reviewFeatures","reviewW","reviewB"],["reviewLogits"]),
                            helper.make_node("Sigmoid",["reviewLogits"],["reviewProbability"])])
    base.graph.initializer.extend([numpy_helper.from_array(np.array([2,3],dtype=np.int64),"reviewAxes"),
                                   numpy_helper.from_array(np.array([1,2,32,32],dtype=np.int64),"reviewShape")])
    base.graph.node.extend([helper.make_node("Unsqueeze",["reviewProbability","reviewAxes"],["reviewScalar"]),
                            helper.make_node("Expand",["reviewScalar","reviewShape"],["reviewGrid"]),
                            helper.make_node("Concat",[score,"reviewGrid"],["inspectionScores"],axis=1)])
    del base.graph.output[:]
    base.graph.output.append(helper.make_tensor_value_info("inspectionScores",TensorProto.FLOAT,[1,35,32,32]))
    onnx.checker.check_model(base)
    onnx.save(base,a.output/"surface.onnx")
    final=ort.InferenceSession(base.SerializeToString(),opts,providers=["CPUExecutionProvider"])
    for i,(domain,v) in enumerate(datasets.items()):
        actual=final.run(None,{"image":v["check"]})[0][0,33+i,0,0]
        np.testing.assert_allclose(actual,v["prob"],atol=.0001)
        spec[domain]["review_channel"]=33+i
        spec[domain]["review_threshold"]=v["threshold"]
    (a.output/"surface.json").write_text(json.dumps(spec,indent=2))
    report={d:v["stats"] for d,v in datasets.items()}
    (a.output/"screen-validation.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()
