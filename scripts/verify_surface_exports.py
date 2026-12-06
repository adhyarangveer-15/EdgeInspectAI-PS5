"""Evaluate the shipped surface graph and application decision rules on saved image-level splits."""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from inspect_edge import make_engine, inspect_frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("assets", "historical_manifest", "extra", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    cases = []
    for r in json.loads(args.historical_manifest.read_text()):
        if r["subset"] == "holdout":
            cases.append((r["domain"],"historical",r["key"],r["kind"],Path(r["file"])))
    for r in json.loads((args.extra/"surface-membership.json").read_text()):
        if r["split"] == "test":
            path = args.extra/"pixels"/(hashlib.sha256(r["key"].encode()).hexdigest()+".npy")
            cases.append((r["domain"],"test",r["key"],r["kind"],path))
    rows = []
    counts = {}
    spec = json.loads((args.assets/"surface.json").read_text())
    model = args.assets/"surface.onnx"
    with ExitStack() as stack:
        infer,_ = make_engine(stack,"pharma",None,model)
        for domain,split,key,kind,path in cases:
            if path.suffix == ".npz":
                with np.load(path) as archive:
                    image=archive["image"]
            else:
                image=np.load(path)
            hits,priority,_=inspect_frame(cv2.cvtColor(image,cv2.COLOR_RGB2BGR),domain,infer,spec)
            defect=kind!="good"
            cm="TP" if hits and defect else "FN" if defect else "FP" if hits else "TN"
            if priority == "RECAPTURE": cm = "RECAPTURE"
            counts.setdefault(domain+"/"+split,Counter())[cm]+=1
            rows.append(dict(domain=domain,split=split,key=key,kind=kind,outcome=cm))
    args.output.write_text(json.dumps(dict(model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                                           counts=counts,cases=rows),indent=2))


if __name__=="__main__":
    main()
