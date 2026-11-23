"""Research transfer check on a fixed sample of DeepPCB's upstream test split.

Evaluate five shared defect classes at the app's IoU and confidence cutoffs.
DeepPCB pin holes and the app's missing-hole class are excluded from this comparison.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import time
import cv2
import numpy as np
import requests
from score_cascade import Cascade
from score_export import evaluate

REV = "08e98c4db5922613fb97176eb3d6497d48260cb1"
BASE = f"https://raw.githubusercontent.com/tangsanli5201/DeepPCB/{REV}/PCBData/"
CLASSES = {1: 4, 2: 3, 3: 0, 4: 1, 5: 5}


def fetch(name):
    for attempt in range(3):
        try:
            response = requests.get(BASE + name, timeout=25)
            response.raise_for_status()
            return response.content
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    out = args.out
    for folder in ("images","labels"):
        (out/folder).mkdir(parents=True, exist_ok=True)
    index = fetch("test.txt").decode().splitlines()
    sample = sorted(index, key=lambda s: hashlib.sha256(("audit-v1/"+s).encode()).digest())[:40]

    def prepare(entry):
        name, annotation = entry.split()
        key = Path(name).stem
        photo = fetch(name.replace(".jpg","_test.jpg"))
        rows = fetch(annotation).decode().splitlines()
        img = cv2.imdecode(np.frombuffer(photo,np.uint8), cv2.IMREAD_GRAYSCALE)
        h,w = img.shape
        labels=[]
        for row in rows:
            x,y,r,b,kind=map(int,row.split())
            if kind in CLASSES:
                labels.append(f"{CLASSES[kind]} {(x+r)/(2*w)} {(y+b)/(2*h)} {(r-x)/w} {(b-y)/h}")
        (out/"images"/(key+".jpg")).write_bytes(photo)
        (out/"labels"/(key+".txt")).write_text("\n".join(labels))
        return {"entry":entry,"sha256":hashlib.sha256(photo).hexdigest()}

    with ThreadPoolExecutor(6) as pool:
        rows=list(pool.map(prepare,sample))
    assert len(list((out/"images").glob("*.jpg")))==len(rows)
    result={"revision":REV,"samples":rows,"included_classes":CLASSES,"results":{}}
    first=args.assets/"pcb_detail_int8.onnx"
    for key,extra in (("previous",None),("dual",args.assets/"pcb_transfer.onnx")):
        model=Cascade(first,args.assets/"best.onnx",extra)
        class SharedClasses:
            size=model.size
            def __call__(self,image):
                return [p for p in model(image) if p[1]!=2]
        metric=evaluate(first,out/"images",out/"labels",detector=SharedClasses())
        metric.pop("map50")
        result["results"][key]=metric
    (out/"deep-pcb-audit.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
