"""Fine-tune on original-board crops with distinct design IDs for training, selection and test."""
from collections import Counter
from pathlib import Path
import argparse
import hashlib
import json
import random
import xml.etree.ElementTree as ET
import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO
from train_partitioned import NAMES

def write_tiles(source,out):
    rng=random.Random(3827); rows=[];selected=set();owners={}
    for ext in sorted((source/"Annotations").iterdir()):
        by_board={}
        for xml in ext.glob("*.xml"):
            by_board.setdefault(xml.stem.split("_")[0],[]).append(xml)
        for board,paths in sorted(by_board.items()):
            split={"11":"val","12":"test"}.get(board,"train")
            paths=sorted(paths,key=lambda p:hashlib.sha256(("tile-set-v1/"+p.stem).encode()).digest())
            for xml in paths[:4 if split=="train" else 5]:
                img=cv2.imread(str(source/"images"/ext.name/(xml.stem+".jpg")))
                if img is None:raise ValueError(xml.stem)
                h,w=img.shape[:2]
                boxes=[]
                for o in ET.parse(xml).getroot().findall("object"):
                    c=NAMES["pcb"].index(o.findtext("name").strip().lower().replace(" ","_"))
                    box=[float(o.findtext("bndbox/"+v)) for v in ("xmin","ymin","xmax","ymax")]
                    boxes.append((c,*box))
                tile=min(h,w,640)
                grid=lambda size: np.linspace(0,size-tile,int(np.ceil((size-tile)/(tile*.83)))+1).astype(int)
                origins=[(x,y) for x in grid(w) for y in grid(h)]
                if split=="train":
                    origins=rng.sample(origins,min(2,len(origins)))+[
                        (int(np.clip((l+r)/2-rng.uniform(.22,.78)*tile,0,w-tile)),
                         int(np.clip((t+b)/2-rng.uniform(.22,.78)*tile,0,h-tile))) for _,l,t,r,b in boxes]
                for x,y in origins:
                    patch=img[y:y+tile,x:x+tile];signature=hashlib.sha256(patch.tobytes()).hexdigest()
                    if signature in owners and owners[signature]!=split:raise ValueError("Cross-split pixel duplicate")
                    if signature in selected:continue
                    labels=[]
                    for c,l,t,r,b in boxes:
                        xx=max(x,l);yy=max(y,t);rr=min(x+tile,r);bb=min(y+tile,b)
                        if rr-xx<2 or bb-yy<2:continue
                        labels.append(f"{c} {((xx+rr)/2-x)/tile:.7f} {((yy+bb)/2-y)/tile:.7f} {(rr-xx)/tile:.7f} {(bb-yy)/tile:.7f}")
                    selected.add(signature); owners[signature]=split
                    name=f"{xml.stem}-x{x}-y{y}"
                    for directory in ("images","labels"):(out/directory/split).mkdir(parents=True,exist_ok=True)
                    if not cv2.imwrite(str(out/"images"/split/(name+".jpg")),patch):raise IOError(name)
                    (out/"labels"/split/(name+".txt")).write_text("\n".join(labels))
                    rows.append(dict(image=name,source=xml.stem,board=board,split=split,sha256_pixels=signature))
    (out/"membership.json").write_text(json.dumps(rows,indent=2))
    cfg=out/"data.yaml";cfg.write_text(yaml.safe_dump(dict(path=str(out.resolve()),train="images/train",val="images/val",test="images/test",names=NAMES["pcb"])))
    print(Counter(r["split"] for r in rows),flush=True)
    return cfg

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ("source","out","checkpoint"):ap.add_argument(n,type=Path)
    ap.add_argument("--parent-membership", type=Path, help="Membership record for the parent training run")
    ap.add_argument("--epochs",type=int,default=12)
    a=ap.parse_args()
    if a.out.exists() and any(a.out.iterdir()):raise ValueError("Choose an unused training output directory")
    manifest=a.parent_membership or a.checkpoint.parents[2]/"membership.json"
    prior=json.loads(manifest.read_text())
    prior_groups={str(r["group"]).zfill(2) for r in prior if r["split"] in ("train","val")}
    if not prior_groups or prior_groups & {"11","12"}:
        raise ValueError("The parent train/validation groups must exclude the two held-out board designs")
    cfg=write_tiles(a.source,a.out)
    (a.out/"parent.json").write_text(json.dumps(dict(checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
        prior_groups=sorted(prior_groups),membership_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest()),indent=2))
    torch.set_num_threads(5)
    model=YOLO(str(a.checkpoint))
    model.train(data=str(cfg),imgsz=512,epochs=a.epochs,patience=6,batch=8,device="cpu",workers=0,amp=False,freeze=6,optimizer="AdamW",lr0=.0008,
                mosaic=.1,close_mosaic=3,scale=.2,seed=3827,project=str(a.out.resolve()),name="fit",plots=False)
    best=YOLO(str(model.trainer.best))
    for size in (320,640):
        export=Path(best.export(format="onnx",imgsz=size,device="cpu",simplify=False,dynamic=False,opset=17))
        (a.out/f"pcb-{size}.onnx").write_bytes(export.read_bytes())
if __name__=="__main__":main()
