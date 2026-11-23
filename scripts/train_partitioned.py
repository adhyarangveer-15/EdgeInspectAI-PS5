"""Train from a generic COCO checkpoint on disjoint inspection partitions."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import shutil

import cv2
import torch
import yaml
from ultralytics import YOLO

NAMES = {
    "pcb": ["mouse_bite","spur","missing_hole","short","open_circuit","spurious_copper"],
    "steel": ["crazing","inclusion","patches","pitted_surface","rolled-in_scale","scratches"],
}

def prepare(domain, source, output):
    seen = {}
    excluded = {}
    membership = []
    paths = sorted(source.glob("*/images/*.jpg") if domain == "pcb" else source.glob("images/*/*.jpg"))
    for photo in paths:
        if domain == "pcb":
            group = re.search(r"l_light_(\d+)_", photo.name).group(1)
            split = {"01":"test", "05":"val"}.get(group, "train")
            label = photo.parent.parent/"labels"/(photo.stem+".txt")
        else:
            group = photo.stem
            split = photo.parent.name
            label = source/"labels"/split/(photo.stem+".txt")
        image = cv2.imread(str(photo))
        if image is None: raise ValueError(f"Missing image pixels: {photo}")
        digest = hashlib.sha256(image.tobytes()).hexdigest()
        annotation = label.read_text().strip() if label.is_file() else None
        if annotation is None:
            raise ValueError(f"Missing ground truth: {label}")
        if digest in seen:
            prev_split, prev_annotation, _, _ = seen[digest]
            def boxes(text):
                return sorted(tuple(round(float(x),5) for x in line.split()) for line in text.splitlines() if line.strip())
            if split != prev_split or boxes(annotation) != boxes(prev_annotation):
                excluded[digest]="conflicting group or ground truth"
            continue
        seen[digest] = (split, annotation, photo, group)
    for digest,(split,annotation,photo,group) in seen.items():
        if digest in excluded: continue
        for folder in ("images","labels"):
            (output/folder/split).mkdir(parents=True,exist_ok=True)
        name=digest[:24]
        shutil.copyfile(photo,output/"images"/split/(name+".jpg"))
        (output/"labels"/split/(name+".txt")).write_text(annotation)
        membership.append(dict(source=str(photo.relative_to(source)), image=name, group=group, split=split, pixel_sha256=digest))
    if min(Counter(m["split"] for m in membership).get(s,0) for s in ("train","val","test")) == 0:
        raise ValueError("All three partitions must contain images")
    (output/"membership.json").write_text(json.dumps(membership,indent=2))
    (output/"quarantine.json").write_text(json.dumps(excluded,indent=2))
    config=output/"data.yaml"
    config.write_text(yaml.safe_dump({"path":str(output.resolve()),**{s:"images/"+s for s in ("train","val","test")},"names":NAMES[domain]}))
    return config

def export_test(best, domain, output, config):
    for size in (320,640):
        ref=YOLO(str(best))
        converted=ref.export(format="onnx",imgsz=size,device="cpu",dynamic=False,simplify=False,opset=17)
        shutil.copyfile(converted,output/f"{domain}-{size}.onnx")
        metrics=ref.val(data=str(config),split="test",imgsz=size,batch=4,workers=0,device="cpu",plots=False)
        p,r,ap,_=metrics.box.mean_results()
        (output/f"test-{size}.json").write_text(json.dumps(dict(precision=p,recall=r,
            f1=2*p*r/(p+r) if p+r else 0,map50=ap,per_class_map50=metrics.box.ap50.tolist()),indent=2))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain",choices=NAMES)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("coco",type=Path)
    parser.add_argument("--epochs",type=int,default=24)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    if args.resume:
        torch.set_num_threads(5)
        trainer=YOLO(str(args.output/"fit/weights/last.pt"))
        trainer.train(resume=True,device="cpu")
        export_test(trainer.trainer.best,args.domain,args.output,args.output/"data.yaml")
        return
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Use a fresh output directory to avoid mixing old split files")
    config=prepare(args.domain,args.source,args.output)
    print("Split complete",Counter(m["split"] for m in json.loads((args.output/"membership.json").read_text())),flush=True)
    # Both domains start from generic weights, never from a previous inspection checkpoint.
    model=YOLO(str(args.coco))
    if len(model.names)!=80 or model.names[0]!="person": raise ValueError("Expected COCO detector")
    (args.output/"initialization.sha256").write_text(hashlib.sha256(args.coco.read_bytes()).hexdigest())
    os.environ["YOLO_AUTOINSTALL"]="False"
    torch.set_num_threads(5)
    model.train(data=str(config),imgsz=512 if args.domain=="pcb" else 320,epochs=args.epochs,
                patience=8,optimizer="AdamW",lr0=.0015,workers=0,device="cpu",batch=8,amp=False,
                freeze=6,mosaic=.20,scale=.20,multi_scale=.25,close_mosaic=3,seed=319,
                project=str(args.output.resolve()),name="fit",plots=False)
    export_test(model.trainer.best,args.domain,args.output,config)

if __name__=="__main__":main()
