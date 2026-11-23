"""Measure defect-scale shift and run the frozen steel cascade on independent industrial components."""
import argparse
import json
import zipfile
from pathlib import Path
import hashlib
from collections import Counter,defaultdict
import cv2
import numpy as np
from score_cascade import Cascade

def board(folder):
    sizes=Counter(); edges=[]; light=[]; contrast=[]; names=[]
    for path in sorted((folder/"images").glob("*.jpg")):
        im=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE); h,w=im.shape
        sizes[f"{w}x{h}"]+=1;light.append(im.mean());contrast.append(im.std());names.append(path.name)
        for row in (folder/"labels"/(path.stem+".txt")).read_text().splitlines():
            _,_,_,bw,bh=map(float,row.split());edges.append(min(bw*w,bh*h)*640/max(h,w))
    return dict(frames=len(names),sizes=sizes,boxes=len(edges),median_short_edge_at_640=float(np.median(edges)),
                median_grayscale=float(np.median(light)),median_rms_contrast=float(np.median(contrast)))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for a in ("assets","tiles","external","kolektor","out"):p.add_argument(a,type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    # The grouped board dataset stores images and labels in per-split directories.
    class Split:
        def __truediv__(self,k):return a.tiles/k/"test"
    result=dict(board_design12=board(Split()),transfer_70=board(a.external))
    (a.out/"pcb-shift.json").write_text(json.dumps(result,indent=2))
    detector=Cascade(a.assets/"steel_neu.onnx",a.assets/"steel_detail.onnx")
    cm=Counter();parts=defaultdict(list);details=[]
    with zipfile.ZipFile(a.kolektor) as archive:
        for path in sorted(n for n in archive.namelist() if n.lower().endswith(".jpg")):
            im=cv2.imdecode(np.frombuffer(archive.read(path),np.uint8),cv2.IMREAD_COLOR)
            mask=cv2.imdecode(np.frombuffer(archive.read(path[:-4]+"_label.bmp"),np.uint8),cv2.IMREAD_GRAYSCALE)
            true=bool(mask.any());found=bool(detector(im));parts[path.split("/")[0]].append((true,found))
            cm["TP" if true and found else "FN" if true else "FP" if found else "TN"]+=1
            details.append(dict(image=path,defect=true,flag=found))
    pc=Counter()
    for obs in parts.values():
        t=any(o[0] for o in obs);f=any(o[1] for o in obs)
        pc["TP" if t and f else "FN" if t else "FP" if f else "TN"]+=1
    report=dict(dataset="KolektorSDD electrical commutators",archive_sha256=hashlib.sha256(a.kolektor.read_bytes()).hexdigest(),
                image_counts=cm,component_counts=pc,model="Frozen NEU steel cascade, unchanged 0.45 threshold",results=details)
    (a.out/"steel-commutators.json").write_text(json.dumps(report,indent=2))
    print(cm,pc)
if __name__=="__main__":main()
