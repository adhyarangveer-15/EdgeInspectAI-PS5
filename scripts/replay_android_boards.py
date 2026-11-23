"""Prepare reproducible paired binary PCB fixtures from the upstream test split, or score saved Android boxes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import hashlib,json
import cv2
import numpy as np
from check_deep_pcb import fetch
from fit_reference_board import CLASS, get_pair, ious


def prepare(folder,archive):
    folder.mkdir(exist_ok=True,parents=True)
    rows=fetch("test.txt").decode().splitlines()
    pilot=set(sorted(rows,key=lambda s:hashlib.sha256(("audit-v1/"+s).encode()).digest())[:40])
    rows=sorted(set(rows)-pilot,key=lambda s:hashlib.sha256(("reference-audit-v1/"+s).encode()).digest())[:40]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda r:get_pair(r,folder),rows))
    with ZipFile(archive,"w") as z:
        for row in rows:
            key=Path(row.split()[0]).stem
            reference=folder/(key+"_temp.jpg")
            z.write(folder/(key+"_test.jpg"),"paired/"+key+".jpg")
            z.write(reference,"gold/"+key+".jpg")
            # A small registration offset exercises tolerance on known-good image controls.
            shifted=np.roll(cv2.imread(str(reference),0),1,axis=1)
            shifted[:,0]=shifted[:,1]
            ok,data=cv2.imencode(".jpg",shifted)
            assert ok
            z.writestr("control/"+key+".jpg",data.tobytes())
    (folder/"test-membership.json").write_text(json.dumps(rows,indent=2))


def score(rows,project,fixtures):
    result={}
    for row in rows:
        group,filename=row["image"].split("/")
        key=Path(filename).stem
        if group=="control":
            truth=[]
        elif group=="paired":
            truth=[(CLASS[int(k)],np.array([x,y,r,b])/640) for x,y,r,b,k in np.loadtxt(fixtures/(key+".txt"),ndmin=2)]
        else:
            folder=project/("data/independent_test_set_2/labels" if group=="external" else "work/factory-board-tiles-complete/labels/test")
            truth=[]
            for line in (folder/(key+".txt")).read_text().splitlines():
                k,x,y,w,h=map(float,line.split())
                truth.append((int(k),np.array([x-w/2,y-h/2,x+w/2,y+h/2])))
        cm=result.setdefault(group,Counter())
        cm["images"]+=1
        if "review_required" in row: cm["abstained"]+=1
        hits=sorted(row["hits"],key=lambda p:-p[0])
        if "review_required" in row:
            cm["image_abstained_defective" if truth else "image_abstained_clean"]+=1
        else:
            cm["image_"+("TP" if hits and truth else "FN" if truth else "FP" if hits else "TN")]+=1
        for _,kind,box in hits:
            ids=[i for i,t in enumerate(truth) if t[0]==kind]
            if ids:
                overlap=ious(np.array(box),np.stack([truth[i][1] for i in ids]))
                if overlap.max()>=.5:
                    cm["TP"]+=1;truth.pop(ids[int(overlap.argmax())]);continue
            cm["FP"]+=1
        cm["FN"]+=len(truth)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    prep=sub.add_parser("prepare")
    for arg in ("fixtures","archive"):prep.add_argument(arg,type=Path)
    scoring=sub.add_parser("score")
    for arg in ("rows","project","fixtures","output"):scoring.add_argument(arg,type=Path)
    a=p.parse_args()
    if a.command=="prepare":prepare(a.fixtures,a.archive)
    else:a.output.write_text(json.dumps(score(json.loads(a.rows.read_text()),a.project,a.fixtures),indent=2))
