"""Measure shipped surface rules and select a validation-only review threshold per domain."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import copy
import csv
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
from inspect_edge import ASSETS, make_engine, surface_hits, surface_pixels, has_surface_detail
from score_cascade import Cascade
from prepare_imprint_fit import camera_crop

KINDS = {"color":"discoloration","thread":"thread irregularity","broken":"broken strand",
         "metal_contamination":"foreign material","broken_large":"broken wall","broken_small":"broken wall",
         "broken_teeth":"closure damage","split_teeth":"closure damage","squeezed_teeth":"closure damage",
         "fabric_border":"closure edge damage","fabric_interior":"closure fabric damage","flip":"orientation mismatch",
         "squeeze":"deformation","poke":"puncture","combined":"mixed surface damage","pill_type":"appearance mismatch",
         "faulty_imprint":"imprint defect","component_crack":"surface crack"}
DOMAINS = ["pcb","steel","textile","packaging","automotive","pharma"]
CARD_KINDS = [["good","open_circuit","missing_hole","good"],["defect","good","good","defect"],
              ["hole","good","thread","good"],["good","broken_large","good","contamination"],
              ["good","scratch","bent","good"],["crack","good","good","faulty_imprint"]]


def metrics(rows):
    counts = Counter()
    for r in rows:
        if r.get("recapture"):
            continue
        pos = r["kind"] != "good"
        counts[("TP" if pos else "FP") if r["hits"] else ("FN" if pos else "TN")] += 1
    tp,fp,fn,tn = [counts[k] for k in ("TP","FP","FN","TN")]
    def ratio(n,d):
        return n/d if d else None
    times = [r["ms"] for r in rows]
    typed = [r for r in rows if r["kind"] not in ("defect","good")]
    return dict(n=len(rows),recaptures=sum(bool(r.get("recapture")) for r in rows),
                TP=tp,FP=fp,FN=fn,TN=tn,precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),
                F1=ratio(2*tp,2*tp+fp+fn),normal_fpr=ratio(fp,fp+tn),
                typed_recall=ratio(sum(KINDS.get(r["kind"],r["kind"]) in r["hits"] for r in typed),len(typed)),
                p50_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)))


def surface(image, domain, infer, spec, guard=False):
    start = time.perf_counter()
    mat = surface_pixels(image,spec[domain])
    rejected = guard and not has_surface_detail(mat)
    if rejected:
        hits = []
    else:
        maps = infer(mat.astype(np.float32)/255)
        hits = surface_hits(maps,domain,spec,image.shape[1],image.shape[0])
    return dict(hits=[h["label"] for h in hits],ms=1000*(time.perf_counter()-start),recapture=bool(rejected))


def cards(root, infer, spec, phase):
    rows = []
    for i,domain in enumerate(DOMAINS):
        folder, = root.glob(f"{i+1:02} *")
        if i < 2:
            model = (Cascade(ASSETS/"pcb_detail_int8.onnx",ASSETS/"best.onnx",ASSETS/"pcb_transfer.onnx") if i==0
                     else Cascade(ASSETS/"steel_neu.onnx",ASSETS/"steel_detail.onnx"))
            from inspect_edge import LABELS
        for letter,kind in zip("ABCD",CARD_KINDS[i]):
            file, = folder.glob("Card "+letter+".*")
            image = cv2.imread(str(file))
            if i < 2:
                start=time.perf_counter()
                hits=model(image)
                result=dict(hits=[LABELS[domain][c] for _,c,_ in hits],ms=1000*(time.perf_counter()-start))
            else:
                result=surface(image,domain,infer,spec,guard=phase=="after")
            rows.append(dict(domain=domain,split="card-regression",key=letter,kind=kind,
                             phase=phase,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),**result))
    return rows


def select_thresholds(val, base, infer, cache):
    selected = copy.deepcopy(base)
    grid = []
    for domain, original in base.items():
        candidates = []
        for resize in ("linear","area"):
            configs = []
            for delta in (0, -.05, .05):
                d = copy.deepcopy(original)
                if resize == "area":
                    d["resize"] = resize
                if "review_threshold" in d:
                    d["review_threshold"] += delta
                else:
                    # Shift logits together to preserve class ordering and stay inside (0,1).
                    t = np.asarray(d["thresholds"])
                    d["thresholds"] = (1/(1+np.exp(-(np.log(t/(1-t))+4*delta)))).tolist()
                configs.append((d,[]))
            for r in val:
                if r["domain"] != domain:
                    continue
                image = cv2.imread(str(cache/r["key"]))
                pixels = surface_pixels(image,configs[0][0])
                maps = infer(pixels.astype(np.float32)/255)
                for d, rows in configs:
                    hits = surface_hits(maps,domain,{domain:d},image.shape[1],image.shape[0])
                    rows.append(dict(kind=r["kind"],hits=[h["label"] for h in hits],ms=0.0))
            for d,rows in configs:
                m = metrics(rows)
                if m["normal_fpr"] is None or m["recall"] is None:
                    raise ValueError("Both classes required: "+domain)
                grid.append(dict(domain=domain,config=d,**{k:v for k,v in m.items() if not k.endswith("_ms")}))
                candidates.append((d,m))
        # No validation regression on binary OR typed recall. Break exact ties towards production.
        baseline = candidates[0][1]
        viable = [(d,m) for d,m in candidates if m["recall"] >= baseline["recall"]
                  and m["typed_recall"] >= baseline["typed_recall"] and m["normal_fpr"] <= baseline["normal_fpr"]]
        selected[domain] = max(viable,key=lambda row:(row[1]["F1"],row[1]["typed_recall"]))[0]
    return selected,grid


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cache",type=Path)
    ap.add_argument("cards",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("--baseline-spec",type=Path,required=True)
    ap.add_argument("--cards-only",action="store_true")
    args=ap.parse_args()
    base=json.loads(args.baseline_spec.read_text())
    args.out.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        infer,_=make_engine(stack,"pharma",None)
        if args.cards_only:
            selected,grid,cases=base,[],[]
        else:
            cases=json.loads((args.cache/"manifest.json").read_text())
            for row in cases:
                if hashlib.sha256((args.cache/row["key"]).read_bytes()).hexdigest()!=row["sha256"]:
                    raise ValueError(row["key"])
            selected,grid=select_thresholds([r for r in cases if r["split"]=="val"],base,infer,args.cache)
        rows=[]
        deployed=json.loads((ASSETS/"surface.json").read_text())
        for phase,spec in [("before",base),("validation_candidate",selected),("after",deployed)]:
            rows.extend(cards(args.cards,infer,spec,phase))
            for video,idx,kind in [
                    ("Automotive-A",1031,"empty"),("Automotive-D",1461,"empty"),
                    ("Pharma-B",1178,"empty"),("Pharma-D",1177,"empty"),
                    ("Pharma-B",706,"good"),("Pharma-C",1881,"good"),("Pharma-D",1692,"faulty_imprint")]:
                recording, = (args.cards.parent/"Printed Card Camera Runs").glob("*/"+video+"-*.mp4")
                im=camera_crop(recording,idx)
                domain="automotive" if video.startswith("Automotive") else "pharma"
                rows.append(dict(domain=domain,split="camera-blank" if kind=="empty" else "camera-card",
                                 key=f"{recording.name}#{idx}",kind="good" if kind=="empty" else kind,
                                 sha256_pixels=hashlib.sha256(im.tobytes()).hexdigest(),phase=phase,
                                 **surface(im,domain,infer,spec,guard=phase!="before")))
            for domain in DOMAINS[2:]:
                for level in (0,127,255):
                    image=np.full((400,600,3),level,np.uint8)
                    rows.append(dict(domain=domain,split="synthetic-uniform",phase=phase,key=str(level),kind="good",
                                     **surface(image,domain,infer,spec,guard=phase=="after")))
            for r in cases:
                rows.append(dict(**r,phase=phase,**surface(cv2.imread(str(args.cache/r["key"])),r["domain"],infer,
                                                          spec,guard=phase=="after")))
    (args.out/"audit-cases.json").write_text(json.dumps(rows,indent=2))
    (args.out/"surface-selected.json").write_text(json.dumps(selected,indent=2))
    (args.out/"surface-grid.json").write_text(json.dumps(grid,indent=2))
    groups=defaultdict(list)
    for r in rows:
        groups[(r["phase"],r["domain"],r["split"])].append(r)
    summary=[dict(phase=p,domain=d,split=s,**metrics(group)) for (p,d,s),group in groups.items()]
    with (args.out/"surface-results.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=summary[0].keys())
        w.writeheader()
        w.writerows(summary)

if __name__=="__main__":
    main()
