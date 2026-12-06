"""Select primary QDQ settings on design 11, evaluate frozen candidates on design 12."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
from inspect_edge import ASSETS
from score_export import Detector, evaluate


def run(root, split, options):
    weights = ASSETS/"pcb_detail_int8.onnx"
    folder = root/"images"/split
    truth = root/"labels"/split
    members = [r for r in json.loads((root/"membership.json").read_text()) if r["split"] == split]
    assert {r["board"] for r in members} == {{"val":"11", "test":"12"}[split]}
    files = [folder/(r["image"] + ".jpg") for r in members]
    assert files and all(p.is_file() for p in files)
    engine = Detector(weights)
    results = []
    for nms in sorted({iou for _, iou in options}):
        engine.nms_iou = nms
        cache = []
        times = []
        for p in files:
            image = cv2.imread(str(p))
            start = time.perf_counter()
            cache.append(engine(image))
            times.append(1000*(time.perf_counter()-start))
        for conf, iou in options:
            if iou != nms:
                continue
            stream = iter(cache)
            def cached(_):
                return next(stream)
            cached.size, cached.nms_iou = engine.size, nms
            row = evaluate(weights, folder, truth, detector=cached, confidence=conf, files=files)
            row.update(split=split, p50_ms=float(np.median(times)), p95_ms=float(np.percentile(times,95)))
            results.append(row)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tiles", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    baseline = (.45, .45)
    rows = run(args.tiles, "val", [(t,n) for t in (.30,.45,.60) for n in (.35,.45,.55)])
    base = next(r for r in rows if (r["confidence"],r["nms_iou"]) == baseline)
    best = max((r for r in rows if r["recall"] >= base["recall"]),
               key=lambda r: (r["F1"], -abs(r["nms_iou"]-.45), -abs(r["confidence"]-.45)))
    selected = (best["confidence"], best["nms_iou"])
    args.output.parent.mkdir(exist_ok=True,parents=True)
    report = dict(selected=selected, membership_sha256=hashlib.sha256((args.tiles/"membership.json").read_bytes()).hexdigest(),
                  validation=rows)
    args.output.write_text(json.dumps(report,indent=2))
    report["test"] = run(args.tiles, "test", list(dict.fromkeys([baseline,selected])))
    args.output.write_text(json.dumps(report,indent=2))
