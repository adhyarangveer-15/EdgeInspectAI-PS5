"""Replay Android's first pass, FP32 verification and overlapping crop policy on desktop."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from score_export import Detector, evaluate


class Cascade:
    def __init__(self, first, detail, transfer=None, thorough=False):
        self.first = Detector(first)
        self.detail = Detector(detail)
        self.thorough = thorough
        self.transfer = Detector(transfer) if transfer else None
        self.size = self.first.size
        self.stages = Counter()

    def __call__(self, image):
        def screened(model, pixels):
            return [hit for hit in model(pixels) if hit[0] >= .45]

        hits = screened(self.first, image)
        if self.transfer:
            hits += screened(self.transfer, image)
        if not self.thorough and any(score >= .75 for score, _, _ in hits):
            self.stages["first"] += 1
            return self.merge(hits)
        hits += screened(self.detail, image)
        if not self.thorough and any(score >= .75 for score, _, _ in hits):
            self.stages["full_detail"] += 1
        else:
            self.stages["with_tiles"] += 1
            height, width = image.shape[:2]
            w, h = max(1, int(width * .62)), max(1, int(height * .62))
            for y in sorted({0, height-h}):
                for x in sorted({0, width-w}):
                    crop = image[y:y+h, x:x+w]
                    for score, cls, box in screened(self.detail, crop):
                        scale = np.array([w,h,w,h])
                        offset = np.array([x,y,x,y])
                        hits.append((score, cls, (box*scale+offset) / [width,height,width,height]))
        return self.merge(hits)

    @staticmethod
    def merge(hits):
        kept = []
        for cls in {hit[1] for hit in hits}:
            group = [hit for hit in hits if hit[1] == cls]
            boxes = np.array([hit[2] for hit in group])
            boxes[:,2:] -= boxes[:,:2]
            indices = cv2.dnn.NMSBoxes(boxes.tolist(), [hit[0] for hit in group], .449999, .45)
            kept.extend(group[i] for i in np.asarray(indices,dtype=int).ravel())
        return sorted(kept, key=lambda hit:-hit[0])

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("first","detail","images","labels","output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--external", type=Path)
    parser.add_argument("--transfer", type=Path, help="Additional full-board PCB detector")
    parser.add_argument("--thorough", action="store_true", help="Verify all four crops even when another region is confident")
    args = parser.parse_args()
    cascade = Cascade(args.first, args.detail, args.transfer, args.thorough)
    result = evaluate(args.first,args.images,args.labels,args.external,detector=cascade)
    result["thorough"] = args.thorough
    if args.transfer:
        result["transfer_sha256"] = hashlib.sha256(args.transfer.read_bytes()).hexdigest()
    result["detail_sha256"] = hashlib.sha256(args.detail.read_bytes()).hexdigest()
    result["stages_including_external"] = dict(cascade.stages)
    result.pop("map50")  # This dispatch policy only exposes candidates above the operating threshold.
    args.output.write_text(json.dumps(result,indent=2))
