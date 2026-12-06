"""Prepare original pharma TRAIN keys and masks. Add one reviewed, overlay-free camera hard negative."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import cv2
from prepare_surface_audit import download


def camera_crop(path, index):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.set(cv2.CAP_PROP_POS_FRAMES,index):
            raise ValueError(path)
        ok,image = cap.read()
        if not ok or image.shape[:2] != (1066,480):
            raise ValueError("Wrong recording or frame: "+str(path))
        # Inner camera preview only, verified visually on this recording layout.
        return image[445:775,116:364]
    finally:
        cap.release()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache",type=Path)
    p.add_argument("recordings",type=Path)
    args=p.parse_args()
    base=json.loads((Path(__file__).parent/"surface_training/split.json").read_text())
    rows=[]
    for kind in sorted({r["kind"] for r in base if r["domain"]=="pharma"}):
        group=[r for r in base if r["domain"]=="pharma" and r["subset"]=="train" and r["kind"]==kind]
        group.sort(key=lambda r:hashlib.sha256(("imprint-v1/"+r["key"]).encode()).hexdigest())
        for r in group[:10 if kind=="faulty_imprint" else 4]:
            key=r["key"]
            mask=key.replace("/test/","/ground_truth/").replace(".png","_mask.png") if kind=="faulty_imprint" else None
            rows.append(dict(key=key,kind=kind,mask=mask,source="MVTec AD"))
    def fetch(row):
        path=download(args.cache,row["key"])
        row["sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
        if row["mask"]:
            mask=download(args.cache,row["mask"])
            row["mask_sha256"]=hashlib.sha256(mask.read_bytes()).hexdigest()
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch,rows))
    file,=args.recordings.glob("*/Automotive-B-110539.mp4")
    camera=camera_crop(file,1564)
    dest=args.cache/"camera/Automotive-B-1564.png"
    dest.parent.mkdir(exist_ok=True)
    if not cv2.imwrite(str(dest),camera):
        raise IOError(dest)
    rows.append(dict(key=dest.relative_to(args.cache).as_posix(),kind="empty station",mask=None,
                     source=file.name,frame=1564,sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
    (args.cache/"imprint-train.json").write_text(json.dumps(rows,indent=2))
