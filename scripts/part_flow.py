"""Run a labeled motion simulation using two reference images."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import time
import cv2
import numpy as np
from inspect_edge import ASSETS, DOMAINS, make_engine, inspect_frame

def simulate(good,defective):
    images=[cv2.imread(str(p)) for p in (good,defective)]
    if any(i is None for i in images):raise ValueError("Both simulation reference images are required")
    for level in (1.0,.65):
        for idx,source in enumerate(images):
            part=cv2.resize(source,(240,240))
            for x in range(-260,750,10):
                frame=np.full((360,720,3),34,dtype=np.uint8)
                left=max(0,x);right=min(720,x+240)
                if right>left:frame[60:300,left:right]=part[:,left-x:right-x]
                frame=np.uint8(frame*level)
                frame=cv2.blur(frame,(3,1))
                yield frame,{"lighting_multiplier":level,"reference_label":"defective" if idx else "good"}

def ambient_levels(frame, y, side):
    # These bands lie above and below the horizontal path of the moving part.
    bands=(frame[:y],frame[y+side:])
    strips=[cv2.resize(cv2.cvtColor(b,cv2.COLOR_BGR2GRAY),(32,4),interpolation=cv2.INTER_AREA)
            for b in bands if b.size]
    return np.concatenate(strips).astype(np.float32)

def expected_empty(reference, initial_ambient, ambient):
    # Compare each band with its own calibration pixels, including on a two-tone station.
    low,high=np.percentile(initial_ambient,[25,75])
    gain=1.0
    if high-low>=12:
        dark=initial_ambient<=low
        bright=initial_ambient>=high
        span=np.median(initial_ambient[bright])-np.median(initial_ambient[dark])
        gain=max(0.,(np.median(ambient[bright])-np.median(ambient[dark]))/span)
    offset=np.median(ambient-gain*initial_ambient)
    return np.clip(reference*gain+offset,0,255)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--simulate", required=True, nargs=2, metavar=("GOOD", "DEFECTIVE"), type=Path)
    ap.add_argument("--domain",choices=DOMAINS,required=True)
    ap.add_argument("--hef",type=Path,help="Use a compiled Hailo vision graph for this domain")
    ap.add_argument("--output",required=True,type=Path)
    ap.add_argument("--manifest",required=True,type=Path)
    args=ap.parse_args()
    paths = [args.output, args.manifest, *args.simulate]
    for index,path in enumerate(paths[:2]):
        for other in paths[index+1:]:
            if path.resolve()==other.resolve() or (path.exists() and other.exists() and path.samefile(other)):
                ap.error("Video and manifest outputs must be separate from each other and from the input.")
    with ExitStack() as stack:
        frames = simulate(*args.simulate)
        fps = 24
        source_name = "SIMULATED PART FLOW"
        infer,runtime=make_engine(stack,args.domain,args.hef)
        spec=json.loads((ASSETS/"surface.json").read_text())
        writer=None; empty=[]; ambient_samples=[]; reference=None; active=False; rows=[]; part=0; prev="Waiting for a part"
        for n,(frame,truth) in enumerate(frames):
            h,w=frame.shape[:2];side=min(int(h*2/3),w)
            x=(w-side)//2;y=(h-side)//2
            roi=frame[y:y+side,x:x+side]
            gray=cv2.resize(cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY),(64,64)).astype("f")
            ambient=ambient_levels(frame,y,side)
            if writer is None:
                writer=cv2.VideoWriter(str(args.output),cv2.VideoWriter_fourcc(*"mp4v"),fps,(w,h+96))
                if not writer.isOpened(): raise RuntimeError("Cannot open MP4 output")
                stack.callback(writer.release)
            if reference is None:
                empty.append(gray)
                ambient_samples.append(ambient)
                if len(empty)==10:
                    reference=np.median(empty,axis=0)
                    initial_ambient=np.median(ambient_samples,axis=0)
                prev="Calibrating empty station"
            else:
                changed=np.abs(gray-expected_empty(reference,initial_ambient,ambient))>25
                occupancy=float(changed[:,26:38].mean())
                if occupancy>.28 and not active:
                    active=True;part+=1;best=None;best_score=-1.;best_frame=n;tag=truth
                if active and occupancy>.18:
                    # Select the most complete passage; use sharpness to break occupancy ties.
                    quality=float(changed.mean())+.000001*float(cv2.Laplacian(gray,cv2.CV_32F).var())
                    if quality>best_score:best=roi.copy();best_score=quality;best_frame=n;tag=truth
                if active and occupancy<=.18:
                    active=False
                    if best is not None:
                        start=time.perf_counter()
                        hits,priority,action=inspect_frame(best,args.domain,infer,spec)
                        ms=1000*(time.perf_counter()-start)
                        prev=f"Part {part}   {priority}   |   {len(hits)} candidate(s)"
                        rows.append(dict(part=part,source=source_name,selected_frame=best_frame,decision_frame=n,
                                         domain=args.domain,review_priority=priority,action=action,hits=hits,
                                         inference_ms=ms,**tag))
            visual=cv2.copyMakeBorder(frame,0,96,0,0,cv2.BORDER_CONSTANT,value=(33,39,36))
            cv2.rectangle(visual,(x,y),(x+side,y+side),(131,205,121),2)
            cv2.putText(visual,source_name+"  /  "+args.domain.upper(),(15,h+28),0,.57,(159,220,179),1,cv2.LINE_AA)
            cv2.putText(visual,prev,(15,h+66),0,.66,(242,245,244),2,cv2.LINE_AA)
            writer.write(visual)
        if reference is None: raise RuntimeError("At least ten empty station frames are needed for calibration")
        if active: raise RuntimeError("Simulation ended during the last passage")
        if len(rows) != 4:
            raise RuntimeError(f"Expected four complete simulated passages, found {len(rows)}")
        manifest = {
            "source": source_name, "engine": runtime, "fps": fps, "parts": rows,
            "reference_sha256": {
                label: hashlib.sha256(path.read_bytes()).hexdigest()
                for label, path in zip(("good", "defective"), args.simulate)
            }
        }
        args.manifest.write_text(json.dumps(manifest, indent=2))
if __name__=="__main__":main()
