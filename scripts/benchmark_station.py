"""Compare CPU and HailoRT using identical photos, preprocessing and decision thresholds on the station."""
import argparse
from contextlib import ExitStack
import hashlib,json,platform,time
from pathlib import Path
import cv2
import numpy as np
from inspect_edge import ASSETS,DOMAINS,inspect_frame,make_engine

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--domain",required=True,choices=DOMAINS);ap.add_argument("--images",type=Path,nargs="+",required=True)
    ap.add_argument("--hef",type=Path);ap.add_argument("--cpu-model",type=Path);ap.add_argument("--runs",type=int,default=8)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    if a.runs<1:ap.error("runs must be positive")
    model=a.cpu_model or ASSETS/{"pcb":"pcb_fast.onnx","steel":"steel_neu.onnx"}.get(a.domain,"surface.onnx")
    spec=json.loads((ASSETS/"surface.json").read_text())
    report=dict(domain=a.domain,machine=platform.machine(),platform=platform.platform(),cpu_model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),images=[])
    if a.hef:report["hef_sha256"]=hashlib.sha256(a.hef.read_bytes()).hexdigest()
    with ExitStack() as stack:
        engines=[make_engine(stack,a.domain,None,model)]
        if a.hef:
            engines.append(make_engine(stack,a.domain,a.hef))
            if engines[-1][0].input_size!=engines[0][0].input_size:raise ValueError("Choose the CPU export used to compile this HEF")
        for path in a.images:
            img=cv2.imread(str(path))
            if img is None:raise ValueError(path)
            item=dict(image=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),results={})
            for infer,name in engines:
                inspect_frame(img,a.domain,infer,spec)
                item["results"][name]=dict(latency_ms=[])
            for run in range(a.runs):
                for infer,name in (engines if run%2==0 else reversed(engines)):
                    start=time.perf_counter();hits,priority,_=inspect_frame(img,a.domain,infer,spec)
                    record=item["results"][name];record["latency_ms"].append((time.perf_counter()-start)*1000)
                    record.update(priority=priority,hits=hits)
            for record in item["results"].values():
                record["p50_ms"],record["p95_ms"]=map(float,np.percentile(record["latency_ms"],[50,95]))
            if a.hef:
                cpu,hw=item["results"].values()
                item["priority_agrees"]=cpu["priority"]==hw["priority"]
                item["speedup"]=cpu["p50_ms"]/hw["p50_ms"]
            report["images"].append(item)
    a.output.write_text(json.dumps(report,indent=2))
if __name__=="__main__":main()
