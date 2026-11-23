"""Fetch a pinned external steel test set using labeled training records with and without defects."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import threading

REV="f62039dda2e98ab21e36346a28a22a59d2951fd3"
BASE=f"https://huggingface.co/datasets/Voxel51/severstal_steel_defects/resolve/{REV}/"

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output",type=Path)
    args=ap.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    response=requests.get(BASE+"samples.json?download=true",timeout=120);response.raise_for_status()
    samples=response.json()["samples"]
    selected=[]
    for actual in (False,True):
        eligible=[r for r in samples if r.get("split")=="train" and r.get("has_defect") is actual]
        chosen=sorted(eligible,key=lambda r:hashlib.sha256(("independent-steel-v1/"+r["image_id"]).encode()).digest())[:60]
        assert len(chosen)==60
        selected.extend(chosen)
    tls=threading.local()
    def fetch(r):
        if not hasattr(tls,"session"):
            tls.session=requests.Session()
            tls.session.mount("https://",HTTPAdapter(max_retries=Retry(total=4,backoff_factor=.5,status_forcelist=(429,500,502,503,504))))
        p=args.output/r["image_id"]
        if not p.exists():
            reply=tls.session.get(BASE+r["filepath"],timeout=40);reply.raise_for_status()
            if not reply.content.startswith(b"\xff\xd8"):raise ValueError(p.name)
            p.write_bytes(reply.content)
        return dict(file=p.name,defective=r["has_defect"],source=r["filepath"],sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    with ThreadPoolExecutor(8) as pool:rows=list(pool.map(fetch,selected))
    (args.output/"manifest.json").write_text(json.dumps(rows,indent=2))
if __name__=="__main__":main()
