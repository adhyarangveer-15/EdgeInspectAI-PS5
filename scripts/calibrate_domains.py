"""Recalibrate textile and pharmaceutical heads on previously unused MVTec examples."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import requests
import cv2
import numpy as np
import onnxruntime as ort
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import threading

REV="c75b39616f84db43677bcc8228caaafaf5096d7f"
REPO="foersben/mvtec-ad"
DOMAINS={"textile":("grid","carpet"),"pharma":("pill","capsule")}
def digest(value):return hashlib.sha256(value.encode()).hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets",type=Path)
    parser.add_argument("old_split",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    out=args.output;out.mkdir(exist_ok=True,parents=True)
    excluded={r["key"] for r in json.loads(args.old_split.read_text())}
    meta=requests.get(f"https://huggingface.co/api/datasets/{REPO}/revision/{REV}",timeout=40)
    meta.raise_for_status()
    assert meta.json()["sha"]==REV
    available=[x["rfilename"] for x in meta.json()["siblings"] if x["rfilename"] not in excluded]
    samples=[]
    for domain,categories in DOMAINS.items():
        for category in categories:
            candidates=[k for k in available if k.startswith(category+"/") and len(k.split("/"))==4 and k.split("/")[1] in ("test","train") and k.endswith(".png")]
            # Stratify by label and reserve the second half untouched for evaluation.
            for kind in sorted({k.split("/")[2] for k in candidates}):
                pool=sorted((k for k in candidates if k.split("/")[2]==kind),key=lambda k:digest("factory-v1/"+k))
                limit=70 if kind=="good" else 10
                for i,k in enumerate(pool[:limit]):
                    samples.append(dict(key=k,domain=domain,kind=kind,split="cal" if i%2==0 else "test"))
    spec=json.loads((args.assets/"surface.json").read_text())
    opt=ort.SessionOptions();opt.intra_op_num_threads=2
    session=ort.InferenceSession(str(args.assets/"surface.onnx"),opt,providers=["CPUExecutionProvider"])
    local=threading.local()
    cache=out/"pixels";cache.mkdir(exist_ok=True)
    def load(row):
        path=cache/(digest(row["key"])+".npy")
        if not path.exists():
            if not hasattr(local,"session"):
                local.session=requests.Session()
                local.session.mount("https://",HTTPAdapter(max_retries=Retry(total=5,backoff_factor=.6,status_forcelist=(429,500,502,503,504))))
            reply=local.session.get(f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/"+row["key"],timeout=45)
            reply.raise_for_status()
            im=cv2.imdecode(np.frombuffer(reply.content,np.uint8),cv2.IMREAD_COLOR)
            if im is None: raise ValueError(row["key"])
            np.save(path,cv2.cvtColor(cv2.resize(im,(256,256),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB))
        return np.load(path)
    report={}; pixel_ids=set()
    with ThreadPoolExecutor(10) as pool:
        for row,img in zip(samples,pool.map(load,samples)):
            tag=hashlib.sha256(img.tobytes()).hexdigest()
            if tag in pixel_ids: raise ValueError("Repeated surface pixels: "+row["key"])
            pixel_ids.add(tag)
            d=spec[row["domain"]]
            score=session.run(None,{"image":img.transpose(2,0,1)[None].astype("f")/255})[0][0,d["start"]:d["start"]+len(d["labels"])]
            row["scores"]=np.maximum(np.minimum(score[:,1:],score[:,:-1]).max((1,2)),np.minimum(score[:,:,1:],score[:,:,:-1]).max((1,2))).tolist()
    for domain in DOMAINS:
        rows=[r for r in samples if r["domain"]==domain]
        scores=np.array([r["scores"] for r in rows])
        cal=np.array([r["split"]=="cal" for r in rows])
        defect=np.array([r["kind"]!="good" for r in rows])
        base=np.array(spec[domain]["thresholds"])
        def count(t,ids):
            pred=(scores>=t).any(1)
            return {k:int(np.sum(ids&v)) for k,v in dict(TP=defect&pred,FN=defect&~pred,TN=~defect&~pred,FP=~defect&pred).items()}
        # Fix the operating point using calibration only. Prefer maximum sensitivity at >=95% specificity.
        options=[]
        for q in (.85,.90,.94,.96,.98,1.0):
            reference=np.quantile(scores[cal&~defect],q,axis=0)
            for k in (0,.25,.5,.75,1):
                t=np.maximum(base,(1-k)*base+k*np.nextafter(reference.astype("f"),np.float32(np.inf)))
                cm=count(t,cal);sp=cm["TN"]/(cm["TN"]+cm["FP"]);se=cm["TP"]/(cm["TP"]+cm["FN"])
                options.append(((sp>=.95,se if sp>=.95 else sp,se,-sum(t)),t))
        _,thresholds=max(options,key=lambda r:r[0])
        spec[domain]["thresholds"]=thresholds.tolist()
        report[domain]={"baseline":count(base,~cal),"calibration":count(thresholds,cal),"evaluation":count(thresholds,~cal)}
    (out/"surface.json").write_text(json.dumps(spec,indent=2))
    (out/"surface-evaluation.json").write_text(json.dumps(report,indent=2))
    (out/"surface-membership.json").write_text(json.dumps([{k:v for k,v in r.items() if k!="scores"} for r in samples],indent=2))
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()
