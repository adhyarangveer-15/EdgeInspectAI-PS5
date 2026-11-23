from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import hashlib, json, os, random, time
import cv2
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import threading

root=Path(__file__).resolve().parent
repo="foersben/mvtec-ad"
rev="c75b39616f84db43677bcc8228caaafaf5096d7f"
meta=requests.get("https://huggingface.co/api/datasets/"+repo+"/revision/"+rev,timeout=25).json()
assert rev==meta['sha']
files={s['rfilename'] for s in meta['siblings']}
out=root/'samples';out.mkdir(exist_ok=True)
group={'carpet':'textile','grid':'textile','bottle':'packaging','zipper':'packaging','metal_nut':'automotive','pill':'pharma','capsule':'pharma'}
records=[]
for category,domain in group.items():
    selected={}
    for key in sorted(files):
        p=key.split('/')
        if len(p)==4 and p[0]==category and p[1] in ('train','test') and key.endswith('.png'):
            if p[1]=='train' and p[2]!='good': continue
            selected.setdefault((p[1],p[2]),[]).append(key)
    for (phase,kind),keys in sorted(selected.items()):
        random.Random(f'edgeinspect-v1-{category}-{phase}-{kind}').shuffle(keys)
        count=16 if phase=='train' else 14
        for i,key in enumerate(keys[:count]):
            mask=key.replace('/test/','/ground_truth/').replace('.png','_mask.png') if kind!='good' else None
            if mask and mask not in files: raise RuntimeError(mask)
            subset='train' if phase=='train' or (kind!='good' and i%4!=0) else 'holdout'
            records.append(dict(domain=domain,category=category,kind=kind,key=key,mask=mask,subset=subset))
local=threading.local()
def getimage(path):
    if not hasattr(local,'session'):
        local.session=requests.Session()
        local.session.mount('https://',HTTPAdapter(max_retries=Retry(total=4,backoff_factor=1,status_forcelist=(429,500,502,503,504))))
    r=local.session.get(f'https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}',timeout=35)
    r.raise_for_status()
    return cv2.imdecode(np.frombuffer(r.content,np.uint8),cv2.IMREAD_UNCHANGED)
def prep(row):
    tag=hashlib.sha256(row['key'].encode()).hexdigest()[:20]
    dest=out/(tag+'.npz')
    if not dest.exists():
        im=getimage(row['key'])
        if im is None: raise ValueError(row['key'])
        if im.ndim==2: im=cv2.cvtColor(im,cv2.COLOR_GRAY2BGR)
        im=cv2.resize(im,(256,256),interpolation=cv2.INTER_AREA)
        mask=getimage(row['mask']) if row['mask'] else np.zeros((256,256),np.uint8)
        if mask.ndim>2: mask=mask[:,:,0]
        mask=cv2.resize(mask,(256,256),interpolation=cv2.INTER_NEAREST)
        np.savez_compressed(dest,image=cv2.cvtColor(im,cv2.COLOR_BGR2RGB),mask=mask)
    row['file']=str(dest)
    return row
print("revision",rev,"images",len(records),flush=True)
done=[]
with ThreadPoolExecutor(12) as pool:
    tasks=[pool.submit(prep,r) for r in records]
    for f in as_completed(tasks):
        done.append(f.result())
        if len(done)%50==0:print("prepared",len(done),flush=True)
(root/'manifest.json').write_text(json.dumps(sorted(done,key=lambda r:r['key'])))
(root/'data-revision.txt').write_text(rev)
