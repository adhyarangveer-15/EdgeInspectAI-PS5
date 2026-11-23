from pathlib import Path
import re, json, hashlib
import numpy as np
import onnxruntime as ort
root=Path(__file__).resolve().parent
data=root
rows=json.loads((data/'manifest.json').read_text())
for r in json.loads((data/'split.json').read_text()):
    if r['category']=='kolektor':
        r['file']=str(data/'samples'/('ksdd-'+r['key'].split('/',1)[1].replace('/','-')+'.npz')); rows.append(r)
spec=json.loads((data/'surface.json').read_text())
opt=ort.SessionOptions();opt.intra_op_num_threads=3
sess=ort.InferenceSession(str(data/'surface.onnx'),opt,providers=['CPUExecutionProvider'])
report={}
for domain,d in spec.items():
    obs=[];names=[];kinds=[];cal=[]
    for r in rows:
        if r['domain']!=domain or r['subset']!='holdout':continue
        key=r['key']; group=key.rsplit('/',1)[0] if r['category']=='kolektor' else key
        # Allocation is deterministic by physical component for Kolektor.
        inc=int(hashlib.sha256(('offline-cal-v1/'+group).encode()).hexdigest(),16)%2==0
        a=np.load(r['file'])['image'].transpose(2,0,1)[None].astype('f')/255
        m=sess.run(None,{'image':a})[0][0,d['start']:d['start']+len(d['labels'])]
        # A four-connected region of at least two cells exists iff an adjacent pair passes.
        score=np.maximum(np.minimum(m[:,1:],m[:,:-1]).max((1,2)),np.minimum(m[:,:,1:],m[:,:,:-1]).max((1,2)))
        obs.append(score);kinds.append(r['kind']!='good');cal.append(inc);names.append(key)
    scores=np.stack(obs);actual=np.array(kinds);cal=np.array(cal)
    base=np.array(d['thresholds'],dtype='f')
    # Per-channel upper quantiles target 95% clean calibration specificity or better.
    clean=scores[cal & ~actual]
    candidates=[]
    for quant in (.90,.92,.94,.96,.98,1.):
        t=np.maximum(base,np.nextafter(np.quantile(clean,quant,axis=0).astype('f'),np.float32(np.inf)))
        pred=(scores>=t).any(1)
        specificity=(~pred[cal & ~actual]).mean()
        sens=pred[cal & actual].mean()
        candidates.append(((specificity>=.95,sens if specificity>=.95 else specificity,specificity),t))
    t=max(candidates,key=lambda v:v[0])[1]
    def result(thresh,sel):
        flag=(scores>=thresh).any(1)
        return dict(TP=int((sel&actual&flag).sum()),FN=int((sel&actual&~flag).sum()),TN=int((sel&~actual&~flag).sum()),FP=int((sel&~actual&flag).sum()))
    report[domain]={'cal':result(t,cal),'before':result(base,~cal),'after':result(t,~cal),'eval_files':[n for n,inc in zip(names,cal) if not inc]}
    d['thresholds']=t.tolist()
    print(domain,{k:v for k,v in report[domain].items() if k!='eval_files'},flush=True)
(root/'surface_calibrated.json').write_text(json.dumps(spec,indent=2));(root/'validation.json').write_text(json.dumps(report,indent=2))
