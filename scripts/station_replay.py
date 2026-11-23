from pathlib import Path
import json
from argparse import ArgumentParser
from collections import Counter
from zipfile import ZipFile
from urllib.request import urlopen
CLASSES={1:4,2:3,3:0,4:1,5:5,6:6}
REV='08e98c4db5922613fb97176eb3d6497d48260cb1'
def iou(a,b):
    w=max(0,min(a[2],b[2])-max(a[0],b[0]))
    h=max(0,min(a[3],b[3])-max(a[1],b[1]))
    return w*h/max(1e-9,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-w*h)
def score(rows,m):
    out={}
    for gain in m['brightness']:
        at=[r for r in rows if abs(r['gain']-gain)<1e-5]
        empty=[r for r in at if r['type']=='empty']
        assert len(empty)==1
        stats=Counter(empty_seconds=empty[0]['simulated_seconds'],empty_events=empty[0]['events'])
        for kind in ['clean','defective']:
            cases=[r for r in at if r['type']==kind]
            assert len(cases)==len(m['rows']) and {r['key'] for r in cases}==set(m['annotations'])
            stats[kind]=len(cases)
            for r in cases:
                stats[kind+'_flagged']+=r['alert'];stats[kind+'_raw']+=r['candidate_any']
                stats[kind+'_not_seen']+=r['present_frames']==0
                stats[kind+'_abstained']+='abstention' in r
                truth=[]
                if kind=='defective':
                    for line in m['annotations'][r['key']]:
                        x,y,u,v,k=map(int,line.split())
                        truth.append((CLASSES[k],[p/640 for p in (x,y,u,v)]))
                for _,cls,box in sorted(r.get('registered_boxes',[]),key=lambda x:-x[0]):
                    best=max(((iou(box,b),i) for i,(c,b) in enumerate(truth) if c==cls),default=(0,-1))
                    if best[0]>=.5:
                        stats['box_tp']+=1; truth.pop(best[1])
                    else:stats['box_fp']+=1
                stats['box_fn']+=len(truth)
        out[str(gain)]=dict(stats)
    return out
def main():
    p=ArgumentParser(description='Prepare or score the frozen group12000 digital PCB station replay.')
    p.add_argument('action',choices=['prepare','score']);p.add_argument('file',type=Path)
    a=p.parse_args()
    m=json.loads((Path(__file__).parent/'inspection_evidence/station-reservation.json').read_text('utf-8-sig'))
    if a.action=='score':
        print(json.dumps(score(json.loads(a.file.read_text('utf-8-sig'))['rows'],m),indent=2));return
    with ZipFile(a.file,'x') as z:
        for row in m['rows']:
            path,annotation=row.split()
            for kind in ('temp','test'):
                name=path[:-4]+'_'+kind+'.jpg'
                with urlopen(f'https://raw.githubusercontent.com/tangsanli5201/DeepPCB/{REV}/PCBData/{name}',timeout=30) as r:
                    z.writestr(Path(name).name,r.read())
        z.writestr('manifest.json',json.dumps(m))
if __name__=='__main__':main()

