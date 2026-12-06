"""Offline inspection on Arm Linux. OpenCV camera/image input, ONNX CPU or a compatible Hailo HEF."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "app/src/main/assets"
DOMAINS = ("pcb", "steel", "textile", "packaging", "automotive", "pharma")
LABELS = {"pcb": ["mouse_bite","spur","missing_hole","short","open_circuit","spurious_copper"],
          "steel": ["crazing","inclusion","patches","pitted_surface","rolled-in_scale","scratches"]}
ACTIONS = {"pcb":"Verify the highlighted track or hole against the board drawing.",
           "steel":"Check the indicated surface under controlled lighting against the strip specification.",
           "textile":"Compare the marked weave with the approved fabric swatch.",
           "packaging":"Inspect the closure and perform the approved integrity check.",
           "automotive":"Hold the component and verify the marked area against the drawing.",
           "pharma":"Segregate the suspect unit and verify its surface and imprint against the batch reference."}

def make_engine(stack, domain, hef, onnx_path=None):
    if hef:
        from hailo_platform import VDevice, FormatType
        dev=stack.enter_context(VDevice())
        model=dev.create_infer_model(str(hef))
        shape=tuple(model.input().shape)
        sizes=(320,640) if domain in LABELS else (256,)
        if len(shape)!=3 or shape[0]!=shape[1] or shape[0] not in sizes or shape[2]!=3:
            raise ValueError(f"HEF input {shape} is incompatible with {domain}")
        model.set_batch_size(1)
        model.input().set_format_type(FormatType.FLOAT32)
        model.output().set_format_type(FormatType.FLOAT32)
        config=stack.enter_context(model.configure())
        out=np.empty(model.output().shape,dtype=np.float32)
        bindings=config.create_bindings()
        bindings.output().set_buffer(out)
        def infer(rgb):
            bindings.input().set_buffer(np.ascontiguousarray(rgb))
            config.run([bindings],10000)
            return out
        infer.input_size=shape[0]
        return infer,"HailoRT"
    import onnxruntime as ort
    file={"pcb":"pcb_fast.onnx","steel":"steel_neu.onnx"}.get(domain,"surface.onnx")
    opts=ort.SessionOptions();opts.intra_op_num_threads=4
    sess=ort.InferenceSession(str(onnx_path or ASSETS/file),opts,providers=["CPUExecutionProvider"])
    def infer(rgb):
        tensor=np.ascontiguousarray(rgb.transpose(2,0,1)[None])
        return sess.run(None,{sess.get_inputs()[0].name:tensor})[0][0]
    infer.input_size=sess.get_inputs()[0].shape[-1]
    return infer,"ONNX CPU"

class InsufficientSurfaceDetail(ValueError):
    pass


def detect(frame, domain, infer, spec):
    h,w=frame.shape[:2]
    if domain in LABELS:
        size=infer.input_size
        scale=min(size/w,size/h)
        nw,nh=max(1,round(w*scale)),max(1,round(h*scale))
        left,top=(size-nw)//2,(size-nh)//2
        mat=np.full((size,size,3),114,np.uint8)
        mat[top:top+nh,left:left+nw]=cv2.resize(frame,(nw,nh))
        raw=np.squeeze(infer(cv2.cvtColor(mat,cv2.COLOR_BGR2RGB).astype(np.float32)/255))
        anchors=sum((size//stride)**2 for stride in (8,16,32))
        if raw.shape==(anchors,10):raw=raw.T
        if raw.shape!=(10,anchors):raise ValueError(f"Incompatible raw YOLO output: {raw.shape}")
        bounds=[]; scores=[]; classes=[]
        for col in raw.T[raw[4:].max(axis=0)>=.45]:
            cx,cy,bw,bh=col[:4]
            x1,y1=max(0.,(cx-bw/2-left)/nw),max(0.,(cy-bh/2-top)/nh)
            x2,y2=min(1.,(cx+bw/2-left)/nw),min(1.,(cy+bh/2-top)/nh)
            if x2<=x1 or y2<=y1:continue
            bounds.append([x1*w,y1*h,(x2-x1)*w,(y2-y1)*h])
            scores.append(float(col[4:].max()));classes.append(int(col[4:].argmax()))
        hits=[]
        for c in set(classes):
            ix=[i for i,k in enumerate(classes) if k==c]
            for j in np.ravel(cv2.dnn.NMSBoxes([bounds[i] for i in ix],[scores[i] for i in ix],.44999,.45)):
                i=ix[j]; x,y,bw,bh=bounds[i]
                hits.append(dict(label=LABELS[domain][c],score=scores[i],box=[int(x),int(y),int(x+bw),int(y+bh)]))
        return hits
    pixels=surface_pixels(frame,spec[domain])
    if not has_surface_detail(pixels):
        raise InsufficientSurfaceDetail("No visible surface detail. Reframe the part and repeat inspection.")
    return surface_hits(infer(pixels.astype(np.float32)/255),domain,spec,w,h)


def has_surface_detail(pixels):
    p = pixels.astype(np.int16)
    dh = (np.abs(np.diff(p, axis=0)) > 8).any(axis=2).sum()
    dw = (np.abs(np.diff(p, axis=1)) > 8).any(axis=2).sum()
    return int(dh + dw) >= (p.shape[0] * p.shape[1]) // 64


def surface_pixels(frame, config):
    area = config.get("resize") == "area" and min(frame.shape[:2]) >= 256
    pixels = cv2.resize(frame,(256,256),interpolation=cv2.INTER_AREA if area else cv2.INTER_LINEAR)
    return cv2.cvtColor(pixels,cv2.COLOR_BGR2RGB)


def surface_hits(maps,domain,spec,w,h):
    if maps.shape[:2]==(32,32):maps=maps.transpose(2,0,1)
    if maps.ndim!=3 or maps.shape[1:]!=(32,32):raise ValueError(f"Incompatible surface heatmaps: {maps.shape}")
    d=spec[domain]; hits=[]
    gate=None
    if "review_channel" in d:
        gate_map=maps[d["review_channel"]]
        gate=float(np.partition(gate_map.ravel(),-3)[-3:].mean()) if d.get("review_reduction")=="top3" else float(gate_map[0,0])
    if gate is not None and gate<d["review_threshold"]:return []
    for i,(label,t) in enumerate(zip(d["labels"],d["thresholds"])):
        m=maps[d["start"]+i]
        n,ids,stats,_=cv2.connectedComponentsWithStats((m>=t).astype(np.uint8),connectivity=4)
        for k in range(1,n):
            x,y,bw,bh,area=stats[k]
            if area>=2:
                hits.append(dict(label=label,score=float(m[ids==k].max()),box=[int(x*w/32),int(y*h/32),int((x+bw)*w/32),int((y+bh)*h/32)]))
    if gate is not None and not hits:
        if d.get("review_reduction")=="top3":
            n,ids,stats,_=cv2.connectedComponentsWithStats((gate_map>=d["review_threshold"]).astype(np.uint8),connectivity=4)
            for k in range(1,n):
                x,y,bw,bh,area=stats[k]
                if area>=2:
                    hits.append(dict(label="unclassified surface anomaly",score=float(gate_map[ids==k].max()),box=[int(x*w/32),int(y*h/32),int((x+bw)*w/32),int((y+bh)*h/32)]))
        if not hits:hits.append(dict(label="whole-image appearance review",score=gate,box=[0,0,w,h]))
    return sorted(hits,key=lambda a:-a["score"])[:12]

def review(domain,hits):
    labels={h["label"] for h in hits}
    urgent={"missing_hole","short","open_circuit","surface crack","crack","foreign material","contamination","broken wall","puncture","appearance mismatch"}
    if not hits:return "NONE DETECTED","Check focus and lighting and complete the normal manual inspection."
    priority="CRITICAL" if labels & urgent else "MAJOR"
    if labels=={"spur"}:priority="MINOR"
    if labels <= {"unclassified surface anomaly", "whole-image appearance review"}:priority="REVIEW"
    return priority,ACTIONS[domain]

def inspect_frame(frame,domain,infer,spec):
    try:
        hits = detect(frame,domain,infer,spec)
    except InsufficientSurfaceDetail as error:
        return [],"RECAPTURE",str(error)
    priority,action = review(domain,hits)
    return hits,priority,action


def advise(runner,pte,tokenizer,row):
    labels=", ".join(sorted({hit["label"] for hit in row["candidates"]})) or "none detected"
    prompt=f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\nGive one verification step. Keep the operator review priority.<|eot_id|><|start_header_id|>user<|end_header_id|>\nArea {row['domain']}. Candidates {labels}. Priority {row['priority']}. {row['action']}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n"
    result=subprocess.run([str(runner),"--model_path",str(pte),"--tokenizer_path",str(tokenizer),"--prompt",prompt],capture_output=True,text=True,check=True,timeout=180)
    return result.stdout.split(prompt)[-1].strip()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain",choices=DOMAINS,required=True)
    inputs=parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--image",type=Path);inputs.add_argument("--camera",type=int)
    parser.add_argument("--hef",type=Path);parser.add_argument("--log",type=Path,default=Path("inspections.jsonl"))
    parser.add_argument("--llama-runner",type=Path)
    parser.add_argument("--pte",type=Path);parser.add_argument("--tokenizer",type=Path)
    args=parser.parse_args()
    if args.llama_runner and not (args.pte and args.tokenizer):parser.error("Supply --pte and --tokenizer with --llama-runner")
    spec=json.loads((ASSETS/"surface.json").read_text())
    with ExitStack() as stack:
        infer,runtime=make_engine(stack,args.domain,args.hef)
        cap=None
        if args.camera is not None:
            cap=cv2.VideoCapture(args.camera);stack.callback(cap.release);stack.callback(cv2.destroyAllWindows)
            if not cap.isOpened():raise RuntimeError("Camera unavailable")
        while True:
            frame=cap.read()[1] if cap else cv2.imread(str(args.image))
            if frame is None:raise RuntimeError("Could not read inspection image")
            start=time.perf_counter()
            hits,priority,action=inspect_frame(frame,args.domain,infer,spec)
            row=dict(timestamp=datetime.now(timezone.utc).isoformat(),domain=args.domain,runtime=runtime,
                     ms=round(1000*(time.perf_counter()-start),1),priority=priority,action=action,candidates=hits)
            if cap:
                for hit in hits:
                    x,y,X,Y=hit["box"];cv2.rectangle(frame,(x,y),(X,Y),(0,180,240),2)
                    cv2.putText(frame,hit["label"],(x,max(15,y)),0,.5,(0,180,240),1)
                cv2.putText(frame,f"{priority}  SPACE: log  ESC: exit",(10,25),0,.65,(0,180,240),2)
                cv2.imshow("EdgeInspect",frame); key=cv2.waitKey(1)&255
                if key==27:break
                if key!=32:continue
            if args.llama_runner and priority != "RECAPTURE":
                try:row["llama_advice"]=advise(args.llama_runner,args.pte,args.tokenizer,row)
                except (OSError,subprocess.SubprocessError) as err:row["advisor_error"]=str(err)
            print(json.dumps(row),flush=True)
            with args.log.open("a",encoding="utf-8") as log:log.write(json.dumps(row)+"\n")
            if not cap:break

if __name__=="__main__":main()
