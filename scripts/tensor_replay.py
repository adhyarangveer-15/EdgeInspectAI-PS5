"""Run a PNG through actual Android detectors and compare intermediate arrays on CPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import cv2
import numpy as np
import onnxruntime as ort
from inspect_edge import ASSETS

PKG = "com.example.edgeinspect.offline.audit"
PRIVATE = "cache/tensor-replay"
ADB = shutil.which("adb") or str(Path(os.environ.get("LOCALAPPDATA",""))/"Android/Sdk/platform-tools/adb.exe")


def adb(*args, data=None, check=True):
    return subprocess.run([ADB,*args],input=data,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                          check=check,timeout=90)


def diff(a,b):
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError(f"Invalid tensor comparison: {a.shape}, {b.shape}")
    err = np.abs(a-b)
    return dict(max=float(err.max()), mean=float(err.mean()), p99=float(np.quantile(err,.99)))


def decode_grids(grids, size):
    outputs = []
    for grid in sorted(grids, reverse=True):
        raw = grids[grid].reshape(grid,grid,70)
        dist = raw[:,:,:64].reshape(grid,grid,4,16)
        weights = np.exp(dist - dist.max(-1,keepdims=True))
        sides = (weights @ np.arange(16,dtype=np.float32)) / weights.sum(-1)
        y,x = np.mgrid[:grid,:grid].astype(np.float32) + .5
        l,t,r,b = sides.transpose(2,0,1)
        coords = np.stack([x+(r-l)/2,y+(b-t)/2,l+r,t+b],-1)*(size/grid)
        probs = 1/(1+np.exp(-np.clip(raw[:,:,64:],-80,80)))
        outputs.append(np.concatenate([coords,probs],axis=-1).reshape(-1,10).T)
    return np.concatenate(outputs,axis=1)


def replay(image, domain, engine, out):
    fixture = cv2.imencode(".png",image)[1].tobytes()
    out.mkdir(parents=True,exist_ok=True)
    adb("shell","am","force-stop",PKG)
    adb("shell","run-as",PKG,"mkdir","-p",PRIVATE)
    adb("shell","run-as",PKG,"rm","-f",f"{PRIVATE}/result.json")
    png = out/"fixture.png"
    png.write_bytes(fixture)
    staging = "/data/local/tmp/ps5-" + hashlib.sha256(fixture).hexdigest() + ".png"
    adb("push",str(png),staging)
    adb("shell","run-as",PKG,"cp",staging,f"{PRIVATE}/fixture.png")
    adb("shell","rm","-f",staging)
    adb("shell","am","start","-W","-n",f"{PKG}/com.example.edgeinspect.TensorReplayActivity",
        "--es","engine",engine,"--es","domain",domain)
    for _ in range(120):
        res = adb("exec-out","run-as",PKG,"cat",f"{PRIVATE}/result.json",check=False)
        if res.stdout.startswith(b"{"):
            break
        time.sleep(1)
    else:
        raise RuntimeError(f"No Android result: {engine}/{domain}")
    report = json.loads(res.stdout)
    if "error" in report:
        raise RuntimeError(str(report))
    assert report["fixture_sha256"] == hashlib.sha256(fixture).hexdigest()
    asset = ASSETS/report["asset"]
    assert hashlib.sha256(asset.read_bytes()).hexdigest() == report["asset_sha256"]
    lite = asset.suffix == ".tflite"
    yolo = domain in ("steel","pcb")
    size = 320 if yolo else 256
    def array(name):
        data = adb("exec-out","run-as",PKG,"cat",f"{PRIVATE}/{name}.f32").stdout
        return np.frombuffer(data,dtype="<f4")
    device = (array("input-nhwc").reshape(size,size,3).transpose(2,0,1) if lite
              else array("input-nchw").reshape(3,size,size))[None]
    h,w = image.shape[:2]
    if yolo:
        scale = size/max(h,w)
        nw,nh = max(1,int(w*scale+.5)),max(1,int(h*scale+.5))
        x,y = (size-nw)//2,(size-nh)//2
        mat = np.full((size,size,3),114,np.uint8)
        mat[y:y+nh,x:x+nw] = cv2.resize(image,(nw,nh))
    else:
        spec = json.loads((ASSETS/"surface.json").read_text())[domain]
        mode = cv2.INTER_AREA if spec.get("resize") == "area" and min(h,w) >= size else cv2.INTER_LINEAR
        mat = cv2.resize(image,(size,size),interpolation=mode)
    desktop = np.ascontiguousarray(mat[:,:,::-1].transpose(2,0,1)[None],dtype=np.float32)/255
    opt = ort.SessionOptions()
    opt.intra_op_num_threads=3
    session = ort.InferenceSession(str(asset.with_suffix(".onnx")),opt,providers=["CPUExecutionProvider"])
    def infer(value):
        return session.run(None,{session.get_inputs()[0].name:value})[0][0]
    same_input = infer(device)
    independent = infer(desktop)
    arrays = dict(android_input=device, desktop_input=desktop, desktop_output=independent,
                  desktop_on_android_input=same_input)
    if lite:
        grids = {g:array(f"grid-{g}").reshape(g,g,70) for g in (size//8,size//16,size//32)}
        arrays.update({f"android_grid_{g}":grid for g,grid in grids.items()})
        actual = decode_grids(grids,size)
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            report["desktop_litert"] = "unavailable"
        else:
            interpreter = Interpreter(model_path=str(asset),num_threads=2)
            interpreter.allocate_tensors()
            interpreter.set_tensor(interpreter.get_input_details()[0]["index"],device.transpose(0,2,3,1).copy())
            interpreter.invoke()
            for tensor in interpreter.get_output_details():
                grid = interpreter.get_tensor(tensor["index"])[0]
                report[f"same_flatbuffer_grid_{len(grid)}"] = diff(grid,grids[len(grid)])
                arrays[f"desktop_grid_{len(grid)}"] = grid
    else:
        actual = array("output").reshape(same_input.shape)
    arrays["android_output"] = actual
    report["input_diff"] = diff(device,desktop)
    for name,expected in [("same_input",same_input),("independent_preprocessing",independent)]:
        if yolo:
            report[name+"_xywh_px"] = diff(actual[:4],expected[:4])
            report[name+"_class_probs"] = diff(actual[4:],expected[4:])
        else:
            report[name+"_heatmaps"] = diff(actual,expected)
    np.savez_compressed(out/"tensors.npz",**arrays)
    (out/"report.json").write_text(json.dumps(report,indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--domain",choices=("pcb","steel","pharma","automotive","textile","packaging"),required=True)
    parser.add_argument("--image",type=Path,required=True)
    parser.add_argument("--engines",nargs="+",default=["CPU","NNAPI","GPU"])
    args = parser.parse_args()
    image = cv2.imread(str(args.image))
    if image is None:
        raise ValueError(args.image)
    for engine in args.engines:
        report = replay(image,args.domain,engine,args.output/engine)
        print(engine,report["actual"],flush=True)
