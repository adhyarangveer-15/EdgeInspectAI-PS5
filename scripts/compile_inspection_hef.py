"""Compile an EdgeInspect ONNX graph on a Hailo DFC host with representative RGB calibration images."""
import argparse
from pathlib import Path
import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arch", required=True, help="DFC target supported by the installed SDK and device")
    args = parser.parse_args()
    from hailo_sdk_client import ClientRunner
    surface = args.onnx.name == "surface.onnx"
    size = 256 if surface else (320 if args.onnx.name in {"steel_neu.onnx", "pcb_fast.onnx"} else 640)
    images = []
    for path in sorted(args.calibration.iterdir()):
        image = cv2.imread(str(path)) if path.is_file() else None
        if image is None:
            continue
        if surface:
            image = cv2.resize(image, (size, size))
        else:
            h, w = image.shape[:2]
            scale = min(size / h, size / w)
            nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
            left, top = (size - nw) // 2, (size - nh) // 2
            pad = np.full((size, size, 3), 114, np.uint8)
            pad[top:top + nh, left:left + nw] = cv2.resize(image, (nw, nh))
            image = pad
        images.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255)
    if not images:
        parser.error("Provide representative images for this domain")
    runner = ClientRunner(hw_arch=args.arch)
    runner.translate_onnx_model(str(args.onnx), args.onnx.stem)
    runner.optimize(np.stack(images))
    args.output.write_bytes(runner.compile())


if __name__ == "__main__":
    main()
