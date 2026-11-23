from pathlib import Path

import cv2
import numpy as np
import onnx
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)


INPUT_SIZE = 640


def preprocess(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Could not read calibration image: {path}")
    height, width = image.shape[:2]
    scale = min(INPUT_SIZE / width, INPUT_SIZE / height)
    resized_width = round(width * scale)
    resized_height = round(height * scale)
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((INPUT_SIZE, INPUT_SIZE, 3), 114, dtype=np.uint8)
    left = (INPUT_SIZE - resized_width) // 2
    top = (INPUT_SIZE - resized_height) // 2
    canvas[top : top + resized_height, left : left + resized_width] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    return np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]


class Reader(CalibrationDataReader):
    def __init__(self, paths: list[Path]):
        self.paths = paths
        self.index = 0

    def get_next(self):
        if self.index >= len(self.paths):
            return None
        path = self.paths[self.index]
        self.index += 1
        return {"images": preprocess(path)}

    def rewind(self):
        self.index = 0


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Calibrate the 640 px backbone and neck with training images only.")
    for name in ("model", "training_images", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    paths = sorted(p for p in args.training_images.iterdir() if p.suffix.lower() in {".jpg", ".png", ".jpeg"})
    if not paths:
        raise ValueError("Empty calibration directory")
    indices = np.linspace(0, len(paths) - 1, min(64, len(paths)), dtype=int)
    graph = onnx.load(str(args.model))
    excluded = [node.name for node in graph.graph.node if node.name.startswith("/model.22/")]
    if not excluded:
        raise ValueError("Expected a YOLOv8 detection head")
    quantize_static(graph, str(args.output), Reader([paths[i] for i in indices]),
                    quant_format=QuantFormat.QDQ, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    per_channel=True, calibrate_method=CalibrationMethod.MinMax, nodes_to_exclude=excluded,
                    extra_options={"ActivationSymmetric": True, "WeightSymmetric": True})
