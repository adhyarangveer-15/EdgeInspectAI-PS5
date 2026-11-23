# Reproduce the surface detector

Use Python 3.11 with torch, torchvision, effdet 0.4.1, timm 1.0.22, OpenCV, numpy, requests, onnx and onnxruntime. This run used torch 2.14.1 on CPU. Work in this directory.

1. Download the original EfficientDet-D0 state dictionary as `efficientdet.pth` from https://github.com/rwightman/efficientdet-pytorch/releases/download/v0.1/tf_efficientdet_d0_34-f153e0cf.pth . Verify SHA-256 `f153e0cfe3c987981ab2d02ce32c8a5fa0b4092bc97abcf95c887e2e05bd4003`.
2. Download the fine-annotation Kolektor archive as `kolektor.zip` from https://go.vicos.si/kolektorsdd . Verify SHA-256 `65dc621693418585de9c4467d1340ea7958a6181816f0dc2883a1e8b61f9d4dc`.
3. Run `python get_images.py` to fetch the pinned MVTec AD subset and prepare RGB thumbnails and masks.
4. Run `python train.py` to generate surface.onnx, surface.json, split.json and holdout.json. Export also checks the numerical output against PyTorch. Use the two surface model files together in app/src/main/assets.

The included split and evaluation report correspond to the packaged model. Read the dataset and model attribution files in the app assets before redistribution.

## Offline release

After preparing the data and running train.py, run `python calibrate.py` in this directory. Copy surface_calibrated.json to app/src/main/assets/surface.json. The base thresholds in the training directory are retained for before/after comparisons. The 165 evaluation images and counts appear in ../inspection_evidence/validation.json.
