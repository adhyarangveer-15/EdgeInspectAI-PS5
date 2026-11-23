# Factory build model provenance

The CPU PCB path combines the tiled-design 640 px mixed INT8 export with the grouped 640 px parent checkpoint. The realme GPU path runs FP32-weight LiteRT exports of the tiled-design and grouped checkpoints. The FP32 verification graph and four overlapping crops run on uncertain inputs. The 320 px PCB graph remains available to the engineering benchmark. Steel uses the 320 px graph followed by the 640 px verification policy. Each source has the same six-class ordering as its training configuration.

PCB models start with generic COCO YOLOv8n, then train on grouped PCB images and original design crops. The tiled stage selects on design 11 and evaluates on design 12. Neither design appears in the preceding checkpoint training. Raw-board mirror revision 77c2517907b94e42b931d894a88490fecb919685. Pixel hashes, source group IDs, operating thresholds and evaluation results are in the evidence archive. Training-code entry points are train_partitioned.py, fit_board_tiles.py and quantize_detail.py. Class scores are measured with score_export.py. score_cascade.py replays the shipping dispatch policy at its fixed threshold on desktop.

Steel models start with generic COCO YOLOv8n and train on NEU-DET-corrected. See app/src/main/assets/steel_model_notice. The external Severstal check uses labeled examples from a different production setting. Image-level transfer results differ considerably from in-domain results.

The shared four-domain surface graph uses an EfficientDet-D0 feature pyramid, typed classifications and normal-patch anomaly scores. A logistic gate screens textiles. A defect-balanced patch classifier screens pharmaceutical units using the mean of the top three patch probabilities. Reproduce the base graph using surface_training, generate unused examples with calibrate_domains.py and fit the prior heads with fit_surface_screen.py. Apply fit_pharma_patches.py to that prior export for the current pharma head. Keep the base graph before appending the two channels. Surface and dataset attributions are in the app assets.

The five LiteRT YOLO exports use the same trained FP32 convolution weights as their corresponding ONNX models. The Android decoder converts the three grids of distribution and class logits to boxes. Rebuild with scripts/export_mobile_yolo.py. pcb_transfer.onnx is the grouped, pre-tile 640 px checkpoint.

The optional paired board classifier uses two registered 640 px binary line scans. It was fitted on 200 entries from the DeepPCB trainval split using fit_reference_board.py. The scan corpus is designated for research by its authors. A pin hole and a missing hole have separate class IDs.

| Packaged asset | SHA-256 |
|---|---|
| best.onnx | c0325b3382dbb2d4b58e0f864c29f0823e03de54161e8b8de18042c814e6a54d |
| best.tflite | 09cc69e3ad45fe9628cb1a1d13b700e065e7e3c85f63425d90b2f47350255ab9 |
| pcb_detail_int8.onnx | 96481147e6eb1e10a95e7e26bc6f7fecb4e2b362fa7fa2f703e342893a240ad1 |
| pcb_fast.onnx | 8227f647a1d65db65b46f7c136f5612e6d729798282ac4ac0c40d08f4b38b6be |
| pcb_fast.tflite | 7c8f3088738c3bf16b7c70b8929274537fa0b2e8c943e4898637bad3a850d8c5 |
| pcb_reference.onnx | 282d1b0a990098c5dab32636674544000c0cf1f6307bec7a4c7a8bdac295d1f2 |
| pcb_transfer.onnx | 19418ebc0b93c02adebe783cd12e4b71fe5acb7a841f71707d57885ef5f932d5 |
| pcb_transfer.tflite | 44cd4424eb703dca5bf585e549a99675028e4bb86ceecb16b5f1233e1444ccb8 |
| steel_detail.onnx | 68bbce8456b05afb28a172dde1d8a54d8d83096eaccdc2a4e2ca0456a6d9a018 |
| steel_detail.tflite | 1ec47ed8b7676137849eebe994dbf32660c4627c9b4d0af124578d4b2c0bf4cf |
| steel_neu.onnx | 04ce4ce37d9308125f5cc6b7709f2d4eb7fc154817d8661d419035012d36f378 |
| steel_neu.tflite | 91e1a79102983c2fc2b0f545b7bafc75c6a54a44072fc393eaa046877b9c5973 |
| surface.json | 57a87f05a6b0089b133e212d1c9431fc8cbfbc800276e2eca33c13d27e8bb9b4 |
| surface.onnx | cdd34708d5af9739afbe85cd2a3ac1fa347772b886ec9a34597ad01d751b8819 |
