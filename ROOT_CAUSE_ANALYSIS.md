# Root Cause Analysis — EdgeInspectAI PS5 Repair

## Executive Summary
On real-world Realme 12x 5G (`RMX3998`) captures and held-out MVTec AD splits, the baseline shipped inspection build (`main` `567ea73` / `codex-handoff` `6aa20b7`) suffered from five interacting defects across preprocessing, detail gating, reference-board binarization, UI/cascade execution, and surface triage model architecture/training. Each failure mode was independently isolated on desktop and on-device hardware, fixed cleanly, and verified with zero test/card leakage.

---

## 1. Surface Classification Model (`surface.onnx`) Failures on Print Cards, Camera Frames, and Typed Subtypes
### Observed Symptoms
- **Pharma camera cards (`camera-card`):** Both clean camera-captured cards (`Pharma-B-111811.mp4#706` capsule, `Pharma-C-112054.mp4#1881` tablet) produced false defect alerts (`1.000` normal FPR) misclassified as `scratch`, `deformation`, or `imprint defect`, while defective `Pharma-D-112329.mp4#1692` (`faulty_imprint`) missed `imprint defect` (`typed_recall = 0.000`).
- **Pharma held-out subtypes (`val` / `test` / `card-regression`):** `typed_recall` was only `0.300` on `val`, `0.1875` on `test`, and `0.000` on `card-regression`. Channel `34` (`fit_pharma_patches.py`) rejected valid cracks (`capsule/test/crack/000`, `020`) while triggering on camera cards.
- **Automotive (`metal_nut`) high false-positive rate:** `normal_fpr` reached `0.250` on `val`, `0.375` on `test`, and `0.500` on `card-regression` (`scratch` threshold pushed to `0.9979`).
- **Packaging (`bottle` + `zipper`) & Textile (`carpet` + `grid`):** `packaging val` had `0.250` normal FPR (`F1=0.800`) and `test` had `0.867` recall; `textile test` had `0.125` normal FPR (`F1=0.667`).

### Root Causes
1. **Insufficient capacity & missing fine spatial resolution in `surface.onnx` heads (`scripts/surface_training/train.py`):**
   - Baseline heads (`heads.0`..`heads.3`) applied `1x1` convolutions solely to `/pyramid/Concat_1_output_0` (`[1, 128, 32, 32]`, stride 8), ignoring fine stride-4 features (`blocks.1` `[1, 24, 64, 64]`), semantic object context (`blocks.4` `[1, 112, 16, 16]`), and high-resolution edge cues (`256x256` pixels). Without multi-scale spatial (`3x3` / dilated) context, printed pill/capsule lettering (`"500"` / `"FF"`) and hairline cracks could not be separated reliably from normal textures.
2. **Tiny unaugmented studio training pools (`split.json`):**
   - Only `16` normal images per MVTec category were used, with zero augmentation for rectangular portrait/landscape camera aspect ratios (`480x1066` / `248x330`), A4 card outer paper margins / nested card borders, phone JPEG/video compression, or exposure/black-level lift.
   - In `automotive`, `263` grayscale Kolektor commutator strips were mixed into the `16`-image `metal_nut` clean pool, skewing `metal_nut` thresholds (`scratch` drifted to `0.9979`) and causing `37.5%` test FPR.

### Resolution
- Curated a strictly disjoint MVTec AD training (`fit=1,662`) and calibration (`cal=441`) pool via `scripts/prepare_surface_train_v2.py`, excluding all `535` keys in `audit_val (106)`, `audit_test (97)`, and `orig_holdout (332)` plus SHA-256 / pixel-hash / near-duplicate thumbnail matches (`L1 < 0.40`) against all print cards and camera frames.
- Trained `MultiScaleSurfaceHeads` (`scripts/train_surface_v2.py`) fusing a trainable `256->32` RGB edge/contrast stem + `blocks.1` (`64->32`) + `blocks.2` (`32x32`) + `Concat_1` (`32x32`) + `blocks.4` global context (`16->32`) on top of the frozen `/pyramid` backbone, while preserving frozen original Kolektor `surface crack` weights (channel `21`, threshold `0.96874`).
- Refined `head_pharma` (`PharmaSpatialHeadV2`, `scripts/refine_pharma_and_splice.py`) with dedicated `3x3` + dilated spatial blocks, nested double-bordered A4 sheet + JPEG compression + portrait aspect-ratio camera simulation, clean-hinge margin loss, and broadcast `textile` channel `33` (`MaxPool2d(32)`) so `SurfaceDetector.kt` and `scripts/inspect_edge.py` (`gate_map[0,0]`) stay schema-identical without `"review_reduction": "max"`.

---

## 2. Android-vs-Desktop Preprocessing Divergence (`SurfaceResize.kt` & `surface.json`)
### Observed Symptoms
- `tensor_replay.py` in Phase B measured `input_diff.max` up to `0.02745` (`7/255`) on `automotive`, `packaging` (`0.02745`), and `pharma` (`0.01176`), producing heatmap differences up to `0.0951` (`independent_preprocessing_heatmaps.max`).
### Root Cause
- `app/src/main/assets/surface.json` enabled `"resize": "area"` only on `textile` (added by Codex on `textile` + tested), leaving `packaging`, `automotive`, and `pharma` on Android `Bitmap.createScaledBitmap(..., true)` Skia bilinear filtering while desktop inference/training used OpenCV `INTER_AREA`.
### Resolution
- All four domains (`textile`, `packaging`, `automotive`, `pharma`) were trained/calibrated with `INTER_AREA` and configured with `"resize": "area"` in `surface.json`.
- Phase G `tensor_replay.py` confirmed `input_diff.max = 0.0` (exact bit-for-bit match) and `independent_preprocessing_heatmaps.max <= 3.43e-5` across `auto-card-a`, `auto-card-b`, `pharma-card-d`, `pack-card-b` (`in_max <= 0.00392` on `textile-card-b/c`, `pack-card-a`). (Smaller `248x330` screen-recording crops fall back to bilinear when `min(w, h) < 256` per `SurfaceDetector.kt:26`.)

---

## 3. Blank / Sparse Desk Edge False Alerts (`SurfaceResize.kt` & `scripts/inspect_edge.py`)
### Observed Symptoms
- Uniform synthetic inputs (`0`, `127`, `255`) and sparse single-edge desk frames (`Pharma-B-111811.mp4#1178`, `max_diff = 30`, `frac_gt8 = 0.00545`) bypassed `hasSurfaceDetail` and triggered false alerts (`synthetic-uniform` 6/12 FP in `before`).
### Root Cause
- Baseline `SurfaceDetector.kt` had no detail gate; Codex's handoff/earlier `hasSurfaceDetail` checked only whether a single neighboring pixel pair exceeded delta `8` (`max_diff > 8`), allowing a single sharp paper/desk border line on an otherwise blank frame to pass. Meanwhile genuine smallest parts had `frac_gt8 >= 0.01504`.
### Resolution
- Updated `hasSurfaceDetail` in `SurfaceResize.kt` and `has_surface_detail` in `scripts/inspect_edge.py` to require `edge_count >= pixels.size / 64` (`>= 1,024` edges with channel delta `> 8` out of `65,536` pixels on a `256x256` frame), verified by JVM unit test `SurfaceResizeTest`, instrumentation test `InspectionPixelsTest.sparseSingleLineBlankSheetRequiresRecapture`, desktop `camera-blank` (`4/4 RECAPTURE`) / `synthetic-uniform` (`12/12 RECAPTURE`), and hardware `tensor_replay` on `pharma_B_1178_blank.png`.

---

## 4. Reference-Board Low-Gain Abstentions (`ReferenceBoard.kt`)
### Observed Symptoms
- On `stationTrial` at `gain = 0.72` (dimmed illumination), baseline `ReferenceBoard.binary()` abstained on `8/8` clean boards and `8/8` defective boards (`box_fn = 52`, `box_tp = 0`).
### Root Cause
- `ReferenceBoard.binary()` used hardcoded luminance extremes (`gray < 30 || gray > 225`) and a fixed binarization cutoff of `128`. Under `0.72` gain (`max_gray = 184`, `span = 184`), bright regions fell below `225` and midtones shifted across `128`, triggering false low-contrast abstention.
### Resolution
- Replaced fixed cutoffs in `ReferenceBoard.binary()` with a 256-bin histogram Otsu midpoint threshold + dynamic `span >= 80.0` contrast validation and dark/bright extreme-band fraction checks.
- Re-running `stationTrial` on `RMX3998` recovered `gain = 0.72` from `8/8` abstentions (`box_fn = 52`) to `box_tp = 37, box_fp = 1, box_fn = 15, clean_abstained = 0/8, defective_abstained = 2/8`, matching `gain = 1.0` (`37 TP / 1 FP / 15 FN`).

---

## 5. Crop Clamping, Overlay Coloring, Startup Picker, and Redundant 640px Pass
### Observed Causes & Fixes
- **`InspectionImage.kt`:** Added explicit `left/top/width/height` bounds clamping in `orientedFrame` after rotation/crop transformations (covered by `InspectionPixelsTest.croppedRotatedFrameClampsBoundsAndPreservesColor`).
- **`OverlayView.kt`:** Expanded `classColors` from `6` to `11` distinct colors (preventing color collision across 10-class surface domains) and separated final `results` rendering from `provisional` rendering to eliminate object-equality (`det in provisional`) coloring/confidence bugs.
- **`MainActivity.kt`:** Fixed missing initial `domainPicker` startup selection (`domainInitialized` guard), eliminated redundant full-image 640px CPU `detail.detect` execution when GPU/NNAPI `detector` already ran 640px FP32 `best.tflite`, and removed duplicate `overlayView.setResults(emptyList())` in the failure path.
