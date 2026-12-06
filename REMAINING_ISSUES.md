# Remaining Issues & Known Limitations

1. **Production Package Keystore Mismatch on Current Handset (`RMX3998`):**
   - `adb install -r EdgeInspectAI-production-debug.apk` failed with `INSTALL_FAILED_UPDATE_INCOMPATIBLE` because the pre-existing `com.example.edgeinspect.offline` package on the handset was signed with the original laptop's debug keystore, whereas `EdgeInspectAI-production-debug.apk` was built on this laptop.
   - To avoid destroying the existing install or its `1.18 GB` `files/llama/Llama-3.2-1B-Instruct-QLORA_INT4_EO8.pte`, `com.example.edgeinspect.offline` was preserved untouched and all updated code + models were validated on `com.example.edgeinspect.offline.audit` (which also verified ExecuTorch Llama with the staged `.pte`). Installing the updated `com.example.edgeinspect.offline` cleanly requires either building with the original `~/.android/debug.keystore` or explicitly uninstalling the old package and re-pushing the two Llama files from your local `<MODELS_DIR>/llama/` backup.

2. **Subtle Pharma MVTec Recall & Typed Recall (`val`/`test`):**
   - While clean `normal_fpr` dropped to `0.000` across `val`, `test`, `card-regression`, and `camera-card` (fixing both false-positive camera card frames `#706` and `#1881`), and `typed_recall` improved more than 3x (`0.1875 -> 0.625` on `test`, `0.30 -> 0.65` on `val`, `0.00 -> 1.00` on `card-regression` and `camera-card`), binary recall on MVTec studio `pharma` `test` was `11/16` (`0.6875` vs `12/16` `0.7500` baseline). Subtle hairline defects (`pill/test/crack/001`, `003`, `capsule/test/crack/020`, `pill/test/color/009`, `pill/test/scratch/019`) remain challenging at `256x256` with conservative `top3` false-positive suppression.

3. **Unmodified YOLO Checkpoints (`PCB` & `Steel`) and Card Subtype Limits:**
   - **Steel (`NEU-DET` / `steel_neu.onnx` / `best.onnx`):** `card-regression` (`n=4` printed paper cards) remains `F1=0.400` (`TP=1, FP=2, FN=1`) because no labeled NEU-DET training/validation corpus is present locally to retrain or recalibrate safely without overfitting printouts.
   - **PCB (`best.onnx` / `pcb_detail_int8.onnx` / `pcb_transfer.onnx`):** Shipping `0.45 / 0.45` thresholds were retained (`card-regression` `n=4` has `1` FP on `Card A`; `pcbTrial` on `80` station templates achieves `39/40` paired hits and `0/40` control FPs with `44000053.jpg` abstaining safely due to low binary contrast).
   - **Textile Card C (`carpet/thread`) & Card A (`carpet/hole`) Subtypes:** Binary detection F1 is `1.000` (`0` FPs on `val`, `test`, `cards`), and `val` `typed_recall` is `1.000`, though `Card A` (`hole`) and `Card C` (`thread`) predict `cut` and `hole`/`foreign material` respectively on the paper printouts (`card-regression typed_recall = 0.000`).

4. **Screen-Recording Small-Crop Bilinear Fallback (`< 256px`):**
   - When an input bitmap's shortest side is `< 256px` (such as the `248x330` cropped screen-recording test fixtures `pharma_B_706_good.png`, `pharma_C_1881_good.png`, `pharma_D_1692_imprint.png`), `SurfaceDetector.kt:26` falls back to `Bitmap.createScaledBitmap` bilinear resizing (`input_diff.max` `0.016–0.031`), whereas live camera frames and full-resolution photo uploads (`>= 256px`) use `areaPixels` (`input_diff.max = 0.0` / `<= 0.00392`).

5. **Kolektor `automotive` Channel `21` (`surface crack`):**
   - Original `heads.2` weights for `surface crack` (`ch 21`, threshold `0.96874`) were preserved frozen inside `surface.onnx` because the local workspace lacks raw KolektorSDD training/test images to independently re-evaluate `surface crack` recall; non-Kolektor `metal_nut` channels (`17..20, 22`) were retrained and verified (`F1=1.000`, `0.000` FPR on `val`, `test`, `card-regression`).

6. **Live Camera UI Session Check & Realme USB Verification Setting:**
   - Full regression coverage ran via `InspectionPixelsTest`, `tensor_replay.py` (including real recorded frames `#706`, `#1881`, `#1692`, `#1178`), `stationTrial`, `pcbTrial`, `acceleratorTrial`, `VisionBenchmark`, and `advisorTrial`. Interactive manual CameraX UI viewfinder swipe/photo-picker gestures were not UI-automated on screen.
   - `Verify apps over USB` (`verifier_verify_adb_installs`) was toggled off by the user during testing to allow `adb install -r`; remember to toggle it back on in Developer Options if desired for daily phone security.
