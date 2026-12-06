# Device Test Results — Realme 12x 5G (`RMX3998`) & Desktop Regressions

## Test Device & Environment
- **Handset:** Realme 12x 5G (`RMX3998`, product `RMX3998IN`, device `RE5C94L1`), Android 16 (API 36).
- **Isolated Audit Package (`-PisolatedAudit`, launcher label `EdgeAI v2`):** `com.example.edgeinspect.offline.audit`
  - App APK: `<AUDIT_DIR>/apks/EdgeInspectAI-audit-debug.apk` (`275,238,412` bytes, SHA-256 `C8302B3E0E8C24C074E50B3F57090A955E0B51D6F797D5266800280C206AA906`)
  - AndroidTest APK: `<AUDIT_DIR>/apks/EdgeInspectAI-audit-androidTest.apk` (`658,311` bytes, SHA-256 `73AF83C1A5947EF73481B995EE968C7F1B826052BDBFCFEF23B68DE11D3242AB`)
- **Production Debug APK (launcher label `EdgeAI v2 Pro`):** `<AUDIT_DIR>/apks/EdgeInspectAI-production-debug.apk` (`275,238,408` bytes, SHA-256 `AE28504D74EA289600C0A0067A4E859E8974C6F76BFEBF9B743AD04E40785100`)
  - *Note:* Existing on-phone `com.example.edgeinspect.offline` (`files/llama/` 1.18 GB `.pte` intact) was signed by the original development machine's debug keystore (`INSTALL_FAILED_UPDATE_INCOMPATIBLE` against the secondary build machine's debug keystore), so it was preserved untouched rather than uninstalled/wiped. Full updated APK hardware verification ran on `com.example.edgeinspect.offline.audit`.
  - *(Large binary artifacts, test APKs, and MVTec datasets live in external sibling folders `<AUDIT_DIR>`, `<CARDS_DIR>`, and `<MODELS_DIR>` outside this Git repository.)*

---

## 1. Automated Test Suites
| Suite | Scope | Result |
|---|---|---|
| `:app:testDebugUnitTest --rerun` (production) | JVM unit tests (`ExampleUnitTest` 1, `InspectionSopTest` 3, `LivePartGateTest` 4, `PhaseTwoTest` 2, `SurfaceResizeTest` 3) | `BUILD SUCCESSFUL` (`13 tests, 0 failures, 0 errors, 0 skipped`) |
| `:app:testDebugUnitTest -PisolatedAudit --rerun` | Isolated audit JVM unit tests (same 5 suites, 13 tests) | `BUILD SUCCESSFUL` (`13 tests, 0 failures, 0 errors, 0 skipped`) |
| `python -m unittest test_part_flow -v` | Python station lighting unit tests (`scripts/test_part_flow.py`) | `Ran 3 tests in 0.157s OK` |
| `am instrument -w com.example.edgeinspect.offline.audit.test/...` | On-device `ExampleInstrumentedTest` (1) + `InspectionPixelsTest` (5 incl. rotated/clamped crop & sparse blank sheet rejection) | `OK (6 tests)` in `3.603s` |

---

## 2. On-Device `stationTrial` (`ReferenceBoard` Otsu Binarization Fix)
- Evidence: `<AUDIT_DIR>/device-baseline/audit-station-result.json` (baseline) vs `<AUDIT_DIR>/phase-g-device/station-result.json` (post-fix).

| Gain | Metric | Baseline (`6aa20b7`) | Final Build |
|---|---|---|---|
| `1.0` | `clean_flagged` / `clean_abstained` | `0 / 8` / `0 / 8` | `0 / 8` / `0 / 8` |
| `1.0` | `defective_abstained` | `2 / 8` | `2 / 8` |
| `1.0` | `box_tp / box_fp / box_fn` | `37 / 1 / 15` | `37 / 1 / 15` |
| `0.72` | `clean_abstained` | **`8 / 8` (100% abstained)** | **`0 / 8` (0% abstained, 0 FP)** |
| `0.72` | `defective_abstained` | **`8 / 8` (100% abstained)** | **`2 / 8` (matches `gain=1.0`)** |
| `0.72` | `box_tp / box_fp / box_fn` | **`0 / 0 / 52`** | **`37 / 1 / 15` (matches `gain=1.0`)** |

---

## 3. On-Device `pcbTrial`, `acceleratorTrial`, and `VisionBenchmark`
- **`pcbTrial` (`<AUDIT_DIR>/phase-g-device/pcb-trial.json`):**
  - `paired`: `n=40`, `hits=39`, `abstain=1` (`paired/44000053.jpg`, low contrast template), median `74.0 ms`.
  - `control`: `n=40`, `hits=0` (`0%` false alerts), `abstain=1` (`control/44000053.jpg`), median `67.7 ms`.
- **`VisionBenchmark` (`<AUDIT_DIR>/phase-g-device/vision-benchmark-latest.json`, `28` runs):**
  - `sample_missing_hole.jpg` (`fast` 320px): `ORT CPU` `99.4 ms`, `XNNPACK + CPU` `82.1 ms`, `LiteRT NNAPI` `93.4 ms`, `LiteRT GPU` `62.2 ms` (`short 0.484–0.490`).
  - `sample_missing_hole.jpg` (`detail` 640px): `ORT CPU` `372.7 ms`, `LiteRT GPU` `175.5 ms` (`missing_hole 0.896, 0.734`).
  - `sample_missing_hole.jpg` (`int8` 640px): `ORT CPU` `322.8 ms`, `XNNPACK + CPU` `226.9 ms` (`missing_hole 0.879, 0.637`).
  - `steel_metal_surface_crack.jpg`: `fast GPU` `67.3 ms`, `detail GPU` `177.3 ms`, `hits=[]` (`0` FPs).
  - `review_bottle_broken_small.jpg` (`surface.onnx` refined v2): `ORT CPU` `253.7 ms`, `XNNPACK + CPU` `121.7 ms`, `NNAPI -> XNNPACK + CPU` **`119.4 ms`**, `GPU -> XNNPACK + CPU` `121.5 ms` (`broken wall 1.0`, `unclassified surface anomaly 1.0`).

---

## 4. On-Device Desktop-vs-Android `tensor_replay.py` Parity (`phase-g-parity/`)
All updated APK runs on `RMX3998` confirm `"resize": "area"` eliminates Android-vs-desktop resize drift on >= 256px inputs and that real camera captures behave identically on phone hardware and desktop:

| Case & Domain | Engine | `med_ms` | `input_diff.max` | `same_input_heatmaps.max` | `indep_preproc_heatmaps.max` | Device Hits |
|---|---|---|---|---|---|---|
| `pharma-card-d` (`faulty_imprint`) | `CPU` | `401.5` | `0.0` | `7.81e-06` | `7.81e-06` | `unclassified (0.866), scratch (0.440), imprint defect (0.375), puncture (0.362)` |
| `pharma-card-d` (`faulty_imprint`) | `NNAPI/XNN` | `154.7` | `0.0` | `7.23e-06` | `7.23e-06` | Identical (`imprint defect 0.375`) |
| `pharma-706-good` (real camera) | `NNAPI/XNN` | `117.8` | `0.0196`* | `5.72e-06` | `0.0898` | **`[]` (Clean, 0 FP — before had false scratch/deformation)** |
| `pharma-1881-good` (real camera) | `NNAPI/XNN` | `123.6` | `0.0314`* | `3.39e-05` | `0.1003` | **`[]` (Clean, 0 FP — before had false alerts)** |
| `pharma-1692-imprint` (real camera) | `NNAPI/XNN` | `123.5` | `0.0157`* | `8.43e-06` | `0.2409` | **`unclassified (0.781), imprint defect (0.482), puncture (0.409)`** |
| `pharma-1178-blank` (blank edge) | `CPU` | — | — | — | — | **`InsufficientSurfaceDetail` (RECAPTURE)** |
| `auto-card-a` (`good`) | `NNAPI/XNN` | `140.3` | `0.0` | `2.10e-05` | `2.10e-05` | **`[]` (Clean, 0 FP)** |
| `auto-card-b` (`scratch`) | `NNAPI/XNN` | `145.7` | `0.0` | `7.93e-06` | `7.93e-06` | **`scratch (1.0), unclassified (1.0)`** (before mislabeled bent/discoloration) |
| `textile-card-b` (`good`) | `NNAPI/XNN` | `136.0` | `0.00392` | `2.92e-06` | `0.0366` | **`[]` (Clean, 0 FP)** |
| `textile-card-c` (`thread`) | `NNAPI/XNN` | `137.0` | `0.00392` | `3.81e-06` | `0.0168` | `unclassified (0.995), hole (0.981), foreign material (0.884)` |
| `pack-card-a` (`good`) | `NNAPI/XNN` | `162.5` | `0.00392` | `2.51e-05` | `1.85e-04` | **`[]` (Clean, 0 FP)** |
| `pack-card-b` (`broken_large`) | `NNAPI/XNN` | `154.9` | `0.0` | `2.45e-05` | `2.45e-05` | **`broken wall (1.0), unclassified (0.999)`** |
| `pcb-card-b` | `GPU` | `57.9` | `0.0392` | — | — | `[]` |
| `steel-card-d` | `GPU` | `56.9` | `0.0353` | — | — | `[]` |

*\*Screen-recording ROI fixtures (`248x330`) have `min(w, h) = 248 < 256`, so `SurfaceDetector.kt:26` intentionally routes them through `Bitmap.createScaledBitmap` bilinear scaling while >= 256px camera/photo images route through exact `areaPixels` (`input_diff.max = 0.0`).*

---

## 5. Offline ExecuTorch Llama & SOP Advisor Verification
- Ran `advisorTrial` on `com.example.edgeinspect.offline.audit` BOTH **without** `files/llama` (confirmed clean missing-model handling / SOP fallback behavior) and **with** `Llama-3.2-1B-Instruct-QLORA_INT4_EO8.pte` + `tokenizer.model` staged (`files/llama/`):
  - `<AUDIT_DIR>/phase-g-device/audit-advisor-trial.json`: **`12/12` cases completed, `accepted=10`, `correct=10`** (`ttft_ms` ~1.7–5.0 s on first/cold vs subsequent calls), matching baseline production `existing-prod-advisor-trial.json` (`12 total, 10 accepted, 10 correct`).

---

## Reproduction & Deployment Commands

```powershell
# 1. Surface v2 Training & Audit (PowerShell, using project .venv)
$py = "<VENV_PYTHON>"
& $py scripts/prepare_surface_train_v2.py --cards-dir "<CARDS_DIR>" --audit-dir "<AUDIT_DIR>" --out-dir "<AUDIT_DIR>/mvtec_train_v2"
& $py scripts/train_surface_v2.py --epochs 24 --steps-per-epoch 48 --data-dir "<AUDIT_DIR>/mvtec_train_v2" --out-dir "<AUDIT_DIR>/surface-v2-candidate"
& $py scripts/refine_pharma_and_splice.py --epochs 34 --steps-per-epoch 24 --batch-size 24 --data-dir "<AUDIT_DIR>/mvtec_train_v2" --v2-dir "<AUDIT_DIR>/surface-v2-candidate" --out-dir "<AUDIT_DIR>/surface-v2-refined2"
& $py scripts/audit_surfaces.py "<AUDIT_DIR>/mvtec" "<CARDS_DIR>" "<AUDIT_DIR>/phase-e-refined2" --baseline-spec "<AUDIT_DIR>/baseline-surface.json"

# 2. Build & Test Separate APKs
$env:JAVA_HOME = "<JAVA_HOME>"
$env:ANDROID_HOME = "<ANDROID_SDK>"
.\gradlew.bat :app:testDebugUnitTest :app:assembleDebug :app:assembleDebugAndroidTest -PisolatedAudit
.\gradlew.bat :app:testDebugUnitTest :app:assembleDebug

# 3. Deploy Audit APK & Run Instrumentation on Realme 12x 5G
adb install -r "<AUDIT_DIR>/apks/EdgeInspectAI-audit-debug.apk"
adb install -r "<AUDIT_DIR>/apks/EdgeInspectAI-audit-androidTest.apk"
adb shell am instrument -w com.example.edgeinspect.offline.audit.test/androidx.test.runner.AndroidJUnitRunner

# 4. Deploy Production APK onto a clean handset (or after backing up / uninstalling old-keystore com.example.edgeinspect.offline)
adb install -r "<AUDIT_DIR>/apks/EdgeInspectAI-production-debug.apk"
# Optional: restore local Llama 3.2 1B model if freshly installed
# adb push "<MODELS_DIR>/llama/Llama-3.2-1B-Instruct-QLORA_INT4_EO8.pte" /data/local/tmp/
# adb push "<MODELS_DIR>/llama/tokenizer.model" /data/local/tmp/
# adb shell "run-as com.example.edgeinspect.offline mkdir -p files/llama && run-as com.example.edgeinspect.offline cp /data/local/tmp/Llama-3.2-1B-Instruct-QLORA_INT4_EO8.pte files/llama/ && run-as com.example.edgeinspect.offline cp /data/local/tmp/tokenizer.model files/llama/ && rm -f /data/local/tmp/Llama-3.2-1B-Instruct-QLORA_INT4_EO8.pte /data/local/tmp/tokenizer.model"
```
