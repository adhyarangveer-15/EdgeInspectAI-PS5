# Codex Handoff Audit

## Git Recovery & Baseline Isolation
- **Pre-continuation remote `main`:** `567ea73`
- **Codex handoff snapshot:** Preserved verbatim on branch `codex-handoff` (`6aa20b7`) plus a separate out-of-repo offline patch/untracked backup.
- **Working repair branch:** `repair-ps5-continuation` branched off `6aa20b7` (`main` untouched).
- **Exact Codex handoff diff (`567ea73..6aa20b7`):** `29 files changed, 1389 insertions(+), 72 deletions(-)` (17 tracked modified files + 12 previously untracked files including `app/src/debug/AndroidManifest.xml`).

---

## Verification of Codex Handoff Claims vs Disk & Hardware Reality

| Codex Claim / Item | Status Confirmed on Disk / Device | Notes & Continuation Action |
|---|---|---|
| Previous run edited ~28 files (+1101/-72) | **Confirmed (29 files, +1389/-72)** | Includes `app/src/debug/AndroidManifest.xml`, `TensorReplayActivity.kt`, `SurfaceResize.kt`, `InspectionImage.kt`, `LivePartGate.kt`, `OverlayView.kt`, `MainActivity.kt`, `MobileYolo.kt`, `YoloDetector.kt`, `SurfaceDetector.kt`, `audit_*.py`, `prepare_*.py`, `fit_imprint.py`, `tensor_replay.py`. |
| Isolated audit package & manifest separation | **Present** | `-PisolatedAudit` sets `applicationId = "com.example.edgeinspect.offline.audit"`, keeping `com.example.edgeinspect.offline` (`files/llama/` 1.18 GB `.pte`) untouched; launcher labels set to `EdgeAI v2` (audit) and `EdgeAI v2 Pro` (production). |
| Android CPU vs desktop CPU parity (~4.6e-6 on same tensor) for `pharma` Card D | **Reproduced in Phase B** | Phase B `parity/pharma/CPU/report.json` showed `same_input_heatmaps.max = 4.62e-6`, `hits = [scratch 0.952, deformation 0.847]`; `independent_preprocessing_heatmaps.max = 0.05077` (`input_diff.max = 0.01176` due to missing `"resize": "area"` on `pharma`, `automotive`, `packaging`). Fixed in continuation via `"resize": "area"` on all 4 domains (`pharma` `Card D` `indep_max` now `7.81e-6`). |
| Flat uniform inputs (`0/127/255`) produced 6 false alerts without detail guard | **Reproduced (`before` `FP=3 textile, 3 packaging`)** | Baseline `hasSurfaceDetail` passed single-line desk frame `Pharma-B#1178`. Tightened to `edge_count >= pixels.size / 64` (`SurfaceResize.kt` & `scripts/inspect_edge.py`). Confirmed `12/12` synthetic-uniform & `4/4` camera-blank `RECAPTURE`. |
| PCB threshold lowering (45 -> 87 FP boxes) reverted cleanly | **Confirmed & Retained** | Shipping PCB cascade thresholds (`0.45 / 0.45`) and `pcb_detail_int8` + `pcb_transfer` + `best.onnx` retained (`audit-pcb.json` `F1=0.747`; `pcbTrial`: `39/40` paired hits, `0/40` control FPs). |
| Experimental `fit_imprint.py` candidate NOT shipped | **Confirmed (`ps5-audit/imprint-candidate/fit.json`)** | `surface.onnx` in repo at `6aa20b7` was still the baseline checkpoint (`cdd34708...`); experimental 1x1 imprint probe (`val F1=0.333`, `test F1=0.286`) was left unshipped. Replaced in continuation with full multi-scale `SurfaceV2` + `PharmaSpatialHeadV2` trained on `1,662` disjoint MVTec images. |
| Device regressions & instrumentation interrupted | **Confirmed (`audit-final-install.log`)** | Codex's install log ended right after APK installation without executing `am instrument`, `stationTrial`, `pcbTrial`, `acceleratorTrial`, or full multi-domain `tensor_replay`. All baseline Phase B and post-fix Phase G hardware runs were completed in continuation. |

---

## Summary of Continuation Additions (`6aa20b7..working tree`)
- **Modified (12 tracked files, including binary model):**
  - Android code & build/manifest: `app/build.gradle.kts`, `app/src/main/AndroidManifest.xml`, `SurfaceResize.kt`, `InspectionImage.kt`, `ReferenceBoard.kt`, `OverlayView.kt`, `MainActivity.kt`, `InspectionPixelsTest.kt`
  - Assets: `app/src/main/assets/surface.onnx` (multi-scale spatial heads + Kolektor `ch21` preservation), `app/src/main/assets/surface.json` (`"resize": "area"` on all 4 surface domains + `cal`-calibrated thresholds)
  - Scripts: `scripts/inspect_edge.py` (`>= 1/64` edge detail rule), `scripts/tensor_replay.py` (added `textile`, `packaging` CLI choices)
- **Added (9 new files):**
  - Tests & training/curation scripts: `app/src/test/java/com/example/edgeinspect/SurfaceResizeTest.kt`, `scripts/prepare_surface_train_v2.py`, `scripts/train_surface_v2.py`, `scripts/refine_pharma_and_splice.py`
  - Audit reports & validation data: `BEFORE_AFTER_VALIDATION.csv`, `CODEX_HANDOFF_AUDIT.md`, `DEVICE_TEST_RESULTS.md`, `REMAINING_ISSUES.md`, `ROOT_CAUSE_ANALYSIS.md`
