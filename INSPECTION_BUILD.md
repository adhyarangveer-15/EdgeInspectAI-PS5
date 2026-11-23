# EdgeInspectAI Android inspection build

The current submission is in reports/PS5 Submission. The 17 November release and its benchmark evidence are in reports/EdgeInspectAI-Phase2. The earlier Factory release is archived separately.

## Reproduce the offline PCB demonstration

Disable Wi-Fi and mobile data. In PCB inspection, select **Sample** and **Aligned PCB | Good reference control**, then **Run inspection**. The image on screen is also the known-good reference for artwork 50600050. The self-comparison should produce zero candidates. Select **Aligned PCB | Defective scan** and run inspection again. Both samples use the paired 640 px binary comparator. The second inspection uses the very same bundled reference and should show five candidates and critical priority. Tap **Ask Llama**, wait for the local procedure, then open **View local inspection log** to see both records. Import the licensed model and tokenizer before the offline demonstration. The reference and test scans are from the DeepPCB research dataset at revision 08e98c4db5922613fb97176eb3d6497d48260cb1, group50600. The clean control is a self-comparison.

## Use the live station

Fix the camera, lighting and background. Select **Live**, clear the inspection area and tap **Set empty station**. The app shows **Waiting for part** until enough cells differ from the empty view. Recalibrate after moving the camera or changing lighting. A live defect alert requires the same label and overlapping location on three successive analyzed frames. Freeze is available for an inspected part once provisional candidates have cleared or confirmed. Keep one part in view at a time. A fast-moving or low-contrast part can be missed. Use still or paired review for suspicious parts.

## Reproduce the reserved digital PCB test

From the project root run the following commands with the signed debug app installed, USB debugging enabled and adb available. The preparation step fetches the pinned upstream scans. Start with a new output ZIP. The app runs the replay locally.

```powershell
python scripts/station_replay.py prepare station-fixtures.zip
adb push station-fixtures.zip /data/local/tmp/edgeinspect-station-fixtures.zip
adb shell run-as com.example.edgeinspect.offline cp /data/local/tmp/edgeinspect-station-fixtures.zip files/station-fixtures.zip
adb shell am force-stop com.example.edgeinspect.offline
adb shell am start -W -n com.example.edgeinspect.offline/com.example.edgeinspect.MainActivity --ez stationTrial true
```

Wait for the trial to finish, then pull the JSON with the command below. The file is replaced atomically at completion. When repeating the test, check its modification time. Use the package ID of the installed build if you built the Windows project directly.

```powershell
adb exec-out run-as com.example.edgeinspect.offline cat files/station-result.json | Set-Content -Encoding utf8 station-result.json
python scripts/station_replay.py score station-result.json
```

The reservation records the eight pairs, annotations and frozen gate/model hashes. Raw phone results and card-level observations are in scripts/inspection_evidence. The replay uses a synthetic background, a translated board image and two digital gains. The earlier 70-photo folder is a regression set with 41 exact training matches. For physical qualification reserve and identify a new manufacturing lot before tuning, measure actual illumination at each setup, and use independently manufactured good boards.

## Run an inspection

Select the product area, then choose a sample, a photo or the rear camera. The screen highlights candidates, assigns a review priority and gives an operator action. A major or critical candidate triggers haptic and accessibility alerts. A still inspection or a frozen frame creates a local CSV entry. A blank result requires manual inspection. Live analysis drops queued frames to keep the display current.

Six areas are available: PCB, rolled steel, fabric, packaging, automotive components and visible tablet/capsule surfaces. PCB and steel automatically verify uncertain full-image results with the higher-resolution model and overlapping crops. The casting sample is labeled as an example outside the rolled-strip training domain.

Use **On-device model settings** to import the Llama 3.2 1B Instruct ExecuTorch PTE and its matching tokenizer. The app checks both SHA-256 hashes before promoting the files. The model is licensed separately. Ask Llama after completing an inspection or freezing a frame. The prompt supplies normalized XYXY coordinates, ordinal priority and two actions retrieved from a local procedure. The operator sees the selected approved text or a labeled rule fallback. Site staff should review the supplied demonstration procedures before using them on their own products.

For a 640 × 640 binary PCB line scan, select PCB and the photo input, then choose the image of the board being inspected. Tap **Compare with aligned 640 px binary reference** and choose a known-good scan of the same artwork, orientation, crop and polarity. Reference mismatch or insufficient contrast requests another input. Regular camera and photo inspection use the single-image detectors.

The realme RMX3998 defaults to the GPU for board and steel YOLO models unless an operator previously selected another engine. Use **Vision engine** to select GPU, Android NNAPI, XNNPACK or CPU. The mobile delegates run the trained convolutional heads. Box decoding and NMS run on the CPU. The remaining four domain heads use the surface ONNX graph. When a delegate fails to initialize or run, the detector uses an available CPU backend and reports it with the result. An NNAPI request can include CPU partitions. Per-operator delegation counts come from the captured native trace.

Llama loads its imported weights asynchronously and retains them for the activity lifetime. Each advisory checks both SOP orders with fresh generation contexts. Disagreement, malformed output or a response outside the permitted priority rule displays the named local fallback. The pharmaceutical review queue stores a pending record for every saved unit and accepts a named human disposition.

## Build and profile on Android

The matching files are published together in the [ExecuTorch Community Llama 3.2 1B Instruct release](https://huggingface.co/executorch-community/Llama-3.2-1B-Instruct-QLORA_INT4_EO8-ET/tree/main). Choose `Llama-3.2-1B-Instruct-QLORA_INT4_EO8.pte` and `tokenizer.model`. The accepted SHA-256 digests are `ab7b7ebf97421c7770ad97d4abfdf8650a7d9f9dc1ce9a0c4663d49f7b7a08ac` and `82e9d31979e92ab929cd544440f129d9ecd797b69e327f80f17e1c50d5551b55`, respectively.

Open the project in Android Studio, install the SDK version declared by app/build.gradle.kts and run the wrapper from its root.

```powershell
.\gradlew.bat :app:assembleDebug :app:testDebugUnitTest
```

The side-by-side debug APK installs as `com.example.edgeinspect.offline`. The main Windows project retains `com.example.edgeinspect`. The factory APK does not request Internet access. The separate earlier Nemotron test application uses an optional LAN service. No external advisor is required by the factory workflow.

Start the debug benchmark on a USB-connected phone with the following commands. Use the debug intent flags `acceleratorTrial`, `advisorTrial` or `pcbTrial` to replay the mobile YOLO samples, paired SOP cases or an app-private pcb-fixtures.zip. Results are written as accelerator-trial.json, advisor-trial.json or pcb-trial.json in the app files directory. scripts/replay_android_boards.py prepares and scores paired PCB fixtures. The engine override also works without `--ez benchmark true` for operator-driven inspection. `CPU` selects the baseline. Use the package ID of the build you installed. Capture each profile before launching another profiling session.

```powershell
adb shell am force-stop com.example.edgeinspect.offline
adb shell am start -W -n com.example.edgeinspect.offline/com.example.edgeinspect.MainActivity --ez profile true --es engine XNNPACK --ez benchmark true
adb exec-out run-as com.example.edgeinspect.offline cat files/vision-benchmark.json
adb exec-out run-as com.example.edgeinspect.offline cat files/inspection-profile.jsonl
```

`vision-benchmark.json` contains two reversed-order blocks per model and provider, each with eight warm timings. A separate profiling pass records operator assignment. Live frame records distinguish detector time, camera arrival, presentation commit and alert dispatch. CPU percentage uses one core as 100%. XNNPACK runs supported operators on the Arm CPU and falls back to ORT CPU kernels for others. The trace contains metadata and omits camera pixels.

## Linux and optional Hailo vision

Install OpenCV, NumPy and ONNX Runtime for CPU inference. `python scripts/inspect_edge.py --help` describes all six areas and the optional ExecuTorch CPU runner. `scripts/compile_inspection_hef.py` converts a compatible graph and representative inputs on a supported Dataflow Compiler host. A hardware-specific HEF is needed for the HailoRT vision branch. Raspberry Pi and Hailo execution remain unverified. The validated on-device Llama and procedure-selection results in the report are from Android.

## Reproduce the simulated demo

Supply a clean reference photo and a defective reference photo. The simulator moves each image through the inspection region at brightness multipliers of 1.00 and 0.65. It writes a labeled MP4 and a JSON manifest with the four decisions and the reference image hashes.

```powershell
python scripts/part_flow.py --domain packaging --simulate good.jpg defective.jpg --output simulated-flow.mp4 --manifest simulated-flow.json
```

Run `python scripts/test_part_flow.py` to check the simulation's lighting compensation. The APK and source archive exclude the licensed Llama model and private inspection logs.
