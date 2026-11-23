# EdgeInspectAI

An offline Android quality-control assistant for the Arm Bharat AI-SoC Challenge, PS5. EdgeInspectAI inspects a sample, uploaded image, or live camera frame and records candidate defects, review priority, and an operator action. Llama 3.2 1B runs locally through ExecuTorch after model import.

## Submission deliverables

| Deliverable | Link |
| --- | --- |
| Source code | [Browse the Android app](app/) or [download the tested source archive](https://github.com/adhyarangveer-15/EdgeInspectAI-PS5/releases/download/submission-2026-11-23/EdgeInspectAI-Source.zip) |
| Application | [Download the Android APK](https://github.com/adhyarangveer-15/EdgeInspectAI-PS5/releases/download/submission-2026-11-23/EdgeInspectAI-Android.apk) |
| Demonstration | [Download the offline PCB walkthrough (MP4)](https://github.com/adhyarangveer-15/EdgeInspectAI-PS5/releases/download/submission-2026-11-23/EdgeInspectAI-Demonstration.mp4) |
| Technical report | [Read the technical report (PDF)](docs/EdgeInspectAI-Technical-Report.pdf) |

[Download all four deliverables in one ZIP](https://github.com/adhyarangveer-15/EdgeInspectAI-PS5/releases/download/submission-2026-11-23/EdgeInspectAI-PS5-Deliverables.zip). The [validation report](docs/EdgeInspectAI-Validation-Report.pdf) includes the 24-card observations and held-out digital PCB replay. [Release file checksums](docs/SHA256SUMS.txt)

## Reproduce the demonstration

1. Install the APK on a compatible Arm Android phone. The project was tested on a realme RMX3998.
2. Import the matching Llama model and tokenizer in **On-device model settings**. The licensed model files are distributed separately. [Download details and model hashes](INSPECTION_BUILD.md)
3. Disable Wi-Fi and mobile data. Select **PCB inspection → Sample → Aligned PCB | Good reference control** and tap **Run inspection**. Repeat with **Aligned PCB | Defective scan**. Both samples use the same known-good reference.
4. Tap **Ask Llama** to see the local procedure. Open **View local inspection log** to see both records.

## Interpreting the results

The registered binary-scan comparator achieved 82.7% box recall and 85.1% precision on an earlier evaluation of 40 held-out pairs. It requires an aligned 640 px reference scan. The live camera pipeline uses a separate detector and requires empty-station calibration. In a later eight-pair digital replay, it missed seven of eight defective inputs at the original brightness and eight of eight at reduced brightness. Printed-card observations measure repeatability and include false alerts on clean targets. [Evaluation conditions and limitations](docs/EdgeInspectAI-Validation-Report.pdf)

## Build and license

Open the extracted project in Android Studio or run the following from the repository root on Windows with the Android SDK configured.

~~~powershell
.\gradlew.bat :app:assembleDebug :app:testDebugUnitTest
~~~

Project code is distributed under the [included license](LICENSE). Models, datasets, and sample photographs retain their own terms. See the [asset provenance](scripts/inspection_evidence/MODELS.md), [surface model notice](app/src/main/assets/surface_model_notice.txt), and [steel model notices](app/src/main/assets/steel_model_notice/). The DeepPCB samples are designated for research.
