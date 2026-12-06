# Local prototype validation baseline — 30 November 2026

This report records checks actually run in the project `.venv`. It is a software and
dataset baseline, **not** evidence that the system predicts Fall Armyworm outbreaks
on Ugandan farms.

## Environment and inputs

- Windows 11; 13th Gen Intel Core i5-13420H; CPU used for both inference backends.
  CUDA was unavailable in this environment.
- Python 3.12.0, PyTorch 2.15.0+cpu, Ultralytics 8.4.215, ONNX Runtime 1.32.0,
  Grad-CAM 1.5.7, Streamlit 1.67.0.
- PyTorch checkpoint: `runs/detect/pest_detection_model-6/weights/best.pt`
  (SHA-256 `1E4D9CE0DB8AACBB45636D059E153C4FBB87D7C190651266AF53F528A15A33ED`).
- ONNX checkpoint: `runs/detect/pest_detection_model-6/weights/best.onnx`
  (SHA-256 `50C0101AABD697EB279024F003FD1789DFBDE0CD76A9AB9C051657A79CA24926`).
- Same 640 × 640 validation image for both backends:
  `dataset/fall armyworm.v2i.yolov8/valid/images/0A5E7104-FF40-49E9-95CD-EA530C6D5519-12_11_44_jpeg_jpg.rf.efa45fd6db9490826a7f5e705e54b021.jpg`
  (SHA-256 `0AF204C294080A6EBE7060BD5E3BDA8164348B88CA8FABB7CFF269EA69319330`).
- Display confidence threshold: 0.10. Synthetic climate seed: 42. The sample's
  source filename did not occur in the train or test image folders.

## Executed checks

| Check | Observed result |
|---|---|
| Automated suite | 31 tests passed in 53.079 seconds. Dashboard tests covered no upload, missing model, failed inference, zero detections, weather labels, and Grad-CAM failure handling through Streamlit's test harness. |
| PyTorch image inference | Two boxes: `fall-armyworm-larval-damage` 0.929385 and `maize-streak-disease` 0.102701. |
| ONNX image inference | Same two labels and confidence scores to six decimal places on this image. This is one-image agreement, not general backend equivalence. |
| Grad-CAM smoke check | Passed using a separate load of the matching PyTorch checkpoint. It returned a 640 × 640 overlay for `fall-armyworm-larval-damage`. The overlay's explanatory quality was not assessed. |
| Integrated rule and advisory | For each backend, the normal synthetic scenario had 0/72 matching hours and returned Moderate with the photo; the higher-risk scenario had 33/72 and returned High with the same photo. English SMS previews were 123 and 124 characters; draft Luganda previews were 130 characters. No SMS was sent. |
| Streamlit server startup | The server printed its local URL. The HTTP health request could not connect and the browser attempt timed out in this environment, so live dashboard availability was **not verified** in this run. The automated Streamlit app tests did pass. |

Single-run CPU timings from `scripts/validate_prototype.py` (milliseconds):

| Backend | Model load | First prediction wall time | Second prediction wall time | First result's internal inference stage |
|---|---:|---:|---:|---:|
| PyTorch | 224.95 | 638.35 | 263.52 | 397.00 |
| ONNX Runtime | 48.78 | 1526.27 | 662.47 | 616.09 |

The Grad-CAM call took 1223.30 ms in that run. The wall times include different
setup and processing costs; these single runs are **not latency benchmarks**. A
subsequent smoke run also passed, with different timings. Ultralytics reported that
the optional `onnx` package was absent, but ONNX Runtime inference succeeded. The
validation scripts disable Ultralytics auto-install; no package was installed.

## Detector evaluation on the provided test split

The saved PyTorch checkpoint was evaluated at 640 pixels on the dataset's `test`
split, without retraining. Ultralytics scanned 1,271 images (1,990 annotated
instances, 35 background images, zero corrupt images).

| Evaluation | Images | Instances | Precision | Recall | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|---:|---:|
| Provided test split | 1,271 | 1,990 | 0.736 | 0.800 | 0.764 | 0.762 |
| Source-disjoint subset described below | 998 | 1,552 | 0.726 | 0.777 | 0.748 | 0.746 |

Per-class mAP50 as printed by Ultralytics:

| Class | Provided test | Source-disjoint subset |
|---|---:|---:|
| Fall Armyworm egg | 0.108 | 0.106 |
| Fall Armyworm frass | 0.883 | 0.876 |
| Fall Armyworm larva | 0.951 | 0.949 |
| Fall Armyworm larval damage | 0.860 | 0.870 |
| Healthy maize | 0.893 | 0.872 |
| Maize streak disease | 0.888 | 0.812 |

**Later annotation audit:** [Detection error analysis](docs/detection_error_analysis/README.md)
found that 1,420 of 1,552 reference boxes in the filename-disjoint subset cover
the entire image. Only 18 images have localized labels. At confidence 0.10 and
class-aware IoU 0.50, none of the 132 localized labels matched the saved model's
predictions. The aggregate metrics above are therefore dominated by full-image
boxes and must not be used as evidence that pests were precisely located.

**Material dataset limitation:** removing the Roboflow `.rf.<hash>` suffix revealed
212 source filenames shared by train and test, 211 shared by train and validation,
and 57 shared by validation and test. At least 215 test images share a source name
with a training image. One train/test pair with the same source name was visually
confirmed to show the same maize photo with different augmentation. Therefore, the
provided test split is not fully independent of training, and its overall metrics
must not be presented as a clean generalisation estimate.

The second evaluation copied test images whose source names appeared in neither
train nor validation into a temporary directory. It excluded 273 images, leaving
998 images from 964 source names. This reduces **known filename-based overlap**; it
does not detect differently named duplicates or prove field independence. The test
set still contains multiple augmentations of some retained sources. Fall Armyworm
egg detection remains weak in both evaluations. The near-equality of reported
mAP50 and mAP50–95 should also be independently checked before publication.

## What has not been established

- No farm-level pest outbreak forecasting accuracy, biological validity of the
  25 °C / 72% RH / 18-hour demonstration cutoffs, or benefit to farmer decisions.
- No live regional weather API check in this run, on-farm sensor input, farmer
  usability study, Luganda linguistic review, or actual SMS delivery.
- No Raspberry Pi or field-device latency benchmark. The measurements above are
  from this Windows CPU environment only.

The next scientific validation step is to collect genuinely independent, dated
field photos and pest observations, confirm the labels with agricultural experts,
and compare the system with a simple scouting baseline. The egg class needs
particular attention before any farmer-facing claim of reliable detection.

## Offline CPU benchmark on the development computer

On 6 December 2026, `scripts/benchmark_edge.py` ran on a Windows 11 development
computer with an Intel Core i5-13420H, 12 logical CPUs, Python 3.12.0, PyTorch
2.15.0+cpu, Ultralytics 8.4.215, and ONNX Runtime 1.32.0. Each checkpoint ran in
its own process with the same three local validation photos, one first check,
and 20 repeated checks at confidence 0.10. The photos were the default smoke-test
image followed by the first two filenames in sorted order from the validation image folder.

| CPU backend | Checkpoint (MiB) | Setup (ms) | First check (ms) | Repeated median (ms) | Repeated p95 (ms) | Peak process memory (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| PyTorch | 6.2 | 210.56 | 549.25 | 212.93 | 291.44 | 510.5 |
| ONNX Runtime | 12.2 | 84.55 | 1,569.15 | 609.34 | 646.66 | 543.0 |

Setup measures creation of the model object. The first check also includes any
model initialization deferred until prediction. Checks include photo decoding,
inference, and the rule and advisory using a fixed simulated window. Peak memory
includes the Python process and its inference libraries. PyTorch had lower
median latency and peak memory in this run. Target edge hardware performance
and field accuracy still need separate measurements.

To benchmark a device using its local checkpoint and photos, follow the
[benchmark command](README.md#benchmark-on-an-edge-device).

## Reproduce locally

From the repository root, with the existing `.venv` and local weights/dataset:

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -B scripts\validate_prototype.py
.\.venv\Scripts\python.exe -B scripts\evaluate_detector.py
.\.venv\Scripts\python.exe -B scripts\evaluate_detector.py --source-disjoint
```

The evaluation commands can take several minutes on CPU. Ultralytics may create
an ignored label cache under the local dataset. The source-disjoint command copies
its temporary evaluation data outside the repository; it does not rewrite the
original dataset or model weights.
