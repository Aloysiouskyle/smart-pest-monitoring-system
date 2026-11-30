# Detection error analysis

This is a **diagnostic box audit**, not a field accuracy estimate or an outbreak forecast.
The images come from the existing public Roboflow test split. Source filenames also
seen in train or validation were excluded. Different names can still depict the same
photo, and retained images can include multiple augmentations of one source.

## Method

- Checkpoint: `runs/detect/pest_detection_model-6/weights/best.pt` (SHA-256 `1e4d9ce0db8aacbb45636d059e153c4fbb87d7c190651266af53f528a15a33ed`).
- Images: 998 filename-disjoint test images; 273 excluded by source filename.
- Device: `NVIDIA GeForce RTX 3050 6GB Laptop GPU`; image size: 640; confidence ≥ 0.10; class-aware IoU ≥ 0.50.
- Runtime: Python 3.12.0, PyTorch 2.5.1+cu121, Ultralytics 8.4.198.
- Each prediction can match one ground-truth box of the same class. An unmatched
  label is a miss (FN); an unmatched prediction is an extra box (FP).
- These fixed-threshold counts are **not** Ultralytics mAP. Labels have not been
  independently checked by an agronomist; apparent errors may include bad labels.

## Critical annotation finding

Of 1552 reference boxes,
**1420 cover the entire photo** and only
132 are localized. 949 images contain only full-frame labels;
18 have localized labels;
31 have no labels.
A full-frame match is closer to a photo-level class match than evidence that the
model pinpointed a pest. The overall box counts below are dominated by those
full-frame labels and should **not** be presented as localization accuracy.

| Class | Full-frame labels | Localized labels |
|---|---:|---:|
| fall-armyworm-egg | 26 | 27 |
| fall-armyworm-frass | 340 | 9 |
| fall-armyworm-larva | 143 | 0 |
| fall-armyworm-larval-damage | 543 | 74 |
| healthy-maize | 351 | 22 |
| maize-streak-disease | 17 | 0 |

Across the original dataset splits, full-frame labels are also common in
training. These counts are from the source files before filename exclusions:

| Split | Full-frame labels | Localized labels | Full-frame share |
|---|---:|---:|---:|
| train | 10809 | 467 | 95.9% |
| valid | 1831 | 203 | 90.0% |
| test | 1825 | 165 | 91.7% |

## Counts

All selected images, including full-frame labels:

| Class | Matched (TP) | Extra (FP) | Missed (FN) | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| fall-armyworm-egg | 6 | 27 | 47 | 0.182 | 0.113 |
| fall-armyworm-frass | 318 | 121 | 31 | 0.724 | 0.911 |
| fall-armyworm-larva | 136 | 35 | 7 | 0.795 | 0.951 |
| fall-armyworm-larval-damage | 540 | 80 | 77 | 0.871 | 0.875 |
| healthy-maize | 345 | 50 | 28 | 0.873 | 0.925 |
| maize-streak-disease | 14 | 13 | 3 | 0.518 | 0.824 |
| **All classes** | **1359** | **326** | **193** | **0.806** | **0.876** |

77 images contain at least one missed label; 278 contain at least one extra box. These groups can overlap.

On the **18 images with localized labels only**,
the same matching rule gives the following counts. This small, augmented subset
is also not an independent field test:

| Class | Matched (TP) | Extra (FP) | Missed (FN) | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| fall-armyworm-egg | 0 | 0 | 27 | n/a | 0.000 |
| fall-armyworm-frass | 0 | 11 | 9 | 0.000 | 0.000 |
| fall-armyworm-larva | 0 | 1 | 0 | 0.000 | n/a |
| fall-armyworm-larval-damage | 0 | 11 | 74 | 0.000 | 0.000 |
| healthy-maize | 0 | 7 | 22 | 0.000 | 0.000 |
| maize-streak-disease | 0 | 0 | 0 | n/a | n/a |
| **All classes** | **0** | **30** | **132** | **0.000** | **0.000** |

## Example errors

Each example shows reference labels on the left and model boxes on the right.
Orange boxes are missed labels; red boxes are extra model predictions. Green and
blue boxes show matches. Examples are chosen for fewest total errors and boxes,
then filename. They are clear diagnostic examples, not random samples.

### Missed egg

Source test image: `BB990664-D29D-48E9-8AB3-EAB88ADC88B1-12_23_59_jpeg.rf.dc529d6645b0216e577960d858a9e6df.jpg`. Reference geometry: localized. Missed labels: 3; extra boxes: 2.

![Annotated missed_egg example](examples/missed_egg.png)

### Extra egg

Source test image: `1629886813209_jpg.rf.a2fc52826a5130e726dd8f9f6b7da59b.jpg`. Reference geometry: full-frame. Missed labels: 0; extra boxes: 1.

![Annotated extra_egg example](examples/extra_egg.png)

### Missed other armyworm

Source test image: `1624227848394_jpg.rf.6476de96daedc6a2a05c392658e17e46.jpg`. Reference geometry: localized. Missed labels: 3; extra boxes: 1.

![Annotated missed_other_armyworm example](examples/missed_other_armyworm.png)

### Extra other armyworm

Source test image: `IMG_20220705_151752_606_jpg.rf.c3d3cc0e728e1baf4280731e3270588e.jpg`. Reference geometry: none. Missed labels: 0; extra boxes: 1.

![Annotated extra_other_armyworm example](examples/extra_other_armyworm.png)

### Missed other class

Source test image: `1625325346261_jpg.rf.23d3e87fe86718bd83c76ea77d2d01ea.jpg`. Reference geometry: localized. Missed labels: 1; extra boxes: 1.

![Annotated missed_other_class example](examples/missed_other_class.png)

### Extra other class

Source test image: `1622341388030_jpg.rf.a869a6f7ba5bf67613b4c4f939d2b2a4.jpg`. Reference geometry: none. Missed labels: 0; extra boxes: 1.

![Annotated extra_other_class example](examples/extra_other_class.png)

## What to do next

1. Check whether full-frame labels were intended as photo-level tags. For actual
   detection, redraw boxes around the relevant plant signs; if only a photo-level
   class is known, evaluate an image classifier instead of treating it as a box.
2. Have a maize pest specialist review egg labels and the selected extra predictions.
3. Collect new, dated farm photos with independent labels and group them by farm/source
   before splitting. Keep that field test set untouched during model development.
4. Improve annotations and training examples for the confirmed failure modes, then
   compare a new checkpoint against this saved baseline and the independent set.

## Reproduce

From the repository root, with the local dataset and weights:

```powershell
python -B scripts\analyze_detection_errors.py
```

The script uses CUDA when available, otherwise CPU. It writes this report,
`summary.json`, and 6 selected overlays. It never retrains the model.

Dataset attribution: [Fall Armyworm, Roboflow Universe v2](https://universe.roboflow.com/fall-armyworm/fall-armyworm/dataset/2), CC BY 4.0 as declared in `data.yaml`.
