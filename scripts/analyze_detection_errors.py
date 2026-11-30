"""Diagnose saved YOLO detections on filename-disjoint test images.

This is a fixed-threshold box audit, not an mAP calculation or a field study.
"""

import argparse
import hashlib
import json
import os
import platform
from collections import Counter
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset/fall armyworm.v2i.yolov8"
CHECKPOINT = ROOT / "runs/detect/pest_detection_model-6/weights/best.pt"
OUTPUT = ROOT / "docs/detection_error_analysis"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
EXPECTED_NAMES = (
    "fall-armyworm-egg", "fall-armyworm-frass", "fall-armyworm-larva",
    "fall-armyworm-larval-damage", "healthy-maize", "maize-streak-disease",
)
SHORT_NAMES = ("egg", "frass", "larva", "damage", "healthy", "streak")


@dataclass(frozen=True)
class Box:
    class_id: int
    xyxy: tuple[float, float, float, float]
    confidence: float | None = None


@dataclass(frozen=True)
class Match:
    matched_truth: frozenset[int]
    matched_predictions: frozenset[int]
    missed_truth: tuple[int, ...]
    extra_predictions: tuple[int, ...]


@dataclass
class ImageAudit:
    path: Path
    image_size: tuple[int, int]
    truth: list[Box]
    predictions: list[Box]
    match: Match


def source_id(path: Path) -> str:
    """Group Roboflow variants that share a source filename."""
    return path.stem.split(".rf.", 1)[0]


def box_iou(left: Box, right: Box) -> float:
    """Return intersection over union for two pixel-coordinate boxes."""
    ax1, ay1, ax2, ay2 = left.xyxy
    bx1, by1, bx2, by2 = right.xyxy
    width = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    height = max(0.0, min(ay2, by2) - max(ay1, by1))
    intersection = width * height
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def is_full_frame(box: Box, image_size: tuple[int, int]) -> bool:
    """Identify labels that literally cover the entire exported image."""
    width, height = image_size
    return all(abs(actual - expected) <= 0.001 for actual, expected in
               zip(box.xyxy, (0, 0, width, height)))


def match_boxes(truth: list[Box], predictions: list[Box], iou_threshold: float) -> Match:
    """Greedily match high-confidence predictions to unused same-class labels."""
    if not 0 < iou_threshold <= 1:
        raise ValueError("IoU threshold must be in (0, 1]")
    if any(box.confidence is None or not 0 <= box.confidence <= 1 for box in predictions):
        raise ValueError("Every prediction needs a confidence in [0, 1]")
    matched_truth: set[int] = set()
    matched_predictions: set[int] = set()
    order = sorted(range(len(predictions)), key=lambda index: (-predictions[index].confidence, index))
    for prediction_index in order:
        prediction = predictions[prediction_index]
        candidates = (
            (box_iou(prediction, box), truth_index)
            for truth_index, box in enumerate(truth)
            if truth_index not in matched_truth and box.class_id == prediction.class_id
        )
        best_iou, best_index = max(candidates, default=(0.0, -1))
        if best_iou >= iou_threshold:
            matched_truth.add(best_index)
            matched_predictions.add(prediction_index)
    return Match(
        frozenset(matched_truth),
        frozenset(matched_predictions),
        tuple(index for index in range(len(truth)) if index not in matched_truth),
        tuple(index for index in range(len(predictions)) if index not in matched_predictions),
    )


def read_labels(path: Path, image_size: tuple[int, int], class_count: int) -> list[Box]:
    """Read YOLO labels and convert normalized centre boxes to pixel corners."""
    if not path.is_file():
        return []
    width, height = image_size
    boxes = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"{path}:{line_number}: expected class, x, y, width, height")
        try:
            class_id = int(fields[0])
            x, y, w, h = map(float, fields[1:])
        except ValueError as error:
            raise ValueError(f"{path}:{line_number}: invalid YOLO label") from error
        if not (0 <= class_id < class_count and 0 <= x <= 1 and 0 <= y <= 1
                and 0 < w <= 1 and 0 < h <= 1):
            raise ValueError(f"{path}:{line_number}: label outside valid class or coordinate range")
        boxes.append(Box(class_id, ((x - w / 2) * width, (y - h / 2) * height,
                                    (x + w / 2) * width, (y + h / 2) * height)))
    return boxes


def test_images(dataset: Path, include_overlap: bool) -> tuple[list[Path], int]:
    """Select test photos; by default exclude names also seen in train/valid."""
    test_dir = dataset / "test/images"
    if not test_dir.is_dir():
        raise FileNotFoundError(test_dir)
    images = sorted(path for path in test_dir.iterdir()
                    if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    if include_overlap:
        return images, 0
    known_sources = set()
    for split in ("train", "valid"):
        directory = dataset / split / "images"
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        known_sources.update(source_id(path) for path in directory.iterdir()
                             if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    selected = [path for path in images if source_id(path) not in known_sources]
    return selected, len(images) - len(selected)


def dataset_label_geometry(dataset: Path, class_count: int) -> dict[str, dict[str, int]]:
    """Count literal full-image and localized labels in the original splits."""
    geometry = {}
    for split in ("train", "valid", "test"):
        directory = dataset / split / "labels"
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        full_frame = localized = 0
        files = sorted(directory.glob("*.txt"))
        for path in files:
            for box in read_labels(path, (640, 640), class_count):
                if is_full_frame(box, (640, 640)):
                    full_frame += 1
                else:
                    localized += 1
        geometry[split] = {"label_files": len(files), "full_frame": full_frame,
                           "localized": localized}
    return geometry


def summarize(audits: list[ImageAudit], names: dict[int, str]) -> dict:
    """Count class-aware true positives, false positives and false negatives."""
    def row(count: Counter) -> dict:
        tp, fp, fn = (count[key] for key in ("tp", "fp", "fn"))
        return {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(tp / (tp + fp), 4) if tp + fp else None,
            "recall": round(tp / (tp + fn), 4) if tp + fn else None,
        }
    def tabulate(items: list[ImageAudit]) -> dict:
        counts = {index: Counter(tp=0, fp=0, fn=0) for index in names}
        for audit in items:
            for index in audit.match.matched_truth:
                counts[audit.truth[index].class_id]["tp"] += 1
            for index in audit.match.missed_truth:
                counts[audit.truth[index].class_id]["fn"] += 1
            for index in audit.match.extra_predictions:
                counts[audit.predictions[index].class_id]["fp"] += 1
        total = sum(counts.values(), Counter())
        return {
            "images": len(items),
            "images_with_missed_labels": sum(bool(a.match.missed_truth) for a in items),
            "images_with_extra_boxes": sum(bool(a.match.extra_predictions) for a in items),
            "overall": row(total),
            "per_class": {names[index]: row(counts[index]) for index in sorted(names)},
        }

    full_frame = Counter()
    localized = Counter()
    for audit in audits:
        for box in audit.truth:
            (full_frame if is_full_frame(box, audit.image_size) else localized)[names[box.class_id]] += 1
    localized_audits = [audit for audit in audits if audit.truth and
                        all(not is_full_frame(box, audit.image_size) for box in audit.truth)]
    result = tabulate(audits)
    result["annotation_geometry"] = {
        "full_frame_labels": sum(full_frame.values()),
        "localized_labels": sum(localized.values()),
        "images_only_full_frame": sum(bool(a.truth) and all(is_full_frame(b, a.image_size)
                                                       for b in a.truth) for a in audits),
        "images_with_localized_labels": len(localized_audits),
        "background_images": sum(not a.truth for a in audits),
        "per_class": {name: {"full_frame": full_frame[name], "localized": localized[name]}
                      for name in names.values()},
    }
    result["localized_label_images"] = tabulate(localized_audits)
    return result


def select_examples(audits: list[ImageAudit]) -> list[tuple[str, ImageAudit]]:
    """Choose one low-clutter example per useful error category."""
    categories = (
        ("missed_egg", {0}, "missed"),
        ("extra_egg", {0}, "extra"),
        ("missed_other_armyworm", {1, 2, 3}, "missed"),
        ("extra_other_armyworm", {1, 2, 3}, "extra"),
        ("missed_other_class", {4, 5}, "missed"),
        ("extra_other_class", {4, 5}, "extra"),
    )
    selected = []
    used = set()
    for title, classes, kind in categories:
        def target_errors(audit: ImageAudit) -> list[Box]:
            boxes = audit.truth if kind == "missed" else audit.predictions
            indices = audit.match.missed_truth if kind == "missed" else audit.match.extra_predictions
            return [boxes[index] for index in indices if boxes[index].class_id in classes]
        choices = sorted((audit for audit in audits
                          if audit.path not in used and target_errors(audit)),
                         key=lambda audit: (
                             not any(not is_full_frame(box, audit.image_size)
                                     for box in target_errors(audit)),
                             len(audit.match.missed_truth) + len(audit.match.extra_predictions),
                             len(audit.truth) + len(audit.predictions),
                             audit.path.name,
                         ))
        if choices:
            audit = choices[0]
            selected.append((title, audit))
            used.add(audit.path)
    return selected


def draw_example(audit: ImageAudit, destination: Path) -> None:
    """Show reference labels and model boxes side by side for readability."""
    with Image.open(audit.path) as opened:
        image = opened.convert("RGB")
    band = 58
    canvas = Image.new("RGB", (image.width * 2, image.height + band), "white")
    canvas.paste(image, (0, band))
    canvas.paste(image, (image.width, band))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 17)
    except OSError:
        font = ImageFont.load_default()
    draw.text((8, 6), "Reference labels", fill="black", font=font)
    draw.text((8, 30), "Green: matched  |  Orange: missed", fill="black", font=font)
    draw.text((image.width + 8, 6), "Model predictions", fill="black", font=font)
    draw.text((image.width + 8, 30), "Blue: matched  |  Red: extra", fill="black", font=font)

    def outlined(box: Box, color: str, label: str, x_offset: int, label_row: int) -> None:
        x1, y1, x2, y2 = box.xyxy
        x1, x2 = sorted((max(0, min(image.width - 1, x1)), max(0, min(image.width - 1, x2))))
        y1, y2 = sorted((max(0, min(image.height - 1, y1)), max(0, min(image.height - 1, y2))))
        x1, x2 = x1 + x_offset, x2 + x_offset
        draw.rectangle((x1, y1 + band, x2, y2 + band), outline=color, width=3)
        text_y = band + 20 * label_row if y1 < 20 else y1 + band - 19
        text_width = draw.textbbox((0, 0), label, font=font)[2] + 6
        text_x = max(x_offset, min(x1, x_offset + image.width - text_width))
        draw.rectangle((text_x, text_y, text_x + text_width, text_y + 19), fill=color)
        draw.text((text_x + 3, text_y), label, fill="white", font=font)

    for index, box in enumerate(audit.truth):
        color = "#16803c" if index in audit.match.matched_truth else "#d47b00"
        outlined(box, color, f"GT {SHORT_NAMES[box.class_id]}", 0, index)
    for index, box in enumerate(audit.predictions):
        color = "#0866b8" if index in audit.match.matched_predictions else "#c92525"
        outlined(box, color, f"AI {SHORT_NAMES[box.class_id]} {box.confidence:.2f}", image.width, index)
    canvas.save(destination, format="PNG")


def markdown_report(summary: dict, examples: list[dict], metadata: dict) -> str:
    lines = [
        "# Detection error analysis",
        "",
        "This is a **diagnostic box audit**, not a field accuracy estimate or an outbreak forecast.",
        "The images come from the existing public Roboflow test split. Source filenames also",
        "seen in train or validation were excluded. Different names can still depict the same",
        "photo, and retained images can include multiple augmentations of one source.",
        "",
        "## Method",
        "",
        f"- Checkpoint: `{metadata['checkpoint']}` (SHA-256 `{metadata['checkpoint_sha256']}`).",
        f"- Images: {summary['images']} filename-disjoint test images; {metadata['excluded_overlap']} excluded by source filename.",
        f"- Device: `{metadata['device']}`; image size: 640; confidence ≥ {metadata['confidence']:.2f}; class-aware IoU ≥ {metadata['iou']:.2f}.",
        f"- Runtime: Python {metadata['python']}, PyTorch {metadata['torch']}, Ultralytics {metadata['ultralytics']}.",
        "- Each prediction can match one ground-truth box of the same class. An unmatched",
        "  label is a miss (FN); an unmatched prediction is an extra box (FP).",
        "- These fixed-threshold counts are **not** Ultralytics mAP. Labels have not been",
        "  independently checked by an agronomist; apparent errors may include bad labels.",
        "",
        "## Critical annotation finding",
        "",
        f"Of {summary['annotation_geometry']['full_frame_labels'] + summary['annotation_geometry']['localized_labels']} reference boxes,",
        f"**{summary['annotation_geometry']['full_frame_labels']} cover the entire photo** and only",
        f"{summary['annotation_geometry']['localized_labels']} are localized. "
        f"{summary['annotation_geometry']['images_only_full_frame']} images contain only full-frame labels;",
        f"{summary['annotation_geometry']['images_with_localized_labels']} have localized labels;",
        f"{summary['annotation_geometry']['background_images']} have no labels.",
        "A full-frame match is closer to a photo-level class match than evidence that the",
        "model pinpointed a pest. The overall box counts below are dominated by those",
        "full-frame labels and should **not** be presented as localization accuracy.",
        "",
        "| Class | Full-frame labels | Localized labels |",
        "|---|---:|---:|",
    ]
    for name, geometry in summary["annotation_geometry"]["per_class"].items():
        lines.append(f"| {name} | {geometry['full_frame']} | {geometry['localized']} |")
    lines.extend([
        "",
        "Across the original dataset splits, full-frame labels are also common in",
        "training. These counts are from the source files before filename exclusions:",
        "",
        "| Split | Full-frame labels | Localized labels | Full-frame share |",
        "|---|---:|---:|---:|",
    ])
    for split, geometry in metadata["dataset_label_geometry"].items():
        total = geometry["full_frame"] + geometry["localized"]
        share = geometry["full_frame"] / total if total else 0
        lines.append(f"| {split} | {geometry['full_frame']} | {geometry['localized']} | {share:.1%} |")
    lines.extend([
        "",
        "## Counts",
        "",
        "All selected images, including full-frame labels:",
        "",
        "| Class | Matched (TP) | Extra (FP) | Missed (FN) | Precision | Recall |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    def metric(value: float | None) -> str:
        return f"{value:.3f}" if value is not None else "n/a"
    for name, row in summary["per_class"].items():
        lines.append(f"| {name} | {row['tp']} | {row['fp']} | {row['fn']} | {metric(row['precision'])} | {metric(row['recall'])} |")
    row = summary["overall"]
    lines.extend([
        f"| **All classes** | **{row['tp']}** | **{row['fp']}** | **{row['fn']}** | **{metric(row['precision'])}** | **{metric(row['recall'])}** |",
        "",
        f"{summary['images_with_missed_labels']} images contain at least one missed label; "
        f"{summary['images_with_extra_boxes']} contain at least one extra box. These groups can overlap.",
        "",
        f"On the **{summary['localized_label_images']['images']} images with localized labels only**,",
        "the same matching rule gives the following counts. This small, augmented subset",
        "is also not an independent field test:",
        "",
        "| Class | Matched (TP) | Extra (FP) | Missed (FN) | Precision | Recall |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for name, row in summary["localized_label_images"]["per_class"].items():
        lines.append(f"| {name} | {row['tp']} | {row['fp']} | {row['fn']} | {metric(row['precision'])} | {metric(row['recall'])} |")
    row = summary["localized_label_images"]["overall"]
    lines.extend([
        f"| **All classes** | **{row['tp']}** | **{row['fp']}** | **{row['fn']}** | **{metric(row['precision'])}** | **{metric(row['recall'])}** |",
        "",
        "## Example errors",
        "",
        "Each example shows reference labels on the left and model boxes on the right.",
        "Orange boxes are missed labels; red boxes are extra model predictions. Green and",
        "blue boxes show matches. Examples are chosen for fewest total errors and boxes,",
        "then filename. They are clear diagnostic examples, not random samples.",
        "",
    ])
    for example in examples:
        lines.extend([
            f"### {example['category'].replace('_', ' ').capitalize()}",
            "",
            f"Source test image: `{example['source_image']}`. Reference geometry: {example['reference_geometry']}. "
            f"Missed labels: {example['missed']}; extra boxes: {example['extra']}.",
            "",
            f"![Annotated {example['category']} example]({example['file']})",
            "",
        ])
    lines.extend([
        "## What to do next",
        "",
        "1. Check whether full-frame labels were intended as photo-level tags. For actual",
        "   detection, redraw boxes around the relevant plant signs; if only a photo-level",
        "   class is known, evaluate an image classifier instead of treating it as a box.",
        "2. Have a maize pest specialist review egg labels and the selected extra predictions.",
        "3. Collect new, dated farm photos with independent labels and group them by farm/source",
        "   before splitting. Keep that field test set untouched during model development.",
        "4. Improve annotations and training examples for the confirmed failure modes, then",
        "   compare a new checkpoint against this saved baseline and the independent set.",
        "",
        "## Reproduce",
        "",
        "From the repository root, with the local dataset and weights:",
        "",
        "```powershell",
        "python -B scripts\\analyze_detection_errors.py",
        "```",
        "",
        "The script uses CUDA when available, otherwise CPU. It writes this report,",
        f"`summary.json`, and {len(examples)} selected overlays. It never retrains the model.",
        "",
        "Dataset attribution: [Fall Armyworm, Roboflow Universe v2](https://universe.roboflow.com/fall-armyworm/fall-armyworm/dataset/2), CC BY 4.0 as declared in `data.yaml`.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--confidence", type=float, default=0.10)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--max-images", type=int, help="limit sorted images for a quick smoke check")
    parser.add_argument("--include-overlap", action="store_true", help="include source filenames shared with train/valid")
    args = parser.parse_args()
    if not 0 < args.confidence <= 1 or not 0 < args.iou <= 1:
        parser.error("confidence and IoU must be in (0, 1]")
    if args.batch < 1 or (args.max_images is not None and args.max_images < 1):
        parser.error("batch and max-images must be positive")
    checkpoint, dataset, output = (path.resolve() for path in (args.checkpoint, args.dataset, args.output))
    if not checkpoint.is_file():
        parser.error(f"checkpoint not found: {checkpoint}")
    images, excluded = test_images(dataset, args.include_overlap)
    if args.max_images is not None:
        images = images[:args.max_images]
    if not images:
        parser.error("no test images selected")

    os.environ["YOLO_AUTOINSTALL"] = "False"
    import torch
    from ultralytics import YOLO

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(checkpoint))
    names = {int(index): str(name) for index, name in model.names.items()}
    if tuple(names.get(index) for index in range(len(EXPECTED_NAMES))) != EXPECTED_NAMES:
        raise ValueError("checkpoint classes do not match the expected six-class dataset")
    audits = []
    for offset in range(0, len(images), args.batch):
        chunk = images[offset:offset + args.batch]
        results = model.predict(source=[str(path) for path in chunk], conf=args.confidence,
                                imgsz=640, batch=args.batch, device=device, verbose=False)
        if len(results) != len(chunk):
            raise RuntimeError("prediction count does not match image count")
        for path, result in zip(chunk, results):
            label = dataset / "test/labels" / f"{path.stem}.txt"
            truth = read_labels(label, (result.orig_shape[1], result.orig_shape[0]), len(names))
            boxes = result.boxes
            predictions = [Box(int(cls), tuple(map(float, xyxy)), float(conf))
                           for cls, xyxy, conf in zip(boxes.cls.tolist(),
                                                      boxes.xyxy.tolist(), boxes.conf.tolist())]
            audits.append(ImageAudit(path, (result.orig_shape[1], result.orig_shape[0]),
                                     truth, predictions, match_boxes(truth, predictions, args.iou)))
        print(f"Processed {len(audits)}/{len(images)} images", flush=True)

    summary = summarize(audits, names)
    metadata = {
        "checkpoint": checkpoint.relative_to(ROOT).as_posix() if checkpoint.is_relative_to(ROOT) else str(checkpoint),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "dataset": dataset.relative_to(ROOT).as_posix() if dataset.is_relative_to(ROOT) else str(dataset),
        "excluded_overlap": excluded,
        "confidence": args.confidence,
        "iou": args.iou,
        "device": torch.cuda.get_device_name(0) if device == 0 else "CPU",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "ultralytics": version("ultralytics"),
        "dataset_label_geometry": dataset_label_geometry(dataset, len(names)),
        "include_overlap": args.include_overlap,
        "limited_to": args.max_images,
    }
    examples = []
    examples_dir = output / "examples"
    examples_dir.mkdir(parents=True, exist_ok=True)
    for category, audit in select_examples(audits):
        filename = f"{category}.png"
        draw_example(audit, examples_dir / filename)
        examples.append({
            "category": category,
            "source_image": audit.path.name,
            "file": f"examples/{filename}",
            "missed": len(audit.match.missed_truth),
            "extra": len(audit.match.extra_predictions),
            "reference_geometry": ("localized" if audit.truth and
                                   all(not is_full_frame(box, audit.image_size) for box in audit.truth)
                                   else "full-frame" if audit.truth else "none"),
        })
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps({"method": metadata, "counts": summary,
                                                        "examples": examples}, indent=2) + "\n", encoding="utf-8")
    (output / "README.md").write_text(markdown_report(summary, examples, metadata), encoding="utf-8")
    print(json.dumps({"output": str(output), "counts": summary["overall"],
                      "images": len(images), "examples": len(examples)}))


if __name__ == "__main__":
    main()
