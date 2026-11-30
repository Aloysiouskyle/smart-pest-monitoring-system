"""Evaluate the saved detector on all test images or a source-disjoint subset."""

import argparse
import json
import os
import shutil
from pathlib import Path
from tempfile import gettempdir, mkdtemp

os.environ["YOLO_AUTOINSTALL"] = "False"

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "runs/detect/pest_detection_model-6/weights/best.pt"
DATASET = ROOT / "dataset/fall armyworm.v2i.yolov8"


def _source_id(image: Path) -> str:
    """Remove Roboflow's augmentation suffix from an image filename."""
    return image.stem.split(".rf.", 1)[0]


def _source_disjoint_test() -> tuple[Path, dict]:
    """Copy test images whose source filename appears in neither train nor val."""
    excluded = {
        _source_id(image)
        for split in ("train", "valid")
        for image in (DATASET / split / "images").iterdir()
        if image.is_file()
    }
    destination = Path(mkdtemp(prefix="source_disjoint_", dir=gettempdir()))
    images = destination / "images"
    labels = destination / "labels"
    images.mkdir()
    labels.mkdir()
    kept = 0
    excluded_count = 0
    kept_sources = set()
    for image in (DATASET / "test" / "images").iterdir():
        if not image.is_file():
            continue
        source = _source_id(image)
        if source in excluded:
            excluded_count += 1
            continue
        shutil.copy2(image, images / image.name)
        label = DATASET / "test" / "labels" / f"{image.stem}.txt"
        if label.is_file():
            shutil.copy2(label, labels / label.name)
        kept += 1
        kept_sources.add(source)
    original = (ROOT / "data.yaml").read_text(encoding="utf-8")
    replacements = {
        "path:": f"path: {json.dumps(destination.as_posix())}",
        "train:": "train: images",
        "val:": "val: images",
        "test:": "test: images",
    }
    config = "\n".join(
        next((replacement for key, replacement in replacements.items() if line.startswith(key)), line)
        for line in original.splitlines()
    ) + "\n"
    data_file = destination / "data.yaml"
    data_file.write_text(config, encoding="utf-8")
    return data_file, {
        "test_images": kept,
        "unique_source_names": len(kept_sources),
        "excluded_test_images": excluded_count,
        "temporary_dataset": str(destination),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-disjoint", action="store_true",
                        help="exclude test source filenames also present in train or validation")
    args = parser.parse_args()
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)
    data_file, subset = _source_disjoint_test() if args.source_disjoint else (ROOT / "data.yaml", {})
    metrics = YOLO(str(CHECKPOINT)).val(
        data=str(data_file),
        split="test",
        imgsz=640,
        batch=8,
        device="cpu",
        workers=0,
        plots=False,
        save_json=False,
        project=str(Path(gettempdir()) / "pest_monitoring_validation"),
        name="held_out_test",
        exist_ok=True,
    )
    print("TEST_METRICS=" + json.dumps({
        "source_disjoint_by_filename": args.source_disjoint,
        **subset,
        "precision": round(float(metrics.box.mp), 6),
        "recall": round(float(metrics.box.mr), 6),
        "map50": round(float(metrics.box.map50), 6),
        "map50_95": round(float(metrics.box.map), 6),
    }))


if __name__ == "__main__":
    main()
