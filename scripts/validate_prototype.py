"""Run a repeatable local smoke check of the existing pest-monitoring pipeline."""

import argparse
import json
import os
import platform
import sys
from collections import defaultdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter

os.environ["YOLO_AUTOINSTALL"] = "False"

import onnxruntime
import streamlit
import torch
import ultralytics
from PIL import Image
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE = ROOT / (
    "dataset/fall armyworm.v2i.yolov8/valid/images/"
    "0A5E7104-FF40-49E9-95CD-EA530C6D5519-12_11_44_jpeg_jpg."
    "rf.efa45fd6db9490826a7f5e705e54b021.jpg"
)
WEIGHTS = ROOT / "runs/detect/pest_detection_model-6/weights"


def _milliseconds(start: float) -> float:
    return round((perf_counter() - start) * 1000, 2)


def _check_model(path: Path, image: Image.Image, confidence: float) -> tuple[dict, object]:
    from inference import predict_image

    started = perf_counter()
    model = YOLO(str(path))
    load_ms = _milliseconds(started)

    started = perf_counter()
    result = predict_image(model, image, confidence, "cpu")
    first_wall_ms = _milliseconds(started)

    started = perf_counter()
    predict_image(model, image, confidence, "cpu")
    second_wall_ms = _milliseconds(started)

    boxes = []
    if result.boxes is not None:
        for class_id, score in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist()):
            boxes.append({"label": str(result.names[int(class_id)]), "confidence": round(float(score), 6)})
    return {
        "checkpoint": str(path.relative_to(ROOT)),
        "load_ms": load_ms,
        "first_prediction_wall_ms": first_wall_ms,
        "second_prediction_wall_ms": second_wall_ms,
        "model_stage_ms": {key: round(float(value), 2) for key, value in result.speed.items()},
        "boxes": boxes,
    }, result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--confidence", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 < args.confidence <= 1:
        parser.error("--confidence must be greater than zero and at most one")

    sys.path.insert(0, str(ROOT))
    from advisory_agent import build_advisory
    from forecasting_agent import assess_risk
    from inference import generate_gradcam
    from microclimate_sim import generate_telemetry

    sample = args.image.resolve()
    if not sample.is_file():
        parser.error(f"image not found: {sample}")
    with Image.open(sample) as opened:
        image = opened.convert("RGB")

    try:
        gradcam_version = version("grad-cam")
    except PackageNotFoundError:
        gradcam_version = None

    report = {
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "device_used": "CPU",
            "cuda_available": torch.cuda.is_available(),
            "torch": torch.__version__,
            "ultralytics": ultralytics.__version__,
            "onnxruntime": onnxruntime.__version__,
            "onnx_providers": onnxruntime.get_available_providers(),
            "streamlit": streamlit.__version__,
            "grad_cam": gradcam_version,
        },
        "sample_image": str(sample.relative_to(ROOT)) if sample.is_relative_to(ROOT) else str(sample),
        "image_size": list(image.size),
        "confidence_threshold": args.confidence,
        "seed": args.seed,
        "backends": {},
        "pipeline": {},
        "gradcam": {},
    }

    pytorch_result = None
    for label, filename in (("pytorch", "best.pt"), ("onnx", "best.onnx")):
        path = WEIGHTS / filename
        if not path.is_file():
            report["backends"][label] = {"error": f"Missing checkpoint: {path}"}
            continue
        try:
            report["backends"][label], result = _check_model(path, image, args.confidence)
            if label == "pytorch":
                pytorch_result = result
            detections = defaultdict(list)
            for box in report["backends"][label]["boxes"]:
                detections[box["label"]].append(box["confidence"])
            for scenario in ("normal", "higher_risk"):
                rows = generate_telemetry(scenario, seed=args.seed)
                assessment = assess_risk(rows, dict(detections))
                advisory = build_advisory(assessment)
                report["pipeline"][f"{label}_{scenario}"] = {
                    "telemetry_hours": assessment.telemetry_hours,
                    "matching_hours": assessment.matching_hours,
                    "image_status": assessment.image_status,
                    "risk_level": assessment.risk_level,
                    "english_sms_characters": len(advisory.english),
                    "draft_luganda_sms_characters": len(advisory.luganda),
                }
        except Exception as error:
            report["backends"][label] = {"checkpoint": str(path.relative_to(ROOT)), "error": str(error)}

    if gradcam_version is None:
        report["gradcam"] = {"status": "skipped", "reason": "Optional grad-cam package is not installed"}
    elif pytorch_result is None or pytorch_result.boxes is None or len(pytorch_result.boxes) == 0:
        report["gradcam"] = {"status": "skipped", "reason": "No PyTorch detection available"}
    else:
        try:
            strongest = int(pytorch_result.boxes.conf.argmax().item())
            class_id = int(pytorch_result.boxes.cls[strongest].item())
            started = perf_counter()
            overlay = generate_gradcam(YOLO(str(WEIGHTS / "best.pt")), image, class_id, "cpu")
            report["gradcam"] = {
                "status": "passed",
                "target_label": str(pytorch_result.names[class_id]),
                "overlay_size": list(overlay.size),
                "wall_ms": _milliseconds(started),
            }
        except Exception as error:
            report["gradcam"] = {"status": "failed", "error": str(error)}

    print(json.dumps(report, indent=2))
    return int(any("error" in value for value in report["backends"].values()) or report["gradcam"]["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
