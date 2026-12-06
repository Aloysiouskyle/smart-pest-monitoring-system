"""Benchmark local CPU photo checks with one checkpoint per process."""

import argparse
import itertools
import json
import math
import os
import platform
import sys
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path
from statistics import median
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]


def summarize_latencies(samples: list[float]) -> dict:
    """Summarize milliseconds using the nearest-rank 95th percentile."""
    ordered = sorted(samples)
    return {
        "count": len(ordered),
        "median_ms": round(median(ordered), 2),
        "p95_ms": round(ordered[math.ceil(0.95 * len(ordered)) - 1], 2),
        "samples_ms": [round(sample, 2) for sample in samples],
    }


def peak_process_memory_bytes() -> int | None:
    if sys.platform == "win32":
        try:
            import psutil
        except ImportError:
            return None
        return getattr(psutil.Process().memory_info(), "peak_wset", None)
    if sys.platform.startswith("linux"):
        from resource import RUSAGE_SELF, getrusage

        return getrusage(RUSAGE_SELF).ru_maxrss * 1024
    return None


def benchmark(checkpoint: Path, photos: list[Path], runs: int, confidence: float) -> dict:
    os.environ["YOLO_AUTOINSTALL"] = "False"
    os.environ["YOLO_OFFLINE"] = "True"
    sys.path.insert(0, str(ROOT))

    import torch
    import ultralytics
    from PIL import Image
    from ultralytics import YOLO

    from advisory_agent import build_advisory
    from forecasting_agent import assess_risk
    from inference import predict_image
    from microclimate_sim import generate_telemetry

    rows = generate_telemetry("normal", seed=42)
    started = perf_counter()
    model = YOLO(str(checkpoint), task="detect")
    setup_ms = (perf_counter() - started) * 1000

    def photo_check(photo: Path) -> tuple[float, int]:
        started = perf_counter()
        with Image.open(photo) as opened:
            image = opened.convert("RGB")
        result = predict_image(model, image, confidence, "cpu")
        detections = defaultdict(list)
        if result.boxes is not None:
            for class_id, score in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist()):
                detections[str(result.names[int(class_id)])].append(float(score))
        build_advisory(assess_risk(rows, detections))
        return (perf_counter() - started) * 1000, sum(map(len, detections.values()))

    first_ms, first_boxes = photo_check(photos[0])
    # Rotate through the supplied photos in order, without using the dashboard session cache.
    samples = [photo_check(photo)[0] for photo in itertools.islice(itertools.cycle(photos), runs)]
    runtime_version = None
    if checkpoint.suffix == ".onnx":
        import onnxruntime

        runtime_version = onnxruntime.__version__
    return {
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "ultralytics": ultralytics.__version__,
        "torch": torch.__version__,
        "torch_intraop_threads": torch.get_num_threads(),
        "onnxruntime": runtime_version,
        "device": "cpu",
        "checkpoint": checkpoint.name,
        "checkpoint_bytes": checkpoint.stat().st_size,
        "photos": [photo.name for photo in photos],
        "confidence_threshold": confidence,
        "model_setup_ms": round(setup_ms, 2),
        "first_photo_check": {"ms": round(first_ms, 2), "boxes": first_boxes},
        "warm_photo_checks": summarize_latencies(samples),
        "peak_process_memory_bytes": peak_process_memory_bytes(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path, help="local .pt or .onnx checkpoint")
    parser.add_argument("--image", required=True, action="append", type=Path, help="local photo, repeat for more photos")
    parser.add_argument("--runs", type=int, default=10, help="number of photo checks after the first call")
    parser.add_argument("--confidence", type=float, default=0.10, help="detection threshold")
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be at least one")
    if not 0 < args.confidence <= 1:
        parser.error("--confidence must be greater than zero and at most one")
    checkpoint = args.weights.resolve()
    if not checkpoint.is_file() or checkpoint.suffix not in (".pt", ".onnx"):
        parser.error("--weights must point to an existing local .pt or .onnx file")
    photos = [photo.resolve() for photo in args.image]
    for photo in photos:
        if not photo.is_file():
            parser.error(f"image not found: {photo}")

    with redirect_stdout(sys.stderr):
        report = benchmark(checkpoint, photos, args.runs, args.confidence)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
