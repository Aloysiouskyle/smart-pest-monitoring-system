"""Verify report statistics and local-input validation without loading a model."""

import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts.benchmark_edge import main, summarize_latencies


class EdgeBenchmarkTests(unittest.TestCase):
    def test_median_and_nearest_rank_p95_preserve_sample_order(self):
        samples = [float(value) for value in reversed(range(1, 21))]
        report = summarize_latencies(samples)
        self.assertEqual(report["count"], 20)
        self.assertEqual(report["median_ms"], 10.5)
        self.assertEqual(report["p95_ms"], 19.0)
        self.assertEqual(report["samples_ms"], samples)

    def test_invalid_arguments_fail_before_opening_a_model(self):
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "weights.onnx"
            checkpoint.touch()
            missing = Path(directory) / "missing.jpg"
            arguments = ["--weights", str(checkpoint), "--image", str(missing)]
            for options, message in ((["--runs", "0"], "--runs must be at least one"),
                                     (["--confidence", "nan"], "--confidence must be greater"),
                                     ([], "image not found")):
                errors = StringIO()
                with self.subTest(options=options), patch("scripts.benchmark_edge.benchmark") as run:
                    with redirect_stderr(errors), self.assertRaises(SystemExit) as error:
                        main(arguments + options)
                    self.assertEqual(error.exception.code, 2)
                    self.assertIn(message, errors.getvalue())
                    run.assert_not_called()
            checkpoint.unlink()
            with redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit):
                main(arguments)
            self.assertIn("existing local .pt or .onnx file", errors.getvalue())
