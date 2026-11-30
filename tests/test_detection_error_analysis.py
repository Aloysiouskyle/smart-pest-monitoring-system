"""Check the diagnostic matching and dataset selection rules without model weights."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.analyze_detection_errors import (
    Box, ImageAudit, box_iou, dataset_label_geometry, is_full_frame, match_boxes,
    read_labels, select_examples, source_id, summarize,
    test_images as select_test_images,
)


class DetectionErrorAnalysisTests(unittest.TestCase):
    def test_one_label_matches_only_one_prediction(self):
        truth = [Box(0, (0, 0, 10, 10))]
        predictions = [Box(0, (0, 0, 10, 10), 0.9), Box(0, (0, 0, 10, 10), 0.8)]
        matched = match_boxes(truth, predictions, 0.5)
        self.assertEqual(matched.matched_predictions, frozenset({0}))
        self.assertEqual(matched.extra_predictions, (1,))
        self.assertEqual(matched.missed_truth, ())

    def test_wrong_class_and_low_overlap_are_miss_plus_extra(self):
        truth = [Box(0, (0, 0, 10, 10)), Box(1, (20, 20, 30, 30))]
        predictions = [Box(1, (0, 0, 10, 10), 0.9), Box(1, (40, 40, 50, 50), 0.8)]
        matched = match_boxes(truth, predictions, 0.5)
        self.assertEqual(matched.missed_truth, (0, 1))
        self.assertEqual(matched.extra_predictions, (0, 1))
        self.assertEqual(box_iou(truth[0], predictions[0]), 1.0)

    def test_iou_boundary_and_summary(self):
        truth = [Box(0, (0, 0, 10, 10)), Box(1, (20, 20, 30, 30))]
        predictions = [Box(0, (0, 0, 10, 10), 0.5)]
        matched = match_boxes(truth, predictions, 1.0)
        report = summarize([ImageAudit(Path("sample.jpg"), (100, 100), truth, predictions, matched)],
                           {0: "egg", 1: "frass"})
        self.assertEqual(report["overall"]["tp"], 1)
        self.assertEqual(report["overall"]["fn"], 1)
        self.assertEqual(report["per_class"]["egg"]["recall"], 1.0)
        self.assertEqual(report["per_class"]["frass"]["precision"], None)
        self.assertFalse(is_full_frame(truth[0], (100, 100)))
        self.assertEqual(report["annotation_geometry"]["localized_labels"], 2)
        with self.assertRaises(ValueError):
            match_boxes(truth, predictions, 0)

    def test_full_frame_labels_are_counted_separately(self):
        full = Box(0, (0, 0, 100, 100))
        local = Box(0, (10, 10, 20, 20))
        audits = [
            ImageAudit(Path("full.jpg"), (100, 100), [full], [Box(0, full.xyxy, 0.8)],
                       match_boxes([full], [Box(0, full.xyxy, 0.8)], 0.5)),
            ImageAudit(Path("local.jpg"), (100, 100), [local], [],
                       match_boxes([local], [], 0.5)),
        ]
        report = summarize(audits, {0: "egg"})
        self.assertTrue(is_full_frame(full, (100, 100)))
        self.assertEqual(report["annotation_geometry"]["full_frame_labels"], 1)
        self.assertEqual(report["annotation_geometry"]["localized_labels"], 1)
        self.assertEqual(report["localized_label_images"]["overall"]["fn"], 1)

    def test_source_overlap_excluded_and_yolo_labels_parsed(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for split in ("train", "valid", "test"):
                (root / split / "images").mkdir(parents=True)
            (root / "train/images/maize.rf.aaa.jpg").touch()
            (root / "test/images/maize.rf.bbb.jpg").touch()
            (root / "test/images/other.rf.ccc.jpg").touch()
            selected, excluded = select_test_images(root, include_overlap=False)
            self.assertEqual([path.name for path in selected], ["other.rf.ccc.jpg"])
            self.assertEqual(excluded, 1)
            self.assertEqual(source_id(selected[0]), "other")
            labels = root / "labels.txt"
            labels.write_text("0 0.5 0.5 0.25 0.5\n", encoding="utf-8")
            self.assertEqual(read_labels(labels, (100, 200), 6)[0].xyxy,
                             (37.5, 50.0, 62.5, 150.0))
            labels.write_text("7 0.5 0.5 0.25 0.5\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_labels(labels, (100, 200), 6)

    def test_dataset_geometry_counts_original_splits(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for split in ("train", "valid", "test"):
                directory = root / split / "labels"
                directory.mkdir(parents=True)
                (directory / "sample.txt").write_text(
                    "0 0.5 0.5 1 1\n1 0.5 0.5 0.25 0.25\n", encoding="utf-8"
                )
            geometry = dataset_label_geometry(root, 6)
            self.assertEqual(geometry["train"],
                             {"label_files": 1, "full_frame": 1, "localized": 1})
            self.assertEqual(geometry["test"]["full_frame"], 1)

    def test_gallery_prefers_a_localized_egg_miss(self):
        full = Box(0, (0, 0, 100, 100))
        local = Box(0, (10, 10, 20, 20))
        audits = [
            ImageAudit(Path("a.jpg"), (100, 100), [full], [],
                       match_boxes([full], [], 0.5)),
            ImageAudit(Path("b.jpg"), (100, 100), [local], [],
                       match_boxes([local], [], 0.5)),
        ]
        self.assertEqual(select_examples(audits)[0][1].path, Path("b.jpg"))


if __name__ == "__main__":
    unittest.main()
