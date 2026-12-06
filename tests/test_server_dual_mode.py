from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

import server as server_mod


class TestDualModeServerIntegration(unittest.TestCase):
    def test_status_and_summary_helpers(self) -> None:
        runs = server_mod._collect_runs()
        names = [r["name"] for r in runs]
        if (Path("runs") / "osd_5class_baseline" / "results.json").is_file():
            self.assertIn("osd_5class_baseline", names)
            summary = server_mod._collect_osd_summary()
            self.assertTrue(summary["available"])
            self.assertEqual(summary["run_name"], "osd_5class_baseline")
            self.assertIsNotNone(summary["calibration"])
            self.assertIsNotNone(summary["test_results"])

    def test_osd_inference_rejects_geotiff_filename(self) -> None:
        ckpt = Path("runs/osd_5class_baseline/best_model.pt")
        if not ckpt.is_file():
            self.skipTest("OSD baseline checkpoint not present")
        with self.assertRaisesRegex(ValueError, "expects .jpg/.jpeg/.png"):
            server_mod._run_osd_inference(
                b"dummy", "bad_scene.tif", 128, 128, "osd_5class_baseline"
            )

    def test_real_osd_inference_and_human_review_on_test_samples(self) -> None:
        ckpt = Path("runs/osd_5class_baseline/best_model.pt")
        img_95 = Path("data/raw/osd/test/images/img_0095.jpg")
        img_28 = Path("data/raw/osd/test/images/img_0028.jpg")
        gt_28 = Path("data/raw/osd/test/labels_1D/img_0028.png")
        if not (ckpt.is_file() and img_95.is_file() and img_28.is_file() and gt_28.is_file()):
            self.skipTest("OSD checkpoint or test samples not present")

        # 1. img_0095 (known Look-alike false-alarm case) -> must be DEFER_HUMAN_REVIEW & georeferenced=False
        res_95 = server_mod._run_osd_inference(
            img_95.read_bytes(), "img_0095.jpg", 320, 166, "osd_5class_baseline"
        )
        self.assertEqual(res_95["mode"], "osd")
        self.assertFalse(res_95["georeferenced"])
        self.assertEqual(len(res_95["class_breakdown"]), 5)
        self.assertAlmostEqual(sum(c["pct"] for c in res_95["class_breakdown"]), 100.0, places=2)
        self.assertEqual(res_95["review_decision"]["review_status"], "DEFER_HUMAN_REVIEW")
        self.assertIsNone(res_95["ground_truth_metrics"])

        # 2. img_0028 with matching labels_1D PNG -> returns 5-class ground-truth metrics
        res_28 = server_mod._run_osd_inference(
            img_28.read_bytes(),
            "img_0028.jpg",
            320,
            166,
            "osd_5class_baseline",
            gt_bytes=gt_28.read_bytes(),
        )
        self.assertIsNotNone(res_28["ground_truth_metrics"])
        self.assertGreater(res_28["ground_truth_metrics"]["mean_iou"], 0.4)
        self.assertEqual(len(res_28["preview_classes"]), 320 * 166)
        self.assertEqual(len(res_28["preview_confidence"]), 320 * 166)
        self.assertEqual(len(res_28["preview_uncertain_oil"]), 320 * 166)
        # Ensure JSON serializability
        encoded = json.dumps(res_28)
        self.assertIn("review_decision", encoded)


if __name__ == "__main__":
    unittest.main()
