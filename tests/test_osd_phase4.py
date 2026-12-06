from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src import osd_uncertainty


class TestOsdPhase4CalibrationAndReview(unittest.TestCase):
    def test_confidence_margin_and_entropy_bounds(self) -> None:
        # Pixel (0,0): certain class 1; Pixel (0,1): 50/50 Oil vs Look-alike tie; Pixel (0,2): uniform
        probs = np.zeros((5, 1, 3), dtype=np.float32)
        probs[:, 0, 0] = [0.01, 0.96, 0.01, 0.01, 0.01]
        probs[:, 0, 1] = [0.02, 0.48, 0.48, 0.01, 0.01]
        probs[:, 0, 2] = [0.20, 0.20, 0.20, 0.20, 0.20]

        maps = osd_uncertainty.compute_confidence_and_uncertainty(probs)
        self.assertEqual(maps["pred_class"][0, 0], 1)
        self.assertAlmostEqual(float(maps["confidence"][0, 0]), 0.96, places=4)
        self.assertAlmostEqual(float(maps["margin"][0, 1]), 0.0, places=4)
        self.assertAlmostEqual(float(maps["normalized_entropy"][0, 2]), 1.0, places=4)
        self.assertGreater(
            float(maps["oil_lookalike_ambiguity"][0, 1]),
            float(maps["oil_lookalike_ambiguity"][0, 0]),
        )

    def test_temperature_scaling_reduces_overconfident_nll(self) -> None:
        rng = np.random.default_rng(11)
        n = 500
        targets = rng.integers(0, 5, size=n)
        # Deliberately overconfident logits (multiplied by 4.0 with 20% label noise)
        logits = rng.normal(0.0, 1.0, size=(5, n))
        for i in range(n):
            true_c = targets[i] if rng.random() > 0.2 else (targets[i] + 1) % 5
            logits[true_c, i] += 3.0
        logits *= 2.5

        fit = osd_uncertainty.fit_temperature_scaling(logits, targets)
        self.assertGreater(fit["temperature"], 1.0)
        self.assertLess(fit["val_nll_after"], fit["val_nll_before"])

        probs_before = osd_uncertainty.softmax_probs(logits, temperature=1.0)
        probs_after = osd_uncertainty.softmax_probs(logits, temperature=fit["temperature"])
        cal_before = osd_uncertainty.compute_calibration_metrics(probs_before, targets)
        cal_after = osd_uncertainty.compute_calibration_metrics(probs_after, targets)
        self.assertLess(cal_after["ece"], cal_before["ece"])

    def test_human_review_policy_routing(self) -> None:
        policy = osd_uncertainty.ReviewPolicy(
            confidence_threshold=0.70,
            margin_threshold=0.25,
            entropy_threshold=0.65,
            min_oil_pixels=50,
            defer_oil_fraction=0.35,
        )

        # 1. Clean Sea scene -> NO_OIL_ALERT
        sea_probs = np.zeros((5, 20, 20), dtype=np.float32)
        sea_probs[0] = 0.94
        sea_probs[1:] = 0.015
        dec_sea = osd_uncertainty.evaluate_scene_review_policy(sea_probs, policy, "clean_sea")
        self.assertEqual(dec_sea["review_status"], "NO_OIL_ALERT")
        self.assertFalse(dec_sea["defer_to_human"])

        # 2. High-confidence Oil slick -> AUTO_OIL_ALERT
        high_oil = sea_probs.copy()
        high_oil[:, 5:15, 5:15] = np.array([0.02, 0.92, 0.04, 0.01, 0.01])[:, None, None]
        dec_auto = osd_uncertainty.evaluate_scene_review_policy(high_oil, policy, "clear_oil")
        self.assertEqual(dec_auto["review_status"], "AUTO_OIL_ALERT")
        self.assertFalse(dec_auto["defer_to_human"])

        # 3. Uncertain Oil vs Look-alike competition -> DEFER_HUMAN_REVIEW
        ambig_oil = sea_probs.copy()
        ambig_oil[:, 5:15, 5:15] = np.array([0.06, 0.49, 0.42, 0.02, 0.01])[:, None, None]
        dec_defer = osd_uncertainty.evaluate_scene_review_policy(ambig_oil, policy, "ambig_oil")
        self.assertEqual(dec_defer["review_status"], "DEFER_HUMAN_REVIEW")
        self.assertTrue(dec_defer["defer_to_human"])
        self.assertGreaterEqual(dec_defer["uncertain_oil_pixels"], 100)

    def test_risk_coverage_and_visualizations(self) -> None:
        confs = np.array([0.95, 0.90, 0.85, 0.60, 0.55, 0.40], dtype=np.float32)
        correct = np.array([True, True, True, False, False, False])
        rc = osd_uncertainty.compute_risk_coverage_curve(confs, correct, coverages=(1.0, 0.5))
        self.assertAlmostEqual(rc["points"][0]["risk"], 0.0)   # 50% coverage -> all 3 right
        self.assertAlmostEqual(rc["points"][1]["risk"], 0.5)   # 100% coverage -> 3/6 wrong

        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "panel.png"
            raw = np.full((32, 32), 100, dtype=np.uint8)
            gt = np.zeros((32, 32), dtype=np.int64)
            pred = np.zeros((32, 32), dtype=np.int64)
            pred[8:16, 8:16] = 1
            conf = np.full((32, 32), 0.5, dtype=np.float32)
            u_oil = pred == 1
            dec = {
                "sample_id": "test/img_0001",
                "review_status": "DEFER_HUMAN_REVIEW",
                "mean_oil_confidence": 0.5,
                "mean_oil_margin": 0.1,
            }
            osd_uncertainty.save_confidence_uncertainty_panel(
                raw, gt, pred, conf, u_oil, dec, p1
            )
            self.assertTrue(p1.is_file())


if __name__ == "__main__":
    unittest.main()
