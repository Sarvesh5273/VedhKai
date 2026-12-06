from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src import osd_error_analysis, osd_metrics


class TestOsdPhase3LossesAndErrorAnalysis(unittest.TestCase):
    def test_soft_dice_and_focal_losses_ignore_invalid_pixels(self) -> None:
        logits = torch.randn((2, 5, 16, 16), requires_grad=True)
        targets = torch.randint(0, 5, (2, 16, 16))
        valid = torch.ones((2, 16, 16), dtype=torch.float32)
        valid[:, :4, :] = 0.0

        for loss_name in ("ce", "ce_dice", "focal_dice"):
            if logits.grad is not None:
                logits.grad.zero_()
            loss = osd_metrics.compute_osd_loss(loss_name, logits, targets, valid)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            assert logits.grad is not None
            # Gradients at masked invalid rows must stay zero
            self.assertEqual(float(logits.grad[:, :, :4, :].abs().sum().item()), 0.0)

    def test_class_weight_modes(self) -> None:
        records = [
            {
                "class_counts": {
                    "0": 90000,
                    "1": 1000,
                    "2": 5000,
                    "3": 40,
                    "4": 4000,
                }
            }
        ]
        sqrt_w = osd_metrics.compute_class_weights_by_mode(records, "sqrt_cap6")
        gentle_w = osd_metrics.compute_class_weights_by_mode(records, "gentle_cap3")
        uniform_w = osd_metrics.compute_class_weights_by_mode(records, "uniform")

        self.assertEqual(uniform_w, [1.0, 1.0, 1.0, 1.0, 1.0])
        self.assertLessEqual(max(gentle_w), 3.0)
        self.assertGreaterEqual(min(gentle_w), 0.4)
        self.assertLessEqual(max(sqrt_w), 6.0)

    def test_confusion_matrix_error_analysis_and_highlight_map(self) -> None:
        cm = np.array(
            [
                [1000, 50, 20, 10, 5],   # Sea: 50 FP->Oil
                [10, 60, 30, 0, 0],      # Oil: 30 FN->Look-alike, 10->Sea
                [40, 25, 200, 0, 0],     # Look-alike: 25 FP->Oil
                [2, 0, 0, 5, 3],         # Ship: 5 TP
                [10, 5, 0, 15, 300],     # Land: 15 FP->Ship
            ],
            dtype=np.int64,
        )
        analysis = osd_error_analysis.analyze_confusion_matrix(cm)
        ovl = analysis["oil_vs_lookalike"]
        self.assertEqual(ovl["oil_predicted_as_lookalike"], 30)
        self.assertEqual(ovl["lookalike_predicted_as_oil"], 25)
        self.assertEqual(analysis["oil_error_breakdown"]["oil_total_fp"], 80)
        self.assertEqual(analysis["oil_error_breakdown"]["oil_total_fn"], 40)
        self.assertEqual(analysis["ship_analysis"]["ship_fp"], 25)

        raw = np.full((8, 8), 120, dtype=np.uint8)
        gt = np.zeros((8, 8), dtype=np.int64)
        pred = np.zeros((8, 8), dtype=np.int64)
        gt[0, 0] = 2
        pred[0, 0] = 1  # Look->Oil FP => Red (244, 63, 94)
        gt[0, 1] = 1
        pred[0, 1] = 2  # Oil->Look FN => Magenta (217, 70, 239)
        err_rgb = osd_error_analysis.build_error_highlight_rgb(raw, gt, pred)
        self.assertEqual(tuple(err_rgb[0, 0].tolist()), (244, 63, 94))
        self.assertEqual(tuple(err_rgb[0, 1].tolist()), (217, 70, 239))

        with tempfile.TemporaryDirectory() as tmp:
            chart_path = Path(tmp) / "err.png"
            osd_error_analysis.save_error_breakdown_chart(analysis, chart_path)
            self.assertTrue(chart_path.is_file())


if __name__ == "__main__":
    unittest.main()
