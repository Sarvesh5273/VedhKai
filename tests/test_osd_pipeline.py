from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from audit_osd import inspect_osd_dataset
from eval_osd import main as eval_osd_main
from src import osd_metrics, osd_model
from train_osd import main as train_osd_main


def _write_synthetic_osd(root: Path, n_train: int = 8, n_test: int = 2) -> Path:
    rng = np.random.default_rng(7)
    for split, count in (("train", n_train), ("test", n_test)):
        (root / split / "images").mkdir(parents=True, exist_ok=True)
        (root / split / "labels_1D").mkdir(parents=True, exist_ok=True)
        for i in range(1, count + 1):
            stem = f"img_{i:04d}"
            gray = rng.integers(80, 180, size=(64, 64), dtype=np.uint8)
            msk = np.zeros((64, 64), dtype=np.uint8)
            msk[8:20, 8:20] = 1
            msk[24:36, 24:36] = 2
            msk[40:44, 40:44] = 3
            msk[48:60, 10:25] = 4
            gray[msk == 1] = 30
            gray[msk == 2] = 55
            gray[msk == 3] = 240
            gray[msk == 4] = 200
            rgb = np.stack([gray, gray, gray], axis=-1)
            Image.fromarray(rgb).save(root / split / "images" / f"{stem}.jpg")
            Image.fromarray(msk).save(root / split / "labels_1D" / f"{stem}.png")
    report = inspect_osd_dataset(root, strict_counts=False)
    audit_path = root / "osd_audit.json"
    audit_path.write_text(json.dumps(report), encoding="utf-8")
    return audit_path


class TestOsdFiveClassPipeline(unittest.TestCase):
    def test_inspect_osd_input_channels_prefers_1_when_identical(self) -> None:
        identical = [{"image_channels": 3, "channels_identical": True}]
        info = osd_model.inspect_osd_input_channels(identical)
        self.assertEqual(info["effective_in_channels"], 1)

        distinct = [{"image_channels": 3, "channels_identical": False}]
        info2 = osd_model.inspect_osd_input_channels(distinct)
        self.assertEqual(info2["effective_in_channels"], 3)

    def test_osd_unet_shape_and_determinism(self) -> None:
        osd_model.set_seed(123)
        net_a = osd_model.OsdUNet(in_channels=1, num_classes=5, base_channels=8)
        osd_model.set_seed(123)
        net_b = osd_model.OsdUNet(in_channels=1, num_classes=5, base_channels=8)
        x = torch.randn(2, 1, 64, 64)
        net_a.eval()
        net_b.eval()
        with torch.no_grad():
            out_a = net_a(x)
            out_b = net_b(x)
        self.assertEqual(tuple(out_a.shape), (2, 5, 64, 64))
        torch.testing.assert_close(out_a, out_b)

    def test_multiclass_confusion_respects_valid_mask(self) -> None:
        pred = np.array([[0, 1, 2, 3, 4], [1, 1, 2, 3, 4]], dtype=np.int64)
        tgt = np.array([[0, 1, 2, 3, 4], [0, 2, 2, 3, 4]], dtype=np.int64)
        valid = np.array([[1, 1, 1, 1, 1], [0, 0, 1, 1, 1]], dtype=np.int64)
        cm = osd_metrics.compute_multiclass_confusion(pred, tgt, valid=valid, num_classes=5)
        self.assertEqual(int(cm.sum()), 8)
        self.assertEqual(int(np.trace(cm)), 8)
        m = osd_metrics.confusion_to_multiclass_metrics(cm)
        self.assertAlmostEqual(m["mean_iou"], 1.0)
        self.assertAlmostEqual(m["per_class"]["1"]["iou"], 1.0)

    def test_masked_cross_entropy_ignores_invalid_pixels(self) -> None:
        logits = torch.zeros((1, 5, 2, 2), requires_grad=True)
        targets = torch.tensor([[[0, 1], [2, 3]]])
        valid = torch.tensor([[[1.0, 0.0], [0.0, 0.0]]])
        loss = osd_metrics.masked_cross_entropy_loss(logits, targets, valid)
        self.assertAlmostEqual(float(loss.item()), float(np.log(5)), places=5)
        loss.backward()
        assert logits.grad is not None
        self.assertEqual(float(logits.grad[:, :, 0, 1].abs().sum().item()), 0.0)

        with self.assertRaisesRegex(ValueError, "no valid pixels"):
            osd_metrics.masked_cross_entropy_loss(logits, targets, torch.zeros_like(valid))

    def test_end_to_end_train_and_eval_on_synthetic_osd(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_root = tmp_path / "osd"
            audit_path = _write_synthetic_osd(data_root, n_train=8, n_test=2)
            run_dir = tmp_path / "run_osd"

            prev_threads = torch.get_num_threads()
            prev_det = torch.are_deterministic_algorithms_enabled()
            try:
                with patch.object(
                    sys,
                    "argv",
                    [
                        "train_osd.py",
                        "--data",
                        str(data_root),
                        "--audit",
                        str(audit_path),
                        "--output",
                        str(run_dir),
                        "--epochs",
                        "2",
                        "--batch-size",
                        "2",
                        "--patch-size",
                        "64",
                        "--train-patches-per-image",
                        "1",
                        "--val-patches-per-image",
                        "1",
                        "--base-channels",
                        "4",
                        "--val-fraction",
                        "0.25",
                        "--threads",
                        "2",
                    ],
                ):
                    train_osd_main()

                self.assertTrue((run_dir / "best_model.pt").is_file())
                self.assertTrue((run_dir / "last_model.pt").is_file())
                train_res = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
                self.assertFalse(train_res["test_evaluated"])
                self.assertEqual(len(train_res["history"]), 2)

                with patch.object(
                    sys,
                    "argv",
                    [
                        "eval_osd.py",
                        "--data",
                        str(data_root),
                        "--audit",
                        str(audit_path),
                        "--run",
                        str(run_dir),
                        "--num-visualizations",
                        "2",
                        "--threads",
                        "2",
                    ],
                ):
                    eval_osd_main()

                test_res = json.loads((run_dir / "test_results.json").read_text(encoding="utf-8"))
                self.assertEqual(test_res["test_samples_evaluated"], 2)
                self.assertTrue(test_res["leakage_verified_clean"])
                self.assertEqual(len(test_res["confusion_matrix"]), 5)
                self.assertTrue((run_dir / "visualizations" / "summary_metrics.png").is_file())
                self.assertGreaterEqual(len(test_res["visualizations"]), 2)
            finally:
                torch.set_num_threads(prev_threads)
                torch.use_deterministic_algorithms(prev_det)


if __name__ == "__main__":
    unittest.main()
