from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from audit_osd import inspect_osd_dataset
from src import osd_data


def _write_osd_pair(
    root: Path,
    split: str,
    stem: str,
    image_arr: np.ndarray,
    mask_arr: np.ndarray,
    write_rgb: bool = True,
) -> None:
    (root / split / "images").mkdir(parents=True, exist_ok=True)
    (root / split / "labels_1D").mkdir(parents=True, exist_ok=True)
    Image.fromarray(image_arr.astype(np.uint8)).save(root / split / "images" / f"{stem}.jpg")
    Image.fromarray(mask_arr.astype(np.uint8)).save(
        root / split / "labels_1D" / f"{stem}.png"
    )
    if write_rgb:
        (root / split / "labels").mkdir(parents=True, exist_ok=True)
        rgb = np.zeros((*mask_arr.shape, 3), dtype=np.uint8)
        rgb[mask_arr == 1] = [0, 255, 255]
        rgb[mask_arr == 2] = [255, 0, 0]
        Image.fromarray(rgb).save(root / split / "labels" / f"{stem}.png")


class TestOsdAuditAndLoader(unittest.TestCase):
    def test_inspect_osd_dataset_valid_and_class_distribution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = np.full((64, 80, 3), 128, dtype=np.uint8)
            msk = np.zeros((64, 80), dtype=np.uint8)
            msk[0:10, 0:10] = 1
            msk[10:20, 0:10] = 2
            msk[20:25, 0:4] = 3
            msk[30:40, 0:10] = 4
            _write_osd_pair(root, "train", "img_0001", img, msk)
            _write_osd_pair(root, "test", "img_0001", img, msk)

            report = inspect_osd_dataset(root, strict_counts=False)
            self.assertEqual(report["observed_counts"], {"train": 1, "test": 1})
            self.assertEqual(report["total_samples"], 2)
            rec = report["records"][0]
            self.assertEqual(rec["shape"], [64, 80])
            self.assertEqual(rec["image_channels"], 3)
            self.assertEqual(rec["label_1d_channels"], 1)
            self.assertEqual(len(rec["image_sha256"]), 64)
            self.assertEqual(len(rec["label_1d_sha256"]), 64)
            self.assertEqual(rec["class_counts"]["1"], 100)
            self.assertEqual(rec["class_counts"]["2"], 100)
            self.assertEqual(rec["class_counts"]["3"], 20)
            self.assertEqual(rec["class_counts"]["4"], 100)

    def test_inspect_rejects_invalid_class_id_and_dimension_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = np.full((32, 32, 3), 100, dtype=np.uint8)
            bad_msk = np.zeros((32, 32), dtype=np.uint8)
            bad_msk[0, 0] = 5  # Invalid class ID
            _write_osd_pair(root, "train", "img_0001", img, bad_msk, write_rgb=False)
            _write_osd_pair(root, "test", "img_0001", img, np.zeros((32, 32), dtype=np.uint8), False)
            with self.assertRaisesRegex(ValueError, "Invalid class IDs"):
                inspect_osd_dataset(root, strict_counts=False)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_osd_pair(
                root,
                "train",
                "img_0001",
                np.zeros((32, 32, 3), dtype=np.uint8),
                np.zeros((32, 40), dtype=np.uint8),
                write_rgb=False,
            )
            _write_osd_pair(
                root,
                "test",
                "img_0001",
                np.zeros((32, 32, 3), dtype=np.uint8),
                np.zeros((32, 32), dtype=np.uint8),
                write_rgb=False,
            )
            with self.assertRaisesRegex(ValueError, "Dimension mismatch"):
                inspect_osd_dataset(root, strict_counts=False)

    def test_jpg_normalization_and_stats(self) -> None:
        arr = np.array([[0.0, 127.5, 255.0]], dtype=np.float32)
        unit = osd_data.normalize_osd_image(arr)
        np.testing.assert_allclose(unit, [[0.0, 0.5, 1.0]], atol=1e-6)
        self.assertEqual(unit.dtype, np.float32)

        stats = osd_data.OsdNormalizationStats(mean=0.5, std=0.25, standardize=True)
        z = osd_data.normalize_osd_image(arr, stats)
        np.testing.assert_allclose(z, [[-2.0, 0.0, 2.0]], atol=1e-5)

        with self.assertRaises(ValueError):
            osd_data.normalize_osd_image(np.array([[-1.0, 10.0]], dtype=np.float32))

    def test_iter_osd_patches_edge_padding_and_valid_mask(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = np.full((150, 200, 3), 255, dtype=np.uint8)
            msk = np.zeros((150, 200), dtype=np.uint8)
            msk[10:20, 10:20] = 1
            msk[140:150, 180:200] = 2
            _write_osd_pair(root, "train", "img_0001", img, msk, write_rgb=False)

            patches = list(
                osd_data.iter_osd_patches(
                    root / "train" / "images" / "img_0001.jpg",
                    root / "train" / "labels_1D" / "img_0001.png",
                    patch_size=128,
                    stride=128,
                )
            )
            self.assertEqual(len(patches), 4)
            # Bottom-right tile starts at (128, 128), available size = (22, 72)
            br = patches[-1]
            self.assertEqual(br["image"].shape, (128, 128))
            self.assertEqual(br["label"].dtype, np.int64)
            self.assertEqual(float(br["valid_mask"].sum()), 22 * 72)
            self.assertEqual(float(br["valid_mask"][22:, :].sum()), 0.0)
            self.assertEqual(float(br["valid_mask"][:22, 72:].sum()), 0.0)
            self.assertEqual(int((br["label"] == 2).sum()), 10 * 20)

    def test_deterministic_split_leaves_test_untouched(self) -> None:
        records = [
            {
                "sample_id": f"train/img_{i:04d}",
                "supplied_split": "train",
                "class_counts": {"0": 90, "1": 5 if i % 2 == 0 else 0, "2": 5 if i % 3 == 0 else 0},
            }
            for i in range(40)
        ] + [
            {
                "sample_id": f"test/img_{i:04d}",
                "supplied_split": "test",
                "class_counts": {"0": 100},
            }
            for i in range(10)
        ]

        split_a = osd_data.split_osd_records(records, val_fraction=0.2, seed=42)
        split_b = osd_data.split_osd_records(records, val_fraction=0.2, seed=42)
        split_c = osd_data.split_osd_records(records, val_fraction=0.2, seed=99)

        self.assertEqual(
            [r["sample_id"] for r in split_a["val"]],
            [r["sample_id"] for r in split_b["val"]],
        )
        self.assertNotEqual(
            [r["sample_id"] for r in split_a["val"]],
            [r["sample_id"] for r in split_c["val"]],
        )
        self.assertEqual(len(split_a["test"]), 10)
        self.assertEqual(len(split_a["val"]), 8)
        self.assertEqual(len(split_a["train"]), 32)
        train_ids = {r["sample_id"] for r in split_a["train"]}
        val_ids = {r["sample_id"] for r in split_a["val"]}
        test_ids = {r["sample_id"] for r in split_a["test"]}
        self.assertTrue(train_ids.isdisjoint(val_ids))
        self.assertTrue(train_ids.isdisjoint(test_ids))
        self.assertTrue(val_ids.isdisjoint(test_ids))

    def test_real_osd_audit_and_loader_integration(self) -> None:
        audit_path = Path("data/osd_audit.json")
        data_root = Path("data/raw/osd")
        if not audit_path.exists() or not data_root.exists():
            self.skipTest("Real OSD dataset or data/osd_audit.json not present")

        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        self.assertEqual(audit["observed_counts"], {"train": 1002, "test": 110})
        self.assertEqual(audit["total_samples"], 1112)

        split = osd_data.split_osd_records(audit["records"], val_fraction=0.15, seed=42)
        self.assertEqual(len(split["train"]) + len(split["val"]), 1002)
        self.assertEqual(len(split["test"]), 110)

        # Verify all 5 classes appear in train, val, and test
        for name in ("train", "val", "test"):
            summary = osd_data.summarize_osd_split_classes(split[name])
            for cid in range(5):
                self.assertGreater(summary[str(cid)]["pixels"], 0, f"Missing class {cid} in {name}")

        # Verify real image/mask loading and normalization on a training sample
        sample_rec = split["train"][0]
        stats = osd_data.compute_osd_normalization_stats(
            [data_root / r["image"] for r in split["train"][:10]],
            sample_stride=8,
            standardize=False,
        )
        sample = osd_data.load_osd_sample(
            data_root / sample_rec["image"],
            data_root / sample_rec["label_1d"],
            stats=stats,
        )
        self.assertEqual(sample["image"].dtype, np.float32)
        self.assertGreaterEqual(float(sample["image"].min()), 0.0)
        self.assertLessEqual(float(sample["image"].max()), 1.0)
        self.assertEqual(sample["label"].dtype, np.int64)


if __name__ == "__main__":
    unittest.main()
