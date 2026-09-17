import json
import sys

import numpy as np
import pytest
import torch

from src import data as data_mod
from src import metrics as metrics_mod
from src import model as model_mod
from train import main, masked_loss, source_hashes, verify_files


def test_patch_extraction_values_and_alignment(tmp_path):
    rng = np.random.default_rng(7)
    height, width = 300, 260
    image = rng.normal(-22.0, 4.0, size=(height, width)).astype(np.float32)
    mask = np.zeros((height, width), dtype=np.float32)
    mask[40:90, 60:120] = 1.0
    image_path = tmp_path / "img.tif"
    mask_path = tmp_path / "msk.tif"
    data_mod.write_tif(image_path, image)
    data_mod.write_tif(mask_path, mask)

    patches = data_mod.extract_patches(image_path, mask_path, patch_size=256, stride=256)
    assert len(patches) == 4
    stats = data_mod.NORMALIZATION_STATS
    for patch in patches:
        row, col = patch["row"], patch["col"]
        with data_mod.rasterio.open(image_path) as src:
            window = data_mod.rasterio.windows.Window(col, row, 256, 256)
            expected = src.read(1, window=window, boundless=True, fill_value=0).astype(np.float32)
        valid = patch["valid_mask"]
        expected[~valid.astype(bool)] = stats.offset
        np.testing.assert_allclose(patch["image"], data_mod.normalize(expected, stats))
        assert (patch["image"][~valid.astype(bool)] == 0).all()
        assert valid.shape == (256, 256)
        h_avail = min(256, height - row)
        w_avail = min(256, width - col)
        assert valid[h_avail:, :].sum() == 0
        assert valid[:h_avail, w_avail:].sum() == 0
        assert valid[:h_avail, :w_avail].all()
        label = patch["label"]
        rows = slice(max(0, 40 - row), min(256, 90 - row))
        cols = slice(max(0, 60 - col), min(256, 120 - col))
        if row <= 40 < row + 256 and col <= 60 < col + 256:
            assert label[rows, cols].sum() > 0


def test_extract_patches_stride_overlap(tmp_path):
    rng = np.random.default_rng(1)
    image_path = tmp_path / "img.tif"
    mask_path = tmp_path / "msk.tif"
    data_mod.write_tif(image_path, rng.normal(size=(512, 512)).astype(np.float32))
    data_mod.write_tif(mask_path, np.zeros((512, 512), dtype=np.float32))
    patches = data_mod.extract_patches(image_path, mask_path, patch_size=256, stride=128)
    assert len(patches) == 9


def test_normalization_is_deterministic_and_bounded():
    stats = data_mod.NormalizationStats(offset=-30.0, scale=10.0)
    values = np.array([-40.0, -25.0, -15.0], dtype=np.float32)
    normalized = data_mod.normalize(values, stats)
    assert normalized.dtype == np.float32
    assert float(normalized.min()) == 0.0
    assert float(normalized.max()) == 1.0
    again = data_mod.normalize(values, stats)
    np.testing.assert_array_equal(normalized, again)


def test_compute_normalization_stats_uses_train_percentiles(tmp_path):
    rng = np.random.default_rng(3)
    path = tmp_path / "img.tif"
    data_mod.write_tif(path, rng.normal(-25.0, 5.0, size=(200, 300)).astype(np.float32))
    stats = data_mod.compute_normalization_stats([path], sample_stride=4)
    assert stats.offset < -20
    assert 18.0 < stats.scale < 26.0


def test_metrics_perfect_and_empty_predictions():
    target = torch.zeros((1, 64, 64))
    target[0, 10:20, 10:20] = 1.0
    valid = torch.ones((1, 64, 64))
    perfect = metrics_mod.compute_confusion((target > 0.5).float(), target, valid)
    assert perfect.tp == 100 and perfect.fp == 0 and perfect.fn == 0 and perfect.tn == 64 * 64 - 100
    metrics = metrics_mod.confusion_to_metrics(perfect)
    assert metrics.iou == pytest.approx(1.0)
    assert metrics.precision == pytest.approx(1.0)
    assert metrics.recall == pytest.approx(1.0)

    empty = metrics_mod.compute_confusion(torch.zeros((1, 64, 64)), target, valid)
    empty_metrics = metrics_mod.confusion_to_metrics(empty)
    assert empty_metrics.recall == 0.0
    assert empty_metrics.precision == 0.0
    assert empty_metrics.iou == 0.0


def test_metrics_respect_valid_mask():
    target = torch.ones((1, 8, 8))
    pred = torch.zeros((1, 8, 8))
    valid = torch.zeros((1, 8, 8))
    valid[0, :4, :] = 1.0
    confusion = metrics_mod.compute_confusion(pred, target, valid)
    assert confusion.fn == 32 and confusion.tp == 0 and confusion.fp == 0


def test_masked_pixels_contribute_to_no_confusion_counts():
    pred = torch.tensor([1, 1, 0, 0, 1, 1, 0, 0])
    target = torch.tensor([1, 0, 1, 0, 1, 0, 1, 0])
    valid = torch.tensor([1, 1, 1, 1, 0, 0, 0, 0])
    counts = metrics_mod.compute_confusion(pred, target, valid)
    assert counts == metrics_mod.ConfusionCounts(tp=1, fp=1, fn=1, tn=1)
    assert sum(vars(counts).values()) == int(valid.sum())
    empty = metrics_mod.compute_confusion(pred, target, torch.zeros_like(valid))
    assert empty == metrics_mod.ConfusionCounts(0, 0, 0, 0)


def test_unet_output_shape_and_determinism():
    torch.manual_seed(0)
    model = model_mod.UNet(in_channels=1, base_channels=8)
    model.eval()
    x = torch.randn(2, 1, 64, 64)
    with torch.no_grad():
        out1 = model(x)
        out2 = model(x)
    assert out1.shape == (2, 1, 64, 64)
    torch.testing.assert_close(out1, out2)


def test_seed_reproducibility_of_init():
    model_mod.set_seed(123)
    weights_a = model_mod.UNet(in_channels=1, base_channels=4).state_dict()
    model_mod.set_seed(123)
    weights_b = model_mod.UNet(in_channels=1, base_channels=4).state_dict()
    for key in weights_a:
        torch.testing.assert_close(weights_a[key], weights_b[key])


def test_split_by_date_group_excludes_val_test_from_train():
    records = [
        {"scene_id": f"s{i}", "date_group": g}
        for i, g in enumerate(["a", "a", "b", "c", "d", "e"])
    ]
    split = data_mod.split_scenes(records, val_groups=["d"], test_groups=["e"])
    train_ids = {r["scene_id"] for r in split["train"]}
    assert train_ids == {"s0", "s1", "s2", "s3"}
    assert {r["scene_id"] for r in split["val"]} == {"s4"}
    assert {r["scene_id"] for r in split["test"]} == {"s5"}


@pytest.mark.parametrize("scale", [0, -1, float("nan"), float("inf")])
def test_invalid_normalization_rejected(scale):
    with pytest.raises(ValueError):
        data_mod.NormalizationStats(0, scale)


@pytest.mark.parametrize("val,test", [(["b"], ["b"]), (["x"], ["c"]), ([], ["c"])])
def test_invalid_splits_rejected(val, test):
    records = [{"scene_id": g, "date_group": g} for g in ["a", "b", "c"]]
    with pytest.raises(ValueError):
        data_mod.split_scenes(records, val, test)


def test_zero_nodata_requires_explicit_assumption(tmp_path):
    image, mask = tmp_path / "image.tif", tmp_path / "mask.tif"
    data_mod.write_tif(image, np.ones((16, 16), dtype=np.float32))
    data_mod.write_tif(mask, np.zeros((16, 16), dtype=np.float32))
    with data_mod.rasterio.open(mask, "r+") as dst:
        dst.nodata = 0
    stats = data_mod.NormalizationStats(0, 1)
    with pytest.raises(ValueError, match="background semantics"):
        list(data_mod.iter_patches(image, mask, 16, 16, stats))
    patches = list(data_mod.iter_patches(image, mask, 16, 16, stats, True))
    assert patches[0]["valid_mask"].sum() == 256
    assert patches[0]["label"].sum() == 0


def test_nonfinite_pixels_and_nonzero_nodata_remain_invalid(tmp_path):
    image, mask = tmp_path / "image.tif", tmp_path / "mask.tif"
    values = np.ones((16, 16), dtype=np.float32)
    values[0, 0] = np.nan
    labels = np.zeros_like(values)
    labels[0, 1] = -9999
    data_mod.write_tif(image, values)
    data_mod.write_tif(mask, labels)
    with data_mod.rasterio.open(mask, "r+") as dst:
        dst.nodata = -9999
    patch = next(data_mod.iter_patches(image, mask, 16, 16,
                                       data_mod.NormalizationStats(0, 1), True))
    assert patch["valid_mask"].sum() == 254
    assert np.isfinite(patch["image"]).all()
    assert patch["label"].sum() == 0


def test_masked_loss_ignores_invalid_pixels_and_gradients():
    logits = torch.tensor([0.0, 9.0], requires_grad=True)
    loss = masked_loss(logits, torch.tensor([1.0, 0.0]), torch.tensor([1.0, 0.0]))
    assert loss.item() == pytest.approx(np.log(2))
    loss.backward()
    assert logits.grad is not None
    assert logits.grad[1].item() == 0
    with pytest.raises(ValueError, match="no valid"):
        masked_loss(logits, torch.zeros(2), torch.zeros(2))


def test_source_hashes_independent_of_cwd(tmp_path, monkeypatch):
    before = source_hashes()
    monkeypatch.chdir(tmp_path)
    assert source_hashes() == before
    assert {"src/data.py", "src/metrics.py", "uv.lock"}.issubset(before)


def test_file_mutation_rejected(tmp_path):
    path = tmp_path / "image.tif"
    data_mod.write_tif(path, np.ones((16, 16), dtype=np.float32))
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_files(tmp_path, [{"image": "image.tif", "image_sha256": "bad"}])


def test_training_end_to_end_reproducible(tmp_path, monkeypatch):
    from audit_dataset import sha256

    records = []
    for index, group in enumerate(["20180821", "20190908", "20200822", "20181231"]):
        image = tmp_path / f"{group}.tif"
        mask = tmp_path / f"{group}_mask.tif"
        values = np.random.default_rng(index).normal(-20, 3, (32, 32)).astype(np.float32)
        labels = np.zeros((32, 32), dtype=np.float32)
        labels[8:24, 8:24] = 1
        data_mod.write_tif(image, values)
        data_mod.write_tif(mask, labels)
        records.append({"scene_id": group, "date_group": group, "shape": [32, 32],
                        "image": image.name, "mask": mask.name,
                        "image_sha256": sha256(image), "mask_sha256": sha256(mask)})
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"records": records}))
    (tmp_path / records[-1]["image"]).unlink()
    (tmp_path / records[-1]["mask"]).unlink()
    previous_threads = torch.get_num_threads()
    previous_determinism = torch.are_deterministic_algorithms_enabled()
    try:
        for name in ["a", "b"]:
            monkeypatch.setattr(sys, "argv", [
                "train.py", "--data", str(tmp_path), "--audit", str(audit),
                "--output", str(tmp_path / name), "--epochs", "1", "--patch-size", "32",
                "--patches-per-scene", "1", "--base-channels", "2",
                "--assume-zero-background",
            ])
            main()
    finally:
        torch.set_num_threads(previous_threads)
        torch.use_deterministic_algorithms(previous_determinism)
    a = json.loads((tmp_path / "a" / "results.json").read_text())
    b = json.loads((tmp_path / "b" / "results.json").read_text())
    assert a["history"] == b["history"]
    assert a["test_evaluated"] is False
    weights_a = torch.load(tmp_path / "a" / "model.pt", weights_only=True)
    weights_b = torch.load(tmp_path / "b" / "model.pt", weights_only=True)
    for key in weights_a["model"]:
        torch.testing.assert_close(weights_a["model"][key], weights_b["model"][key], rtol=0, atol=0)
