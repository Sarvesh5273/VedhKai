from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src import data as data_mod
from src import model as model_mod
from train import evaluate, load_sample


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/raw/zenodo-4672426"))
    parser.add_argument("--audit", type=Path, default=Path("data/audit.json"))
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()

    checkpoint = torch.load(args.run / "model.pt", weights_only=True)
    config = json.loads((args.run / "config.json").read_text())
    if not config["args"].get("assume_zero_background"):
        raise ValueError("Refusing to evaluate a run trained without explicit background opt-in")

    audit = json.loads(args.audit.read_text())
    split = data_mod.split_scenes(
        audit["records"], val_groups=["20190908", "20200822"], test_groups=["20181231"])
    test_scenes = [r["scene_id"] for r in split["test"]]
    if any(scene in json.dumps(config["sample_coordinates"]) for scene in test_scenes):
        raise ValueError("Test scenes were already touched by the training run")
    stats = data_mod.NormalizationStats(**checkpoint["normalization"])
    test_patches = load_sample(
        args.data, split["test"], stats, int(config["args"]["patch_size"]),
        int(config["args"]["patches_per_scene"]), int(config["args"]["seed"]), True)
    model = model_mod.UNet(in_channels=1, base_channels=int(checkpoint["base_channels"]))
    model.load_state_dict(checkpoint["model"])

    observed = evaluate(model, test_patches, int(config["args"]["batch_size"]))
    background = json.loads((args.run / "results.json").read_text())[
        "all_background_validation"]

    print(json.dumps({
        "run": str(args.run),
        "test_scenes": test_scenes,
        "tiles_evaluated": len(test_patches),
        "model_metrics": observed["metrics"],
        "model_counts": observed["counts"],
        "all_background_reference": background,
        "verdict": {
            "beats_background_iou": observed["metrics"]["iou"] > background["iou"],
            "beats_background_accuracy":
                observed["metrics"]["precision"] > 0
                and observed["counts"]["tp"] > 0,
        },
        "per_scene": observed["per_scene"],
        "scope": observed["scope"] + "; first-ever use of these test scenes",
    }, indent=2))


if __name__ == "__main__":
    main()
