from __future__ import annotations

import argparse
import email.parser
import json
import mimetypes
import tempfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "runs"
WEB_DIST = ROOT / "web" / "dist"
OSD_RAW_DIR = ROOT / "data" / "raw" / "osd"


def _has_module(name: str) -> bool:
    try:
        __import__(name)
        return True
    except ImportError:
        return False


def _available_checkpoints() -> list[str]:
    if not RUNS_DIR.exists():
        return []
    return sorted(p.parent.name for p in RUNS_DIR.glob("*/model.pt") if p.is_file())


def _available_osd_checkpoints() -> list[str]:
    if not RUNS_DIR.exists():
        return []
    return sorted(p.parent.name for p in RUNS_DIR.glob("*/best_model.pt") if p.is_file())


def _load_osd_temperature(run_dir: Path) -> float:
    cal_path = run_dir / "phase4_calibration" / "calibration_and_review.json"
    if cal_path.is_file():
        try:
            data = json.loads(cal_path.read_text(encoding="utf-8"))
            t = float(data["temperature_scaling"]["temperature"])
            if t > 0:
                return t
        except (OSError, KeyError, ValueError, json.JSONDecodeError):
            pass
    return 1.0


def _collect_runs() -> list[dict[str, Any]]:
    if not RUNS_DIR.exists():
        return []
    items: list[dict[str, Any]] = []
    for results_path in sorted(RUNS_DIR.glob("*/results.json")):
        run_dir = results_path.parent
        config_path = run_dir / "config.json"
        try:
            results = json.loads(results_path.read_text(encoding="utf-8"))
            config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
            history = results.get("history", [])
            last_val = history[-1].get("validation", {}) if history else {}
            args = config.get("args", {})
            pipeline = config.get("pipeline", "geotiff_binary_unet")
            if pipeline == "osd_5class_unet":
                best_ep = int(results.get("best_epoch", len(history)))
                best_entry = next(
                    (h for h in history if int(h.get("epoch", -1)) == best_ep),
                    history[-1] if history else {},
                )
                val_data = best_entry.get("validation", {})
                per_cls = val_data.get("per_class", {})
                oil_metrics = per_cls.get("1", {})
                test_res_path = run_dir / "test_results.json"
                test_evaluated = test_res_path.is_file()
                items.append({
                    "name": run_dir.name,
                    "pipeline": pipeline,
                    "epochs": args.get("epochs", len(history)),
                    "base_channels": args.get("base_channels", 8),
                    "val_iou": val_data.get("mean_iou"),
                    "val_oil_iou": oil_metrics.get("iou"),
                    "val_precision": oil_metrics.get("precision"),
                    "val_recall": oil_metrics.get("recall"),
                    "val_f1": oil_metrics.get("f1"),
                    "test_evaluated": test_evaluated,
                })
            else:
                metrics = last_val.get("metrics", {})
                items.append({
                    "name": run_dir.name,
                    "pipeline": pipeline,
                    "epochs": args.get("epochs", len(history)),
                    "base_channels": args.get("base_channels", 8),
                    "val_iou": metrics.get("iou"),
                    "val_precision": metrics.get("precision"),
                    "val_recall": metrics.get("recall"),
                    "val_f1": metrics.get("f1"),
                    "test_evaluated": bool(results.get("test_evaluated", False)),
                })
        except (OSError, json.JSONDecodeError):
            continue
    return items


def _collect_osd_summary() -> dict[str, Any]:
    run_names = _available_osd_checkpoints()
    if not run_names:
        return {"available": False, "samples": []}
    run_dir = RUNS_DIR / run_names[-1]
    cal_path = run_dir / "phase4_calibration" / "calibration_and_review.json"
    test_path = run_dir / "test_results.json"
    payload: dict[str, Any] = {
        "available": True,
        "run_name": run_dir.name,
        "temperature": _load_osd_temperature(run_dir),
        "calibration": None,
        "test_results": None,
        "available_test_samples": [],
    }
    if cal_path.is_file():
        cal_data = json.loads(cal_path.read_text(encoding="utf-8"))
        payload["calibration"] = {
            "temperature_scaling": cal_data.get("temperature_scaling"),
            "review_policy": cal_data.get("review_policy"),
            "validation_calibration": {
                "before": {
                    k: v
                    for k, v in cal_data.get("validation_calibration", {}).get("before", {}).items()
                    if k != "bins"
                },
                "after": {
                    k: v
                    for k, v in cal_data.get("validation_calibration", {}).get("after", {}).items()
                    if k != "bins"
                },
            },
            "test_calibration": {
                "before": {
                    k: v
                    for k, v in cal_data.get("test_calibration", {}).get("before", {}).items()
                    if k != "bins"
                },
                "after": {
                    k: v
                    for k, v in cal_data.get("test_calibration", {}).get("after", {}).items()
                    if k != "bins"
                },
            },
            "test_risk_coverage": cal_data.get("test_risk_coverage"),
            "test_triage_summary": cal_data.get("test_triage_summary"),
            "scene_decisions": cal_data.get("scene_decisions", [])[:25],
        }
    if test_path.is_file():
        t_data = json.loads(test_path.read_text(encoding="utf-8"))
        payload["test_results"] = {
            "test_samples_evaluated": t_data.get("test_samples_evaluated"),
            "metrics": t_data.get("metrics"),
            "confusion_matrix": t_data.get("confusion_matrix"),
        }
    test_img_dir = OSD_RAW_DIR / "test" / "images"
    if test_img_dir.is_dir():
        payload["available_test_samples"] = [p.name for p in sorted(test_img_dir.glob("*.jpg"))[:20]]
    return payload


def _parse_multipart(content_type: str, body: bytes) -> dict[str, tuple[str | None, bytes]]:
    raw = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode() + body
    msg = email.parser.BytesParser().parsebytes(raw)
    parts: dict[str, tuple[str | None, bytes]] = {}
    if not msg.is_multipart():
        return parts
    for part in msg.get_payload():
        disp = part.get("Content-Disposition", "")
        name = part.get_param("name", header="Content-Disposition")
        filename = part.get_param("filename", header="Content-Disposition")
        if isinstance(name, str) and disp:
            payload = part.get_payload(decode=True) or b""
            parts[name] = (filename if isinstance(filename, str) else None, payload)
    return parts


def _run_unet_inference(
    tiff_bytes: bytes,
    threshold: float,
    preview_width: int,
    preview_height: int,
    checkpoint_name: str | None,
    scene_name: str = "uploaded_scene.tif",
) -> dict[str, Any]:
    import numpy as np
    import rasterio
    import torch
    from rasterio.enums import Resampling
    from rasterio.windows import Window

    from src import data as data_mod
    from src import gis as gis_mod
    from src import model as model_mod

    checkpoints = _available_checkpoints()
    if not checkpoints:
        raise RuntimeError("No trained GeoTIFF checkpoint found in runs/*/model.pt")
    chosen = checkpoint_name if checkpoint_name in checkpoints else checkpoints[-1]
    ckpt = torch.load(RUNS_DIR / chosen / "model.pt", map_location="cpu", weights_only=True)
    stats = data_mod.NormalizationStats(**ckpt["normalization"])
    net = model_mod.UNet(in_channels=1, base_channels=int(ckpt["base_channels"]))
    net.load_state_dict(ckpt["model"])
    net.eval()

    with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as tmp:
        tmp.write(tiff_bytes)
        tmp_path = Path(tmp.name)

    try:
        with rasterio.open(tmp_path) as src:
            if src.count != 1:
                raise ValueError(f"Expected single-band SAR GeoTIFF, found {src.count} bands")
            height, width = src.height, src.width
            patch_size = 128
            rows = data_mod.patch_starts(height, patch_size, patch_size)
            cols = data_mod.patch_starts(width, patch_size, patch_size)
            prob_full = np.zeros((height, width), dtype=np.float32)
            valid_full = np.zeros((height, width), dtype=bool)

            with torch.no_grad():
                for row in rows:
                    for col in cols:
                        window = Window(col, row, patch_size, patch_size)
                        img = src.read(1, window=window, boundless=True, fill_value=0).astype(
                            np.float32
                        )
                        valid = src.read_masks(1, window=window, boundless=True) > 0
                        h_avail = min(patch_size, height - row)
                        w_avail = min(patch_size, width - col)
                        inside = np.zeros((patch_size, patch_size), dtype=bool)
                        inside[:h_avail, :w_avail] = True
                        valid &= inside & np.isfinite(img)
                        img[~valid] = stats.offset
                        normed = data_mod.normalize(img, stats)
                        tensor = torch.from_numpy(normed)[None, None, :, :]
                        probs = torch.sigmoid(net(tensor))[0, 0].numpy()
                        prob_full[row : row + h_avail, col : col + w_avail] = probs[
                            :h_avail, :w_avail
                        ]
                        valid_full[row : row + h_avail, col : col + w_avail] = valid[
                            :h_avail, :w_avail
                        ]

            valid_pixels = int(valid_full.sum())
            if valid_pixels == 0:
                raise ValueError("Uploaded GeoTIFF has no valid finite pixels")
            oil_mask = (prob_full >= threshold) & valid_full
            predicted_oil_pixels = int(oil_mask.sum())
            mean_conf = float(prob_full[oil_mask].mean()) if predicted_oil_pixels > 0 else 0.0

            gis_payload: dict[str, Any]
            try:
                t = src.transform
                affine = (float(t.a), float(t.b), float(t.c), float(t.d), float(t.e), float(t.f))
                meta = gis_mod.build_geometadata(
                    str(src.crs) if src.crs else None, affine, width, height
                )
                gis_payload = gis_mod.build_gis_payload(
                    meta, scene_name, binary_mask=oil_mask, valid_mask=valid_full
                )
            except ValueError as gis_err:
                gis_payload = {"georeferenced": False, "error": str(gis_err)}

            mem_profile = {
                "driver": "MEM",
                "height": height,
                "width": width,
                "count": 1,
                "dtype": "float32",
            }
            with rasterio.MemoryFile() as memfile:
                with memfile.open(**mem_profile) as mem:
                    mem.write(prob_full, 1)
                    preview_arr = mem.read(
                        1,
                        out_shape=(preview_height, preview_width),
                        resampling=Resampling.bilinear,
                    )
    finally:
        tmp_path.unlink(missing_ok=True)

    return {
        "mode": "geotiff",
        "checkpoint_name": chosen,
        "normalization": {"offset": stats.offset, "scale": stats.scale},
        "patch_size": 128,
        "tiles_processed": len(rows) * len(cols),
        "predicted_oil_pixels": predicted_oil_pixels,
        "valid_pixels": valid_pixels,
        "predicted_oil_pct": (predicted_oil_pixels / valid_pixels) * 100.0,
        "mean_confidence": mean_conf,
        "preview_width": preview_width,
        "preview_height": preview_height,
        "preview_probabilities": preview_arr.astype(np.float32).ravel().tolist(),
        "gis": gis_payload,
    }


def _run_osd_inference(
    image_bytes: bytes,
    filename: str,
    preview_width: int,
    preview_height: int,
    checkpoint_name: str | None,
    gt_bytes: bytes | None = None,
) -> dict[str, Any]:
    import numpy as np
    import torch
    from PIL import Image

    from src import osd_data, osd_metrics, osd_model, osd_uncertainty

    checkpoints = _available_osd_checkpoints()
    if not checkpoints:
        raise RuntimeError("No trained 5-class OSD checkpoint found in runs/*/best_model.pt")
    chosen = checkpoint_name if checkpoint_name in checkpoints else checkpoints[-1]
    run_dir = RUNS_DIR / chosen
    ckpt = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=True)
    stats = osd_data.OsdNormalizationStats(**ckpt["normalization"])
    temperature = _load_osd_temperature(run_dir)

    net = osd_model.OsdUNet(
        in_channels=int(ckpt["in_channels"]),
        num_classes=int(ckpt["num_classes"]),
        base_channels=int(ckpt["base_channels"]),
    )
    net.load_state_dict(ckpt["model"])
    net.eval()

    suffix = Path(filename).suffix.lower() or ".jpg"
    if suffix not in {".jpg", ".jpeg", ".png"}:
        raise ValueError(f"OSD Image Mode expects .jpg/.jpeg/.png input, got '{filename}'")

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(image_bytes)
        tmp_path = Path(tmp.name)

    try:
        raw_gray = osd_data.load_osd_image(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    height, width = raw_gray.shape
    norm_img = osd_data.normalize_osd_image(raw_gray, stats)
    pad_h = (8 - (height % 8)) % 8
    pad_w = (8 - (width % 8)) % 8
    tensor = torch.from_numpy(norm_img)[None, None, :, :]
    if pad_h or pad_w:
        tensor = torch.nn.functional.pad(tensor, (0, pad_w, 0, pad_h), mode="reflect")

    with torch.no_grad():
        logits = net(tensor)[0, :, :height, :width].cpu().numpy().astype(np.float32)

    probs = osd_uncertainty.softmax_probs(logits, temperature=temperature)
    maps = osd_uncertainty.compute_confidence_and_uncertainty(probs)
    decision = osd_uncertainty.evaluate_scene_review_policy(probs, sample_id=filename)
    uncertain_oil_mask = decision.pop("uncertain_oil_mask")
    decision.pop("uncertain_mask")

    pred_class = maps["pred_class"]
    total_pixels = height * width
    class_breakdown: list[dict[str, Any]] = []
    for cid in range(osd_data.NUM_OSD_CLASSES):
        cnt = int((pred_class == cid).sum())
        cls_probs = maps["confidence"][pred_class == cid]
        class_breakdown.append({
            "class_id": cid,
            "name": osd_data.OSD_CLASS_NAMES[cid],
            "pixels": cnt,
            "pct": round((cnt / total_pixels) * 100.0, 4),
            "mean_confidence": round(float(cls_probs.mean()), 4) if cnt > 0 else None,
        })

    gt_eval: dict[str, Any] | None = None
    if gt_bytes is not None:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as gt_tmp:
            gt_tmp.write(gt_bytes)
            gt_path = Path(gt_tmp.name)
        try:
            gt_mask = osd_data.load_osd_mask(gt_path)
        finally:
            gt_path.unlink(missing_ok=True)
        if gt_mask.shape != (height, width):
            raise ValueError(
                f"Ground-truth mask shape {gt_mask.shape} does not match image {(height, width)}"
            )
        cm = osd_metrics.compute_multiclass_confusion(pred_class, gt_mask)
        gt_eval = {
            "confusion_matrix": cm.tolist(),
            **osd_metrics.confusion_to_multiclass_metrics(cm),
        }

    # Resize maps cleanly to requested preview dimensions for fast browser canvas rendering
    pw = max(1, min(640, preview_width))
    ph = max(1, min(640, preview_height))
    pred_preview = np.asarray(
        Image.fromarray(pred_class.astype(np.uint8)).resize((pw, ph), Image.Resampling.NEAREST)
    )
    conf_preview = np.asarray(
        Image.fromarray((maps["confidence"] * 255.0).clip(0, 255).astype(np.uint8)).resize(
            (pw, ph), Image.Resampling.BILINEAR
        )
    ).astype(np.float32) / 255.0
    entropy_preview = np.asarray(
        Image.fromarray((maps["normalized_entropy"] * 255.0).clip(0, 255).astype(np.uint8)).resize(
            (pw, ph), Image.Resampling.BILINEAR
        )
    ).astype(np.float32) / 255.0
    u_oil_preview = np.asarray(
        Image.fromarray(uncertain_oil_mask.astype(np.uint8)).resize((pw, ph), Image.Resampling.NEAREST)
    )

    return {
        "mode": "osd",
        "georeferenced": False,
        "checkpoint_name": chosen,
        "temperature": temperature,
        "width": width,
        "height": height,
        "total_pixels": total_pixels,
        "mean_confidence": round(float(maps["confidence"].mean()), 4),
        "mean_entropy": round(float(maps["normalized_entropy"].mean()), 4),
        "class_breakdown": class_breakdown,
        "review_decision": decision,
        "ground_truth_metrics": gt_eval,
        "preview_width": pw,
        "preview_height": ph,
        "preview_classes": pred_preview.astype(np.uint8).ravel().tolist(),
        "preview_confidence": np.round(conf_preview.ravel(), 3).tolist(),
        "preview_entropy": np.round(entropy_preview.ravel(), 3).tolist(),
        "preview_uncertain_oil": u_oil_preview.astype(np.uint8).ravel().tolist(),
    }


class VedhKaiHandler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        route = parsed.path

        if route == "/api/status":
            checkpoints = _available_checkpoints()
            osd_checkpoints = _available_osd_checkpoints()
            active_osd = osd_checkpoints[-1] if osd_checkpoints else None
            self._send_json(
                HTTPStatus.OK,
                {
                    "connected": True,
                    "checkpointAvailable": bool(checkpoints),
                    "checkpoints": checkpoints,
                    "activeCheckpoint": checkpoints[-1] if checkpoints else None,
                    "osdCheckpointAvailable": bool(osd_checkpoints),
                    "osdCheckpoints": osd_checkpoints,
                    "activeOsdCheckpoint": active_osd,
                    "osdCalibrationTemp": _load_osd_temperature(RUNS_DIR / active_osd)
                    if active_osd
                    else None,
                    "torchAvailable": _has_module("torch"),
                    "rasterioAvailable": _has_module("rasterio"),
                    "pillowAvailable": _has_module("PIL"),
                },
            )
            return

        if route == "/api/runs":
            self._send_json(HTTPStatus.OK, {"runs": _collect_runs()})
            return

        if route == "/api/osd/summary":
            self._send_json(HTTPStatus.OK, _collect_osd_summary())
            return

        if route == "/api/osd/sample":
            qs = parse_qs(parsed.query)
            name = (qs.get("name") or [""])[0]
            kind = (qs.get("kind") or ["image"])[0]
            if not name or "/" in name or "\\" in name or ".." in name:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid sample name"})
                return
            if kind == "mask":
                stem = Path(name).stem
                target = (OSD_RAW_DIR / "test" / "labels_1D" / f"{stem}.png").resolve()
                ctype = "image/png"
            else:
                target = (OSD_RAW_DIR / "test" / "images" / name).resolve()
                ctype = "image/jpeg"
            if not target.is_relative_to(OSD_RAW_DIR.resolve()) or not target.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "OSD sample not found"})
                return
            data = target.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if WEB_DIST.exists():
            rel = route.lstrip("/") or "index.html"
            candidate = (WEB_DIST / rel).resolve()
            if not candidate.is_relative_to(WEB_DIST.resolve()) or not candidate.is_file():
                candidate = WEB_DIST / "index.html"
            content = candidate.read_bytes()
            ext = candidate.suffix.lower()
            explicit_types = {
                ".html": "text/html; charset=utf-8",
                ".js": "application/javascript; charset=utf-8",
                ".mjs": "application/javascript; charset=utf-8",
                ".css": "text/css; charset=utf-8",
                ".json": "application/json; charset=utf-8",
                ".svg": "image/svg+xml",
            }
            ctype = explicit_types.get(ext) or mimetypes.guess_type(str(candidate))[0]
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype or "application/octet-stream")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
            return

        self._send_json(
            HTTPStatus.NOT_FOUND,
            {"error": "Build web/dist with `npm run build` or run Vite dev server in web/."},
        )

    def do_POST(self) -> None:
        if self.path not in {"/api/predict", "/api/predict/osd"}:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown endpoint"})
            return

        content_length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(content_length)
        content_type = self.headers.get("Content-Type", "")
        parts = _parse_multipart(content_type, body)
        if "image" not in parts:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing `image` file upload"})
            return

        mode = parts.get("mode", (None, b""))[1].decode().strip().lower()
        if self.path == "/api/predict/osd" or mode == "osd":
            if not (_has_module("torch") and _has_module("PIL")):
                self._send_json(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    {"error": "torch and Pillow are required on the server for OSD inference."},
                )
                return
            filename, image_bytes = parts["image"]
            gt_bytes = parts["gt_mask"][1] if "gt_mask" in parts else None
            preview_w = int(parts.get("preview_width", (None, b"500"))[1].decode() or "500")
            preview_h = int(parts.get("preview_height", (None, b"260"))[1].decode() or "260")
            ckpt_raw = parts.get("checkpoint", (None, b""))[1].decode().strip()
            try:
                result = _run_osd_inference(
                    image_bytes,
                    filename or "osd_sample.jpg",
                    preview_w,
                    preview_h,
                    ckpt_raw or None,
                    gt_bytes=gt_bytes,
                )
            except Exception as exc:  # noqa: BLE001
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.OK, result)
            return

        if not (_has_module("torch") and _has_module("rasterio")):
            self._send_json(
                HTTPStatus.SERVICE_UNAVAILABLE,
                {"error": "torch and rasterio are required on the server for GeoTIFF U-Net inference."},
            )
            return

        scene_filename, image_bytes = parts["image"]
        threshold = float(parts.get("threshold", (None, b"0.5"))[1].decode() or "0.5")
        preview_w = int(parts.get("preview_width", (None, b"256"))[1].decode() or "256")
        preview_h = int(parts.get("preview_height", (None, b"256"))[1].decode() or "256")
        ckpt_raw = parts.get("checkpoint", (None, b""))[1].decode().strip()

        try:
            result = _run_unet_inference(
                image_bytes,
                threshold,
                preview_w,
                preview_h,
                ckpt_raw or None,
                scene_name=scene_filename or "uploaded_scene.tif",
            )
        except Exception as exc:  # noqa: BLE001
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        self._send_json(HTTPStatus.OK, result)


def main() -> None:
    parser = argparse.ArgumentParser(description="VedhKai dual-mode UI & PyTorch inference bridge")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), VedhKaiHandler)
    print(f"VedhKai server listening on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
