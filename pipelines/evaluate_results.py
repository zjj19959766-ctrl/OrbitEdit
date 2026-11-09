#!/usr/bin/env python3
"""Unified evaluation for already-generated OrbitEdit comparison images.

Metrics:
  * PSNR/MSE: source-vs-output on unedited/background pixels.
  * CLIP Target: masked target-region crop vs target prompt.
  * CLIP Edit: full output image vs target prompt.

This script never runs a generation pipeline and never overwrites generated
images. It only reads images and writes CSV/JSON/TXT summaries.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
# Optional DeepSpeed is incompatible with the base Torch install and is not
# needed for CLIP evaluation.
sys.modules.setdefault("deepspeed", None)
from transformers import AutoTokenizer, CLIPImageProcessor, CLIPModel


DEFAULT_RESULTS = Path(os.environ.get("ORBITEDIT_RESULTS_ROOT", "results"))
DEFAULT_CLIP = Path(os.environ.get("ORBITEDIT_CLIP_PATH", "checkpoints/GYMaster/clip-vit-large-patch14"))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, choices=["PIE-Bench", "MagicBrush", "SNR-Bench"])
    p.add_argument("--methods", nargs="+", required=True, help="Method directory names to evaluate.")
    p.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS)
    p.add_argument("--source-root", type=Path, default=None, help="Optional root containing source images.")
    p.add_argument("--clip-path", type=Path, default=DEFAULT_CLIP)
    p.add_argument("--output", type=Path, default=None, help="Output evaluation directory.")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--max-samples", type=int, default=None)
    return p.parse_args()


def decode_rle(encoded: Any, size: int = 512) -> np.ndarray:
    if encoded is None:
        return np.ones((size, size), dtype=bool)
    if isinstance(encoded, (list, tuple)):
        flat = np.zeros(size * size, dtype=np.uint8)
        for i in range(0, len(encoded) - 1, 2):
            start = max(0, int(encoded[i]))
            length = max(0, int(encoded[i + 1]))
            end = min(flat.size, start + length)
            if start < end:
                flat[start:end] = 1
        return flat.reshape(size, size).astype(bool)
    arr = np.asarray(encoded)
    if arr.ndim == 1 and arr.size == size * size:
        arr = arr.reshape(size, size)
    if arr.ndim != 2:
        raise ValueError(f"Unsupported mask shape: {arr.shape}")
    return arr > 0.5


def resolve_source(dataset_root: Path, relative: Path, source_root: Path | None) -> Path | None:
    candidates: list[Path] = []
    if source_root is not None:
        candidates += [source_root / relative, source_root / relative.name]
    candidates += [
        dataset_root / "annotation_images" / relative,
        dataset_root / "data" / relative,
        dataset_root / relative,
    ]
    for path in candidates:
        if path.is_file():
            return path
    # Last-resort basename search, restricted to the dataset result tree.
    matches = list(dataset_root.rglob(relative.name))
    return matches[0] if matches else None


def resolve_prediction(dataset_root: Path, method: str, relative: Path) -> Path | None:
    candidates = [
        dataset_root / "output" / method / "annotation_images" / relative,
        dataset_root / "output" / method / "annotation_images" / relative.name,
        dataset_root / "Onestep_result" / method / relative,
        dataset_root / "Onestep_result" / method / relative.name,
        dataset_root / method / relative,
        dataset_root / method / relative.name,
    ]
    for path in candidates:
        if path.is_file():
            return path
    matches = [p for p in dataset_root.rglob(relative.name) if method in p.parts]
    return matches[0] if matches else None


def masked_crop(image: Image.Image, mask: np.ndarray) -> Image.Image:
    image = image.convert("RGB")
    mask_img = Image.fromarray((mask.astype(np.uint8) * 255), mode="L")
    if mask_img.size != image.size:
        mask_img = mask_img.resize(image.size, Image.Resampling.NEAREST)
    m = np.asarray(mask_img, dtype=np.float32) / 255.0
    arr = np.asarray(image, dtype=np.float32)
    color = (arr * m[..., None]).sum(axis=(0, 1)) / max(float(m.sum()), 1.0)
    filled = arr * m[..., None] + color[None, None, :] * (1.0 - m[..., None])
    yy, xx = np.where(m > 0.5)
    if len(xx) == 0:
        return image
    pad_x = max(4, int((xx.max() - xx.min() + 1) * 0.12))
    pad_y = max(4, int((yy.max() - yy.min() + 1) * 0.12))
    x0, x1 = max(0, xx.min() - pad_x), min(image.width, xx.max() + 1 + pad_x)
    y0, y1 = max(0, yy.min() - pad_y), min(image.height, yy.max() + 1 + pad_y)
    return Image.fromarray(np.clip(filled[y0:y1, x0:x1], 0, 255).astype(np.uint8))


def background_metrics(source: Image.Image, prediction: Image.Image, mask: np.ndarray) -> tuple[float, float]:
    source = source.convert("RGB").resize(prediction.size, Image.Resampling.BICUBIC)
    a = np.asarray(source, dtype=np.float32) / 255.0
    b = np.asarray(prediction.convert("RGB"), dtype=np.float32) / 255.0
    m = Image.fromarray((mask.astype(np.uint8) * 255), mode="L").resize(prediction.size, Image.Resampling.NEAREST)
    background = np.asarray(m) < 128
    if not background.any():
        return float("nan"), float("nan")
    mse = float(np.mean((a[background] - b[background]) ** 2))
    psnr = float(10.0 * math.log10(1.0 / max(mse, 1e-12)))
    return psnr, mse


class ClipScorer:
    def __init__(self, model_path: Path, device: str):
        self.device = device
        self.model = CLIPModel.from_pretrained(model_path, local_files_only=True).to(device).eval()
        self.processor = CLIPImageProcessor.from_pretrained(model_path, local_files_only=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)

    @torch.no_grad()
    def score(self, image: Image.Image, prompt: str) -> float:
        ib = self.processor(images=image.convert("RGB"), return_tensors="pt")
        tb = self.tokenizer([prompt], return_tensors="pt", padding=True, truncation=True)
        ib = {k: v.to(self.device) for k, v in ib.items()}
        tb = {k: v.to(self.device) for k, v in tb.items()}
        image_feature = F.normalize(self.model.get_image_features(**ib).float(), dim=-1)
        text_feature = F.normalize(self.model.get_text_features(**tb).float(), dim=-1)
        return float((image_feature @ text_feature.T).item() * 100.0)


def mean_std(values: Iterable[float]) -> tuple[float, float]:
    values = [float(x) for x in values if np.isfinite(x)]
    if not values:
        return float("nan"), float("nan")
    return float(np.mean(values)), float(np.std(values))


def fmt_metric(value: float, digits: int = 2) -> str:
    return "nan" if not np.isfinite(value) else f"{value:.{digits}f}"


def metric_row_text(summary: dict[str, Any]) -> str:
    """Return a directly copyable one-row Markdown table."""
    header = "| Method | Samples | PSNR ↑ | MSE ↓ | CLIP Target ↑ | CLIP Edit ↑ |"
    divider = "|---|---:|---:|---:|---:|---:|"
    row = (
        f"| {summary['Method']} | {summary['Samples']} | "
        f"{fmt_metric(summary['PSNR'])} | {fmt_metric(summary['MSE'])} | "
        f"{fmt_metric(summary['CLIP_Target'])} | {fmt_metric(summary['CLIP_Edit'])} |"
    )
    return "\n".join((header, divider, row)) + "\n"


def main() -> None:
    args = parse_args()
    dataset_root = args.results_root / args.dataset
    mapping_path = dataset_root / "data" / "mapping_file.json"
    if not mapping_path.is_file():
        raise FileNotFoundError(mapping_path)
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    records = list(sorted(mapping.items()))
    if args.max_samples is not None:
        records = records[:args.max_samples]
    output_dir = args.output or (dataset_root / "evaluation")
    output_dir.mkdir(parents=True, exist_ok=True)
    scorer = ClipScorer(args.clip_path, args.device)
    per_sample: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []

    for method in args.methods:
        rows = []
        for sample_id, meta in records:
            relative = Path(meta.get("image_path", f"{sample_id}.png"))
            source_path = resolve_source(dataset_root, relative, args.source_root)
            prediction_path = resolve_prediction(dataset_root, method, relative)
            if source_path is None or prediction_path is None:
                continue
            source = Image.open(source_path).convert("RGB")
            prediction = Image.open(prediction_path).convert("RGB")
            mask = decode_rle(meta.get("mask"))
            psnr, mse = background_metrics(source, prediction, mask)
            target_prompt = meta.get("editing_prompt") or meta.get("target_prompt") or meta.get("edited_prompt") or ""
            target_region = masked_crop(prediction, mask)
            clip_target = scorer.score(target_region, target_prompt)
            clip_edit = scorer.score(prediction, target_prompt)
            rows.append({"sample_id": sample_id, "PSNR": psnr, "MSE": mse, "CLIP_Target": clip_target, "CLIP_Edit": clip_edit})

        sample_path = output_dir / f"{method}_per_sample.csv"
        with sample_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["sample_id", "PSNR", "MSE", "CLIP_Target", "CLIP_Edit"])
            writer.writeheader()
            writer.writerows(rows)
        psnr_m, psnr_s = mean_std(r["PSNR"] for r in rows)
        mse_m, mse_s = mean_std(r["MSE"] for r in rows)
        target_m, target_s = mean_std(r["CLIP_Target"] for r in rows)
        edit_m, edit_s = mean_std(r["CLIP_Edit"] for r in rows)
        summary = {"Method": method, "Samples": len(rows), "PSNR": psnr_m, "MSE": mse_m, "CLIP_Target": target_m, "CLIP_Edit": edit_m, "PSNR_std": psnr_s, "MSE_std": mse_s, "CLIP_Target_std": target_s, "CLIP_Edit_std": edit_s}
        summaries.append(summary)
        # One method gets one same-named TXT file.
        (output_dir / f"{method}.txt").write_text(metric_row_text(summary), encoding="utf-8")

    summary_path = output_dir / "summary.csv"
    fields = list(summaries[0].keys()) if summaries else ["Method", "Samples"]
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summaries)
    summary_lines = [
        "| Method | Samples | PSNR ↑ | MSE ↓ | CLIP Target ↑ | CLIP Edit ↑ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    summary_lines.extend(metric_row_text(item).splitlines()[-1] for item in summaries)
    (output_dir / "summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    (output_dir / "summary.json").write_text(json.dumps({"dataset": args.dataset, "metrics": summaries}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
