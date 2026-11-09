from __future__ import annotations

import argparse
import importlib
import importlib.util
import inspect
import json
import logging
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import numpy as np
from PIL import Image

from utils import first_param_point, load_yaml_config


LOGGER = logging.getLogger("pie_bench")

# model root + expected component subdirectories
COMPONENT_SUBDIRS: Dict[str, str] = {
    "unet_path": "unet",
    "scheduler_path": "scheduler",
    "text_encoder_path": "text_encoder",
    "tokenizer_path": "tokenizer",
    "vae_path": "vae",
}
DEFAULT_MODEL_ROOT = "/sd-turbo"
DEFAULT_COMPONENT_PATHS: Dict[str, str] = {
    key: str(Path(DEFAULT_MODEL_ROOT) / subdir) for key, subdir in COMPONENT_SUBDIRS.items()
}

DEFAULT_EDIT_CONFIG = {
    "noise_samples": 1,
    "n_steps": 1,
    "t_start": 0.90,
    "t_end": 0.30,
    "t_delta": 0.15,
    "step_scale": 1.0,
    "cleanup": True,
}

DEFAULT_SEED = 42
# DEFAULT_SEED = 123
# DEFAULT_SEED = 3407
DEFAULT_PRECISION = "fp32"

DEFAULT_PIE_ROOT = Path(__file__).resolve().parent / "pie_bench"
DEFAULT_MAPPING_FILE = "mapping_file.json"
DEFAULT_IMAGE_SUBDIR = "annotation_images"
DEFAULT_METHOD_NAME = "ChordEdit"
DEFAULT_PIPELINE_NAME = "chord"


@dataclass(frozen=True)
class PieRecord:
    sample_id: str
    image_path: Path
    relative_path: Path
    editing_type_id: str
    original_prompt: str
    edited_prompt: str
    full_original_prompt: str
    full_edited_prompt: str
    edit_instruction: str
    mask: Any
    pairs: Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ChordEdit on PIE-Bench data and export PIE-format results.")
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config describing edit params.")
    parser.add_argument(
        "--model-root",
        type=str,
        default=DEFAULT_MODEL_ROOT,
        help="Root folder containing unet/scheduler/text_encoder/tokenizer/vae subfolders.",
    )
    parser.add_argument("--device", type=str, default=None, help="Torch device override, e.g. cuda:0 or cpu.")
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default=None, help="Computation precision.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed overriding the config file.")
    parser.add_argument("--noise-samples", type=int, default=None, help="Number of MC noise samples.")
    parser.add_argument("--antithetic-noise", action="store_true", default=None)
    parser.add_argument(
        "--spatial-frequency-mode",
        choices=["none", "low_frequency", "high_frequency"],
        default=None,
    )
    parser.add_argument("--gt-mask-oracle-alpha-non", type=float, default=None)
    parser.add_argument("--n-steps", type=int, default=None, help="Number of Chord iterations.")
    parser.add_argument("--t-start", type=float, default=None, help="Edit timestep start.")
    parser.add_argument("--t-end", type=float, default=None, help="Edit timestep end.")
    parser.add_argument("--t-delta", type=float, default=None, help="Edit timestep delta.")
    parser.add_argument("--step-scale", type=float, default=None, help="Edit update magnitude.")
    parser.add_argument(
        "--ours-theta-deg",
        type=float,
        default=None,
        help="Absolute angle (degrees) for the energy-preserving ours/theta-sweep editing field.",
    )
    parser.add_argument("--lambda-r", type=float, default=None, help="Cleanup reconstruction coefficient.")
    parser.add_argument("--lambda-p", type=float, default=None, help="Cleanup prompt coefficient.")
    parser.add_argument("--fixed-alpha", type=float, default=None, help="Override cleanup alpha_t with a fixed scalar.")
    parser.add_argument("--fixed-sigma", type=float, default=None, help="Override cleanup sigma_t with a fixed scalar.")
    parser.add_argument("--t-low", type=float, default=None, help="Low-noise cleanup state for stateasync routing.")
    parser.add_argument("--t-high", type=float, default=None, help="High-noise cleanup state for stateasync routing.")
    parser.add_argument("--mix-lambda", type=float, default=None, help="Global low/high state mixing weight for ablations.")
    parser.add_argument("--pred-mask-root", type=str, default=None, help="Root directory of predicted PNG masks.")
    parser.add_argument("--wp-t-values", type=str, default=None, help="Comma/space-separated timesteps for internal W(p) consensus.")
    parser.add_argument("--wp-quantile", type=float, default=None, help="Cross-t quantile for internal W(p) consensus.")
    parser.add_argument("--wp-clip-low", type=float, default=None, help="Low percentile for per-t W(p) robust normalization.")
    parser.add_argument("--wp-clip-high", type=float, default=None, help="High percentile for per-t W(p) robust normalization.")
    parser.add_argument("--wp-lambda", type=float, default=None, help="Injection strength multiplier for internal W(p) routing.")
    parser.add_argument("--wp-gamma", type=float, default=None, help="Support expansion exponent for internal W(p) routing.")
    parser.add_argument("--ecommon-t-values", type=str, default=None, help="Comma/space-separated timesteps for E-common selector.")
    parser.add_argument("--ecommon-clip-low", type=float, default=None, help="Low percentile for E-common normalization.")
    parser.add_argument("--ecommon-clip-high", type=float, default=None, help="High percentile for E-common normalization.")
    parser.add_argument("--ecommon-scale", type=float, default=None, help="Global scale applied to E-common routing weight.")
    parser.add_argument("--ecommon-soft-tau", type=float, default=None, help="Threshold for sigmoid E-common gate.")
    parser.add_argument("--ecommon-soft-temperature", type=float, default=None, help="Temperature for sigmoid E-common gate.")
    parser.add_argument("--cleanup", action="store_true", help="Force cleanup on.")
    parser.add_argument("--no-cleanup", action="store_true", help="Force cleanup off.")
    parser.add_argument(
        "--center-crop",
        dest="center_crop",
        action="store_true",
        default=True,
        help="Center-crop before resize for VAE preprocessing (default).",
    )
    parser.add_argument(
        "--no-center-crop",
        dest="center_crop",
        action="store_false",
        help="Disable center crop before resizing.",
    )
    parser.add_argument(
        "--use-attention-mask",
        action="store_true",
        help="Pass attention masks to the text encoder (defaults off to mirror chord/src).",
    )
    parser.add_argument(
        "--safety-checker",
        dest="use_safety_checker",
        action="store_true",
        help="Enable StableDiffusion safety checker before exporting images.",
    )
    parser.add_argument(
        "--no-safety-checker",
        dest="use_safety_checker",
        action="store_false",
        default=False,
        help="Disable safety checker (default).",
    )
    parser.add_argument("--image-size", type=int, default=512, help="Resolution used when feeding the VAE.")
    parser.add_argument("--max-samples", type=int, default=None, help="Only process the first N records.")
    parser.add_argument(
        "--sample-ids",
        type=str,
        default=None,
        help="Comma-separated sample IDs to process instead of the full mapping.",
    )

    parser.add_argument("--pie-root", type=str, default=None, help="Root directory of PIE-Bench data.")
    parser.add_argument(
        "--mapping-file",
        type=str,
        default=DEFAULT_MAPPING_FILE,
        help="Mapping file path relative to --pie-root.",
    )
    parser.add_argument(
        "--image-subdir",
        type=str,
        default=DEFAULT_IMAGE_SUBDIR,
        help="Subdirectory (inside --pie-root) containing the original PIE annotation images.",
    )
    parser.add_argument(
        "--export-root",
        type=str,
        default=None,
        help="Directory that follows PIE-Bench layout (data/... + output/...). Defaults to --pie-root.",
    )
    parser.add_argument(
        "--method-name",
        type=str,
        default=DEFAULT_METHOD_NAME,
        help="Name used under export_root/output/<method_name>/annotation_images.",
    )
    parser.add_argument(
        "--pipeline-name",
        type=str,
        default=DEFAULT_PIPELINE_NAME,
        help="Pipeline module suffix in pipeline_<name>.py, e.g. chord/base/ours.",
    )
    parser.add_argument(
        "--lora-state-path",
        type=str,
        default=None,
        help="Optional LoRA checkpoint path passed to pipelines that support it.",
    )
    parser.add_argument(
        "--output-subdir",
        type=str,
        default=DEFAULT_IMAGE_SUBDIR,
        help="Subdirectory inside output/<method_name>/ for generated images.",
    )
    parser.add_argument(
        "--source-subdir",
        type=str,
        default=DEFAULT_IMAGE_SUBDIR,
        help="Subdirectory inside data/ where original images are copied when --copy-source is set.",
    )
    parser.add_argument("--copy-source", action="store_true", help="Copy the source PIE images into export_root/data.")
    parser.add_argument(
        "--mapping-dest",
        type=str,
        default="data/mapping_file.json",
        help="Relative path (from export_root) to write the mapping file.",
    )
    parser.add_argument(
        "--no-sync-mapping",
        action="store_true",
        help="Skip copying the PIE mapping file into export_root.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing predictions when present.")
    parser.add_argument(
        "--log-every",
        type=int,
        default=25,
        help="Progress logging interval in number of saved samples (0 disables incremental logs).",
    )
    parser.add_argument(
        "--efficiency-file",
        type=str,
        default=None,
        help="Write inference runtime and peak CUDA memory statistics to this JSON file.",
    )
    parser.add_argument(
        "--t-early",
        type=float,
        default=None,
        help="Temporal-decouple early timestep for compatible pipelines.",
    )
    parser.add_argument(
        "--t-late",
        type=float,
        default=None,
        help="Temporal-decouple late timestep for compatible pipelines.",
    )
    parser.add_argument(
        "--refine-steps",
        type=int,
        default=None,
        help="Temporal-decouple latent refinement steps.",
    )
    parser.add_argument(
        "--lambda-structure",
        type=float,
        default=None,
        help="Temporal-decouple structure-loss weight.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Temporal-decouple latent Adam learning rate.",
    )
    parser.add_argument(
        "--clip-model-path",
        type=str,
        default=None,
        help="Local CLIP model path for compatible refinement pipelines.",
    )
    parser.add_argument("--dde-t-sem", type=float, default=None, help="DDE semantic timestep.")
    parser.add_argument("--dde-t-str", type=float, default=None, help="DDE structure timestep.")
    parser.add_argument("--dde-alpha", type=float, default=None, help="DDE pure semantic coefficient.")
    parser.add_argument("--dde-beta", type=float, default=None, help="DDE structure coefficient.")
    parser.add_argument("--dde-k", type=int, default=None, help="DDE number of structure noise samples.")
    parser.add_argument(
        "--dde-no-normalize-pure",
        action="store_true",
        help="Disable DDE norm matching after projection.",
    )
    parser.add_argument("--field-mode", type=str, default=None, help="Field attribution output mode.")
    parser.add_argument("--field-k", type=int, default=None, help="Field attribution noise count.")
    parser.add_argument("--field-t-main", type=float, default=None, help="Field attribution main timestep.")
    parser.add_argument("--field-delta-main", type=float, default=None, help="Field attribution main delta.")
    parser.add_argument("--field-t-alt", type=float, default=None, help="Field attribution alternate timestep.")
    parser.add_argument("--field-delta-alt", type=float, default=None, help="Field attribution alternate delta.")
    parser.add_argument("--field-target-norm-n1", type=float, default=None)
    parser.add_argument("--field-target-norm-n8", type=float, default=None)
    parser.add_argument(
        "--sfi-mode",
        choices=["none", "k_only", "k_v", "k_only_gated", "k_only_crossdiff_gated"],
        default=None,
    )
    parser.add_argument("--sfi-eta", type=float, default=None)
    parser.add_argument(
        "--sfi-layer-group",
        choices=["all_self_attn", "low_res_self_attn", "high_res_self_attn"],
        default=None,
        help="Self-attention layer group for source feature injection.",
    )
    parser.add_argument(
        "--sfi-branch",
        choices=["current_branch", "previous_branch", "both_branches"],
        default=None,
        help="ChordEdit timestep branch for source feature injection.",
    )
    parser.add_argument("--sfi-gate-quantile", type=float, default=None)
    parser.add_argument(
        "--source-concept-diagnostic",
        action="store_true",
        default=None,
        help="Compute and dump score-space source concept coefficient without changing the edit.",
    )
    parser.add_argument("--magnitude-redistribution-mode", choices=["none", "q75"], default=None)
    parser.add_argument("--magnitude-redistribution-gamma-high", type=float, default=None)
    parser.add_argument("--magnitude-redistribution-gamma-low", type=float, default=None)
    parser.add_argument("--prediction-stat-rescale", action="store_true", default=None)
    parser.add_argument("--apg-projection", action="store_true", default=None)
    parser.add_argument("--value-feature-diagnostic", action="store_true", default=None)
    parser.add_argument("--temporal-edit-residual-beta", type=float, default=None)
    return parser.parse_args()


def load_pipeline_class(pipeline_name: str):
    normalized = (pipeline_name or "").strip().lower()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", normalized):
        raise ValueError(f"Invalid pipeline name '{pipeline_name}'. Use only letters, digits, hyphens, and underscores.")

    module_name = f"pipeline_{normalized}"
    if "-" in normalized:
        module_path = Path(__file__).resolve().parent / f"{module_name}.py"
        if not module_path.exists():
            raise ImportError(f"Failed to import {module_name}. Expected file: {module_name}.py")
        spec_name = module_name.replace("-", "_")
        spec = importlib.util.spec_from_file_location(spec_name, module_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Failed to create import spec for {module_name} from {module_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    else:
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            raise ImportError(f"Failed to import {module_name}. Expected file: {module_name}.py") from exc

    pipeline_class = getattr(module, "ChordEditPipeline", None)
    if pipeline_class is None:
        raise AttributeError(f"{module_name}.py does not define ChordEditPipeline.")
    return pipeline_class


def dtype_from_precision(value: Optional[str]) -> torch.dtype:
    precision = (value or DEFAULT_PRECISION).lower()
    mapping = {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }
    if precision not in mapping:
        raise ValueError(f"Unsupported precision '{value}'. Choose from {list(mapping)}.")
    return mapping[precision]


def expand_component_paths(path_map: Dict[str, Optional[str]]) -> Dict[str, str]:
    expanded: Dict[str, str] = {}
    for key in COMPONENT_SUBDIRS:
        value = path_map.get(key)
        fallback = DEFAULT_COMPONENT_PATHS.get(key)
        final_value = value if value is not None else fallback
        if final_value is None:
            raise ValueError(f"Missing required path for '{key}'. Provide via config or CLI.")
        expanded[key] = str(Path(final_value).expanduser().resolve())
    return expanded


def paths_from_model_root(model_root: str | Path) -> Dict[str, str]:
    root = Path(model_root).expanduser().resolve()
    return {key: str((root / subdir).resolve()) for key, subdir in COMPONENT_SUBDIRS.items()}


def load_pipeline_config(path: Optional[str]) -> tuple[Dict[str, Any], int, Optional[str]]:
    if path is None:
        return (dict(DEFAULT_EDIT_CONFIG), DEFAULT_SEED, DEFAULT_PRECISION)

    cfg = load_yaml_config(path)
    editor_cfg = cfg.get("editor", {})
    seed_value = editor_cfg.get("seed")
    if seed_value is None:
        seed_list = editor_cfg.get("seed_list")
        if isinstance(seed_list, (list, tuple)) and seed_list:
            seed_value = seed_list[0]
        elif seed_list is not None:
            seed_value = seed_list
    seed_value = int(seed_value) if seed_value is not None else DEFAULT_SEED
    precision = editor_cfg.get("precision", DEFAULT_PRECISION)

    params_grid = editor_cfg.get("params_grid", {})
    edit_config = first_param_point(params_grid) if params_grid else dict(DEFAULT_EDIT_CONFIG)

    return edit_config, seed_value, precision


def apply_cli_overrides(args: argparse.Namespace, edit_config: Dict[str, Any], seed: Optional[int]) -> tuple[Dict[str, Any], int]:
    overrides = {
        "noise_samples": args.noise_samples,
        "antithetic_noise": args.antithetic_noise,
        "spatial_frequency_mode": args.spatial_frequency_mode,
        "gt_mask_oracle_alpha_non": args.gt_mask_oracle_alpha_non,
        "n_steps": args.n_steps,
        "t_start": args.t_start,
        "t_end": args.t_end,
        "t_delta": args.t_delta,
        "step_scale": args.step_scale,
        "ours_theta_deg": args.ours_theta_deg,
        "lambda_r": args.lambda_r,
        "lambda_p": args.lambda_p,
        "fixed_alpha": args.fixed_alpha,
        "fixed_sigma": args.fixed_sigma,
        "t_low": args.t_low,
        "t_high": args.t_high,
        "pred_mask_root": args.pred_mask_root,
        "wp_t_values": args.wp_t_values,
        "wp_quantile": args.wp_quantile,
        "wp_clip_low": args.wp_clip_low,
        "wp_clip_high": args.wp_clip_high,
        "wp_lambda": args.wp_lambda,
        "wp_gamma": args.wp_gamma,
        "ecommon_t_values": args.ecommon_t_values,
        "ecommon_clip_low": args.ecommon_clip_low,
        "ecommon_clip_high": args.ecommon_clip_high,
        "ecommon_scale": args.ecommon_scale,
        "ecommon_soft_tau": args.ecommon_soft_tau,
        "ecommon_soft_temperature": args.ecommon_soft_temperature,
        "t_early": args.t_early,
        "t_late": args.t_late,
        "refine_steps": args.refine_steps,
        "lambda_structure": args.lambda_structure,
        "lr": args.lr,
        "temporal_clip_model": args.clip_model_path,
        "dde_t_sem": args.dde_t_sem,
        "dde_t_str": args.dde_t_str,
        "dde_alpha": args.dde_alpha,
        "dde_beta": args.dde_beta,
        "dde_k": args.dde_k,
        "field_mode": args.field_mode,
        "field_k": args.field_k,
        "field_t_main": args.field_t_main,
        "field_delta_main": args.field_delta_main,
        "field_t_alt": args.field_t_alt,
        "field_delta_alt": args.field_delta_alt,
        "field_target_norm_n1": args.field_target_norm_n1,
        "field_target_norm_n8": args.field_target_norm_n8,
        "source_feature_injection_mode": args.sfi_mode,
        "source_feature_injection_eta": args.sfi_eta,
        "source_feature_injection_layer_group": args.sfi_layer_group,
        "source_feature_injection_branch": args.sfi_branch,
        "source_feature_injection_gate_quantile": args.sfi_gate_quantile,
        "source_concept_diagnostic": args.source_concept_diagnostic,
        "magnitude_redistribution_mode": args.magnitude_redistribution_mode,
        "magnitude_redistribution_gamma_high": args.magnitude_redistribution_gamma_high,
        "magnitude_redistribution_gamma_low": args.magnitude_redistribution_gamma_low,
        "prediction_stat_rescale": args.prediction_stat_rescale,
        "apg_projection": args.apg_projection,
        "value_feature_diagnostic": args.value_feature_diagnostic,
        "temporal_edit_residual_beta": args.temporal_edit_residual_beta,
    }
    for key, value in overrides.items():
        if value is not None:
            edit_config[key] = value

    if args.cleanup:
        edit_config["cleanup"] = True
    elif args.no_cleanup:
        edit_config["cleanup"] = False
    if args.dde_no_normalize_pure:
        edit_config["dde_normalize_pure"] = False

    cli_seed = args.seed
    seed_value = seed if cli_seed is None else cli_seed
    if seed_value is None:
        seed_value = DEFAULT_SEED
    return edit_config, int(seed_value)


def resolve_path(base: Path, maybe_relative: str | Path) -> Path:
    candidate = Path(maybe_relative)
    if candidate.is_absolute():
        return candidate.expanduser().resolve()
    return (base / candidate).expanduser().resolve()


def load_pie_records(
    root: Path,
    mapping_path: Path,
    image_subdir: str,
    max_records: Optional[int] = None,
) -> List[PieRecord]:
    if not mapping_path.exists():
        raise FileNotFoundError(f"PIE mapping file not found: {mapping_path}")

    with mapping_path.open("r", encoding="utf-8") as handle:
        mapping = json.load(handle)

    if not isinstance(mapping, dict):
        raise ValueError(f"Expected mapping JSON to be a dict, got {type(mapping).__name__}")

    img_root = (root / image_subdir).expanduser().resolve()
    if not img_root.exists():
        raise FileNotFoundError(f"PIE image directory does not exist: {img_root}")

    records: List[PieRecord] = []
    for sample_id in sorted(mapping.keys()):
        meta = mapping[sample_id]
        rel_value = meta.get("image_path")
        if rel_value is None:
            LOGGER.warning("Sample %s is missing 'image_path'; skipping.", sample_id)
            continue
        rel_path = Path(rel_value)
        # ``img_root`` has already been resolved once above.  Resolving every
        # one of the 700 image paths again is semantically redundant and can
        # be extremely slow on network-mounted PIE data directories.
        abs_path = img_root / rel_path
        # Defer missing-file handling to the guarded image-open operation in
        # the export loop.  This avoids a second network-filesystem stat for
        # every PIE sample while preserving the same skip-on-read-error
        # behavior.

        full_original_prompt = meta.get("original_prompt") or meta.get("source_prompt") or ""
        full_edited_prompt = meta.get("editing_prompt") or meta.get("edited_prompt") or meta.get("target_prompt") or ""
        pair_list = meta.get("pairs") if isinstance(meta, dict) else None
        if isinstance(pair_list, list) and pair_list:
            source_parts = [str(item.get("source_pair", "")).strip() for item in pair_list if str(item.get("source_pair", "")).strip()]
            target_parts = [str(item.get("target_pair", "")).strip() for item in pair_list if str(item.get("target_pair", "")).strip()]
            original_prompt = " ".join(source_parts) if source_parts else full_original_prompt
            edited_prompt = " ".join(target_parts) if target_parts else full_edited_prompt
        else:
            original_prompt = full_original_prompt
            edited_prompt = full_edited_prompt
        edit_instruction = meta.get("editing_instruction") or meta.get("edit_prompt") or edited_prompt
        editing_type_id = str(meta.get("editing_type_id", ""))
        mask = meta.get("mask")

        records.append(
            PieRecord(
                sample_id=sample_id,
                image_path=abs_path,
                relative_path=rel_path,
                editing_type_id=editing_type_id,
                original_prompt=original_prompt,
                edited_prompt=edited_prompt,
                full_original_prompt=full_original_prompt,
                full_edited_prompt=full_edited_prompt,
                edit_instruction=edit_instruction,
                mask=mask,
                pairs=pair_list,
            )
        )
        if max_records is not None and len(records) >= max_records:
            break

    if not records:
        raise FileNotFoundError(f"No valid PIE records found in {mapping_path}.")
    return records


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def copy_file(src: Path, dst: Path, *, overwrite: bool) -> None:
    ensure_dir(dst.parent)
    if overwrite or not dst.exists():
        shutil.copy2(src, dst)


def sync_mapping_file(
    mapping_path: Path,
    export_root: Path,
    dest_relative: str,
    *,
    overwrite: bool,
    selected_sample_ids: Optional[Sequence[str]] = None,
) -> None:
    dest_path = resolve_path(export_root, dest_relative)
    ensure_dir(dest_path.parent)
    if not overwrite and dest_path.exists():
        return

    if not selected_sample_ids:
        shutil.copy2(mapping_path, dest_path)
        return

    with mapping_path.open("r", encoding="utf-8") as handle:
        full_mapping = json.load(handle)
    selected_set = set(selected_sample_ids)
    subset_mapping = {key: value for key, value in full_mapping.items() if key in selected_set}
    with dest_path.open("w", encoding="utf-8") as handle:
        json.dump(subset_mapping, handle, indent=2, ensure_ascii=False)


def save_prediction(image: Image.Image, destination: Path, *, overwrite: bool) -> None:
    ensure_dir(destination.parent)
    if overwrite or not destination.exists():
        image.save(destination)


def load_pred_mask(pred_mask_root: Optional[str], relative_path: Path) -> Optional[torch.Tensor]:
    if not pred_mask_root:
        return None
    mask_path = Path(pred_mask_root).expanduser().resolve() / relative_path.with_suffix(".png")
    if not mask_path.exists():
        # Some datasets store images under an ``images/`` prefix but keep
        # masks flat, e.g. images/000000.png -> masks/000000.png.
        mask_path = Path(pred_mask_root).expanduser().resolve() / relative_path.name
    if not mask_path.exists():
        LOGGER.warning("Predicted mask not found for %s: %s", relative_path, mask_path)
        return None
    with Image.open(mask_path) as mask_image:
        mask = np.asarray(mask_image.convert("L"), dtype=np.float32) / 255.0
    return torch.from_numpy((mask > 0.5).astype(np.float32))[None, None]



def main() -> None:
    args = parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    edit_config, seed, precision = load_pipeline_config(args.config)
    edit_config, seed = apply_cli_overrides(args, edit_config, seed)
    component_paths = expand_component_paths(paths_from_model_root(args.model_root))

    precision_choice_raw = args.precision or precision or DEFAULT_PRECISION
    precision_choice = precision_choice_raw.lower()
    if precision_choice != "fp32":
        LOGGER.warning(
            "Precision '%s' requested, but PIE export forces fp32 for numerical stability.",
            precision_choice_raw,
        )
        precision_choice = "fp32"
    torch_dtype = dtype_from_precision(precision_choice)
    compute_dtype = torch.float32

    pie_root = Path(args.pie_root).expanduser().resolve() if args.pie_root else DEFAULT_PIE_ROOT
    export_root = Path(args.export_root).expanduser().resolve() if args.export_root else pie_root
    mapping_path = resolve_path(pie_root, args.mapping_file)
    ensure_dir(export_root)
    (export_root / "run_config.json").write_text(
        json.dumps(
            {
                "pipeline_name": args.pipeline_name,
                "method_name": args.method_name,
                "seed": seed,
                "edit_config": edit_config,
                "max_samples": args.max_samples,
                "model_root": str(Path(args.model_root).expanduser().resolve()),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    records = load_pie_records(
        pie_root, mapping_path, args.image_subdir, max_records=args.max_samples,
    )
    if args.sample_ids:
        wanted = {item.strip() for item in args.sample_ids.split(",") if item.strip()}
        records = [record for record in records if record.sample_id in wanted]

    if not records:
        LOGGER.error("No PIE records to process. Check dataset paths.")
        return

    LOGGER.info(
        "Loaded %d PIE samples from %s (mapping=%s)",
        len(records),
        pie_root,
        mapping_path,
    )
    LOGGER.info("Seed %s | Edit config %s | Pipeline %s", seed, edit_config, args.pipeline_name)

    pipeline_class = load_pipeline_class(args.pipeline_name)

    pipeline_kwargs = {
        "component_paths": component_paths,
        "default_edit_config": edit_config,
        "device": args.device,
        "torch_dtype": torch_dtype,
        "image_size": args.image_size,
        "use_center_crop": args.center_crop,
        "compute_dtype": compute_dtype,
        "use_attention_mask": args.use_attention_mask,
        "use_safety_checker": args.use_safety_checker,
    }
    signature = inspect.signature(pipeline_class.from_local_weights)
    if "lora_state_path" in signature.parameters and args.lora_state_path is not None:
        pipeline_kwargs["lora_state_path"] = args.lora_state_path

    pipeline = pipeline_class.from_local_weights(**pipeline_kwargs)
    efficiency_start = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    output_dir = export_root / "output" / args.method_name / args.output_subdir
    source_dir = export_root / "data" / args.source_subdir
    ensure_dir(output_dir)
    if args.copy_source:
        ensure_dir(source_dir)

    if not args.no_sync_mapping:
        sync_mapping_file(
            mapping_path,
            export_root,
            args.mapping_dest,
            overwrite=args.overwrite,
            selected_sample_ids=[record.sample_id for record in records],
        )
        LOGGER.info("Synchronized mapping file to %s", resolve_path(export_root, args.mapping_dest))

    processed = 0
    skipped = 0

    for idx, record in enumerate(records, start=1):
        rel_output_path = output_dir / record.relative_path
        if rel_output_path.exists() and not args.overwrite:
            skipped += 1
            continue

        try:
            with Image.open(record.image_path) as img:
                source_image = img.convert("RGB")
        except Exception as exc:  # pragma: no cover - defensive
            LOGGER.error("Failed to read %s: %s", record.image_path, exc)
            skipped += 1
            continue

        try:
            if hasattr(pipeline, "set_sample_context"):
                pred_mask = load_pred_mask(args.pred_mask_root, record.relative_path)
                try:
                    pipeline.set_sample_context(
                        mask=record.mask,
                        pred_mask=pred_mask,
                        sample_id=record.sample_id,
                        image_path=record.image_path,
                        relative_path=record.relative_path,
                        editing_type_id=record.editing_type_id,
                        full_source_prompt=record.full_original_prompt,
                        full_target_prompt=record.full_edited_prompt,
                        pairs=record.pairs,
                        component_dump_root=export_root / "components",
                        export_root=export_root,
                        method_name=args.method_name,
                        step_tag="step0",
                    )
                except TypeError:
                    pipeline.set_sample_context(mask=record.mask)
            result = pipeline(
                image=source_image,
                source_prompt=record.original_prompt,
                target_prompt=record.edited_prompt,
                seed=seed,
                output_type="pil",
            )
        except Exception as exc:  # pragma: no cover - runtime safety
            LOGGER.exception("Pipeline failed on %s: %s", record.sample_id, exc)
            skipped += 1
            continue

        images = result.images
        if isinstance(images, list) and images:
            generated = images[0]
        elif torch.is_tensor(images):
            # Fall back to tensor output if requested differently.
            generated = pipeline._tensor_to_pil(images)[0]  # type: ignore[attr-defined]
        else:
            LOGGER.warning("No images returned for sample %s; skipping.", record.sample_id)
            skipped += 1
            continue

        save_prediction(generated, rel_output_path, overwrite=args.overwrite)

        if args.copy_source:
            target_source_path = source_dir / record.relative_path
            copy_file(record.image_path, target_source_path, overwrite=args.overwrite)

        processed += 1
        if args.log_every and processed % args.log_every == 0:
            LOGGER.info("Saved %d/%d samples (skipped=%d)", processed, len(records), skipped)

    LOGGER.info(
        "Finished PIE export. Saved %d sample(s), skipped %d (existing/errors). Results: %s",
        processed,
        skipped,
        output_dir,
    )

    if args.efficiency_file:
        efficiency_path = Path(args.efficiency_file).expanduser().resolve()
        efficiency_path.parent.mkdir(parents=True, exist_ok=True)
        runtime_seconds = time.perf_counter() - efficiency_start
        efficiency = {
            "runtime_seconds": runtime_seconds,
            "runtime_minutes": runtime_seconds / 60.0,
            "peak_vram_gib": (
                torch.cuda.max_memory_allocated() / (1024 ** 3)
                if torch.cuda.is_available() else None
            ),
            "processed_samples": processed,
            "skipped_samples": skipped,
            "device": str(args.device or ("cuda" if torch.cuda.is_available() else "cpu")),
        }
        with efficiency_path.open("w", encoding="utf-8") as handle:
            json.dump(efficiency, handle, indent=2)
        LOGGER.info("Efficiency written to %s", efficiency_path)


if __name__ == "__main__":
    main()
