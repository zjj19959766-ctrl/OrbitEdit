from __future__ import annotations

import logging
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from diffusers import DDPMScheduler, AutoencoderKL, UNet2DConditionModel
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker
from diffusers.utils import BaseOutput
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from transformers import AutoTokenizer, CLIPImageProcessor, CLIPTextModel

DEFAULT_SEED = 42
DEFAULT_COMPUTE_DTYPE = torch.float32
DEFAULT_SAFETY_CHECKER_ID = "CompVis/stable-diffusion-safety-checker"

LOGGER = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pipeline output container
# ---------------------------------------------------------------------------


@dataclass
class ChordEditPipelineOutput(BaseOutput):
    images: List[Image.Image] | torch.Tensor
    latents: torch.Tensor


class _CenterSquareCropTransform:
    """Center-crop the shorter image dimension before resizing."""

    def __call__(self, image: Image.Image) -> Image.Image:
        width, height = image.size
        if width == height:
            return image
        target = min(width, height)
        try:
            resample = Image.Resampling.LANCZOS  # type: ignore[attr-defined]
        except AttributeError:  # pragma: no cover
            resample = Image.LANCZOS
        return ImageOps.fit(
            image,
            (target, target),
            method=resample,
            centering=(0.5, 0.5),
        )

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"{self.__class__.__name__}()"


class _CrossAttentionDifferenceProcessor:
    """Capture source/target cross-attention difference in the same UNet call.

    The UNet executes self-attention before cross-attention inside a transformer
    block, so a self-attention processor consumes the most recently captured
    map from the preceding cross-attention block at the same branch. This adds
    no UNet forward and leaves the cross-attention output unchanged.
    """

    def __init__(self, base_processor, context: Dict[str, Any]):
        self.base_processor = base_processor
        self.context = context

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, *args, **kwargs):
        if encoder_hidden_states is None:
            return self.base_processor(attn, hidden_states, encoder_hidden_states, attention_mask, temb, *args, **kwargs)
        residual = hidden_states
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)
        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)
        flat_batch, query_length, _ = hidden_states.shape
        text_length = encoder_hidden_states.shape[1]
        attention_mask = attn.prepare_attention_mask(attention_mask, text_length, flat_batch)
        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)
        if attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)
        q = attn.to_q(hidden_states)
        k = attn.to_k(encoder_hidden_states)
        v = attn.to_v(encoder_hidden_states)
        qh = attn.head_to_batch_dim(q)
        kh = attn.head_to_batch_dim(k)
        vh = attn.head_to_batch_dim(v)
        probs = attn.get_attention_scores(qh, kh, attention_mask)

        noise_count = int(self.context["noise_count"])
        sample_batch = int(self.context["sample_batch"])
        expected = noise_count * 4 * sample_batch
        if flat_batch == expected:
            heads = probs.shape[0] // flat_batch
            maps = probs.reshape(noise_count, 4, sample_batch, heads, query_length, text_length)
            # Previous branch is [source_(t-delta), target_(t-delta)].
            diff = (maps[:, 3] - maps[:, 2]).abs().amax(dim=-1).mean(dim=2)
            self.context["cross_diff_previous"] = diff.detach()

        output = torch.bmm(probs, vh)
        output = attn.batch_to_head_dim(output)
        output = attn.to_out[0](output)
        output = attn.to_out[1](output)
        if input_ndim == 4:
            output = output.transpose(-1, -2).reshape(batch_size, channel, height, width)
        if attn.residual_connection:
            output = output + residual
        return output / attn.rescale_output_factor


class _SourceFeatureInjectionProcessor:
    """Self-attention processor that mixes source K/V into target K/V.

    ChordEdit packs one UNet call as [source_t, target_t, source_prev,
    target_prev] for every noise realization. The processor preserves Q and
    cross-attention, and only changes target self-attention rows.
    """

    def __init__(
        self,
        base_processor,
        eta: float,
        inject_value: bool,
        context: Dict[str, Any],
        gated: bool = False,
        branch: str = "both_branches",
        crossdiff_gated: bool = False,
        gate_quantile: float = 0.5,
    ):
        self.base_processor = base_processor
        self.eta = float(eta)
        self.inject_value = bool(inject_value)
        self.context = context
        self.gated = bool(gated)
        self.branch = branch
        self.crossdiff_gated = bool(crossdiff_gated)
        self.gate_quantile = float(gate_quantile)

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, *args, **kwargs):
        # Cross-attention and eta=0 are byte-for-byte delegated to the
        # original diffusers processor; this keeps the baseline path intact.
        if encoder_hidden_states is not None or self.eta <= 0.0:
            return self.base_processor(attn, hidden_states, encoder_hidden_states, attention_mask, temb, *args, **kwargs)

        residual = hidden_states
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)
        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)
        flat_batch, sequence_length, _ = hidden_states.shape
        attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, flat_batch)
        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        q = attn.to_q(hidden_states)
        k = attn.to_k(hidden_states)
        v = attn.to_v(hidden_states)
        noise_count = int(self.context["noise_count"])
        sample_batch = int(self.context["sample_batch"])
        expected = noise_count * 4 * sample_batch
        if flat_batch != expected:
            return self.base_processor(attn, residual, encoder_hidden_states, attention_mask, temb, *args, **kwargs)

        q_flat = q
        q = q.reshape(noise_count, 4, sample_batch, sequence_length, -1)
        k = k.reshape(noise_count, 4, sample_batch, sequence_length, -1)
        v = v.reshape(noise_count, 4, sample_batch, sequence_length, -1)
        # Branches 1 and 3 are target branches; 0 and 2 are source branches.
        branch_pairs = {
            "current_branch": ((1, 0),),
            "previous_branch": ((3, 2),),
            "both_branches": ((1, 0), (3, 2)),
        }[self.branch]
        for target_branch, source_branch in branch_pairs:
            gate = None
            if self.crossdiff_gated and target_branch == 3:
                diff = self.context.get("cross_diff_previous")
                if diff is not None:
                    diff = diff.to(device=k.device, dtype=k.dtype)
                    if diff.shape[-1] != sequence_length:
                        diff = F.interpolate(
                            diff.reshape(-1, 1, diff.shape[-1]),
                            size=sequence_length,
                            mode="linear",
                            align_corners=False,
                        ).reshape(diff.shape[0], diff.shape[1], sequence_length)
                    lo = diff.amin(dim=-1, keepdim=True)
                    hi = diff.amax(dim=-1, keepdim=True)
                    diff_norm = (diff - lo) / (hi - lo).clamp_min(1e-6)
                    threshold = torch.quantile(diff_norm.float(), self.gate_quantile, dim=-1, keepdim=True).to(diff_norm.dtype)
                    gate = (diff_norm <= threshold).to(k.dtype)
                    self.context["gate_sum"] += float(gate.detach().float().sum().item())
                    self.context["gate_count"] += int(gate.numel())
                    gate = gate.unsqueeze(-1)
            if self.gated:
                # Query cosine is computed at corresponding spatial/token positions.
                # (cosine + 1) / 2 gives the requested [0, 1] gate without changing Q.
                gate = torch.nn.functional.cosine_similarity(
                    q[:, source_branch], q[:, target_branch], dim=-1, eps=1e-6
                ).add(1.0).mul(0.5).clamp(0.0, 1.0)
                coeff = self.eta * gate.unsqueeze(-1)
                k[:, target_branch] = (1.0 - coeff) * k[:, target_branch] + coeff * k[:, source_branch]
                self.context["gate_sum"] += float(gate.detach().float().sum().item())
                self.context["gate_count"] += int(gate.numel())
            elif gate is not None:
                k[:, target_branch] = (1.0 - self.eta * gate) * k[:, target_branch] + self.eta * gate * k[:, source_branch]
            else:
                k[:, target_branch] = (1.0 - self.eta) * k[:, target_branch] + self.eta * k[:, source_branch]
            if self.inject_value:
                v[:, target_branch] = (1.0 - self.eta) * v[:, target_branch] + self.eta * v[:, source_branch]
        k = k.reshape(flat_batch, sequence_length, -1)
        v = v.reshape(flat_batch, sequence_length, -1)

        q = attn.head_to_batch_dim(q_flat)
        k = attn.head_to_batch_dim(k)
        v = attn.head_to_batch_dim(v)
        probs = attn.get_attention_scores(q, k, attention_mask)
        hidden_states = torch.bmm(probs, v)
        hidden_states = attn.batch_to_head_dim(hidden_states)
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)
        if attn.residual_connection:
            hidden_states = hidden_states + residual
        return hidden_states / attn.rescale_output_factor


class _ValueFeatureDiagnosticProcessor:
    """Read source/target self-attention V features, then delegate unchanged."""

    def __init__(self, base_processor, context: Dict[str, Any]):
        self.base_processor = base_processor
        self.context = context

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, *args, **kwargs):
        original_hidden_states = hidden_states
        if encoder_hidden_states is None:
            if attn.spatial_norm is not None:
                hidden_states = attn.spatial_norm(hidden_states, temb)
            input_ndim = hidden_states.ndim
            if input_ndim == 4:
                batch_size, channel, height, width = hidden_states.shape
                hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)
            flat_batch, sequence_length, _ = hidden_states.shape
            if attn.group_norm is not None:
                hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)
            value = attn.to_v(hidden_states)
            noise_count = int(self.context["noise_count"])
            sample_batch = int(self.context["sample_batch"])
            expected = noise_count * 4 * sample_batch
            if flat_batch == expected:
                value = value.reshape(noise_count, 4, sample_batch, sequence_length, -1)
                v_src = value[:, 0].mean(dim=0).float()
                v_tar = value[:, 1].mean(dim=0).float()
                numerator = (v_src - v_tar).reshape(sample_batch, -1).norm(dim=1)
                denominator = v_src.reshape(sample_batch, -1).norm(dim=1).clamp_min(1e-8)
                feature_diff = numerator / denominator
                self.context["value_feature_diff"] = float(feature_diff.mean().detach().cpu().item())
                self.context["value_feature_diff_per_batch"] = feature_diff.detach().cpu().tolist()
        return self.base_processor(
            attn, original_hidden_states, encoder_hidden_states, attention_mask, temb, *args, **kwargs
        )


# ---------------------------------------------------------------------------
# ChordEdit Pipeline
# ---------------------------------------------------------------------------


class ChordEditPipeline(DiffusionPipeline):
    """Standalone pipeline that wires up diffusers modules with the Chord editor."""

    def __init__(
        self,
        unet: UNet2DConditionModel,
        scheduler: DDPMScheduler,
        vae: AutoencoderKL,
        tokenizer,
        text_encoder: CLIPTextModel,
        default_edit_config: Optional[Dict[str, Any]] = None,
        image_size: int = 512,
        device: Optional[str | torch.device] = None,
        compute_dtype: torch.dtype = DEFAULT_COMPUTE_DTYPE,
        use_attention_mask: bool = False,
        use_center_crop: bool = True,
        use_safety_checker: bool = False,
        safety_checker_id: Optional[str] = DEFAULT_SAFETY_CHECKER_ID,
    ) -> None:
        super().__init__()
        self.register_modules(
            unet=unet,
            scheduler=scheduler,
            vae=vae,
            tokenizer=tokenizer,
            text_encoder=text_encoder,
        )
        self._device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._compute_dtype = compute_dtype
        self._use_attention_mask = bool(use_attention_mask)
        self.to(self._device)
        self._set_compute_precision()

        self.default_edit_config = default_edit_config or {}
        self.image_size = int(image_size)
        self._use_center_crop = bool(use_center_crop)
        self._vae_transform = self._build_vae_transform()
        self.unet.eval()
        self.vae.eval()
        self.text_encoder.eval()
        self._max_unet_timestep = self.scheduler.config.num_train_timesteps - 1
        self._use_safety_checker = bool(use_safety_checker)
        self._safety_checker_id = safety_checker_id
        self._safety_checker: Optional[StableDiffusionSafetyChecker] = None
        self._safety_feature_extractor: Optional[CLIPImageProcessor] = None
        if self._use_safety_checker:
            self._init_safety_checker()
        self._sample_context: Dict[str, Any] = {}
        self._active_edit_params: Dict[str, Any] = {}

    def _set_compute_precision(self) -> None:
        modules = (self.unet, self.vae, self.text_encoder)
        for module in modules:
            if module is not None:
                module.to(device=self._device, dtype=self._compute_dtype)
    def _init_safety_checker(self) -> None:
        if not self._safety_checker_id:
            LOGGER.warning("Safety checker requested but no identifier provided; disabling safety checks.")
            self._use_safety_checker = False
            return
        try:
            self._safety_checker = StableDiffusionSafetyChecker.from_pretrained(
                self._safety_checker_id,
                torch_dtype=self._compute_dtype,
            ).to(self._device)
            self._safety_feature_extractor = CLIPImageProcessor.from_pretrained(self._safety_checker_id)
        except Exception as exc:  # pragma: no cover - runtime dependency
            LOGGER.warning("Failed to initialize safety checker (%s). Safety checks disabled.", exc)
            self._safety_checker = None
            self._safety_feature_extractor = None
            self._use_safety_checker = False

    # ------------------------------------------------------------------ #
    # Construction helpers
    # ------------------------------------------------------------------ #
    @classmethod
    def from_local_weights(
        cls,
        component_paths: Dict[str, str],
        *,
        default_edit_config: Optional[Dict[str, Any]] = None,
        device: Optional[str | torch.device] = None,
        torch_dtype: torch.dtype = torch.float32,
        image_size: int = 512,
        use_center_crop: bool = True,
        compute_dtype: torch.dtype = DEFAULT_COMPUTE_DTYPE,
        use_attention_mask: bool = False,
        use_safety_checker: bool = False,
        safety_checker_id: Optional[str] = DEFAULT_SAFETY_CHECKER_ID,
    ) -> "ChordEditPipeline":
        """Instantiate the pipeline from individual component checkpoints."""

        unet = UNet2DConditionModel.from_pretrained(
            component_paths["unet_path"],
            torch_dtype=torch_dtype,
        )
        scheduler = DDPMScheduler.from_pretrained(component_paths["scheduler_path"])
        vae = AutoencoderKL.from_pretrained(component_paths["vae_path"], torch_dtype=torch_dtype)
        tokenizer = AutoTokenizer.from_pretrained(component_paths["tokenizer_path"])
        text_encoder = CLIPTextModel.from_pretrained(
            component_paths["text_encoder_path"],
            torch_dtype=torch_dtype,
        )
        return cls(
            unet=unet,
            scheduler=scheduler,
            vae=vae,
            tokenizer=tokenizer,
            text_encoder=text_encoder,
            default_edit_config=default_edit_config,
            image_size=image_size,
            device=device,
            compute_dtype=compute_dtype,
            use_attention_mask=use_attention_mask,
            use_center_crop=use_center_crop,
            use_safety_checker=use_safety_checker,
            safety_checker_id=safety_checker_id,
        )

    def set_sample_context(self, **kwargs: Any) -> None:
        self._sample_context = dict(kwargs)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def __call__(
        self,
        image: Image.Image | torch.Tensor,
        *,
        source_prompt: str,
        target_prompt: str,
        edit_config: Optional[Dict[str, Any]] = None,
        seed: Optional[int] = None,
        output_type: str = "pil",
    ) -> ChordEditPipelineOutput:
        """Run ChordEdit once on a single image."""

        cfg = dict(self.default_edit_config)
        if edit_config:
            cfg.update(edit_config)
        self._sample_context["source_prompt"] = source_prompt
        self._sample_context["target_prompt"] = target_prompt
        required_keys = ["noise_samples", "n_steps", "t_start", "t_end", "t_delta", "step_scale"]
        missing = [k for k in required_keys if k not in cfg]
        if missing:
            raise ValueError(f"edit_config is missing required keys: {missing}")

        pixel_values = self._prepare_image_tensor(image)
        latents = self._encode_image_to_latent(pixel_values)
        src_embed = self.encode_prompt([source_prompt])
        tgt_embed = self.encode_prompt([target_prompt])
        edit_params = self._prepare_edit_params(cfg)
        empty_embed = None
        if bool(edit_params.get("source_concept_diagnostic", False)):
            # Diagnostic only: this embedding is used for one extra score-space
            # UNet call and never participates in the edited latent update.
            empty_embed = self.encode_prompt([""])

        output_latents: List[torch.Tensor] = []
        decoded_batches: List[torch.Tensor] = []

        seed_value = int(seed) if seed is not None else DEFAULT_SEED

        noise_list = self._prepare_noise_list(
            latents=latents,
            seed_value=seed_value,
            num_noises=edit_params["noise_samples"],
            antithetic=bool(edit_params.get("antithetic_noise", False)),
        )

        x0_pred = self._run_edit(
            x_src=latents,
            src_embed=src_embed,
            edit_embed=tgt_embed,
            empty_embed=empty_embed,
            noise=noise_list,
            params=edit_params,
        )

        decoded = self._decode_latent_to_image(x0_pred)
        decoded, _ = self._apply_safety_checker(decoded)
        output_latents.append(x0_pred.detach().cpu())
        decoded_batches.append(decoded.detach().cpu())

        images_tensor = torch.cat(decoded_batches, dim=0)
        latents_tensor = torch.cat(output_latents, dim=0)
        images = self._tensor_to_pil(images_tensor) if output_type == "pil" else images_tensor

        return ChordEditPipelineOutput(
            images=images,
            latents=latents_tensor,
        )

    def encode_prompt(self, prompts: Sequence[str]) -> torch.Tensor:
        """Public helper mirroring diffusers pipelines for text encoding."""
        return self._encode_text(prompts)

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    def _prepare_image_tensor(self, image: Image.Image | torch.Tensor) -> torch.Tensor:
        if isinstance(image, Image.Image):
            vae_tensor = self._vae_transform(image)
        elif torch.is_tensor(image):
            tensor = image.float()
            if tensor.ndim == 3:
                tensor = tensor.unsqueeze(0)
            if tensor.max() > 1.0:
                tensor = tensor / 255.0
            tensor = tensor * 2.0 - 1.0
            vae_tensor = tensor
        else:
            raise TypeError("image must be a PIL.Image or a torch.Tensor.")

        if vae_tensor.ndim == 3:
            vae_tensor = vae_tensor.unsqueeze(0)
        if self._use_center_crop and vae_tensor.ndim == 4:
            _, _, height, width = vae_tensor.shape
            if height != width:
                side = min(height, width)
                top = (height - side) // 2
                left = (width - side) // 2
                vae_tensor = vae_tensor[:, :, top : top + side, left : left + side]
        return vae_tensor.to(device=self._device, dtype=self._compute_dtype)

    def _encode_image_to_latent(self, pixel_values: torch.Tensor) -> torch.Tensor:
        scaling_factor = getattr(self.vae.config, "scaling_factor", 1.0)
        pixel_values = pixel_values.to(device=self._device, dtype=self._compute_dtype)
        latents = self.vae.encode(pixel_values).latent_dist.mode()
        latents = latents * scaling_factor
        return latents.to(device=self._device, dtype=self._compute_dtype)

    def _decode_latent_to_image(self, latents: torch.Tensor) -> torch.Tensor:
        scaling_factor = getattr(self.vae.config, "scaling_factor", 1.0)
        latents = latents.to(device=self._device, dtype=self._compute_dtype)
        decoded = self.vae.decode(latents / scaling_factor).sample
        decoded = (decoded.clamp(-1.0, 1.0) + 1.0) / 2.0
        return decoded.to(dtype=self._compute_dtype)

    def _apply_safety_checker(self, images: torch.Tensor) -> tuple[torch.Tensor, List[bool]]:
        batch = images.shape[0]
        if (
            not self._use_safety_checker
            or self._safety_checker is None
            or self._safety_feature_extractor is None
            or batch == 0
        ):
            return images, [False] * batch

        images_clamped = images.detach().clamp(0.0, 1.0)
        pil_images = self._tensor_to_pil(images_clamped)
        try:
            clip_input = self._safety_feature_extractor(images=pil_images, return_tensors="pt").to(self._device)
            images_np = np.stack([np.array(img).astype(np.float32) / 255.0 for img in pil_images], axis=0)
            images_np = images_np * 2.0 - 1.0
            _, has_nsfw_concept = self._safety_checker(
                images=images_np,
                clip_input=clip_input.pixel_values.to(self._device),
            )
        except Exception as exc:  # pragma: no cover - runtime guard
            LOGGER.warning("Safety checker failed (%s). Skipping safety checks.", exc)
            return images, [False] * batch

        if isinstance(has_nsfw_concept, torch.Tensor):
            has_nsfw = has_nsfw_concept.detach().cpu().to(dtype=torch.bool).tolist()
        else:
            has_nsfw = [bool(flag) for flag in has_nsfw_concept]

        if any(has_nsfw):
            for idx, flagged in enumerate(has_nsfw):
                if flagged:
                    images[idx] = torch.zeros_like(images[idx])
        return images, has_nsfw

    def _encode_text(self, prompts: Sequence[str]) -> torch.Tensor:
        inputs = self.tokenizer(
            list(prompts),
            padding="max_length",
            truncation=True,
            max_length=self.tokenizer.model_max_length,
            return_tensors="pt",
        )
        input_ids = inputs.input_ids.to(self._device)
        attn_mask = inputs.attention_mask.to(self._device) if self._use_attention_mask else None
        outputs = self.text_encoder(input_ids=input_ids, attention_mask=attn_mask)
        if hasattr(outputs, "last_hidden_state"):
            hidden = outputs.last_hidden_state
        else:
            hidden = outputs[0]
        return hidden.to(device=self._device, dtype=self._compute_dtype)

    def _tensor_to_pil(self, tensor: torch.Tensor) -> List[Image.Image]:
        tensor = tensor.detach().cpu().clamp(0.0, 1.0)
        to_pil = transforms.ToPILImage()
        return [to_pil(sample) for sample in tensor]

    def _build_vae_transform(self) -> transforms.Compose:
        """Create image->latent preprocessing transform."""
        ops: List[Any] = []
        if self._use_center_crop:
            ops.append(_CenterSquareCropTransform())
            resize_interp = InterpolationMode.LANCZOS
        else:
            resize_interp = InterpolationMode.BILINEAR
        ops.append(
            transforms.Resize(
                (self.image_size, self.image_size),
                interpolation=resize_interp,
            )
        )
        ops.extend(
            [
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ]
        )
        return transforms.Compose(ops)

    def _prepare_edit_params(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        params = dict(cfg)
        params["noise_samples"] = int(max(1, params["noise_samples"]))
        params["antithetic_noise"] = bool(params.get("antithetic_noise", False))
        params["n_steps"] = int(max(1, params["n_steps"]))
        # params["n_steps"] = int(max(4, params["n_steps"]))
        params["t_start"] = float(max(0.0, min(1.0, params["t_start"])))
        params["t_end"] = float(max(0.0, min(params["t_start"], params["t_end"])))
        t_delta = float(max(0.0, min(1.0, params["t_delta"])))
        if t_delta >= params["t_start"]:
            safe_max = max(1, self._max_unet_timestep)
            t_delta = max(0.0, params["t_start"] - 1.0 / safe_max)
        params["t_delta"] = t_delta
        params["step_scale"] = float(params["step_scale"])
        params["cleanup"] = True
        params["source_feature_injection_eta"] = float(params.get("source_feature_injection_eta", 0.0))
        params["source_feature_injection_mode"] = str(params.get("source_feature_injection_mode", "none"))
        params["source_feature_injection_layer_group"] = str(
            params.get("source_feature_injection_layer_group", "all_self_attn")
        )
        params["source_feature_injection_branch"] = str(
            params.get("source_feature_injection_branch", "both_branches")
        )
        params["source_feature_injection_gate_quantile"] = float(
            max(0.0, min(1.0, params.get("source_feature_injection_gate_quantile", 0.5)))
        )
        params["spatial_frequency_mode"] = str(params.get("spatial_frequency_mode", "none"))
        params["gt_mask_oracle_alpha_non"] = float(params.get("gt_mask_oracle_alpha_non", 1.0))
        return params

    def _decode_gt_mask_to_latent(self, field: torch.Tensor) -> torch.Tensor:
        """Decode PIE-Bench's 512x512 start/length RLE and resize to latent BCHW."""
        encoded = self._sample_context.get("mask")
        if encoded is None:
            raise ValueError("GT-mask oracle requested but no PIE-Bench mask is available")
        if isinstance(encoded, (list, tuple)):
            flat = np.zeros(512 * 512, dtype=np.float32)
            for idx in range(0, len(encoded) - 1, 2):
                start = int(encoded[idx])
                length = min(int(encoded[idx + 1]), flat.size - start)
                if length > 0 and start < flat.size:
                    flat[start : start + length] = 1.0
            mask = flat.reshape(512, 512)
            mask[0, :] = 1.0
            mask[-1, :] = 1.0
            mask[:, 0] = 1.0
            mask[:, -1] = 1.0
        else:
            mask = np.asarray(encoded, dtype=np.float32)
            if mask.shape != (512, 512):
                raise ValueError(f"Unsupported GT mask shape: {mask.shape}")
        tensor = torch.from_numpy(mask).to(device=field.device, dtype=field.dtype)[None, None]
        tensor = F.interpolate(tensor, size=field.shape[-2:], mode="nearest")
        return tensor.expand(field.shape[0], -1, -1, -1)

    def _apply_gt_mask_oracle(self, field: torch.Tensor, alpha_non: float) -> torch.Tensor:
        mask = self._decode_gt_mask_to_latent(field)
        return (mask * field) + ((1.0 - mask) * float(alpha_non) * field)

    def _apply_spatial_frequency_filter(self, field: torch.Tensor, mode: str) -> torch.Tensor:
        """Keep low/high latent spatial frequencies and restore the original norm."""
        if mode == "none":
            return field
        if mode not in {"low_frequency", "high_frequency"}:
            raise ValueError(f"Unknown spatial_frequency_mode={mode}")
        if field.ndim != 4:
            raise ValueError(f"Expected BCHW editing field, got shape={tuple(field.shape)}")

        # FFT is evaluated in fp32 for stable CUDA support, then returned in
        # the pipeline dtype. The circular cutoff is 0.25 of the maximum
        # centered spatial frequency radius.
        work = field.float()
        spectrum = torch.fft.fftshift(torch.fft.fft2(work, dim=(-2, -1)), dim=(-2, -1))
        height, width = field.shape[-2:]
        fy = torch.arange(height, device=field.device, dtype=torch.float32) - height // 2
        fx = torch.arange(width, device=field.device, dtype=torch.float32) - width // 2
        yy, xx = torch.meshgrid(fy, fx, indexing="ij")
        radius = torch.sqrt(xx.square() + yy.square())
        cutoff = 0.25 * radius.max()
        low_mask = radius <= cutoff
        mask = low_mask if mode == "low_frequency" else ~low_mask
        filtered = torch.fft.ifft2(
            torch.fft.ifftshift(spectrum * mask, dim=(-2, -1)), dim=(-2, -1)
        ).real

        raw_norm = work.reshape(work.shape[0], -1).norm(dim=1, keepdim=True)
        filtered_norm = filtered.reshape(filtered.shape[0], -1).norm(dim=1, keepdim=True)
        filtered = filtered * (raw_norm / filtered_norm.clamp_min(1e-8)).view(-1, 1, 1, 1)
        return filtered.to(dtype=field.dtype)

    def _prepare_noise_list(
        self,
        latents: torch.Tensor,
        seed_value: int,
        num_noises: int,
        antithetic: bool = False,
    ) -> List[torch.Tensor]:
        torch.manual_seed(seed_value)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed_value)
        if antithetic:
            if num_noises % 2 != 0:
                raise ValueError("antithetic_noise requires an even noise_samples value")
            half = [
                torch.randn_like(latents, device=latents.device, dtype=self._compute_dtype)
                for _ in range(num_noises // 2)
            ]
            return half + [-noise for noise in half]
        return [
            torch.randn_like(latents, device=latents.device, dtype=self._compute_dtype)
            for _ in range(num_noises)
        ]

    def _time_to_index(self, batch: int, t_scalar: float, device, dtype=torch.long):
        idx = round(self._max_unet_timestep * float(t_scalar))
        idx = max(0, min(self._max_unet_timestep, idx))
        return torch.full((batch,), idx, device=device, dtype=dtype)

    def _get_alpha_sigma(self, tensor: torch.Tensor, timesteps: torch.Tensor):
        alphas_cumprod = self.scheduler.alphas_cumprod.to(dtype=torch.float32, device=tensor.device)
        alpha_t = alphas_cumprod[timesteps].sqrt().view(-1, 1, 1, 1)
        sigma_t = (1 - alphas_cumprod[timesteps]).sqrt().view(-1, 1, 1, 1)
        alpha_t = alpha_t.to(dtype=tensor.dtype, device=tensor.device)
        sigma_t = sigma_t.to(dtype=tensor.dtype, device=tensor.device)
        eps = torch.finfo(alpha_t.dtype).eps
        alpha_t = alpha_t.clamp(min=eps)
        return alpha_t, sigma_t

    def _pred_x0(self, x_anchor, timesteps, cond, noise):
        alpha_t, sigma_t = self._get_alpha_sigma(x_anchor, timesteps)
        z_t = alpha_t * x_anchor + sigma_t * noise
        noise_pred = self.unet(
            sample=z_t,
            timestep=timesteps,
            encoder_hidden_states=cond,
            return_dict=False,
        )[0]
        x0_pred = (z_t - sigma_t * noise_pred) / alpha_t
        return x0_pred

    def _unet_with_source_feature_injection(
        self, *, samples, timesteps, conds, num_noises, sample_batch, eta, mode, layer_group, branch
    ):
        """Run exactly one UNet forward with source K/V injection on selected self-attention layers."""
        diagnostic_enabled = bool(self._active_edit_params.get("value_feature_diagnostic", False))
        if (eta <= 0.0 or mode == "none") and not diagnostic_enabled:
            return self.unet(sample=samples, timestep=timesteps, encoder_hidden_states=conds, return_dict=False)[0]
        if mode != "none" and mode not in {"k_only", "k_v", "k_only_gated", "k_only_crossdiff_gated"}:
            raise ValueError(
                f"Unknown source_feature_injection_mode={mode}; use none, k_only, k_v, "
                "k_only_gated, or k_only_crossdiff_gated"
            )
        if layer_group not in {"all_self_attn", "low_res_self_attn", "high_res_self_attn"}:
            raise ValueError(
                "Unknown source_feature_injection_layer_group="
                f"{layer_group}; use all_self_attn, low_res_self_attn, or high_res_self_attn"
            )
        if branch not in {"current_branch", "previous_branch", "both_branches"}:
            raise ValueError(
                f"Unknown source_feature_injection_branch={branch}; "
                "use current_branch, previous_branch, or both_branches"
            )
        original = dict(self.unet.attn_processors)
        context = {
            "noise_count": int(num_noises),
            "sample_batch": int(sample_batch),
            "gate_sum": 0.0,
            "gate_count": 0,
        }
        processors = {}
        diagnostic_self_name = None
        if bool(self._active_edit_params.get("value_feature_diagnostic", False)):
            self_names = [name for name in original if name.endswith("attn1.processor")]
            # The first self-attention precedes prompt cross-attention and has
            # identical source/target hidden states. Use the first subsequent
            # self-attention, where the prompt-conditioned branch difference
            # is actually observable.
            diagnostic_self_name = self_names[1] if len(self_names) > 1 else (self_names[0] if self_names else None)
            self._sample_context["value_feature_block"] = diagnostic_self_name
        for name, processor in original.items():
            # diffusers SD UNet convention: attn1=self-attention, attn2=cross-attention.
            is_self_attn = name.endswith("attn1.processor")
            is_low_res = name.startswith("down_blocks.") or name.startswith("mid_block.")
            is_high_res = name.startswith("up_blocks.")
            inject_here = (
                layer_group == "all_self_attn"
                or (layer_group == "low_res_self_attn" and is_low_res)
                or (layer_group == "high_res_self_attn" and is_high_res)
            )
            if name == diagnostic_self_name:
                processors[name] = _ValueFeatureDiagnosticProcessor(processor, context=context)
            elif mode == "k_only_crossdiff_gated" and name.endswith("attn2.processor"):
                processors[name] = _CrossAttentionDifferenceProcessor(processor, context=context)
            elif is_self_attn and inject_here:
                processors[name] = _SourceFeatureInjectionProcessor(
                    processor,
                    eta=eta,
                    inject_value=(mode == "k_v"),
                    context=context,
                    gated=(mode == "k_only_gated"),
                    branch=branch,
                    crossdiff_gated=(mode == "k_only_crossdiff_gated"),
                    gate_quantile=float(self._active_edit_params.get("source_feature_injection_gate_quantile", 0.5)),
                )
            else:
                processors[name] = processor
        self.unet.set_attn_processor(processors)
        try:
            output = self.unet(sample=samples, timestep=timesteps, encoder_hidden_states=conds, return_dict=False)[0]
            if diagnostic_enabled and context.get("value_feature_diff") is not None:
                self._sample_context["value_feature_diff"] = context["value_feature_diff"]
                self._sample_context["value_feature_diff_per_batch"] = context.get("value_feature_diff_per_batch")
            if mode in {"k_only_gated", "k_only_crossdiff_gated"} and context["gate_count"] > 0:
                self._sample_context["sfi_gate_mean"] = context["gate_sum"] / context["gate_count"]
            return output
        finally:
            self.unet.set_attn_processor(original)

    def _u_estimate(self, x_anchor, src_embed, edit_embed, noise, t_s: float, delta: float, empty_embed=None):
        batch, device = x_anchor.shape[0], x_anchor.device
        t_idx_s = self._time_to_index(batch, t_s, device=device)
        t_idx_s0 = self._time_to_index(batch, max(0.0, t_s - delta), device=device)

        noises = noise if isinstance(noise, (list, tuple)) else [noise]

        alpha_s, sigma_s = self._get_alpha_sigma(x_anchor, t_idx_s)
        alpha_prev, sigma_prev = self._get_alpha_sigma(x_anchor, t_idx_s0)

        num_noises = len(noises)
        noise_stack = torch.stack(noises, dim=0)

        x_anchor_b = x_anchor.unsqueeze(0).expand(num_noises, -1, -1, -1, -1)
        alpha_s_b = alpha_s.unsqueeze(0).expand(num_noises, -1, -1, -1, -1)
        alpha_prev_b = alpha_prev.unsqueeze(0).expand(num_noises, -1, -1, -1, -1)
        sigma_s_b = sigma_s.unsqueeze(0).expand(num_noises, -1, -1, -1, -1)
        sigma_prev_b = sigma_prev.unsqueeze(0).expand(num_noises, -1, -1, -1, -1)

        z_s = alpha_s_b * x_anchor_b + sigma_s_b * noise_stack
        z_prev = alpha_prev_b * x_anchor_b + sigma_prev_b * noise_stack

        samples = torch.stack([z_s, z_s, z_prev, z_prev], dim=1)
        samples = samples.reshape(num_noises * 4 * batch, *x_anchor.shape[1:])

        conds = torch.cat([src_embed, edit_embed, src_embed, edit_embed], dim=0)
        repeat_dims = [num_noises] + [1] * (conds.dim() - 1)
        conds = conds.repeat(*repeat_dims)

        timesteps = torch.cat([t_idx_s, t_idx_s, t_idx_s0, t_idx_s0], dim=0)
        timesteps = timesteps.repeat(num_noises)

        alpha_cat = torch.stack(
            [alpha_s_b, alpha_s_b, alpha_prev_b, alpha_prev_b],
            dim=1,
        ).reshape(num_noises * 4 * batch, 1, 1, 1)
        sigma_cat = torch.stack(
            [sigma_s_b, sigma_s_b, sigma_prev_b, sigma_prev_b],
            dim=1,
        ).reshape(num_noises * 4 * batch, 1, 1, 1)

        noise_pred = self._unet_with_source_feature_injection(
            samples=samples,
            timesteps=timesteps,
            conds=conds,
            num_noises=num_noises,
            sample_batch=batch,
            eta=float(self._active_edit_params.get("source_feature_injection_eta", 0.0)),
            mode=str(self._active_edit_params.get("source_feature_injection_mode", "none")),
            layer_group=str(self._active_edit_params.get("source_feature_injection_layer_group", "all_self_attn")),
            branch=str(self._active_edit_params.get("source_feature_injection_branch", "both_branches")),
        )

        if empty_embed is not None:
            # Use exactly the same current-branch z_t and timestep as the
            # source/target scores. This diagnostic does not alter noise_pred,
            # x0_all, u_hat, or the final latent update.
            empty_conds = empty_embed.expand(num_noises * batch, -1, -1)
            eps_empty = self.unet(
                sample=z_s.reshape(num_noises * batch, *x_anchor.shape[1:]),
                timestep=t_idx_s.repeat(num_noises),
                encoder_hidden_states=empty_conds,
                return_dict=False,
            )[0]
            eps_all = noise_pred.reshape(num_noises, 4, batch, *x_anchor.shape[1:])
            eps_src = eps_all[:, 0].mean(dim=0)
            eps_tar = eps_all[:, 1].mean(dim=0)
            eps_empty_mean = eps_empty.reshape(num_noises, batch, *x_anchor.shape[1:]).mean(dim=0)
            d_score = eps_src - eps_tar
            r_src = eps_src - eps_empty_mean
            denom = d_score.float().reshape(batch, -1).pow(2).sum(dim=1) + 1e-8
            coeff = (
                (r_src.float().reshape(batch, -1) * d_score.float().reshape(batch, -1)).sum(dim=1)
                / denom
            )
            self._sample_context["source_concept_coeff"] = float(coeff.mean().detach().cpu().item())
            self._sample_context["source_concept_coeff_per_batch"] = coeff.detach().cpu().tolist()
            self._sample_context["source_concept_d_norm"] = float(
                d_score.float().reshape(batch, -1).norm(dim=1).mean().detach().cpu().item()
            )

        x0_all = (samples - sigma_cat * noise_pred) / alpha_cat
        x0_all = x0_all.reshape(num_noises, 4, batch, *x_anchor.shape[1:])
        x_src_p_s, x_tar_p_s, x_src_p_s0, x_tar_p_s0 = x0_all.unbind(dim=1)

        dv_s_all = x_tar_p_s - x_src_p_s
        dv_s0_all = x_tar_p_s0 - x_src_p_s0
        denom = (t_s + delta)
        if denom <= 1e-6:
            u_samples = dv_s_all
        else:
            u_samples = (delta * dv_s_all + t_s * dv_s0_all) / denom
        u_hat = u_samples.mean(dim=0)
        self._sample_context["editing_field_variance"] = float(
            (u_samples - u_hat.unsqueeze(0)).float().pow(2).mean().detach().cpu().item()
        )
        temporal_edit_beta = float(self._active_edit_params.get("temporal_edit_residual_beta", 0.0))
        if temporal_edit_beta != 0.0:
            # Current-branch residual relative to the previous branch. The
            # beta=0 path is exactly the original u_hat update.
            u_edit = dv_s_all.mean(dim=0) - dv_s0_all.mean(dim=0)
            u_hat = u_hat + temporal_edit_beta * u_edit
        eps_all = noise_pred.reshape(num_noises, 4, batch, *x_anchor.shape[1:])
        if bool(self._active_edit_params.get("prediction_stat_rescale", False)):
            # Sample-adaptive prediction-statistics rescale. This is the only
            # change to the final editing direction; all sampling and timestep
            # operations above remain unchanged.
            pred_src = eps_all[:, 0].mean(dim=0)
            eps_tar = eps_all[:, 1].mean(dim=0)
            d_score = pred_src - eps_tar
            pred_edit = pred_src + d_score
            alpha = pred_src.float().std() / (pred_edit.float().std() + 1e-8)
            u_hat = u_hat * alpha.to(dtype=u_hat.dtype)
            self._sample_context["prediction_stat_alpha"] = float(alpha.detach().cpu().item())
        if bool(self._active_edit_params.get("apg_projection", False)):
            # APG-style projection of the current editing direction. This
            # branch is disabled by default and changes only the final d used
            # by the latent update.
            src = eps_all[:, 0].mean(dim=0).float()
            d_score = src - eps_all[:, 1].mean(dim=0).float()
            denom = (src.reshape(src.shape[0], -1) * src.reshape(src.shape[0], -1)).sum(dim=1, keepdim=True) + 1e-8
            coeff = (d_score.reshape(d_score.shape[0], -1) * src.reshape(src.shape[0], -1)).sum(dim=1, keepdim=True) / denom
            proj = coeff.reshape(src.shape[0], 1, 1, 1) * src
            d_perp = d_score - proj
            d_apg = d_perp + 0.5 * proj
            # Match the score-direction transformation to the actual final
            # ChordEdit field scale, without changing any other operation.
            # Apply the APG direction while retaining the original field norm.
            apg_norm = d_apg.reshape(d_apg.shape[0], -1).norm(dim=1, keepdim=True).clamp_min(1e-8)
            u_norm = u_hat.float().reshape(u_hat.shape[0], -1).norm(dim=1, keepdim=True).clamp_min(1e-8)
            u_hat = (d_apg * (u_norm / apg_norm).reshape(d_score.shape[0], 1, 1, 1)).to(u_hat.dtype)
        if str(self._active_edit_params.get("magnitude_redistribution_mode", "none")) == "q75":
            # Strict controlled-variable experiment: redistribute the spatial
            # magnitude of the already-constructed ChordEdit field, then restore
            # its exact global L2 norm. No model output or other edit parameter
            # is changed.
            flat = u_hat.float().reshape(u_hat.shape[0], -1)
            original_norm = flat.norm(dim=1, keepdim=True)
            spatial_mag = u_hat.float().norm(dim=1)  # channel-wise ||d(p)||_2
            threshold = torch.quantile(spatial_mag.reshape(spatial_mag.shape[0], -1), 0.75, dim=1, keepdim=True)
            high = spatial_mag.reshape(spatial_mag.shape[0], -1) >= threshold
            gamma_high = float(self._active_edit_params.get("magnitude_redistribution_gamma_high", 1.25))
            gamma_low = float(self._active_edit_params.get("magnitude_redistribution_gamma_low", 0.75))
            weights = torch.where(high, gamma_high, gamma_low).reshape_as(spatial_mag)
            redistributed = u_hat.float() * weights.unsqueeze(1)
            redistributed_flat = redistributed.reshape(redistributed.shape[0], -1)
            redistributed_norm = redistributed_flat.norm(dim=1, keepdim=True).clamp_min(1e-8)
            u_hat = (redistributed_flat * (original_norm / redistributed_norm)).reshape_as(u_hat).to(u_hat.dtype)
        return u_hat

    def _run_edit(
        self,
        x_src: torch.Tensor,
        src_embed: torch.Tensor,
        edit_embed: torch.Tensor,
        empty_embed: Optional[torch.Tensor],
        noise: List[torch.Tensor],
        params: Dict[str, Any],
    ) -> torch.Tensor:
        device = x_src.device
        if params["n_steps"] == 1:
            t_grid = [params["t_start"]]
        else:
            t_grid = torch.linspace(
                params["t_start"],
                params["t_end"],
                steps=params["n_steps"],
                device=device,
            ).tolist()

        x_curr = x_src
        self._active_edit_params = params
        try:
            for step_idx, t_s in enumerate(t_grid):
                u_hat = self._u_estimate(
                    x_curr,
                    src_embed,
                    edit_embed,
                    noise,
                    float(t_s),
                    params["t_delta"],
                    empty_embed=empty_embed,
                )
                u_hat = self._apply_spatial_frequency_filter(
                    u_hat, str(params.get("spatial_frequency_mode", "none"))
                )
                if "gt_mask_oracle_alpha_non" in params and float(params["gt_mask_oracle_alpha_non"]) < 1.0:
                    u_hat = self._apply_gt_mask_oracle(
                        u_hat, float(params["gt_mask_oracle_alpha_non"])
                    )
                self._maybe_save_u_hat(
                    u_hat=u_hat,
                    x_curr=x_curr,
                    step_idx=step_idx,
                    t_s=float(t_s),
                    step_scale=float(params["step_scale"]),
                )
                ### ZJJ关键代码：x_curr当前浅层状态；params["step_scale"]全局干预强度；u_hat编辑干预方向
                x_curr = x_curr + params["step_scale"] * u_hat
        finally:
            self._active_edit_params = {}

        if params["cleanup"]:
            t_end_idx = self._time_to_index(x_src.shape[0], params["t_end"], device=device)
            x_curr = self._pred_x0(x_curr, t_end_idx, edit_embed, noise[0])

        return x_curr

    def _maybe_save_u_hat(
        self,
        *,
        u_hat: torch.Tensor,
        x_curr: torch.Tensor,
        step_idx: int,
        t_s: float,
        step_scale: float,
    ) -> None:
        # Component/u_hat dumps are disabled for all final experiments.
        return
        dump_root = self._sample_context.get("component_dump_root")
        sample_id = self._sample_context.get("sample_id")
        if dump_root is None or sample_id is None:
            return

        step_tag = str(self._sample_context.get("step_tag", "step0"))
        sample_dir = Path(dump_root).expanduser().resolve() / str(sample_id)
        sample_dir.mkdir(parents=True, exist_ok=True)

        u_path = sample_dir / f"{step_tag}_u_hat_step{step_idx}.pt"
        torch.save(u_hat.detach().cpu(), u_path)

        summary = {
            "sample_id": str(sample_id),
            "step_tag": step_tag,
            "step_idx": int(step_idx),
            "t_s": float(t_s),
            "step_scale": float(step_scale),
            "noise_samples": int(self._active_edit_params.get("noise_samples", 1)),
            "antithetic_noise": bool(self._active_edit_params.get("antithetic_noise", False)),
            "editing_field_variance": self._sample_context.get("editing_field_variance"),
            "u_hat_norm": float(u_hat.reshape(-1).float().norm().item()),
            "x_curr_norm": float(x_curr.reshape(-1).float().norm().item()),
            "source_prompt": self._sample_context.get("source_prompt", ""),
            "target_prompt": self._sample_context.get("target_prompt", ""),
            "full_source_prompt": self._sample_context.get("full_source_prompt", ""),
            "full_target_prompt": self._sample_context.get("full_target_prompt", ""),
            "relative_path": str(self._sample_context.get("relative_path", "")),
            "editing_type_id": str(self._sample_context.get("editing_type_id", "")),
            "sfi_gate_mean": self._sample_context.get("sfi_gate_mean"),
            "source_concept_coeff": self._sample_context.get("source_concept_coeff"),
            "source_concept_coeff_per_batch": self._sample_context.get("source_concept_coeff_per_batch"),
            "source_concept_d_norm": self._sample_context.get("source_concept_d_norm"),
            "prediction_stat_alpha": self._sample_context.get("prediction_stat_alpha"),
            "value_feature_diff": self._sample_context.get("value_feature_diff"),
            "value_feature_diff_per_batch": self._sample_context.get("value_feature_diff_per_batch"),
            "value_feature_block": self._sample_context.get("value_feature_block"),
            "pairs": self._sample_context.get("pairs"),
            "tensor_path": str(u_path),
        }
        with (sample_dir / f"{step_tag}_u_hat_step{step_idx}.json").open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, ensure_ascii=False)
