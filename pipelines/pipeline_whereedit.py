from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
try:
    from .whereedit_act import ACT, DEFAULT_ACT_AMPLIFICATION
    from .whereedit_auto_mask import AutoMask
except ImportError:
    from whereedit_act import ACT, DEFAULT_ACT_AMPLIFICATION
    from whereedit_auto_mask import AutoMask
from diffusers import DDPMScheduler, AutoencoderKL, UNet2DConditionModel
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from diffusers.utils import BaseOutput
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from transformers import AutoTokenizer, CLIPTextModel

DEFAULT_SEED = 42
DEFAULT_COMPUTE_DTYPE = torch.float32

LOGGER = logging.getLogger(__name__)


@dataclass
class WhereEditPipelineOutput(BaseOutput):
    images: List[Image.Image] | torch.Tensor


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


# ---------------------------------------------------------------------------
# WhereEdit Pipeline
# ---------------------------------------------------------------------------


class WhereEditPipeline(DiffusionPipeline):
    """WhereEdit: AutoMask-guided one-step image editing with ACT transport."""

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
        self._sample_context: Dict[str, Any] = {}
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
        self._alphas_cumprod: Optional[torch.Tensor] = None
        self.auto_mask = AutoMask(self)

    def set_sample_context(self, **kwargs: Any) -> None:
        self._sample_context = dict(kwargs)

    def _set_compute_precision(self) -> None:
        modules = (self.unet, self.vae, self.text_encoder)
        for module in modules:
            if module is not None:
                module.to(device=self._device, dtype=self._compute_dtype)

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
        **_: Any,
    ) -> "WhereEditPipeline":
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
        )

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
    ) -> WhereEditPipelineOutput:
        """Run WhereEdit once on a single image."""

        cfg = dict(self.default_edit_config)
        if edit_config:
            cfg.update(edit_config)
        required_keys = ["noise_samples", "n_steps", "t_start", "t_end", "t_delta", "step_scale"]
        missing = [k for k in required_keys if k not in cfg]
        if missing:
            raise ValueError(f"edit_config is missing required keys: {missing}")

        pixel_values = self._prepare_image_tensor(image)
        latents = self._encode_image_to_latent(pixel_values)
        prompt_embeds = self._encode_text([source_prompt, target_prompt])
        src_embed = prompt_embeds[0:1]
        tgt_embed = prompt_embeds[1:2]

        edit_params = self._prepare_edit_params(cfg)
        seed_value = int(seed) if seed is not None else DEFAULT_SEED

        noise_list = self._prepare_noise_list(
            latents=latents,
            seed_value=seed_value,
            num_noises=edit_params["noise_samples"],
        )

        x0_pred = self._run_edit(
            x_src=latents,
            src_embed=src_embed,
            edit_embed=tgt_embed,
            noise=noise_list,
            params=edit_params,
            source_prompt=source_prompt,
            target_prompt=target_prompt,
        )

        decoded = self._decode_latent_to_image(x0_pred)
        images = self._tensor_to_pil(decoded) if output_type == "pil" else decoded

        return WhereEditPipelineOutput(images=images)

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
        params["n_steps"] = int(max(1, params["n_steps"]))
        params["t_start"] = float(max(0.0, min(1.0, params["t_start"])))
        params["t_end"] = float(max(0.0, min(params["t_start"], params["t_end"])))
        t_delta = float(max(0.0, min(1.0, params["t_delta"])))
        if t_delta >= params["t_start"]:
            safe_max = max(1, self._max_unet_timestep)
            t_delta = max(0.0, params["t_start"] - 1.0 / safe_max)
        params["t_delta"] = t_delta
        params["step_scale"] = float(params["step_scale"])
        params["cleanup"] = True
        params["bridge_lambda"] = float(max(0.0, min(1.0, params.get("bridge_lambda", 0.5))))
        params["act_amplification"] = float(
            max(0.0, params.get("act_amplification", DEFAULT_ACT_AMPLIFICATION))
        )
        params["bridge_consistency"] = bool(params.get("bridge_consistency", True))
        params["local_edit"] = bool(params.get("local_edit", True))
        edge_buffer = int(params.get("edit_mask_edge_buffer", 3))
        params["edit_mask_edge_buffer"] = max(0, edge_buffer)
        feather_kernel = int(params.get("edit_mask_feather", 7))
        params["edit_mask_feather"] = feather_kernel if feather_kernel % 2 == 1 else max(1, feather_kernel + 1)
        params["edit_mask_feather_passes"] = int(max(1, params.get("edit_mask_feather_passes", 1)))
        params["edit_mask_attn_peak_ratio"] = float(
            max(0.05, min(0.95, params.get("edit_mask_attn_peak_ratio", 0.18)))
        )
        params["edit_mask_min_area"] = float(
            max(0.01, min(0.5, params.get("edit_mask_min_area", 0.06)))
        )
        params["edit_mask_attn_max_area"] = float(
            max(0.05, min(0.95, params.get("edit_mask_attn_max_area", 0.45)))
        )
        params["edit_mask_freeze_subject"] = bool(params.get("edit_mask_freeze_subject", True))
        return params

    def _prepare_noise_list(
        self,
        latents: torch.Tensor,
        seed_value: int,
        num_noises: int,
    ) -> List[torch.Tensor]:
        torch.manual_seed(seed_value)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed_value)
        noise_list = [
            torch.randn_like(latents, device=latents.device, dtype=self._compute_dtype)
            for _ in range(num_noises)
        ]
        return noise_list

    def _provided_edit_mask(self, latent: torch.Tensor) -> Optional[torch.Tensor]:
        supplied = self._sample_context.get("pred_mask")
        if supplied is None:
            return None
        if not torch.is_tensor(supplied):
            supplied = torch.as_tensor(supplied, dtype=torch.float32)
        if supplied.ndim == 2:
            supplied = supplied[None, None]
        elif supplied.ndim == 3:
            supplied = supplied[None]
        return F.interpolate(
            supplied.to(device=latent.device, dtype=latent.dtype),
            size=latent.shape[-2:], mode="nearest",
        ).clamp(0, 1)

    def _time_to_index(self, batch: int, t_scalar: float, device, dtype=torch.long):
        idx = round(self._max_unet_timestep * float(t_scalar))
        idx = max(0, min(self._max_unet_timestep, idx))
        return torch.full((batch,), idx, device=device, dtype=dtype)

    def _get_alpha_sigma(self, tensor: torch.Tensor, timesteps: torch.Tensor):
        if (
            self._alphas_cumprod is None
            or self._alphas_cumprod.device != tensor.device
        ):
            self._alphas_cumprod = self.scheduler.alphas_cumprod.to(
                dtype=torch.float32,
                device=tensor.device,
            )
        alphas_cumprod = self._alphas_cumprod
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

    @staticmethod
    def _robust_mean_stack(stack: torch.Tensor) -> torch.Tensor:
        """Average over the leading MC-noise dimension with variance shrinkage."""
        mu = stack.mean(dim=0)
        if stack.shape[0] == 1:
            return mu

        var = ((stack - mu.unsqueeze(0)) ** 2).mean(dim=0)
        std = torch.sqrt(var + 1e-8)
        shrink = 1.0 / (1.0 + 0.15 * std)
        return mu * shrink

    @staticmethod
    def _bridge_consistency_scale(u_curr: torch.Tensor, u_prev: torch.Tensor) -> torch.Tensor:
        """Shrink transport when bridge directions disagree across timesteps."""
        batch = u_curr.shape[0]
        u_flat = u_curr.reshape(batch, -1)
        prev_flat = u_prev.reshape(batch, -1)
        cosine = (u_flat * prev_flat).sum(dim=1) / (
            u_flat.norm(dim=1) * prev_flat.norm(dim=1) + 1e-8
        )
        cosine = cosine.clamp(min=0.0, max=0.5)
        return cosine.view(batch, *([1] * (u_curr.ndim - 1)))

    def _u_estimate(
        self,
        x_anchor,
        src_embed,
        edit_embed,
        noise,
        t_s: float,
        delta: float,
        bridge_lambda: float = 0.5,
        bridge_consistency: bool = True,
        act_amplification: float = DEFAULT_ACT_AMPLIFICATION,
    ) -> torch.Tensor:
        batch, device = x_anchor.shape[0], x_anchor.device

        t_idx_s = self._time_to_index(batch, t_s, device=device)
        noises = noise if isinstance(noise, (list, tuple)) else [noise]
        num_noises = len(noises)
        noise_stack = torch.stack(noises, dim=0)

        alpha_s, sigma_s = self._get_alpha_sigma(x_anchor, t_idx_s)
        x_anchor_b = x_anchor.unsqueeze(0).expand(num_noises, -1, -1, -1, -1)
        alpha_s_b = alpha_s.unsqueeze(0)
        sigma_s_b = sigma_s.unsqueeze(0)
        z_s = alpha_s_b * x_anchor_b + sigma_s_b * noise_stack

        need_prev = bridge_consistency and delta > 1e-6
        if need_prev:
            t_idx_prev = self._time_to_index(batch, max(0.0, t_s - delta), device=device)
            alpha_prev, sigma_prev = self._get_alpha_sigma(x_anchor, t_idx_prev)
            alpha_prev_b = alpha_prev.unsqueeze(0)
            sigma_prev_b = sigma_prev.unsqueeze(0)
            z_prev = alpha_prev_b * x_anchor_b + sigma_prev_b * noise_stack
            samples = torch.stack([z_s, z_s, z_prev, z_prev], dim=1)
            samples = samples.reshape(num_noises * 4 * batch, *x_anchor.shape[1:])
            conds = torch.cat([src_embed, edit_embed, src_embed, edit_embed], dim=0)
            repeat_dims = [num_noises] + [1] * (conds.dim() - 1)
            conds = conds.repeat(*repeat_dims)
            timesteps = torch.cat([t_idx_s, t_idx_s, t_idx_prev, t_idx_prev], dim=0).repeat(num_noises)
            alpha_cat = torch.stack(
                [alpha_s_b, alpha_s_b, alpha_prev_b, alpha_prev_b],
                dim=1,
            ).reshape(num_noises * 4 * batch, 1, 1, 1)
            sigma_cat = torch.stack(
                [sigma_s_b, sigma_s_b, sigma_prev_b, sigma_prev_b],
                dim=1,
            ).reshape(num_noises * 4 * batch, 1, 1, 1)
        else:
            samples = torch.stack([z_s, z_s], dim=1)
            samples = samples.reshape(num_noises * 2 * batch, *x_anchor.shape[1:])
            conds = torch.cat([src_embed, edit_embed], dim=0)
            repeat_dims = [num_noises] + [1] * (conds.dim() - 1)
            conds = conds.repeat(*repeat_dims)
            timesteps = torch.cat([t_idx_s, t_idx_s], dim=0).repeat(num_noises)
            alpha_cat = torch.stack([alpha_s_b, alpha_s_b], dim=1).reshape(
                num_noises * 2 * batch, 1, 1, 1
            )
            sigma_cat = torch.stack([sigma_s_b, sigma_s_b], dim=1).reshape(
                num_noises * 2 * batch, 1, 1, 1
            )

        noise_pred = self.unet(
            sample=samples,
            timestep=timesteps,
            encoder_hidden_states=conds,
            return_dict=False,
        )[0]

        x0_all = (samples - sigma_cat * noise_pred) / (alpha_cat + 1e-8)
        if need_prev:
            x0_all = x0_all.reshape(num_noises, 4, batch, *x_anchor.shape[1:])
            x_src_s, x_tar_s, x_src_prev, x_tar_prev = x0_all.unbind(dim=1)
        else:
            x0_all = x0_all.reshape(num_noises, 2, batch, *x_anchor.shape[1:])
            x_src_s, x_tar_s = x0_all.unbind(dim=1)

        peak_src = self._robust_mean_stack(x_src_s)
        peak_tgt = self._robust_mean_stack(x_tar_s)
        u_hat = ACT(x_anchor, peak_src, peak_tgt, amplification=act_amplification)

        if need_prev:
            peak_src_prev = self._robust_mean_stack(x_src_prev)
            peak_tgt_prev = self._robust_mean_stack(x_tar_prev)
            u_prev = ACT(x_anchor, peak_src_prev, peak_tgt_prev, amplification=act_amplification)
            u_hat = u_hat * self._bridge_consistency_scale(u_hat, u_prev)

        return u_hat



    def _run_edit(
        self,
        x_src: torch.Tensor,
        src_embed: torch.Tensor,
        edit_embed: torch.Tensor,
        noise: List[torch.Tensor],
        params: Dict[str, Any],
        *,
        source_prompt: str = "",
        target_prompt: str = "",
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
        edit_mask: Optional[torch.Tensor] = None
        subject_mask: Optional[torch.Tensor] = None
        attn_subject_mask: Optional[torch.Tensor] = None
        provided_mask = self._provided_edit_mask(x_src)
        use_local_edit = (
            provided_mask is None
            and bool(params["local_edit"])
            and bool(source_prompt)
            and bool(target_prompt)
        )
        token_indices: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
        if use_local_edit:
            token_indices = self.auto_mask.prompt_token_indices(source_prompt, target_prompt)

        for t_s in t_grid:
            u_hat = self._u_estimate(
                x_curr,
                src_embed,
                edit_embed,
                noise,
                float(t_s),
                params["t_delta"],
                bridge_lambda=float(params["bridge_lambda"]),
                bridge_consistency=bool(params["bridge_consistency"]),
                act_amplification=float(params["act_amplification"]),
            )

            if provided_mask is not None:
                edit_mask = provided_mask
                u_hat = u_hat * edit_mask
            elif use_local_edit:
                assert token_indices is not None
                if attn_subject_mask is None:
                    attn_subject_mask = self.auto_mask.compute_subject_mask(
                        x_curr,
                        src_embed,
                        edit_embed,
                        noise[0],
                        float(t_s),
                        token_indices,
                    )
                if subject_mask is None or not params["edit_mask_freeze_subject"]:
                    subject_mask = self.auto_mask.refine_subject_mask(attn_subject_mask, params)
                    attn_subject_mask = subject_mask
                edit_mask = attn_subject_mask
                u_hat = u_hat * edit_mask

            x_curr = x_curr + params["step_scale"] * u_hat

        if params["cleanup"]:
            t_end_idx = self._time_to_index(x_src.shape[0], params["t_end"], device=device)
            x_curr = self._pred_x0(x_curr, t_end_idx, edit_embed, noise[0])
            if use_local_edit and edit_mask is not None:
                x_curr = AutoMask.apply_local_latent_edit(x_src, x_curr, edit_mask)

        return x_curr


# ``run_pie_bench.py`` discovers every experiment as ``ChordEditPipeline``.
# Keep the original class name above for provenance, while exposing the
# project-wide adapter name expected by the existing evaluation framework.
ChordEditPipeline = WhereEditPipeline

__all__ = ["ChordEditPipeline", "WhereEditPipeline", "WhereEditPipelineOutput"]
