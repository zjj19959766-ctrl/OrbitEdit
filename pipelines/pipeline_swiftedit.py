"""SwiftEdit-style one-step editing adapted to the fixed SD-Turbo model.

The official method uses a trained inversion network and SwiftBrushv2/IP
attention modules.  This unified-backbone version preserves the method
structure: one-step noise prediction, inversion-noise difference mask, and
 mask-guided source/target rescaling, followed by the shared post-edit cleanup.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from diffusers.utils import BaseOutput
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from transformers import AutoTokenizer, CLIPTextModel


@dataclass
class SwiftEditPipelineOutput(BaseOutput):
    images: List[Image.Image] | torch.Tensor
    latents: torch.Tensor


class ChordEditPipeline(DiffusionPipeline):
    """One-step SwiftEdit design on SD-Turbo with cleanup enabled."""

    def __init__(self, unet, scheduler, vae, tokenizer, text_encoder,
                 default_edit_config=None, image_size=512, device=None,
                 compute_dtype=torch.float32, use_center_crop=True):
        super().__init__()
        self.register_modules(unet=unet, scheduler=scheduler, vae=vae,
                              tokenizer=tokenizer, text_encoder=text_encoder)
        self._device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._dtype = compute_dtype
        self.image_size = int(image_size)
        self._center_crop = bool(use_center_crop)
        self.default_edit_config = dict(default_edit_config or {})
        self._sample_context: Dict[str, Any] = {}
        self.to(self._device)
        for module in (self.unet, self.vae, self.text_encoder):
            module.to(self._device, dtype=self._dtype).eval()
        self._max_t = self.scheduler.config.num_train_timesteps - 1

    @classmethod
    def from_local_weights(cls, component_paths: Dict[str, str], *,
                           default_edit_config=None, device=None,
                           torch_dtype=torch.float32, image_size=512,
                           use_center_crop=True, compute_dtype=torch.float32,
                           **_: Any):
        unet = UNet2DConditionModel.from_pretrained(component_paths["unet_path"], torch_dtype=torch_dtype)
        scheduler = DDPMScheduler.from_pretrained(component_paths["scheduler_path"])
        vae = AutoencoderKL.from_pretrained(component_paths["vae_path"], torch_dtype=torch_dtype)
        tokenizer = AutoTokenizer.from_pretrained(component_paths["tokenizer_path"])
        text_encoder = CLIPTextModel.from_pretrained(component_paths["text_encoder_path"], torch_dtype=torch_dtype)
        return cls(unet, scheduler, vae, tokenizer, text_encoder,
                   default_edit_config=default_edit_config, device=device,
                   image_size=image_size, use_center_crop=use_center_crop,
                   compute_dtype=compute_dtype)

    def set_sample_context(self, **kwargs: Any) -> None:
        self._sample_context = dict(kwargs)

    def _transform(self):
        ops = []
        if self._center_crop:
            ops.append(transforms.Lambda(lambda x: ImageOps.fit(x, (min(x.size), min(x.size)), method=Image.Resampling.LANCZOS)))
        ops += [transforms.Resize((self.image_size, self.image_size), interpolation=InterpolationMode.LANCZOS),
                transforms.ToTensor(), transforms.Normalize([.5] * 3, [.5] * 3)]
        return transforms.Compose(ops)

    def _encode_image(self, image):
        x = self._transform()(image.convert("RGB")).unsqueeze(0).to(self._device, self._dtype)
        return self.vae.encode(x).latent_dist.mode() * getattr(self.vae.config, "scaling_factor", 1.0)

    def _decode(self, latent):
        x = self.vae.decode(latent / getattr(self.vae.config, "scaling_factor", 1.0)).sample
        return ((x.clamp(-1, 1) + 1) / 2).float()

    def _provided_edit_mask(self, latent):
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

    def _prompt(self, prompts):
        tok = self.tokenizer(list(prompts), padding="max_length", truncation=True,
                             max_length=self.tokenizer.model_max_length, return_tensors="pt")
        out = self.text_encoder(input_ids=tok.input_ids.to(self._device))
        return (out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]).to(self._dtype)

    def _idx(self, value):
        return torch.full((1,), max(0, min(self._max_t, int(value))), device=self._device, dtype=torch.long)

    def _cleanup_latent(self, latent, target_cond, noise, cfg):
        idx = self._idx(float(cfg.get("t_end", 0.3)) * self._max_t)
        alpha, sigma = self._alpha_sigma(idx, latent)
        noised = alpha * latent + sigma * noise
        pred = self.unet(sample=noised, timestep=idx,
                         encoder_hidden_states=target_cond,
                         return_dict=False)[0]
        return (noised - sigma * pred) / alpha.clamp_min(1e-8)

    def _alpha_sigma(self, idx, ref):
        ac = self.scheduler.alphas_cumprod.to(ref.device, torch.float32)[idx]
        return ac.sqrt().view(1, 1, 1, 1).to(ref.dtype), (1 - ac).sqrt().view(1, 1, 1, 1).to(ref.dtype)

    @torch.no_grad()
    def __call__(self, image, *, source_prompt, target_prompt, edit_config=None, seed=None, output_type="pil"):
        cfg = dict(self.default_edit_config); cfg.update(edit_config or {})
        cfg["cleanup"] = True
        if int(cfg.get("n_steps", 1)) != 1:
            raise ValueError("SwiftEdit is one-step; n_steps must be 1")
        image = image.convert("RGB")
        latent = self._encode_image(image)
        prompt_embeddings = self._prompt([source_prompt, target_prompt])
        source_cond = prompt_embeddings[0:1]
        target_cond = prompt_embeddings[1:2]
        seed_value = int(seed if seed is not None else 42)
        torch.manual_seed(seed_value)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed_value)
        noise = torch.randn_like(latent)

        # Unified-backbone substitute for SwiftEdit's trained inversion model:
        # predict source/target noises at the midpoint and use their difference
        # as the self-guided edit mask.
        idx_mid = self._idx(cfg.get("inverse_timestep", 500))
        alpha_mid, sigma_mid = self._alpha_sigma(idx_mid, latent)
        inv_input = torch.cat([alpha_mid * latent + sigma_mid * noise] * 2, dim=0)
        inv_pred = self.unet(sample=inv_input, timestep=idx_mid.repeat(2),
                             encoder_hidden_states=torch.cat([source_cond, target_cond], dim=0),
                             return_dict=False)[0]
        eps_src, eps_tgt = inv_pred.chunk(2)
        diff = (eps_src - eps_tgt).abs().mean(dim=0, keepdim=True)
        max_value = diff.mean() * float(cfg.get("clamp_rate", 3.0))
        mask = (diff / max_value.clamp_min(1e-8)).clamp(0, 1)
        mask = (mask >= float(cfg.get("mask_threshold", .5))).to(latent.dtype)
        provided_mask = self._provided_edit_mask(latent)
        if provided_mask is not None:
            mask = provided_mask

        # One-step SD-Turbo generation with the predicted source noise and
        # mask-guided target/source latent rescaling.
        idx_gen = self._idx(cfg.get("generation_timestep", self._max_t))
        alpha_gen, sigma_gen = self._alpha_sigma(idx_gen, latent)
        input_latent = alpha_gen * latent + sigma_gen * eps_src
        pred = self.unet(sample=torch.cat([input_latent, input_latent], dim=0),
                         timestep=idx_gen.repeat(2),
                         encoder_hidden_states=torch.cat([source_cond, target_cond], dim=0),
                         return_dict=False)[0]
        x0_src, x0_tgt = ((torch.cat([input_latent, input_latent], dim=0) - sigma_gen * pred) /
                         alpha_gen.clamp_min(1e-8)).chunk(2)
        edit_scale = float(cfg.get("scale_edit", .2))
        background_scale = float(cfg.get("scale_non_edit", 1.0))
        output_latent = latent + mask * edit_scale * (x0_tgt - latent) + (1 - mask) * background_scale * (x0_src - latent)
        if bool(cfg.get("cleanup", False)):
            output_latent = self._cleanup_latent(output_latent, target_cond, noise, cfg)
        image_out = self._decode(output_latent)
        self._sample_context["nfe"] = 3 if bool(cfg.get("cleanup", False)) else 2
        result = [Image.fromarray((image_out[0].cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8))] if output_type == "pil" else image_out
        return SwiftEditPipelineOutput(images=result, latents=output_latent.detach().cpu())


__all__ = ["ChordEditPipeline", "SwiftEditPipelineOutput"]
