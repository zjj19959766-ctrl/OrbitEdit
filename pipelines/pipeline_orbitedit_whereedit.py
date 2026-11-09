"""OrbitEdit applied to WhereEdit's ACT/bridge editing field."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, CLIPImageProcessor, CLIPModel, Dinov2Model

from .pipeline_whereedit import WhereEditPipeline, WhereEditPipelineOutput


class ChordEditPipeline(WhereEditPipeline):
    """WhereEdit field + OrbitEdit LOP/IAA, with no AutoMask local gating."""

    def set_sample_context(self, **kwargs: Any) -> None:
        self._sample_context = dict(kwargs)

    def _orbit_mask(self, latent):
        supplied = self._sample_context.get("pred_mask")
        if supplied is None:
            supplied = self._sample_context.get("mask")
        if supplied is None:
            return torch.ones((latent.shape[0], 1, latent.shape[-2], latent.shape[-1]),
                              device=self._device, dtype=latent.dtype)
        if isinstance(supplied, (list, tuple)):
            flat = np.zeros(512 * 512, dtype=np.float32)
            for i in range(0, len(supplied) - 1, 2):
                start, length = int(supplied[i]), int(supplied[i + 1])
                flat[max(0, start):min(flat.size, start + max(0, length))] = 1.0
            mask = torch.from_numpy(flat.reshape(512, 512))[None, None]
        else:
            mask = torch.as_tensor(supplied, dtype=torch.float32)
            if mask.ndim == 2:
                mask = mask[None, None]
        return F.interpolate(mask.to(self._device), size=latent.shape[-2:], mode="nearest").to(latent.dtype)

    def _score_orbit(self, source, candidates, source_prompt, target_prompt, mask):
        checkpoint_root = Path(os.environ.get("ORBITEDIT_CHECKPOINT_ROOT", "checkpoints"))
        clip_path = checkpoint_root / "GYMaster/clip-vit-large-patch14"
        dino_path = checkpoint_root / "dinov2-base"
        if not hasattr(self, "_orbit_clip"):
            self._orbit_clip = CLIPModel.from_pretrained(clip_path, local_files_only=True).to(self._device).eval()
            self._orbit_clip_proc = CLIPImageProcessor.from_pretrained(clip_path, local_files_only=True)
            self._orbit_dino = Dinov2Model.from_pretrained(dino_path, local_files_only=True).to(self._device).eval()
            self._orbit_dino_proc = AutoImageProcessor.from_pretrained(dino_path, local_files_only=True)
        images = [source] + candidates
        ib = self._orbit_clip_proc(images=images, return_tensors="pt")
        ib = {key: value.to(self._device) for key, value in ib.items()}
        image_features = F.normalize(self._orbit_clip.get_image_features(**ib).float(), dim=-1)
        tb = self.tokenizer([source_prompt, target_prompt], return_tensors="pt", padding=True, truncation=True)
        tb = {key: value.to(self._device) for key, value in tb.items()}
        text_features = F.normalize(self._orbit_clip.get_text_features(**tb).float(), dim=-1)
        semantic = (F.normalize(image_features[1:] - image_features[:1], dim=-1) @
                    F.normalize(text_features[1:] - text_features[:1], dim=-1).T)[:, 0]
        db = self._orbit_dino_proc(images=images, return_tensors="pt")
        db = {key: value.to(self._device) for key, value in db.items()}
        patch = F.normalize(self._orbit_dino(**db).last_hidden_state[:, 1:].float(), dim=-1)
        side = int(round(math.sqrt(patch.shape[1])))
        grid = F.interpolate(mask.float(), (side, side), mode="nearest").flatten() > 0.5
        background = ~grid
        if not bool(background.any()):
            structural = torch.zeros_like(semantic)
        else:
            reference = patch[0] @ patch[0].T
            structural = torch.stack([
                -(((item @ item.T)[background][:, background] -
                   reference[background][:, background]) ** 2).mean()
                for item in patch[1:]
            ])
        weight = float(os.environ.get("ORBIT_IAA_LAMBDA", "1.0"))
        return (semantic + weight * structural).detach().cpu().tolist()

    @torch.no_grad()
    def __call__(self, image, *, source_prompt, target_prompt, edit_config=None,
                 seed=None, output_type="pil"):
        cfg = dict(self.default_edit_config)
        cfg.update(edit_config or {})
        cfg["cleanup"] = True
        if int(cfg.get("n_steps", 1)) != 1:
            raise ValueError("OrbitEdit_whereedit is one-step; n_steps must be 1")

        source = image.convert("RGB")
        latent = self._encode_image_to_latent(self._prepare_image_tensor(source))
        embeds = self._encode_text([source_prompt, target_prompt])
        src, tgt = embeds[0:1], embeds[1:2]
        seed_value = int(seed if seed is not None else 42)
        noise = self._prepare_noise_list(latent, seed_value, 1)
        field = self._u_estimate(
            latent, src, tgt, noise, float(cfg.get("t_start", 0.9)),
            float(cfg.get("t_delta", 0.15)),
            bridge_lambda=float(cfg.get("bridge_lambda", 0.5)),
            bridge_consistency=bool(cfg.get("bridge_consistency", True)),
            act_amplification=float(cfg.get("act_amplification", 2.0)),
        )

        mask = self._orbit_mask(latent)
        edit = mask * field
        background = (1.0 - mask) * field
        e_edit = edit.flatten(1).square().sum(1)
        e_back = background.flatten(1).square().sum(1)
        total = (e_edit + e_back).sqrt().view(-1, 1, 1, 1)
        if bool((e_edit <= 0).any()) or bool((e_back <= 0).any()):
            candidates = [latent + float(cfg.get("step_scale", 1.0)) * field]
        else:
            edit_dir = edit / e_edit.sqrt().view(-1, 1, 1, 1)
            back_dir = background / e_back.sqrt().view(-1, 1, 1, 1)
            mode = os.environ.get("ORBIT_ABLATION", "full").strip().lower()
            if mode == "lop_fixed":
                angles = [float(os.environ.get("ORBIT_FIXED_THETA", "30"))]
            elif mode == "random":
                generator = torch.Generator(device="cpu").manual_seed(int(seed_value))
                angles = [float(torch.randint(0, 4, (1,), generator=generator).item()) * 30.0]
            else:
                raw = os.environ.get("ORBIT_IAA_ANGLES", "0,30,60,90")
                angles = [float(value.strip()) for value in raw.split(",") if value.strip()]
            candidates = [latent + float(cfg.get("step_scale", 1.0)) * total *
                          (math.cos(math.radians(angle)) * edit_dir +
                           math.sin(math.radians(angle)) * back_dir)
                          for angle in angles]

        if cfg["cleanup"]:
            t_end_idx = self._time_to_index(latent.shape[0], cfg.get("t_end", 0.3), device=latent.device)
            candidates = [self._pred_x0(candidate, t_end_idx, tgt, noise[0]) for candidate in candidates]
        images = [Image.fromarray((self._decode_latent_to_image(candidate)[0].cpu()
                                    .permute(1, 2, 0).numpy() * 255).astype(np.uint8))
                  for candidate in candidates]
        mode = os.environ.get("ORBIT_ABLATION", "full").strip().lower()
        if mode in {"lop_fixed", "random"} or len(images) == 1:
            selected = 0
        else:
            scores = self._score_orbit(source, images, source_prompt, target_prompt, mask)
            selected = int(np.argmax(scores))
        result = [images[selected]] if output_type == "pil" else candidates[selected]
        self._sample_context["nfe"] = 2 if cfg["cleanup"] else 1
        return WhereEditPipelineOutput(images=result)


__all__ = ["ChordEditPipeline", "WhereEditPipelineOutput"]
