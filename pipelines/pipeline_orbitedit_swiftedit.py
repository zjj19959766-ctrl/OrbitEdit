"""OrbitEdit allocation applied to the unified SwiftEdit-style residual."""

from __future__ import annotations

import importlib.util
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, CLIPImageProcessor, CLIPModel, Dinov2Model

_PATH = Path(__file__).with_name("pipeline_swiftedit.py")
_SPEC = importlib.util.spec_from_file_location("comp_pipeline_swiftedit", _PATH)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Cannot load SwiftEdit pipeline from {_PATH}")
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)
SwiftEditPipeline = _MODULE.ChordEditPipeline
SwiftEditPipelineOutput = _MODULE.SwiftEditPipelineOutput


class ChordEditPipeline(SwiftEditPipeline):
    """SwiftEdit residual + OrbitEdit LOP/IAA with shared cleanup."""

    def _mask(self, latent):
        supplied = self._sample_context.get("pred_mask")
        if supplied is None:
            supplied = self._sample_context.get("mask")
        if supplied is None:
            return torch.ones((latent.shape[0], 1, latent.shape[-2], latent.shape[-1]), device=self._device, dtype=latent.dtype)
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

    def _score(self, source, candidates, source_prompt, target_prompt, mask):
        checkpoint_root = Path(os.environ.get("ORBITEDIT_CHECKPOINT_ROOT", "checkpoints"))
        cp = checkpoint_root / "GYMaster/clip-vit-large-patch14"
        dp = checkpoint_root / "dinov2-base"
        if not hasattr(self, "_orbit_clip"):
            self._orbit_clip = CLIPModel.from_pretrained(cp, local_files_only=True).to(self._device).eval()
            self._orbit_clip_proc = CLIPImageProcessor.from_pretrained(cp, local_files_only=True)
            self._orbit_dino = Dinov2Model.from_pretrained(dp, local_files_only=True).to(self._device).eval()
            self._orbit_dino_proc = AutoImageProcessor.from_pretrained(dp, local_files_only=True)
        images = [source] + candidates
        ib = self._orbit_clip_proc(images=images, return_tensors="pt")
        ib = {k: v.to(self._device) for k, v in ib.items()}
        im = F.normalize(self._orbit_clip.get_image_features(**ib).float(), dim=-1)
        tb = self.tokenizer([source_prompt, target_prompt], return_tensors="pt", padding=True, truncation=True)
        tb = {k: v.to(self._device) for k, v in tb.items()}
        tx = F.normalize(self._orbit_clip.get_text_features(**tb).float(), dim=-1)
        semantic = (F.normalize(im[1:] - im[:1], dim=-1) @ F.normalize(tx[1:] - tx[:1], dim=-1).T)[:, 0]
        db = self._orbit_dino_proc(images=images, return_tensors="pt")
        db = {k: v.to(self._device) for k, v in db.items()}
        patch = F.normalize(self._orbit_dino(**db).last_hidden_state[:, 1:].float(), dim=-1)
        side = int(round(math.sqrt(patch.shape[1])))
        grid = F.interpolate(mask.float(), (side, side), mode="nearest").flatten() > 0.5
        back = ~grid
        if not bool(back.any()):
            structural = torch.zeros_like(semantic)
        else:
            ref = patch[0] @ patch[0].T
            structural = torch.stack([-(((p @ p.T)[back][:, back] - ref[back][:, back]) ** 2).mean() for p in patch[1:]])
        return (semantic + float(self._sample_context.get("iaa_lambda", 1.0)) * structural).detach().cpu().tolist()

    @torch.no_grad()
    def __call__(self, image, *, source_prompt, target_prompt, edit_config=None, seed=None, output_type="pil"):
        cfg = dict(self.default_edit_config); cfg.update(edit_config or {})
        cfg["cleanup"] = True
        if int(cfg.get("n_steps", 1)) != 1:
            raise ValueError("OrbitEdit_swiftedit is one-step; n_steps must be 1")
        source = image.convert("RGB")
        latent = self._encode_image(source)
        embeds = self._prompt([source_prompt, target_prompt]); src, tgt = embeds[0:1], embeds[1:2]
        torch.manual_seed(int(seed if seed is not None else 42))
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(int(seed if seed is not None else 42))
        noise = torch.randn_like(latent)
        idx_mid = self._idx(cfg.get("inverse_timestep", 500)); a_mid, s_mid = self._alpha_sigma(idx_mid, latent)
        inv_input = torch.cat([a_mid * latent + s_mid * noise] * 2, dim=0)
        inv_pred = self.unet(sample=inv_input, timestep=idx_mid.repeat(2), encoder_hidden_states=torch.cat([src, tgt], dim=0), return_dict=False)[0]
        eps_src, eps_tgt = inv_pred.chunk(2)
        idx_gen = self._idx(cfg.get("generation_timestep", self._max_t)); a_gen, s_gen = self._alpha_sigma(idx_gen, latent)
        input_latent = a_gen * latent + s_gen * eps_src
        pred = self.unet(sample=torch.cat([input_latent, input_latent], dim=0), timestep=idx_gen.repeat(2), encoder_hidden_states=torch.cat([src, tgt], dim=0), return_dict=False)[0]
        x0_src, x0_tgt = ((torch.cat([input_latent, input_latent], dim=0) - s_gen * pred) / a_gen.clamp_min(1e-8)).chunk(2)
        field = x0_tgt - latent
        mask = self._mask(latent); edit = mask * field; back = (1.0 - mask) * field
        ee = edit.flatten(1).square().sum(1); eb = back.flatten(1).square().sum(1); total = (ee + eb).sqrt().view(-1, 1, 1, 1)
        if bool((ee <= 0).any()) or bool((eb <= 0).any()):
            candidates = [latent + field]
        else:
            ed = edit / ee.sqrt().view(-1, 1, 1, 1); bd = back / eb.sqrt().view(-1, 1, 1, 1)
            mode = os.environ.get("ORBIT_ABLATION", "full").strip().lower()
            if mode == "lop_fixed":
                angles = [float(os.environ.get("ORBIT_FIXED_THETA", "30"))]
            elif mode == "random":
                gen = torch.Generator(device="cpu").manual_seed(int(seed if seed is not None else 42))
                angles = [float(torch.randint(0, 4, (1,), generator=gen).item()) * 30.0]
            else:
                raw = os.environ.get("ORBIT_IAA_ANGLES", "0,30,60,90")
                angles = [float(x.strip()) for x in raw.split(",") if x.strip()]
            candidates = [latent + total * (math.cos(math.radians(a)) * ed + math.sin(math.radians(a)) * bd) for a in angles]
        if cfg["cleanup"]:
            candidates = [self._cleanup_latent(c, tgt, noise, cfg) for c in candidates]
        images = [Image.fromarray((self._decode(c)[0].cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)) for c in candidates]
        mode = os.environ.get("ORBIT_ABLATION", "full").strip().lower()
        if mode in {"lop_fixed", "random"} or len(images) == 1:
            selected = 0
        else:
            scores = self._score(source, images, source_prompt, target_prompt, mask)
            selected = int(np.argmax(scores))
        result = [images[selected]] if output_type == "pil" else candidates[selected]
        self._sample_context["nfe"] = 3 if cfg["cleanup"] else 2
        return SwiftEditPipelineOutput(images=result, latents=candidates[selected].detach().cpu())


__all__ = ["ChordEditPipeline", "SwiftEditPipelineOutput"]
