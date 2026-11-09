"""OrbitEdit applied to the native ChordEdit field."""
from __future__ import annotations

import math
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoImageProcessor, CLIPImageProcessor, CLIPModel, Dinov2Model
from .pipeline_chordedit import ChordEditPipeline as _ChordEditPipeline
from .pipeline_chordedit import ChordEditPipelineOutput


class ChordEditPipeline(_ChordEditPipeline):
    """Concrete OrbitEdit-ChordEdit pipeline; no dependency on pipeline_ours.py."""

    def _orbit_mask(self, field):
        supplied = self._sample_context.get("mask")
        if supplied is None:
            return torch.ones((field.shape[0], 1, field.shape[-2], field.shape[-1]), device=field.device, dtype=field.dtype)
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
        return F.interpolate(mask.to(field.device), size=field.shape[-2:], mode="nearest").to(field.dtype)

    def _orbit_models(self):
        if not hasattr(self, "_orbit_clip"):
            checkpoint_root = Path(
                os.environ.get("ORBITEDIT_CHECKPOINT_ROOT", "checkpoints")
            )
            clip_path = checkpoint_root / "GYMaster/clip-vit-large-patch14"
            dino_path = checkpoint_root / "dinov2-base"
            self._orbit_clip = CLIPModel.from_pretrained(clip_path, local_files_only=True).to(self._device).eval()
            self._orbit_clip_proc = CLIPImageProcessor.from_pretrained(clip_path, local_files_only=True)
            self._orbit_dino = Dinov2Model.from_pretrained(dino_path, local_files_only=True).to(self._device).eval()
            self._orbit_dino_proc = AutoImageProcessor.from_pretrained(dino_path, local_files_only=True)

    @torch.no_grad()
    def _score_candidates(self, source, candidates, source_prompt, target_prompt, mask):
        self._orbit_models()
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
        return semantic, structural

    def _mode_angles(self):
        mode = os.environ.get("ORBIT_ABLATION", "full").strip().lower()
        if mode == "lop_fixed":
            return mode, [float(os.environ.get("ORBIT_FIXED_THETA", "30"))]
        if mode == "random":
            return mode, None
        return mode, [0.0, 30.0, 60.0, 90.0]

    @torch.no_grad()
    def __call__(self, image, *, source_prompt, target_prompt, edit_config=None, seed=None, output_type="pil"):
        cfg = dict(self.default_edit_config)
        cfg.update(edit_config or {})
        # Keep cleanup controllable from the shared runner.  The pure LOP
        # ablation uses a fixed angle while still applying native cleanup.
        cfg["cleanup"] = True
        if int(cfg.get("n_steps", 1)) != 1:
            raise ValueError("OrbitEdit-ChordEdit requires n_steps=1")
        self._sample_context["source_prompt"] = source_prompt
        self._sample_context["target_prompt"] = target_prompt
        source = image.convert("RGB")
        latent = self._encode_image_to_latent(self._prepare_image_tensor(source))
        src = self.encode_prompt([source_prompt])
        tgt = self.encode_prompt([target_prompt])
        params = self._prepare_edit_params(cfg)
        self._active_edit_params = params
        seed_value = int(seed) if seed is not None else 42
        noise = self._prepare_noise_list(latent, seed_value, params["noise_samples"], antithetic=bool(params.get("antithetic_noise", False)))
        field = self._u_estimate(latent, src, tgt, noise, float(params["t_start"]), float(params["t_delta"]))
        self._active_edit_params = {}
        mask = self._orbit_mask(field)
        edit, back = mask * field, (1.0 - mask) * field
        ee, eb = edit.flatten(1).square().sum(1), back.flatten(1).square().sum(1)
        mode, angles = self._mode_angles()
        if bool((ee <= 0).any()) or bool((eb <= 0).any()):
            candidates = [latent + float(params["step_scale"]) * field]
        else:
            total = (ee + eb).sqrt().view(-1, 1, 1, 1)
            ed = edit / ee.sqrt().view(-1, 1, 1, 1)
            bd = back / eb.sqrt().view(-1, 1, 1, 1)
            if mode == "random":
                # The sampled angle is a scalar control value; keep its
                # generator on CPU so this is valid for every CUDA device.
                gen = torch.Generator(device="cpu").manual_seed(seed_value)
                angles = [float(torch.randint(0, 4, (1,), generator=gen).item()) * 30.0]
            candidates = [latent + float(params["step_scale"]) * total * (math.cos(math.radians(a)) * ed + math.sin(math.radians(a)) * bd) for a in angles]
        # Final OrbitEdit always uses the same native cleanup as ChordEdit.
        t_end_idx = self._time_to_index(latent.shape[0], params["t_end"], device=latent.device)
        candidates = [self._pred_x0(candidate, t_end_idx, tgt, noise[0]) for candidate in candidates]
        decoded = self._decode_latent_to_image(torch.cat(candidates, dim=0))
        images = self._tensor_to_pil(decoded)
        if mode in {"lop_fixed", "random"} or len(images) == 1:
            selected = 0
        else:
            semantic, structural = self._score_candidates(
                source, images, source_prompt, target_prompt, mask
            )
            if mode == "clip_only":
                score = semantic
            elif mode == "dino_only":
                score = structural
            else:
                score = semantic + float(os.environ.get("ORBIT_IAA_LAMBDA", "1.0")) * structural
            selected = int(torch.argmax(score).item())
        self._sample_context["nfe"] = 1
        chosen = candidates[selected].detach().cpu()
        return ChordEditPipelineOutput(images=[images[selected]] if output_type == "pil" else decoded[selected:selected + 1], latents=chosen)


__all__ = ["ChordEditPipeline", "ChordEditPipelineOutput"]
