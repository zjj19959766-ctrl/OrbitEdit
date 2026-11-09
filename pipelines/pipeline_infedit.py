from __future__ import annotations

"""InfEdit-style virtual inversion under the project's SD-Turbo interface.

This adapts InfEdit's DDCM dual-branch core (source state x_s and target state
x_t) to the existing SD-Turbo scheduler.  It is deliberately labelled
``InfEdit-style``: the official method uses an LCM checkpoint plus its own
AttentionRefine/LocalBlend controller, neither of which is present here.
"""

from typing import Any, Dict, List

import torch

try:
    from .pipeline_chordedit import ChordEditPipeline as _ChordEditPipeline
except ImportError:
    from pipeline_chordedit import ChordEditPipeline as _ChordEditPipeline


class ChordEditPipeline(_ChordEditPipeline):
    """InfEdit DDCM/UAC design adapted to the fixed SD-Turbo backbone.

    The official implementation uses an LCM pipeline and attention-based
    LocalBlend/UAC.  Here the DDCM dual-branch update is retained exactly at
    the alpha/sigma level available from SD-Turbo, while a latent-space
    LocalBlend proxy protects source regions when the official attention
    controller cannot be swapped in without changing the backbone pipeline.
    """

    def _prepare_edit_params(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        params = super()._prepare_edit_params(cfg)
        params["n_steps"] = int(max(1, cfg.get("n_steps", 4)))
        if "n_steps" not in cfg or int(cfg.get("n_steps", 1)) <= 1:
            params["n_steps"] = 4
        params["infedit_target_scale"] = float(cfg.get("infedit_target_scale", 1.0))
        params["local_blend_threshold"] = float(cfg.get("local_blend_threshold", 0.30))
        params["local_blend_strength"] = float(cfg.get("local_blend_strength", 1.0))
        return params

    def _run_edit(
        self,
        x_src: torch.Tensor,
        src_embed: torch.Tensor,
        edit_embed: torch.Tensor,
        noise: List[torch.Tensor],
        params: Dict[str, Any],
        empty_embed: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Virtual inversion: jointly advance source and target latent states.

        For every timestep, the calibrated target clean latent is
        x0_tgt = x_src + ((x_t-x_s)-sigma_t(e_t-e_s))/alpha_t,
        which is the deterministic (eta=0) counterpart of InfEdit's DDCM rule.
        """
        device, batch = x_src.device, x_src.shape[0]
        steps = int(params["n_steps"])
        times = torch.linspace(params["t_start"], params["t_end"], steps=steps, device=device).tolist()
        probe = noise[0]
        first_idx = self._time_to_index(batch, float(times[0]), device)
        alpha0, sigma0 = self._get_alpha_sigma(x_src, first_idx)
        x_s = alpha0 * x_src + sigma0 * probe
        x_t = x_s.clone()

        self._active_edit_params = params
        nfe = 0
        try:
            for index, t_value in enumerate(times):
                t_idx = self._time_to_index(batch, float(t_value), device)
                alpha, sigma = self._get_alpha_sigma(x_src, t_idx)
                # Same latent/timestep; only source/target text condition differs.
                stacked_x = torch.cat([x_s, x_t], dim=0)
                stacked_t = torch.cat([t_idx, t_idx], dim=0)
                stacked_c = torch.cat([src_embed, edit_embed], dim=0)
                eps_s, eps_t = self.unet(
                    sample=stacked_x, timestep=stacked_t,
                    encoder_hidden_states=stacked_c, return_dict=False,
                )[0].chunk(2)
                nfe += 1

                eps_clean = (x_s - alpha * x_src) / sigma.clamp_min(1e-8)
                x0_target = x_src + ((x_t - x_s) - sigma * (eps_t - eps_s)) / alpha.clamp_min(1e-8)
                x0_target = x_src + params["infedit_target_scale"] * (x0_target - x_src)

                if index + 1 < len(times):
                    next_idx = self._time_to_index(batch, float(times[index + 1]), device)
                    alpha_next, sigma_next = self._get_alpha_sigma(x_src, next_idx)
                    # Deterministic DDCM propagation (eta=0).
                    direction = eps_clean + (eps_t - eps_s)
                    x_s = alpha_next * x_src + sigma_next * direction
                    x_t = alpha_next * x0_target + sigma_next * direction
                else:
                    x_t = x0_target

                # UAC/LocalBlend adaptation: retain source latent content in
                # low-demand spatial locations. The official implementation
                # obtains this mask from cross-attention; under the fixed
                # SD-Turbo interface we use normalized target displacement as
                # a deterministic, no-extra-NFE proxy.
                demand = (x0_target - x_src).float().norm(dim=1, keepdim=True)
                scale = demand.flatten(1).amax(dim=1, keepdim=True).view(-1, 1, 1, 1).clamp_min(1e-8)
                demand = demand / scale
                mask = (demand >= params["local_blend_threshold"]).to(x_t.dtype)
                strength = params["local_blend_strength"]
                x_t = mask * x_t + (1.0 - mask) * ((1.0 - strength) * x_t + strength * x_src)
        finally:
            self._active_edit_params = {}
        self._sample_context["nfe"] = int(nfe)
        return x_t
