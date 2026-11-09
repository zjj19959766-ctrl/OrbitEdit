from __future__ import annotations

from typing import Any, Dict, List

import torch

try:
    from .pipeline_chordedit import ChordEditPipeline as _ChordEditPipeline
except ImportError:
    from pipeline_chordedit import ChordEditPipeline as _ChordEditPipeline


class ChordEditPipeline(_ChordEditPipeline):
    """InstantEdit design adapted to the fixed SD-Turbo backbone.

    This preserves the method-level ideas of piecewise rectified-flow
    stepping, inversion-latent injection and disentangled prompt guidance.
    PerFlow-SD15 and its scheduler cannot be loaded without changing the
    requested backbone, so the equations are evaluated with SD-Turbo's
    alpha/sigma parameterization.
    """

    def _prepare_edit_params(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        params = super()._prepare_edit_params(cfg)
        params["n_steps"] = int(max(1, params.get("n_steps", 4)))
        if "n_steps" not in cfg or int(cfg.get("n_steps", 1)) <= 1:
            params["n_steps"] = 4
        params["injection_strength"] = float(max(0.0, min(1.0, params.get("injection_strength", 0.35))))
        params["target_guidance_scale"] = float(params.get("target_guidance_scale", 1.5))
        params["source_guidance_scale"] = float(params.get("source_guidance_scale", 0.5))
        params["dpg_weight"] = float(params.get("dpg_weight", params["target_guidance_scale"]))
        params["cfg_weight"] = float(params.get("cfg_weight", params["source_guidance_scale"]))
        params["piecewise_schedule"] = bool(params.get("piecewise_schedule", True))
        return params

    def _build_piecewise_grid(self, params: Dict[str, Any], device: torch.device) -> List[float]:
        if not params["piecewise_schedule"] or params["n_steps"] == 1:
            return [params["t_start"]]

        midpoint = (params["t_start"] + params["t_end"]) / 2.0
        first_steps = max(1, params["n_steps"] // 2)
        second_steps = max(1, params["n_steps"] - first_steps)
        first = torch.linspace(params["t_start"], midpoint, steps=first_steps, device=device).tolist()
        second = torch.linspace(midpoint, params["t_end"], steps=second_steps + 1, device=device).tolist()[1:]
        return [float(t) for t in first + second]

    def _run_edit(
        self,
        x_src: torch.Tensor,
        src_embed: torch.Tensor,
        edit_embed: torch.Tensor,
        noise: List[torch.Tensor],
        params: Dict[str, Any],
        empty_embed: torch.Tensor | None = None,
    ) -> torch.Tensor:
        device = x_src.device
        t_grid = self._build_piecewise_grid(params, device)

        x_curr = x_src
        nfe = 0
        for t_s in t_grid:
            t_idx = self._time_to_index(x_src.shape[0], float(t_s), device=device)
            source_recon = self._pred_x0(x_curr, t_idx, src_embed, noise[0])
            nfe += 1
            semantic_direction = self._u_estimate(
                x_curr,
                src_embed,
                edit_embed,
                noise,
                float(t_s),
                params["t_delta"],
            )
            nfe += 1
            source_preservation = source_recon - x_curr
            # DPG: remove the source-aligned component from the target
            # direction, then combine the orthogonal edit with source CFG.
            src_flat = source_preservation.float().reshape(source_preservation.shape[0], -1)
            edit_flat = semantic_direction.float().reshape(semantic_direction.shape[0], -1)
            coeff = (edit_flat * src_flat).sum(dim=1, keepdim=True) / (
                src_flat.square().sum(dim=1, keepdim=True) + 1e-8
            )
            edit_orth = (edit_flat - coeff * src_flat).reshape_as(semantic_direction).to(semantic_direction.dtype)
            guided_update = (
                params["dpg_weight"] * edit_orth
                + params["cfg_weight"] * source_preservation
            )
            edited = x_curr + params["step_scale"] * guided_update
            # ILI: inject the original inverted latent at every piecewise
            # segment, rather than only applying a final source blend.
            inject = params["injection_strength"]
            x_curr = (1.0 - inject) * edited + inject * x_src

        if params["cleanup"]:
            t_end_idx = self._time_to_index(x_src.shape[0], params["t_end"], device=device)
            x_curr = self._pred_x0(x_curr, t_end_idx, edit_embed, noise[0])
            nfe += 1

        self._sample_context["nfe"] = int(nfe)

        return x_curr
