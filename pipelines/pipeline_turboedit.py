from __future__ import annotations

from typing import Any, Dict, List

import torch

try:
    from .pipeline_chordedit import ChordEditPipeline as _ChordEditPipeline
except ImportError:
    from pipeline_chordedit import ChordEditPipeline as _ChordEditPipeline


class ChordEditPipeline(_ChordEditPipeline):
    """TurboEdit design adapted to the fixed SD-Turbo backbone.

    The official TurboEdit implementation uses a DDPM-noise trajectory,
    shifted noise timesteps and pseudo guidance.  We retain those algorithmic
    ingredients while using the repository's SD-Turbo model/scheduler and
    public pipeline interface.  The adaptation is intentionally named
    ``TurboEdit-style`` because the official SDXL-Turbo checkpoint is not
    loaded here.
    """

    def _prepare_edit_params(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        params = super()._prepare_edit_params(cfg)
        params["n_steps"] = int(max(1, params.get("n_steps", 4)))
        if "n_steps" not in cfg or int(cfg.get("n_steps", 1)) <= 1:
            params["n_steps"] = 4
        params["edit_strength"] = float(params.get("edit_strength", 1.0))
        params["source_reconstruction_mix"] = float(
            max(0.0, min(1.0, params.get("source_reconstruction_mix", 0.5)))
        )
        # Official TurboEdit uses a shifted noise schedule and pseudo guidance.
        # These defaults are exposed so the SD-Turbo adaptation is reproducible
        # rather than silently inheriting arbitrary ChordEdit values.
        params["noise_shift_delta"] = float(params.get("noise_shift_delta", 1.0))
        params["pseudo_guidance_scale"] = float(params.get("pseudo_guidance_scale", 1.5))
        return params

    def _shifted_pred_x0(self, x, t_value, cond, noise, params):
        """Predict x0 after the TurboEdit-style shifted-noise injection."""
        span = max(float(params["t_start"]) - float(params["t_end"]), 0.0)
        shift = float(params["noise_shift_delta"]) * span / max(int(params["n_steps"]), 1)
        shifted_t = min(1.0, max(0.0, float(t_value) + shift))
        idx = self._time_to_index(x.shape[0], shifted_t, x.device)
        alpha, sigma = self._get_alpha_sigma(x, idx)
        z = alpha * x + sigma * noise
        eps = self.unet(sample=z, timestep=idx, encoder_hidden_states=cond, return_dict=False)[0]
        return (z - sigma * eps) / alpha.clamp_min(1e-8)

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
        t_grid = torch.linspace(
            params["t_start"],
            params["t_end"],
            steps=params["n_steps"],
            device=device,
        ).tolist()

        x_curr = x_src
        nfe = 0
        for t_s in t_grid:
            t_value = float(t_s)
            t_idx = self._time_to_index(x_src.shape[0], t_value, device=device)
            source_recon = self._shifted_pred_x0(x_curr, t_value, src_embed, noise[0], params)
            nfe += 1
            edit_direction = self._u_estimate(
                x_curr,
                src_embed,
                edit_embed,
                noise,
                t_value,
                params["t_delta"],
            )
            nfe += 1
            # Pseudo guidance strengthens only the source-to-target direction;
            # the source reconstruction anchor remains frozen-noise based.
            edit_direction = edit_direction * params["pseudo_guidance_scale"]
            recon_mix = params["source_reconstruction_mix"]
            x_anchor = (1.0 - recon_mix) * x_curr + recon_mix * source_recon
            x_curr = x_anchor + params["step_scale"] * params["edit_strength"] * edit_direction

        if params["cleanup"]:
            t_end_idx = self._time_to_index(x_src.shape[0], params["t_end"], device=device)
            x_curr = self._pred_x0(x_curr, t_end_idx, edit_embed, noise[0])
            nfe += 1

        self._sample_context["nfe"] = int(nfe)

        return x_curr
