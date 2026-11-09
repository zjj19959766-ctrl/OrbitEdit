"""PIE-Bench adapter shared by the four legacy inversion baselines.

The original project exposes P2P and MasaCtrl as command-line editors.  Each
returns a four-panel visualization (text | source | reconstruction | edit).
This adapter preserves their calls and exports only that final edit panel, as
required by ``run_pie_bench.py``.
"""

from __future__ import annotations

import random
import sys
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PNP_ROOT = PROJECT_ROOT / "PnPInversion"
if str(PNP_ROOT) not in sys.path:
    sys.path.insert(0, str(PNP_ROOT))


def _ensure_legacy_utils_module() -> None:
    """Expose legacy ``utils.utils`` without replacing run_pie's root utils."""
    if "utils.utils" in sys.modules:
        return
    utility_path = PNP_ROOT / "utils" / "utils.py"
    spec = importlib.util.spec_from_file_location("utils.utils", utility_path)
    if spec is None or spec.loader is None:  # pragma: no cover - filesystem guard
        raise ImportError(f"Cannot load legacy utility module: {utility_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["utils.utils"] = module
    spec.loader.exec_module(module)
    # The parent is the root-level utils.py already imported by run_pie_bench.
    parent = sys.modules.get("utils")
    if parent is not None:
        setattr(parent, "utils", module)


class InversionBaselinePipeline:
    """Common ``run_pie_bench`` interface for an unmodified legacy editor."""

    EDITOR_KIND: str
    EDIT_METHOD: str

    def __init__(self, *, default_edit_config: dict[str, Any] | None, device: str | torch.device | None) -> None:
        self.default_edit_config = dict(default_edit_config or {})
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._sample_context: dict[str, Any] = {}
        self._editor = None

    @classmethod
    def from_local_weights(
        cls,
        *,
        component_paths: dict[str, str] | None = None,
        default_edit_config: dict[str, Any] | None = None,
        device: str | torch.device | None = None,
        **_: Any,
    ) -> "InversionBaselinePipeline":
        # These baselines load their original SD-v1.4 checkpoint internally;
        # component_paths belongs to ChordEdit and is intentionally unused.
        return cls(default_edit_config=default_edit_config, device=device)

    def set_sample_context(self, **kwargs: Any) -> None:
        self._sample_context = dict(kwargs)

    def _config(self, key: str, default: Any) -> Any:
        return self.default_edit_config.get(key, default)

    def _editor_instance(self):
        if self._editor is not None:
            return self._editor
        _ensure_legacy_utils_module()
        steps = int(self._config("num_ddim_steps", 50))
        if self.EDITOR_KIND == "p2p":
            from models.p2p_editor import P2PEditor
            self._editor = P2PEditor([self.EDIT_METHOD], self.device, num_ddim_steps=steps)
        elif self.EDITOR_KIND == "masactrl":
            from run_editing_masactrl import MasaCtrlEditor
            self._editor = MasaCtrlEditor([self.EDIT_METHOD], self.device, num_ddim_steps=steps)
        else:  # pragma: no cover - subclasses are fixed constants
            raise ValueError(f"Unsupported editor kind: {self.EDITOR_KIND}")
        return self._editor

    @staticmethod
    def _seed(seed: int) -> None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        random.seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    @staticmethod
    def _final_panel(montage: Image.Image) -> Image.Image:
        """Extract the final (right-most) square edit image from legacy output."""
        montage = montage.convert("RGB")
        panel = montage.height
        if montage.width < panel:
            raise ValueError(f"Legacy editor returned an invalid montage size {montage.size}")
        return montage.crop((montage.width - panel, 0, montage.width, panel))

    def _p2p_kwargs(self) -> dict[str, Any]:
        # ``blend_word`` is deliberately None: PIE records do not expose the
        # original runner's optional blended-word metadata through this API.
        return {
            "guidance_scale": float(self._config("guidance_scale", 7.5)),
            "cross_replace_steps": float(self._config("cross_replace_steps", 0.4)),
            "self_replace_steps": float(self._config("self_replace_steps", 0.6)),
            "blend_word": None,
            "eq_params": None,
            "is_replace_controller": bool(self._config("is_replace_controller", False)),
        }

    def __call__(
        self,
        image: Image.Image,
        *,
        source_prompt: str,
        target_prompt: str,
        seed: int | None = None,
        output_type: str = "pil",
        **_: Any,
    ) -> SimpleNamespace:
        if output_type != "pil":
            raise ValueError("Legacy inversion adapters currently support output_type='pil' only.")
        image_path = self._sample_context.get("image_path")
        if image_path is None:
            raise RuntimeError("set_sample_context(image_path=...) must be called before legacy baseline inference.")
        self._seed(int(seed if seed is not None else self._config("seed", 1234)))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        src = str(source_prompt).replace("[", "").replace("]", "")
        tgt = str(target_prompt).replace("[", "").replace("]", "")
        editor = self._editor_instance()
        with torch.no_grad():
            if self.EDITOR_KIND == "p2p":
                montage = editor(self.EDIT_METHOD, str(image_path), src, tgt, **self._p2p_kwargs())
            else:
                montage = editor(
                    self.EDIT_METHOD,
                    str(image_path),
                    src,
                    tgt,
                    guidance_scale=float(self._config("guidance_scale", 7.5)),
                    step=int(self._config("masactrl_step", 4)),
                    layper=int(self._config("masactrl_layer", 10)),
                )
        return SimpleNamespace(images=[self._final_panel(montage)])
