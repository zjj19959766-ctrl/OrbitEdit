"""Direct Inversion + Prompt-to-Prompt (P2P) PIE-Bench pipeline."""
try:
    from ._inversion_baseline_adapter import InversionBaselinePipeline
except ImportError:
    from _inversion_baseline_adapter import InversionBaselinePipeline


class ChordEditPipeline(InversionBaselinePipeline):
    EDITOR_KIND = "p2p"
    EDIT_METHOD = "directinversion+p2p"
