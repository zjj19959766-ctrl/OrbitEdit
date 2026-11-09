"""Direct Inversion + MasaCtrl PIE-Bench pipeline."""
try:
    from ._inversion_baseline_adapter import InversionBaselinePipeline
except ImportError:
    from _inversion_baseline_adapter import InversionBaselinePipeline


class ChordEditPipeline(InversionBaselinePipeline):
    EDITOR_KIND = "masactrl"
    EDIT_METHOD = "directinversion+masactrl"
