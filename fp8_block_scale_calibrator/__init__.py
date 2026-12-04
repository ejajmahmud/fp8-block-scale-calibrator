"""FP8 Block Scale Calibrator: E4M3/E5M2 per-tensor and block-wise quantization calibration."""
from .core import (
    CalibrationReport,
    FP8CalibrationError,
    FP8Calibrator,
    FP8Format,
    quantize_scalar_fp8,
)
__version__ = "0.1.0"
