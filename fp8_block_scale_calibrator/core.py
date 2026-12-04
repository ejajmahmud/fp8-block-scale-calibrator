"""Pure-Python FP8 E4M3 and E5M2 block-wise scale calibration and SQNR evaluator."""
import math
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple


class FP8CalibrationError(ValueError):
    """Raised on invalid tensor inputs, block size, or calibration parameters."""


class FP8Format(str, Enum):
    E4M3 = "E4M3"
    E5M2 = "E5M2"

    @property
    def spec(self) -> Tuple[int, int, int, float]:
        """Returns (exp_bits, mantissa_bits, bias, max_finite_value)."""
        if self == FP8Format.E4M3:
            # OCP E4M3FN: exp_bits=4, mant_bits=3, bias=7, max=448.0 (exp=15, mant=6)
            return 4, 3, 7, 448.0
        # IEEE E5M2: exp_bits=5, mant_bits=2, bias=15, max=57344.0 (exp=30, mant=3)
        return 5, 2, 15, 57344.0


def quantize_scalar_fp8(value: float, fmt: FP8Format = FP8Format.E4M3) -> Tuple[float, bool, bool]:
    """
    Quantizes and dequantizes a scalar into FP8 E4M3 or E5M2 finite precision.
    Returns (dequantized_value, overflow_clamped, underflow_to_zero).
    """
    if math.isnan(value) or math.isinf(value):
        raise FP8CalibrationError("Input tensor must contain only finite numbers")
    if value == 0.0:
        return 0.0, False, False

    _, mant_bits, bias, max_val = fmt.spec
    sign = -1.0 if value < 0.0 else 1.0
    abs_v = abs(value)

    if abs_v > max_val:
        return sign * max_val, True, False

    min_normal = 2.0 ** (1 - bias)
    subnormal_step = 2.0 ** (1 - bias - mant_bits)

    if abs_v < min_normal:
        q_steps = round(abs_v / subnormal_step)
        if q_steps == 0:
            return 0.0, False, True
        max_sub_steps = (1 << mant_bits) - 1
        if q_steps > max_sub_steps:
            return sign * min_normal, False, False
        return sign * (q_steps * subnormal_step), False, False

    mant_frac, exp = math.frexp(abs_v)
    # math.frexp returns m in [0.5, 1.0) so abs_v = m * 2**exp = (2*m) * 2**(exp-1)
    norm_mant = mant_frac * 2.0
    unbiased_exp = exp - 1
    levels = 1 << mant_bits
    q_mant = round((norm_mant - 1.0) * levels) / levels
    if q_mant >= 1.0:
        q_mant = 0.0
        unbiased_exp += 1
    reconstructed = (1.0 + q_mant) * (2.0 ** unbiased_exp)
    if reconstructed > max_val:
        return sign * max_val, True, False
    return sign * reconstructed, False, False


@dataclass(frozen=True)
class CalibrationReport:
    fmt: FP8Format
    block_size: Optional[int]
    percentile: float
    num_elements: int
    block_scales: List[float]
    block_amax: List[float]
    mse: float
    rmse: float
    sqnr_db: float
    overflow_count: int
    overflow_rate: float
    underflow_count: int
    underflow_rate: float
    dequantized: List[float]


class FP8Calibrator:
    """Calibrates FP8 quantization scales and measures distortion/overflow risk."""

    @staticmethod
    def _percentile_abs(vals: Sequence[float], percentile: float) -> float:
        if not vals:
            return 0.0
        abs_sorted = sorted(abs(v) for v in vals)
        if percentile >= 100.0:
            return abs_sorted[-1]
        if percentile <= 0.0:
            return abs_sorted[0]
        pos = (len(abs_sorted) - 1) * (percentile / 100.0)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        if lo == hi:
            return abs_sorted[lo]
        frac = pos - lo
        return abs_sorted[lo] * (1.0 - frac) + abs_sorted[hi] * frac

    def calibrate_tensor(
        self,
        values: Sequence[float],
        fmt: FP8Format = FP8Format.E4M3,
        block_size: Optional[int] = None,
        percentile: float = 100.0,
    ) -> CalibrationReport:
        if not values:
            raise FP8CalibrationError("values must not be empty")
        if not (0.0 < percentile <= 100.0):
            raise FP8CalibrationError("percentile must be in (0, 100]")
        if block_size is not None and block_size < 1:
            raise FP8CalibrationError("block_size must be >= 1")

        _, _, _, fp8_max = fmt.spec
        n = len(values)
        step = n if block_size is None else block_size

        block_scales: List[float] = []
        block_amax: List[float] = []
        dequantized: List[float] = []
        overflow_count = 0
        underflow_count = 0

        for start in range(0, n, step):
            chunk = values[start : start + step]
            amax = self._percentile_abs(chunk, percentile)
            scale = (amax / fp8_max) if amax > 0.0 else 1.0
            block_amax.append(round(amax, 8))
            block_scales.append(scale)

            for v in chunk:
                scaled = v / scale
                q_scaled, ovf, udf = quantize_scalar_fp8(scaled, fmt=fmt)
                if ovf:
                    overflow_count += 1
                if udf:
                    underflow_count += 1
                dequantized.append(q_scaled * scale)

        signal_power = sum(v * v for v in values) / n
        noise_power = sum((v - q) ** 2 for v, q in zip(values, dequantized)) / n
        rmse = math.sqrt(noise_power)

        if noise_power == 0.0:
            sqnr_db = 99.99 if signal_power > 0.0 else 0.0
        elif signal_power == 0.0:
            sqnr_db = 0.0
        else:
            sqnr_db = 10.0 * math.log10(signal_power / noise_power)

        return CalibrationReport(
            fmt=fmt,
            block_size=block_size,
            percentile=percentile,
            num_elements=n,
            block_scales=block_scales,
            block_amax=block_amax,
            mse=noise_power,
            rmse=rmse,
            sqnr_db=sqnr_db,
            overflow_count=overflow_count,
            overflow_rate=overflow_count / n,
            underflow_count=underflow_count,
            underflow_rate=underflow_count / n,
            dequantized=dequantized,
        )

    def compare_configs(
        self,
        values: Sequence[float],
        formats: Sequence[FP8Format] = (FP8Format.E4M3, FP8Format.E5M2),
        block_sizes: Sequence[Optional[int]] = (None, 16),
        percentiles: Sequence[float] = (100.0, 99.5),
    ) -> List[CalibrationReport]:
        reports: List[CalibrationReport] = []
        for fmt in formats:
            for bs in block_sizes:
                for pct in percentiles:
                    reports.append(self.calibrate_tensor(values, fmt=fmt, block_size=bs, percentile=pct))
        reports.sort(key=lambda r: (-r.sqnr_db, r.mse))
        return reports
