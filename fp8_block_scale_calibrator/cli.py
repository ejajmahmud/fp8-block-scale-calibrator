"""CLI entrypoint for FP8 Block Scale Calibrator."""
import argparse
import json
from typing import List, Optional
from .core import FP8CalibrationError, FP8Calibrator, FP8Format


_DEFAULT_TENSOR = [((i % 15) - 7) * 0.12 for i in range(62)] + [180.0, -210.0]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate FP8 E4M3/E5M2 per-tensor or block-wise scales.")
    parser.add_argument("--format", choices=["E4M3", "E5M2"], default="E4M3")
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--percentile", type=float, default=100.0)
    parser.add_argument("--values-json", type=str, default=None, help="JSON list of floats")
    args = parser.parse_args(argv)

    try:
        values = json.loads(args.values_json) if args.values_json else _DEFAULT_TENSOR
        block_size = None if args.block_size <= 0 else args.block_size
        rep = FP8Calibrator().calibrate_tensor(
            values,
            fmt=FP8Format(args.format),
            block_size=block_size,
            percentile=args.percentile,
        )
        print(json.dumps({
            "ok": True,
            "format": rep.fmt.value,
            "block_size": rep.block_size,
            "num_blocks": len(rep.block_scales),
            "sqnr_db": round(rep.sqnr_db, 3),
            "mse": round(rep.mse, 8),
            "overflow_count": rep.overflow_count,
            "underflow_count": rep.underflow_count,
        }, indent=2))
        return 0
    except (FP8CalibrationError, json.JSONDecodeError, ValueError, TypeError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
