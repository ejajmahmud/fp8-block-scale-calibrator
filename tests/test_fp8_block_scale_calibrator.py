import contextlib
import io
import json
import unittest
from fp8_block_scale_calibrator import (
    FP8CalibrationError,
    FP8Calibrator,
    FP8Format,
    quantize_scalar_fp8,
)
from fp8_block_scale_calibrator.cli import main


class TestFp8BlockScaleCalibrator(unittest.TestCase):
    def test_block_wise_beats_per_tensor_on_outlier_tensor(self):
        tensor = [0.001 * ((i % 9) - 4) for i in range(48)] + [250.0, -300.0] + [0.002 * i for i in range(14)]
        cal = FP8Calibrator()
        per_tensor = cal.calibrate_tensor(tensor, fmt=FP8Format.E4M3, block_size=None)
        block_wise = cal.calibrate_tensor(tensor, fmt=FP8Format.E4M3, block_size=16)
        self.assertGreater(block_wise.sqnr_db, per_tensor.sqnr_db)
        self.assertLess(block_wise.mse, per_tensor.mse)
        self.assertEqual(len(block_wise.block_scales), 4)

    def test_percentile_clipping_triggers_overflow_telemetry(self):
        tensor = [1.0] * 99 + [500.0]
        rep = FP8Calibrator().calibrate_tensor(tensor, fmt=FP8Format.E4M3, block_size=None, percentile=99.0)
        self.assertGreaterEqual(rep.overflow_count, 1)
        self.assertGreater(rep.overflow_rate, 0.0)

    def test_zero_tensor_and_e5m2_wide_dynamic_range(self):
        zeros = [0.0] * 16
        rep = FP8Calibrator().calibrate_tensor(zeros, fmt=FP8Format.E4M3)
        self.assertEqual(rep.block_scales, [1.0])
        self.assertEqual(rep.mse, 0.0)

        val_q, ovf, udf = quantize_scalar_fp8(1000.0, FP8Format.E4M3)
        self.assertTrue(ovf)
        self.assertEqual(val_q, 448.0)

        val_e5m2, ovf2, _ = quantize_scalar_fp8(1000.0, FP8Format.E5M2)
        self.assertFalse(ovf2)
        self.assertAlmostEqual(val_e5m2, 1024.0)
        self.assertFalse(udf)

    def test_invalid_inputs_raise(self):
        cal = FP8Calibrator()
        with self.assertRaises(FP8CalibrationError):
            cal.calibrate_tensor([])
        with self.assertRaises(FP8CalibrationError):
            cal.calibrate_tensor([1.0, float("nan")])
        with self.assertRaises(FP8CalibrationError):
            cal.calibrate_tensor([1.0, 2.0], percentile=0.0)

    def test_cli_main(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main(["--format", "E4M3", "--block-size", "16"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["ok"])
        self.assertGreater(payload["sqnr_db"], 20.0)


if __name__ == "__main__":
    unittest.main()
