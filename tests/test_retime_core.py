import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from retime_core import RetimeMapError, build_sample_plan, parse_source_positions


class ParseSourcePositionsTests(unittest.TestCase):
    def test_plain_values(self):
        self.assertEqual(parse_source_positions("0, 1.5\n2 3"), [0.0, 1.5, 2.0, 3.0])

    def test_json_values(self):
        self.assertEqual(parse_source_positions("[0, 0.5, 2]"), [0.0, 0.5, 2.0])

    def test_csv_values(self):
        text = "output_frame,source_frame,phase\n0,0.0,move\n1,1.25,move\n"
        self.assertEqual(parse_source_positions(text), [0.0, 1.25])

    def test_raw_csv_bytes(self):
        data = b"output_frame,source_frame,phase\r\n0,0.0,move\r\n1,1.25,move\r\n"
        self.assertEqual(parse_source_positions(data), [0.0, 1.25])

    def test_stringified_csv_bytes(self):
        data = b"output_frame,source_frame,phase\r\n0,0.0,move\r\n1,1.25,move\r\n"
        self.assertEqual(parse_source_positions(repr(data)), [0.0, 1.25])

    def test_csv_path(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "retime_map.csv"
            path.write_text(
                "output_frame,source_frame\n0,0.0\n1,1.75\n", encoding="utf-8"
            )
            self.assertEqual(parse_source_positions(str(path)), [0.0, 1.75])


class SamplePlanTests(unittest.TestCase):
    def test_direct_fractional_plan(self):
        plan, scale, _ = build_sample_plan([0.0, 1.25, 3.0], 4)
        self.assertEqual(scale, 1.0)
        self.assertEqual((plan[1].low, plan[1].high), (1, 2))
        self.assertAlmostEqual(plan[1].blend, 0.25)

    def test_infers_dense_endpoint_scale(self):
        plan, scale, _ = build_sample_plan(
            [0.0, 1.5, 3.0], source_frame_count=4, sample_frame_count=25
        )
        self.assertEqual(scale, 8.0)
        self.assertEqual((plan[1].low, plan[1].high, plan[1].blend), (12, 13, 0.0))
        self.assertEqual(plan[-1].low, 24)

    def test_explicit_motion_multiplier(self):
        plan, scale, _ = build_sample_plan(
            [1.125],
            source_frame_count=4,
            sample_frame_count=32,
            motion_multiplier=8,
        )
        self.assertEqual(scale, 8.0)
        self.assertEqual((plan[0].low, plan[0].high, plan[0].blend), (9, 10, 0.0))

    def test_clamps_positions(self):
        plan, _, positions = build_sample_plan([-1.0, 5.0], 4, clamp_positions=True)
        self.assertEqual(positions, [0.0, 3.0])
        self.assertEqual((plan[0].low, plan[-1].low), (0, 3))

    def test_rejects_positions_when_clamp_is_off(self):
        with self.assertRaises(RetimeMapError):
            build_sample_plan([4.0], 4, clamp_positions=False)


if __name__ == "__main__":
    unittest.main()
