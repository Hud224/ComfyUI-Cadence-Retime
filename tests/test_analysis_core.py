import math
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis_core import build_cadence_map, format_map_csv


def sampled_motion_variation(analysis):
    cumulative = [0.0]
    for value in analysis.smoothed_motion:
        cumulative.append(cumulative[-1] + value)

    def distance_at(position):
        low = min(int(math.floor(position)), len(cumulative) - 1)
        high = min(low + 1, len(cumulative) - 1)
        blend = position - low
        return cumulative[low] + (cumulative[high] - cumulative[low]) * blend

    distances = [
        distance_at(following) - distance_at(current)
        for current, following in zip(analysis.positions, analysis.positions[1:])
    ]
    mean = sum(distances) / len(distances)
    variance = sum((value - mean) ** 2 for value in distances) / len(distances)
    return math.sqrt(variance) / mean


class CadenceAnalysisTests(unittest.TestCase):
    def test_constant_motion_keeps_native_cadence(self):
        analysis = build_cadence_map(
            motion=[1.0] * 8,
            source_count=9,
            source_fps=24.0,
            output_fps=24.0,
            strength="standard",
            protect_static_edges=True,
        )

        self.assertEqual(analysis.positions, [float(index) for index in range(9)])

    def test_variable_motion_produces_monotonic_normalized_map(self):
        analysis = build_cadence_map(
            motion=[1.0, 1.0, 0.08, 0.08, 0.08, 1.0, 1.0, 1.0],
            source_count=9,
            source_fps=24.0,
            output_fps=24.0,
            strength="strong",
            protect_static_edges=False,
        )

        self.assertEqual(analysis.positions[0], 0.0)
        self.assertEqual(analysis.positions[-1], 8.0)
        self.assertLessEqual(len(analysis.positions), 9)
        self.assertTrue(
            all(
                current <= following
                for current, following in zip(
                    analysis.positions, analysis.positions[1:]
                )
            )
        )

    def test_strength_controls_global_linearization(self):
        motion = (
            [0.25, 0.30, 0.38, 0.50, 0.72, 1.00, 1.35, 1.75]
            + [2.20, 2.70, 2.30, 1.75, 1.10, 0.65, 0.35, 0.18]
            + [0.16, 0.20, 0.32, 0.55, 0.90, 1.40, 2.10, 2.80]
        )
        analyses = {
            strength: build_cadence_map(
                motion=motion,
                source_count=len(motion) + 1,
                source_fps=24.0,
                output_fps=24.0,
                strength=strength,
                protect_static_edges=False,
            )
            for strength in ("gentle", "standard", "strong")
        }

        gentle = sampled_motion_variation(analyses["gentle"])
        standard = sampled_motion_variation(analyses["standard"])
        strong = sampled_motion_variation(analyses["strong"])
        self.assertLess(strong, standard)
        self.assertLess(standard, gentle)
        self.assertLess(strong, 0.03)

    def test_sustained_static_start_and_settle_are_protected(self):
        analysis = build_cadence_map(
            motion=[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            source_count=11,
            source_fps=24.0,
            output_fps=24.0,
            strength="standard",
            protect_static_edges=True,
            minimum_static_frames=3,
        )

        self.assertEqual(analysis.active_start, 3)
        self.assertEqual(analysis.active_end, 7)
        self.assertEqual(analysis.positions[:4], [0.0, 1.0, 2.0, 3.0])
        self.assertEqual(analysis.positions[-4:], [7.0, 8.0, 9.0, 10.0])

    def test_map_csv_is_directly_reusable(self):
        text = format_map_csv([0.0, 0.5, 2.0])
        self.assertEqual(
            text,
            "output_frame,source_frame\n0,0.000000000\n1,0.500000000\n2,2.000000000",
        )


if __name__ == "__main__":
    unittest.main()
