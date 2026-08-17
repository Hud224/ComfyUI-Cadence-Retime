from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parents[1]


def load_module():
    package_name = "cadence_time_map_test_package"
    package_spec = importlib.util.spec_from_file_location(
        package_name,
        PACKAGE_DIR / "__init__.py",
        submodule_search_locations=[str(PACKAGE_DIR)],
    )
    if package_spec is None or package_spec.loader is None:
        raise RuntimeError("Could not load the Cadence Retime package.")
    package = importlib.util.module_from_spec(package_spec)
    sys.modules[package_name] = package
    package_spec.loader.exec_module(package)
    return sys.modules[f"{package_name}.time_map_core"]


class TimeMapCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_module()

    def test_linear_preset(self):
        positions = self.module.build_preset_positions(5, 5, "linear", 1.0)
        self.assertEqual(positions, [0.0, 1.0, 2.0, 3.0, 4.0])

    def test_all_presets_are_monotonic_and_hit_endpoints(self):
        for preset in self.module.PRESETS:
            with self.subTest(preset=preset):
                positions = self.module.build_preset_positions(17, 31, preset, 1.0)
                self.assertEqual(positions[0], 0.0)
                self.assertEqual(positions[-1], 16.0)
                self.assertTrue(
                    all(left <= right for left, right in zip(positions, positions[1:]))
                )

    def test_slow_middle_has_smaller_central_steps(self):
        positions = self.module.build_preset_positions(101, 101, "slow middle", 1.0)
        steps = [right - left for left, right in zip(positions, positions[1:])]
        self.assertLess(steps[49], steps[0])
        self.assertLess(steps[50], steps[-1])

    def test_custom_linear_curve(self):
        positions = self.module.build_control_point_positions(
            11,
            5,
            [[0, 0], [0.5, 0.25], [1, 1]],
            "linear",
        )
        self.assertEqual(positions, [0.0, 1.25, 2.5, 6.25, 10.0])

    def test_custom_smooth_curve_is_monotonic(self):
        positions = self.module.build_control_point_positions(
            20,
            61,
            [[0, 0], [0.2, 0.05], [0.55, 0.7], [1, 1]],
            "smooth",
        )
        self.assertEqual(positions[0], 0.0)
        self.assertEqual(positions[-1], 19.0)
        self.assertTrue(
            all(left <= right for left, right in zip(positions, positions[1:]))
        )

    def test_backward_curve_is_rejected(self):
        with self.assertRaises(self.module.RetimeMapError):
            self.module.build_control_point_positions(
                10,
                10,
                [[0, 0], [0.4, 0.7], [0.7, 0.5], [1, 1]],
                "smooth",
            )

    def test_single_output_uses_first_source_frame(self):
        preset = self.module.build_preset_positions(20, 1, "ease out", 1.0)
        custom = self.module.build_control_point_positions(
            20, 1, [[0, 0], [1, 1]], "smooth"
        )
        self.assertEqual(preset, [0.0])
        self.assertEqual(custom, [0.0])

    def test_constant_speed_curve_preserves_source_cadence(self):
        positions = self.module.build_speed_curve_positions(
            source_frame_count=11,
            source_fps=24.0,
            output_fps=24.0,
            output_frames=0,
            speed_points=[[0.0, 1.0], [1.0, 1.0]],
        )
        self.assertEqual(positions, [float(index) for index in range(11)])

    def test_half_speed_curve_doubles_duration(self):
        positions = self.module.build_speed_curve_positions(
            source_frame_count=11,
            source_fps=24.0,
            output_fps=24.0,
            output_frames=0,
            speed_points=[[0.0, 0.5], [1.0, 0.5]],
        )
        self.assertEqual(len(positions), 21)
        self.assertEqual(positions[0], 0.0)
        self.assertEqual(positions[-1], 10.0)

    def test_double_speed_curve_halves_duration(self):
        positions = self.module.build_speed_curve_positions(
            source_frame_count=11,
            source_fps=24.0,
            output_fps=24.0,
            output_frames=0,
            speed_points=[[0.0, 2.0], [1.0, 2.0]],
        )
        self.assertEqual(len(positions), 6)
        self.assertEqual(positions[0], 0.0)
        self.assertEqual(positions[-1], 10.0)

    def test_speed_curve_duration_lock_keeps_source_duration(self):
        positions = self.module.build_speed_curve_positions(
            source_frame_count=11,
            source_fps=24.0,
            output_fps=24.0,
            output_frames=0,
            speed_points=[[0.0, 0.5], [1.0, 0.5]],
            lock_duration=True,
        )
        self.assertEqual(len(positions), 11)

    def test_speed_curve_explicit_frame_count_wins(self):
        positions = self.module.build_speed_curve_positions(
            source_frame_count=11,
            source_fps=24.0,
            output_fps=24.0,
            output_frames=17,
            speed_points=[[0.0, 2.0], [1.0, 2.0]],
        )
        self.assertEqual(len(positions), 17)

    def test_speed_presets_are_monotonic_and_hit_endpoints(self):
        for preset in self.module.SPEED_PRESETS:
            if preset == "custom":
                continue
            with self.subTest(preset=preset):
                positions = self.module.build_speed_curve_positions(
                    source_frame_count=31,
                    source_fps=24.0,
                    output_fps=24.0,
                    output_frames=0,
                    speed_points=self.module.get_speed_preset_points(preset),
                )
                self.assertEqual(positions[0], 0.0)
                self.assertEqual(positions[-1], 30.0)
                self.assertTrue(
                    all(left <= right for left, right in zip(positions, positions[1:]))
                )


if __name__ == "__main__":
    unittest.main()
