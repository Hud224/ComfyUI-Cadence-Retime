from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


PACKAGE_DIR = Path(__file__).resolve().parents[1]


def load_package():
    spec = importlib.util.spec_from_file_location(
        "cadence_retime_test_package",
        PACKAGE_DIR / "__init__.py",
        submodule_search_locations=[str(PACKAGE_DIR)],
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load the Cadence Retime package.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class NodeRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError as exc:
            raise unittest.SkipTest("PyTorch is not installed in this Python runtime.") from exc
        cls.torch = torch
        cls.package = load_package()

    def test_public_metadata_and_legacy_workflow_compatibility(self):
        self.assertEqual(self.package.__version__, "0.1.0")
        self.assertEqual(
            self.package.NODE_DISPLAY_NAME_MAPPINGS["CadenceTwixtorStyleRetime"],
            "Cadence: Apply Frame Map",
        )
        self.assertEqual(
            self.package.NODE_DISPLAY_NAME_MAPPINGS["CadenceSelfContainedNormalize"],
            "Cadence: Normalize Motion",
        )
        self.assertIn("CadenceTwixtorStyleRetime", self.package.NODE_CLASS_MAPPINGS)
        self.assertEqual(
            self.package.NODE_CLASS_MAPPINGS["CadenceApplyTimeMapAudio"].RETURN_NAMES[-1],
            "retimed_audio",
        )

    def test_linear_fractional_sampling(self):
        source = self.torch.tensor([0.0, 1.0, 2.0]).reshape(3, 1, 1, 1)
        node = self.package.NODE_CLASS_MAPPINGS["CadenceTwixtorStyleRetime"]()

        output, info, fps = node.retime(
            source_images=source,
            source_frame_map="0, 0.5, 1.5, 2",
            sampling_mode="linear frame blend",
            motion_multiplier=0,
            output_fps=24.0,
            clamp_out_of_range=True,
        )

        self.assertEqual(output.flatten().tolist(), [0.0, 0.5, 1.5, 2.0])
        self.assertIn("linear source-frame blend", info)
        self.assertEqual(fps, 24.0)

    def test_dense_motion_batch_sampling(self):
        source = self.torch.tensor([0.0, 1.0, 2.0]).reshape(3, 1, 1, 1)
        dense = self.torch.arange(0.0, 9.0).reshape(9, 1, 1, 1)
        node = self.package.NODE_CLASS_MAPPINGS["CadenceTwixtorStyleRetime"]()

        output, info, _ = node.retime(
            source_images=source,
            source_frame_map="0, 0.25, 1.5, 2",
            sampling_mode="optical-flow batch",
            motion_multiplier=0,
            output_fps=24.0,
            clamp_out_of_range=True,
            motion_interpolated_images=dense,
        )

        self.assertEqual(output.flatten().tolist(), [0.0, 1.0, 6.0, 2.0])
        self.assertIn("temporal scale 4", info)

    def test_dense_sampling_preserves_exact_original_frames(self):
        source = self.torch.tensor([100.0, 200.0, 300.0]).reshape(3, 1, 1, 1)
        dense = self.torch.arange(0.0, 9.0).reshape(9, 1, 1, 1)
        node = self.package.NODE_CLASS_MAPPINGS["CadenceApplyTimeMap"]()

        output, info, _ = node.apply(
            source_images=source,
            time_map=[0.0, 0.25, 1.0, 1.5, 2.0],
            sampling_mode="auto",
            motion_multiplier=0,
            output_fps=24.0,
            clamp_out_of_range=True,
            motion_interpolated_images=dense,
        )

        self.assertEqual(
            output.flatten().tolist(), [100.0, 1.0, 200.0, 6.0, 300.0]
        )
        self.assertIn("3 exact positions use untouched source frames", info)
        self.assertIn("2 fractional positions use the dense interpolation batch", info)

    def test_skip_assist_uses_only_the_selected_vfi_midpoints(self):
        source = self.torch.arange(100.0, 105.0).reshape(5, 1, 1, 1)
        dense = self.torch.arange(17.0).reshape(17, 1, 1, 1)
        node = self.package.NODE_CLASS_MAPPINGS["CadenceSkipAssist"]()

        with patch(
            f"{self.package.__name__}.skip_assist.detect_skipped_transitions",
            return_value=[1, 2],
        ):
            output, fps, info, positions, retimed_audio = node.repair(
                source, 24.0, "standard", dense
            )
            with self.assertRaisesRegex(ValueError, "even-multiplier VFI batch"):
                node.repair(source, 24.0, "standard", dense[:13])

        self.assertEqual(output.flatten().tolist(), [100, 101, 6, 102, 10, 103, 104])
        self.assertEqual(positions, [0, 1, 1.5, 2, 2.5, 3, 4])
        self.assertEqual(fps, 24.0)
        self.assertIn("Inserted 2 via x4 VFI", info)
        self.assertIsNone(retimed_audio)

    def test_skip_assist_returns_original_batch_if_no_gaps(self):
        source = self.torch.zeros((2, 16, 16, 3))
        audio = {"waveform": self.torch.zeros((1, 1, 1280)), "sample_rate": 16000}
        node = self.package.NODE_CLASS_MAPPINGS["CadenceSkipAssist"]()

        output, fps, info, positions, retimed_audio = node.repair(
            source, 25.0, "standard", audio=audio
        )

        self.assertIs(output, source)
        self.assertEqual(fps, 25.0)
        self.assertEqual(positions, [0, 1])
        self.assertIn("No skips detected", info)
        self.assertIs(retimed_audio, audio)

    def test_skip_assist_audio_matches_video_duration_and_preserves_pitch(self):
        torch = self.torch
        source = torch.zeros((72, 1, 1, 1))
        sample_rate = 16000
        frequency = 400
        samples = torch.arange(3 * sample_rate, dtype=torch.float64)
        tone = torch.sin(samples * (2 * torch.pi * frequency / sample_rate)).float()
        waveform = torch.stack((tone, -tone)).unsqueeze(0)
        audio = {"waveform": waveform, "sample_rate": sample_rate, "label": "sync"}
        node = self.package.NODE_CLASS_MAPPINGS["CadenceSkipAssist"]()

        with patch(
            f"{self.package.__name__}.skip_assist.detect_skipped_transitions",
            return_value=[23, 47],
        ):
            repaired, fps, info, _, retimed_audio = node.repair(
                source, 24.0, "standard", audio=audio
            )

        stretched = retimed_audio["waveform"]
        self.assertEqual(stretched.shape, (1, 2, round(len(repaired) * sample_rate / fps)))
        self.assertEqual(retimed_audio["sample_rate"], sample_rate)
        self.assertEqual(retimed_audio["label"], "sync")
        self.assertIn("pitch preservation", info)
        self.assertTrue(torch.equal(
            stretched[..., :sample_rate // 2], waveform[..., :sample_rate // 2]
        ))
        self.assertTrue(torch.equal(
            stretched[..., -sample_rate // 2:], waveform[..., -sample_rate // 2:]
        ))
        self.assertTrue(torch.allclose(stretched[:, 0], -stretched[:, 1]))

        # At the first repair the previous varispeed method would halve the pitch.
        section = stretched[0, 0, 15600:16400]
        spectrum = torch.fft.rfft(section * torch.hann_window(len(section)))
        peak_frequency = int(spectrum.abs().argmax()) * sample_rate / len(section)
        self.assertAlmostEqual(peak_frequency, frequency, delta=20)

    def test_skip_assist_accepts_a_silent_video_audio_output(self):
        from collections.abc import Mapping

        class SilentVideoAudio(Mapping):
            def __getitem__(self, key):
                raise RuntimeError(
                    "VHS failed to extract audio from silent.mp4:\n"
                    "Output file does not contain any stream"
                )

            def __iter__(self):
                return iter(("waveform", "sample_rate"))

            def __len__(self):
                return 2

        node = self.package.NODE_CLASS_MAPPINGS["CadenceSkipAssist"]()
        source = self.torch.zeros((4, 1, 1, 1))
        with patch(
            f"{self.package.__name__}.skip_assist.detect_skipped_transitions", return_value=[1]
        ):
            repaired, _, _, _, retimed_audio = node.repair(
                source, 24.0, "standard", audio=SilentVideoAudio()
            )

        self.assertEqual(len(repaired), 5)
        self.assertIsNone(retimed_audio)

    def test_preset_graph_and_apply_nodes(self):
        source = self.torch.arange(0.0, 5.0).reshape(5, 1, 1, 1)
        preset_node = self.package.NODE_CLASS_MAPPINGS["CadencePresetTimeMap"]()
        graph_node = self.package.NODE_CLASS_MAPPINGS["CadenceTimeMapGraph"]()
        apply_node = self.package.NODE_CLASS_MAPPINGS["CadenceApplyTimeMap"]()

        preset_map, _, preset_info = preset_node.build(
            source_images=source,
            output_frames=9,
            preset="ease in + out",
            strength=0.75,
        )
        graph_map, _, graph_info = graph_node.build(
            source_images=source,
            output_frames=9,
            interpolation="linear",
            control_points="[[0,0],[0.5,0.25],[1,1]]",
        )
        output, apply_info, fps = apply_node.apply(
            source_images=source,
            time_map=graph_map,
            sampling_mode="linear frame blend",
            motion_multiplier=0,
            output_fps=24.0,
            clamp_out_of_range=True,
        )

        self.assertEqual(len(preset_map), 9)
        self.assertEqual(preset_map[0], 0.0)
        self.assertEqual(preset_map[-1], 4.0)
        self.assertIn("ease in + out preset", preset_info)
        self.assertEqual(len(graph_map), 9)
        self.assertEqual(float(output[0].item()), 0.0)
        self.assertEqual(float(output[-1].item()), 4.0)
        self.assertIn("linear custom curve", graph_info)
        self.assertIn("Applied 9-frame time map", apply_info)
        self.assertEqual(fps, 24.0)

    def test_speed_curve_node_derives_duration(self):
        source = self.torch.arange(0.0, 11.0).reshape(11, 1, 1, 1)
        node = self.package.NODE_CLASS_MAPPINGS["CadenceSpeedCurve"]()

        time_map, csv_text, info, fps = node.build(
            source_images=source,
            source_fps=24.0,
            output_fps=24.0,
            preset="custom",
            output_frames=0,
            lock_duration=False,
            interpolation="linear",
            speed_points="[[0,0.5],[1,0.5]]",
        )

        self.assertEqual(len(time_map), 21)
        self.assertEqual(time_map[0], 0.0)
        self.assertEqual(time_map[-1], 10.0)
        self.assertTrue(csv_text.startswith("output_frame,source_frame\n"))
        self.assertIn("effective duration 2x", info)
        self.assertEqual(fps, 24.0)

    def test_audio_aware_apply_preserves_identity_audio(self):
        source = self.torch.arange(0.0, 3.0).reshape(3, 1, 1, 1)
        waveform = self.torch.arange(0.0, 3000.0).reshape(1, 1, 3000)
        audio = {"waveform": waveform, "sample_rate": 24000}
        node = self.package.NODE_CLASS_MAPPINGS["CadenceApplyTimeMapAudio"]()

        output, info, fps, output_audio = node.apply(
            source_images=source,
            time_map=[0.0, 1.0, 2.0],
            sampling_mode="linear frame blend",
            motion_multiplier=0,
            source_fps=24.0,
            output_fps=24.0,
            audio_mode="retime (varispeed)",
            clamp_out_of_range=True,
            audio=audio,
        )

        self.assertEqual(output.flatten().tolist(), [0.0, 1.0, 2.0])
        self.assertEqual(output_audio["waveform"].shape[-1], 3000)
        self.assertTrue(
            self.torch.allclose(output_audio["waveform"], waveform, atol=1e-5)
        )
        self.assertIn("synchronized varispeed", info)
        self.assertEqual(fps, 24.0)

    def test_audio_aware_apply_matches_slow_picture_duration(self):
        source = self.torch.arange(0.0, 3.0).reshape(3, 1, 1, 1)
        waveform = self.torch.arange(0.0, 3000.0).reshape(1, 1, 3000)
        audio = {"waveform": waveform, "sample_rate": 24000}
        node = self.package.NODE_CLASS_MAPPINGS["CadenceApplyTimeMapAudio"]()

        _, _, _, output_audio = node.apply(
            source_images=source,
            time_map=[0.0, 0.5, 1.0, 1.5, 2.0],
            sampling_mode="linear frame blend",
            motion_multiplier=0,
            source_fps=24.0,
            output_fps=24.0,
            audio_mode="retime (varispeed)",
            clamp_out_of_range=True,
            audio=audio,
        )

        self.assertEqual(output_audio["waveform"].shape[-1], 5000)

    def test_direct_csv_socket_takes_priority(self):
        source = self.torch.tensor([0.0, 1.0, 2.0]).reshape(3, 1, 1, 1)
        node = self.package.NODE_CLASS_MAPPINGS["CadenceTwixtorStyleRetime"]()
        csv_data = b"output_frame,source_frame\r\n0,0.0\r\n1,0.5\r\n2,2.0\r\n"

        output, _, _ = node.retime(
            source_images=source,
            source_frame_map="99",
            sampling_mode="linear frame blend",
            motion_multiplier=0,
            output_fps=24.0,
            clamp_out_of_range=True,
            source_frame_map_csv=csv_data,
        )

        self.assertEqual(output.flatten().tolist(), [0.0, 0.5, 2.0])

    def test_direct_cadence_map_takes_priority(self):
        source = self.torch.tensor([0.0, 1.0, 2.0]).reshape(3, 1, 1, 1)
        node = self.package.NODE_CLASS_MAPPINGS["CadenceTwixtorStyleRetime"]()

        output, _, _ = node.retime(
            source_images=source,
            source_frame_map="99",
            sampling_mode="linear frame blend",
            motion_multiplier=0,
            output_fps=24.0,
            clamp_out_of_range=True,
            cadence_map=[0.0, 0.5, 2.0],
            source_frame_map_csv=b"output_frame,source_frame\n0,99\n",
        )

        self.assertEqual(output.flatten().tolist(), [0.0, 0.5, 2.0])

    def test_native_analyzer_outputs_reusable_map(self):
        source = self.torch.zeros((5, 16, 16, 3), dtype=self.torch.float32)
        source[:, 4:12, 4:12, :] = self.torch.arange(5).reshape(5, 1, 1, 1) / 4.0
        node = self.package.NODE_CLASS_MAPPINGS["CadenceAnalyze"]()

        cadence_map, csv_text, info, fps = node.analyze(
            source_images=source,
            source_fps=24.0,
            output_fps=24.0,
            strength="standard",
            protect_static_edges=True,
            minimum_static_frames=3,
            preserve_start_seconds=0.0,
            preserve_end_seconds=0.0,
            analysis_resolution=96,
        )

        self.assertEqual(cadence_map[0], 0.0)
        self.assertEqual(cadence_map[-1], 4.0)
        self.assertTrue(csv_text.startswith("output_frame,source_frame\n"))
        self.assertIn("Analyzed 5 source frames", info)
        self.assertEqual(fps, 24.0)

    def test_self_contained_normalize_runs_without_external_map(self):
        source = self.torch.arange(0.0, 5.0).reshape(5, 1, 1, 1)
        node = self.package.NODE_CLASS_MAPPINGS["CadenceSelfContainedNormalize"]()

        output, csv_text, info, fps = node.normalize(
            source_images=source,
            source_fps=24.0,
            output_fps=24.0,
            strength="standard",
            protect_static_edges=True,
            minimum_static_frames=3,
            preserve_start_seconds=0.0,
            preserve_end_seconds=0.0,
            analysis_resolution=96,
            sampling_mode="linear frame blend",
            motion_multiplier=0,
            clamp_out_of_range=True,
        )

        self.assertEqual(output.shape[1:], source.shape[1:])
        self.assertEqual(float(output[0].item()), 0.0)
        self.assertEqual(float(output[-1].item()), 4.0)
        self.assertTrue(csv_text.startswith("output_frame,source_frame\n"))
        self.assertIn("linear source-frame blend", info)
        self.assertEqual(fps, 24.0)


if __name__ == "__main__":
    unittest.main()
