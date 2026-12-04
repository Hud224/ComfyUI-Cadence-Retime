from __future__ import annotations

from .analysis_core import analyze_image_batch, format_analysis_info, format_map_csv
from .retime_core import RetimeMapError, build_sample_plan, parse_source_positions
from .skip_assist import CadenceSkipAssist
from .time_map_core import (
    PRESETS,
    SPEED_PRESETS,
    build_control_point_positions,
    build_preset_positions,
    build_speed_curve_positions,
    get_speed_preset_points,
    speed_curve_duration_ratio,
)


SAMPLING_MODES = [
    "auto",
    "optical-flow batch",
    "linear frame blend",
    "nearest frame",
]


def _analysis_input_types():
    return {
        "source_images": (
            "IMAGE",
            {
                "tooltip": (
                    "Untouched source video frames. Cadence analysis runs directly "
                    "on this ComfyUI image batch."
                )
            },
        ),
        "source_fps": (
            "FLOAT",
            {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.001},
        ),
        "output_fps": (
            "FLOAT",
            {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.001},
        ),
        "strength": (
            ["gentle", "standard", "strong"],
            {"default": "standard"},
        ),
        "protect_static_edges": (
            "BOOLEAN",
            {
                "default": False,
                "tooltip": (
                    "Optionally preserve sustained static starts and end settles. "
                    "Leave off to linearize the full clip as strongly as possible."
                ),
            },
        ),
        "minimum_static_frames": (
            "INT",
            {
                "default": 3,
                "min": 3,
                "max": 48,
                "step": 1,
                "tooltip": (
                    "A static edge must last at least this many transitions before "
                    "it is protected."
                ),
            },
        ),
        "preserve_start_seconds": (
            "FLOAT",
            {
                "default": 0.0,
                "min": 0.0,
                "max": 30.0,
                "step": 0.001,
                "tooltip": "Optional manual static/ease protection at the start.",
            },
        ),
        "preserve_end_seconds": (
            "FLOAT",
            {
                "default": 0.0,
                "min": 0.0,
                "max": 30.0,
                "step": 0.001,
                "tooltip": "Optional manual settle protection at the end.",
            },
        ),
        "analysis_resolution": (
            "INT",
            {
                "default": 256,
                "min": 96,
                "max": 768,
                "step": 32,
                "tooltip": (
                    "Longest-side resolution used only for motion analysis. This "
                    "does not change output image resolution."
                ),
            },
        ),
    }


def _sample_images(
    source_images,
    positions,
    sampling_mode,
    motion_multiplier,
    clamp_out_of_range,
    motion_interpolated_images=None,
):
    import torch

    source_count = int(source_images.shape[0])
    use_motion = sampling_mode == "optical-flow batch" or (
        sampling_mode == "auto" and motion_interpolated_images is not None
    )
    if use_motion and motion_interpolated_images is None:
        raise RetimeMapError(
            "Optical-flow batch mode needs motion_interpolated_images from an "
            "upstream RIFE/GMFSS/VFI node."
        )

    sample_images = motion_interpolated_images if use_motion else source_images
    sample_count = int(sample_images.shape[0])
    plan, scale, clamped_positions = build_sample_plan(
        positions,
        source_frame_count=source_count,
        sample_frame_count=sample_count if use_motion else None,
        motion_multiplier=int(motion_multiplier) if use_motion else 0,
        clamp_positions=bool(clamp_out_of_range),
    )

    if sampling_mode == "nearest frame":
        indices = [point.high if point.blend >= 0.5 else point.low for point in plan]
        index_tensor = torch.tensor(
            indices, dtype=torch.long, device=sample_images.device
        )
        output = sample_images.index_select(0, index_tensor)
        effective_mode = "nearest source-frame sampling"
    else:
        low_tensor = torch.tensor(
            [point.low for point in plan],
            dtype=torch.long,
            device=sample_images.device,
        )
        high_tensor = torch.tensor(
            [point.high for point in plan],
            dtype=torch.long,
            device=sample_images.device,
        )
        blend_tensor = torch.tensor(
            [point.blend for point in plan],
            dtype=sample_images.dtype,
            device=sample_images.device,
        ).reshape((-1, 1, 1, 1))
        low_images = sample_images.index_select(0, low_tensor)
        high_images = sample_images.index_select(0, high_tensor)
        output = low_images + (high_images - low_images) * blend_tensor
        effective_mode = (
            "optical-flow dense-batch sampling"
            if use_motion
            else "linear source-frame blend"
        )

    exact_source_count = 0
    if use_motion:
        exact_slots = []
        exact_indices = []
        for slot, position in enumerate(clamped_positions):
            nearest = round(position)
            if abs(position - nearest) <= 1e-7:
                exact_slots.append(slot)
                exact_indices.append(int(nearest))
        if exact_slots:
            output = output.clone()
            slot_tensor = torch.tensor(
                exact_slots, dtype=torch.long, device=output.device
            )
            source_tensor = torch.tensor(
                exact_indices, dtype=torch.long, device=source_images.device
            )
            originals = source_images.index_select(0, source_tensor).to(
                device=output.device, dtype=output.dtype
            )
            output.index_copy_(0, slot_tensor, originals)
            exact_source_count = len(exact_slots)

    sampling_info = (
        f"{len(clamped_positions)} output frames; source batch {source_count} frames; "
        f"{effective_mode}; sample batch {sample_count} frames; temporal scale "
        f"{scale:.6g}; source range {min(clamped_positions):.6g}-"
        f"{max(clamped_positions):.6g}."
    )
    if use_motion:
        sampling_info += (
            f" {exact_source_count} exact positions use untouched source frames; "
            f"{len(clamped_positions) - exact_source_count} fractional positions "
            "use the dense interpolation batch."
        )
    return output, sampling_info


def _retime_audio_varispeed(
    audio,
    positions,
    source_fps,
    output_fps,
):
    """Resample ComfyUI AUDIO with the same variable source-frame map as picture."""
    if audio is None:
        return None

    import torch

    waveform = audio.get("waveform")
    sample_rate = int(audio.get("sample_rate", 0))
    if waveform is None or sample_rate <= 0:
        raise RetimeMapError("Audio must contain a waveform and valid sample rate.")
    if waveform.ndim != 3:
        raise RetimeMapError("Audio waveform must use [batch, channels, samples].")
    if source_fps <= 0.0 or output_fps <= 0.0:
        raise RetimeMapError("Source and output FPS must be greater than zero.")
    if not positions:
        raise RetimeMapError("The time map is empty.")

    source_sample_count = int(waveform.shape[-1])
    if source_sample_count == 0:
        return dict(audio)

    target_sample_count = max(
        1, int(round(len(positions) * sample_rate / float(output_fps)))
    )
    map_tensor = torch.tensor(
        positions, dtype=torch.float64, device=waveform.device
    )
    if len(positions) > 1:
        tail_step = max(0.0, float(positions[-1]) - float(positions[-2]))
    else:
        tail_step = float(source_fps) / float(output_fps)
    tail_position = float(positions[-1]) + tail_step
    map_tensor = torch.cat(
        [
            map_tensor,
            torch.tensor([tail_position], dtype=torch.float64, device=waveform.device),
        ]
    )

    output_coordinates = (
        torch.arange(target_sample_count, dtype=torch.float64, device=waveform.device)
        * float(output_fps)
        / float(sample_rate)
    )
    low_frames = torch.floor(output_coordinates).to(torch.long)
    low_frames = low_frames.clamp(0, len(positions) - 1)
    amounts = output_coordinates - low_frames.to(torch.float64)
    source_frame_positions = (
        map_tensor.index_select(0, low_frames) * (1.0 - amounts)
        + map_tensor.index_select(0, low_frames + 1) * amounts
    )
    source_sample_positions = (
        source_frame_positions * float(sample_rate) / float(source_fps)
    ).clamp(0.0, float(source_sample_count - 1))
    low_samples = torch.floor(source_sample_positions).to(torch.long)
    high_samples = (low_samples + 1).clamp(max=source_sample_count - 1)
    blends = (source_sample_positions - low_samples.to(torch.float64)).to(
        waveform.dtype
    ).reshape((1, 1, -1))

    low_audio = waveform.index_select(-1, low_samples)
    high_audio = waveform.index_select(-1, high_samples)
    retimed_waveform = low_audio + (high_audio - low_audio) * blends
    result = dict(audio)
    result["waveform"] = retimed_waveform
    result["sample_rate"] = sample_rate
    return result


def _time_map_source_input():
    return (
        "IMAGE",
        {
            "tooltip": (
                "The source batch supplies the source-frame count used to build "
                "the normalized time map."
            )
        },
    )


def _output_frames_input():
    return (
        "INT",
        {
            "default": 0,
            "min": 0,
            "max": 100000,
            "step": 1,
            "tooltip": "0 keeps the same frame count as the source batch.",
        },
    )


class CadencePresetTimeMap:
    """Build a reusable source-frame map from a speed-ramp preset."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source_images": _time_map_source_input(),
                "output_frames": _output_frames_input(),
                "preset": (PRESETS, {"default": "linear"}),
                "strength": (
                    "FLOAT",
                    {"default": 0.65, "min": 0.0, "max": 1.0, "step": 0.01},
                ),
            }
        }

    RETURN_TYPES = ("CADENCE_MAP", "STRING", "STRING")
    RETURN_NAMES = ("time_map", "source_frame_map_csv", "map_info")
    FUNCTION = "build"
    CATEGORY = "Cadence Retime/Maps"
    DESCRIPTION = (
        "Create a monotonic retime map from a reusable speed preset. Connect "
        "the result to Cadence: Apply Retime."
    )

    def build(self, source_images, output_frames, preset, strength):
        source_count = int(source_images.shape[0])
        positions = build_preset_positions(
            source_frame_count=source_count,
            output_frames=output_frames,
            preset=preset,
            strength=strength,
        )
        info = (
            f"{preset} preset at {float(strength):.0%}; {source_count} source "
            f"frames to {len(positions)} output frames."
        )
        return (positions, format_map_csv(positions), info)


class CadenceTimeMapGraph:
    """Build a reusable source-frame map from editable normalized points."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source_images": _time_map_source_input(),
                "output_frames": _output_frames_input(),
                "interpolation": (["smooth", "linear"], {"default": "smooth"}),
                "control_points": (
                    "STRING",
                    {
                        "default": "[[0.0,0.0],[1.0,1.0]]",
                        "multiline": False,
                        "dynamicPrompts": False,
                        "tooltip": (
                            "Normalized [output time, source time] points. Use the "
                            "Open Curve Editor button or edit the JSON directly."
                        ),
                    },
                ),
            }
        }

    RETURN_TYPES = ("CADENCE_MAP", "STRING", "STRING")
    RETURN_NAMES = ("time_map", "source_frame_map_csv", "map_info")
    FUNCTION = "build"
    CATEGORY = "Cadence Retime/Maps"
    DESCRIPTION = (
        "Draw source time against output time with a visual graph editor. Use "
        "this source-position curve when direct frame mapping is preferable."
    )

    def build(
        self, source_images, output_frames, interpolation, control_points
    ):
        source_count = int(source_images.shape[0])
        positions = build_control_point_positions(
            source_frame_count=source_count,
            output_frames=output_frames,
            control_points=control_points,
            interpolation=interpolation,
        )
        info = (
            f"{interpolation} custom curve; {source_count} source frames to "
            f"{len(positions)} output frames."
        )
        return (positions, format_map_csv(positions), info)


class CadenceSpeedCurve:
    """Build a duration-aware time map from an editable playback-speed curve."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source_images": _time_map_source_input(),
                "source_fps": (
                    "FLOAT",
                    {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.001},
                ),
                "output_fps": (
                    "FLOAT",
                    {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.001},
                ),
                "preset": (SPEED_PRESETS, {"default": "constant 1x"}),
                "output_frames": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 100000,
                        "step": 1,
                        "tooltip": (
                            "0 derives output duration from the speed curve. A positive "
                            "value explicitly overrides the output frame count."
                        ),
                    },
                ),
                "lock_duration": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": (
                            "Globally normalize the speed curve so the output keeps the "
                            "source duration."
                        ),
                    },
                ),
                "interpolation": (["smooth", "linear"], {"default": "smooth"}),
                "speed_points": (
                    "STRING",
                    {
                        "default": "[[0.0,1.0],[1.0,1.0]]",
                        "multiline": False,
                        "dynamicPrompts": False,
                        "tooltip": (
                            "Normalized [source progress, playback speed] points. Use "
                            "the Edit Speed Curve button or edit the JSON directly."
                        ),
                    },
                ),
            }
        }

    RETURN_TYPES = ("CADENCE_MAP", "STRING", "STRING", "FLOAT")
    RETURN_NAMES = (
        "time_map",
        "source_frame_map_csv",
        "map_info",
        "output_fps",
    )
    FUNCTION = "build"
    CATEGORY = "Cadence Retime/Maps"
    DESCRIPTION = (
        "Draw playback speed over source progress. The center line is 1x; above "
        "is faster and below is slower. Duration follows the curve unless locked."
    )

    def build(
        self,
        source_images,
        source_fps,
        output_fps,
        preset,
        output_frames,
        lock_duration,
        interpolation,
        speed_points,
    ):
        source_count = int(source_images.shape[0])
        resolved_points = (
            speed_points if preset == "custom" else get_speed_preset_points(preset)
        )
        duration_ratio = speed_curve_duration_ratio(
            resolved_points, interpolation=interpolation
        )
        positions = build_speed_curve_positions(
            source_frame_count=source_count,
            source_fps=source_fps,
            output_fps=output_fps,
            output_frames=output_frames,
            speed_points=resolved_points,
            interpolation=interpolation,
            lock_duration=lock_duration,
        )
        effective_ratio = 1.0 if lock_duration else duration_ratio
        override = " explicit frame-count override;" if int(output_frames) > 0 else ""
        info = (
            f"{preset} speed curve; {interpolation}; raw duration "
            f"{duration_ratio:.4g}x; effective duration {effective_ratio:.4g}x;"
            f"{override} {source_count} source frames to {len(positions)} output frames."
        )
        return (positions, format_map_csv(positions), info, float(output_fps))


class CadenceApplyTimeMap:
    """Apply a reusable time map to source and optional dense VFI batches."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source_images": ("IMAGE",),
                "time_map": ("CADENCE_MAP",),
                "sampling_mode": (SAMPLING_MODES, {"default": "auto"}),
                "motion_multiplier": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 64,
                        "step": 1,
                        "tooltip": (
                            "0 infers dense spacing. Otherwise match the upstream "
                            "RIFE/GMFSS multiplier."
                        ),
                    },
                ),
                "output_fps": (
                    "FLOAT",
                    {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.001},
                ),
                "clamp_out_of_range": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "motion_interpolated_images": (
                    "IMAGE",
                    {
                        "tooltip": (
                            "Optional x4/x8 VFI batch. Fractional positions use "
                            "these frames while integer positions use untouched "
                            "source frames."
                        )
                    },
                )
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING", "FLOAT")
    RETURN_NAMES = ("retimed_images", "retime_info", "output_fps")
    FUNCTION = "apply"
    CATEGORY = "Cadence Retime/Apply"
    DESCRIPTION = (
        "Apply any Cadence retime map. A connected dense VFI batch supplies "
        "fractional timing only where the curve needs it."
    )

    def apply(
        self,
        source_images,
        time_map,
        sampling_mode,
        motion_multiplier,
        output_fps,
        clamp_out_of_range,
        motion_interpolated_images=None,
    ):
        positions = parse_source_positions(time_map)
        output, sampling_info = _sample_images(
            source_images=source_images,
            positions=positions,
            sampling_mode=sampling_mode,
            motion_multiplier=motion_multiplier,
            clamp_out_of_range=clamp_out_of_range,
            motion_interpolated_images=motion_interpolated_images,
        )
        return (
            output,
            f"Applied {len(positions)}-frame time map. {sampling_info}",
            float(output_fps),
        )


class CadenceApplyTimeMapAudio:
    """Apply one time map to picture and an optional synchronized audio stream."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source_images": ("IMAGE",),
                "time_map": ("CADENCE_MAP",),
                "sampling_mode": (SAMPLING_MODES, {"default": "auto"}),
                "motion_multiplier": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 64,
                        "step": 1,
                        "tooltip": (
                            "0 infers dense spacing. Otherwise match the upstream "
                            "RIFE/GMFSS multiplier."
                        ),
                    },
                ),
                "source_fps": (
                    "FLOAT",
                    {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.001},
                ),
                "output_fps": (
                    "FLOAT",
                    {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.001},
                ),
                "audio_mode": (
                    ["retime (varispeed)", "passthrough"],
                    {
                        "default": "retime (varispeed)",
                        "tooltip": (
                            "Varispeed follows the picture map and changes pitch. "
                            "Passthrough leaves the source audio untouched."
                        ),
                    },
                ),
                "clamp_out_of_range": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "motion_interpolated_images": (
                    "IMAGE",
                    {
                        "tooltip": (
                            "Optional x4/x8 VFI batch used at fractional picture "
                            "positions."
                        )
                    },
                ),
                "audio": (
                    "AUDIO",
                    {
                        "tooltip": (
                            "Connect audio from Load Video. The output can connect "
                            "directly to Video Combine."
                        )
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING", "FLOAT", "AUDIO")
    RETURN_NAMES = ("retimed_images", "retime_info", "output_fps", "retimed_audio")
    FUNCTION = "apply"
    CATEGORY = "Cadence Retime/Apply"
    DESCRIPTION = (
        "Apply a Cadence retime map to picture and optionally retime the source "
        "audio with the same variable-speed map."
    )

    def apply(
        self,
        source_images,
        time_map,
        sampling_mode,
        motion_multiplier,
        source_fps,
        output_fps,
        audio_mode,
        clamp_out_of_range,
        motion_interpolated_images=None,
        audio=None,
    ):
        positions = parse_source_positions(time_map)
        output, sampling_info = _sample_images(
            source_images=source_images,
            positions=positions,
            sampling_mode=sampling_mode,
            motion_multiplier=motion_multiplier,
            clamp_out_of_range=clamp_out_of_range,
            motion_interpolated_images=motion_interpolated_images,
        )
        if audio_mode == "retime (varispeed)":
            output_audio = _retime_audio_varispeed(
                audio=audio,
                positions=positions,
                source_fps=float(source_fps),
                output_fps=float(output_fps),
            )
            audio_info = "Audio follows the map using synchronized varispeed."
        elif audio_mode == "passthrough":
            output_audio = audio
            audio_info = "Audio is passed through unchanged."
        else:
            raise RetimeMapError(f"Unknown audio mode: {audio_mode}")
        if audio is None:
            audio_info = "No audio input was connected."
        return (
            output,
            f"Applied {len(positions)}-frame time map. {sampling_info} {audio_info}",
            float(output_fps),
            output_audio,
        )


class CadenceAnalyze:
    """Create a variable source-frame map directly from a ComfyUI image batch."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": _analysis_input_types()}

    RETURN_TYPES = ("CADENCE_MAP", "STRING", "STRING", "FLOAT")
    RETURN_NAMES = (
        "cadence_map",
        "source_frame_map_csv",
        "analysis_info",
        "output_fps",
    )
    FUNCTION = "analyze"
    CATEGORY = "Cadence Retime/Analysis"
    DESCRIPTION = (
        "Analyze cadence directly from an IMAGE batch and produce a fractional "
        "source-frame map. No external analysis, CSV, or After Effects step is needed."
    )

    def analyze(
        self,
        source_images,
        source_fps,
        output_fps,
        strength,
        protect_static_edges,
        minimum_static_frames,
        preserve_start_seconds,
        preserve_end_seconds,
        analysis_resolution,
    ):
        analysis = analyze_image_batch(
            source_images=source_images,
            source_fps=source_fps,
            output_fps=output_fps,
            strength=strength,
            protect_static_edges=protect_static_edges,
            minimum_static_frames=minimum_static_frames,
            preserve_start_seconds=preserve_start_seconds,
            preserve_end_seconds=preserve_end_seconds,
            analysis_resolution=analysis_resolution,
        )
        return (
            analysis.positions,
            format_map_csv(analysis.positions),
            format_analysis_info(analysis),
            float(output_fps),
        )


class CadenceApplyFrameMap:
    """Apply a dense, fractional source-frame map to a ComfyUI image batch."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source_images": ("IMAGE",),
                "source_frame_map": (
                    "STRING",
                    {
                        "default": "0, 1, 2, 3",
                        "multiline": True,
                        "dynamicPrompts": False,
                        "tooltip": (
                            "Zero-based fractional source frames, pasted "
                            "retime_map.csv content, or a local retime_map.csv path."
                        ),
                    },
                ),
                "sampling_mode": (SAMPLING_MODES, {"default": "auto"}),
                "motion_multiplier": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 64,
                        "step": 1,
                        "tooltip": (
                            "0 infers the dense-batch spacing. Otherwise match the "
                            "upstream RIFE/GMFSS multiplier."
                        ),
                    },
                ),
                "output_fps": (
                    "FLOAT",
                    {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.001},
                ),
                "clamp_out_of_range": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "motion_interpolated_images": (
                    "IMAGE",
                    {
                        "tooltip": (
                            "Optional temporally dense output from RIFE, GMFSS, or "
                            "another optical-flow VFI node."
                        )
                    },
                ),
                "cadence_map": (
                    "CADENCE_MAP",
                    {
                        "tooltip": (
                            "Direct output from Cadence: Analyze Motion. This takes priority "
                            "over CSV and text map inputs."
                        )
                    },
                ),
                "source_frame_map_csv": (
                    "CSV",
                    {
                        "tooltip": (
                            "Raw CSV output from FL Load CSV. When connected, this "
                            "takes priority over the source_frame_map text field."
                        )
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING", "FLOAT")
    RETURN_NAMES = ("retimed_images", "retime_info", "output_fps")
    FUNCTION = "retime"
    CATEGORY = "Cadence Retime/Apply"
    DESCRIPTION = (
        "Apply an imported or manually entered zero-based fractional frame map. "
        "An optional dense VFI batch improves fractional-frame sampling."
    )

    def retime(
        self,
        source_images,
        source_frame_map,
        sampling_mode,
        motion_multiplier,
        output_fps,
        clamp_out_of_range,
        motion_interpolated_images=None,
        cadence_map=None,
        source_frame_map_csv=None,
    ):
        if cadence_map is not None:
            positions = [float(value) for value in cadence_map]
        else:
            map_value = (
                source_frame_map_csv
                if source_frame_map_csv is not None
                else source_frame_map
            )
            positions = parse_source_positions(map_value)

        output, sampling_info = _sample_images(
            source_images=source_images,
            positions=positions,
            sampling_mode=sampling_mode,
            motion_multiplier=motion_multiplier,
            clamp_out_of_range=clamp_out_of_range,
            motion_interpolated_images=motion_interpolated_images,
        )
        info = (
            f"{len(positions)} output frames at {float(output_fps):g} fps; "
            f"{sampling_info}"
        )
        return (output, info, float(output_fps))


class CadenceSelfContainedNormalize:
    """Analyze and apply cadence normalization in one ComfyUI node."""

    @classmethod
    def INPUT_TYPES(cls):
        required = _analysis_input_types()
        required.update(
            {
                "sampling_mode": (SAMPLING_MODES, {"default": "auto"}),
                "motion_multiplier": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 64,
                        "step": 1,
                        "tooltip": (
                            "0 infers dense-batch spacing. Use 4 for a GMFSS/RIFE "
                            "x4 branch when automatic inference is ambiguous."
                        ),
                    },
                ),
                "clamp_out_of_range": ("BOOLEAN", {"default": True}),
            }
        )
        return {
            "required": required,
            "optional": {
                "motion_interpolated_images": (
                    "IMAGE",
                    {
                        "tooltip": (
                            "Optional x4 or x8 optical-flow batch. The source batch "
                            "is still used for cadence analysis."
                        )
                    },
                )
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING", "STRING", "FLOAT")
    RETURN_NAMES = (
        "retimed_images",
        "source_frame_map_csv",
        "retime_info",
        "output_fps",
    )
    FUNCTION = "normalize"
    CATEGORY = "Cadence Retime"
    DESCRIPTION = (
        "Analyze uneven motion and create a normalized retime in one node. An "
        "optional dense VFI batch improves fractional-frame sampling."
    )

    def normalize(
        self,
        source_images,
        source_fps,
        output_fps,
        strength,
        protect_static_edges,
        minimum_static_frames,
        preserve_start_seconds,
        preserve_end_seconds,
        analysis_resolution,
        sampling_mode,
        motion_multiplier,
        clamp_out_of_range,
        motion_interpolated_images=None,
    ):
        analysis = analyze_image_batch(
            source_images=source_images,
            source_fps=source_fps,
            output_fps=output_fps,
            strength=strength,
            protect_static_edges=protect_static_edges,
            minimum_static_frames=minimum_static_frames,
            preserve_start_seconds=preserve_start_seconds,
            preserve_end_seconds=preserve_end_seconds,
            analysis_resolution=analysis_resolution,
        )
        output, sampling_info = _sample_images(
            source_images=source_images,
            positions=analysis.positions,
            sampling_mode=sampling_mode,
            motion_multiplier=motion_multiplier,
            clamp_out_of_range=clamp_out_of_range,
            motion_interpolated_images=motion_interpolated_images,
        )
        info = f"{format_analysis_info(analysis)} {sampling_info}"
        return (
            output,
            format_map_csv(analysis.positions),
            info,
            float(output_fps),
        )


NODE_CLASS_MAPPINGS = {
    "CadenceAnalyze": CadenceAnalyze,
    "CadenceSkipAssist": CadenceSkipAssist,
    # Legacy workflow ID retained so existing graphs continue to load.
    "CadenceTwixtorStyleRetime": CadenceApplyFrameMap,
    "CadenceSelfContainedNormalize": CadenceSelfContainedNormalize,
    "CadencePresetTimeMap": CadencePresetTimeMap,
    "CadenceTimeMapGraph": CadenceTimeMapGraph,
    "CadenceSpeedCurve": CadenceSpeedCurve,
    "CadenceApplyTimeMap": CadenceApplyTimeMap,
    "CadenceApplyTimeMapAudio": CadenceApplyTimeMapAudio,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CadenceAnalyze": "Cadence: Analyze Motion",
    "CadenceSkipAssist": "Cadence: Skip Assist",
    "CadenceTwixtorStyleRetime": "Cadence: Apply Frame Map",
    "CadenceSelfContainedNormalize": "Cadence: Normalize Motion",
    "CadencePresetTimeMap": "Cadence: Retime Preset",
    "CadenceTimeMapGraph": "Cadence: Source-Time Curve",
    "CadenceSpeedCurve": "Cadence: Speed Curve",
    "CadenceApplyTimeMap": "Cadence: Apply Retime",
    "CadenceApplyTimeMapAudio": "Cadence: Apply Retime + Audio",
}
