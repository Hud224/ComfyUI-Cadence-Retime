from __future__ import annotations

from .skip_assist_core import detect_skipped_transitions
from .skip_audio import retime_skip_audio


def _flow_midpoint(first, last):
    """Synthesize one midpoint with bidirectional flow and a backward warp."""
    import cv2
    import numpy as np
    import torch

    height, width, channels = first.shape
    if min(height, width) < 16:
        return (first + last) * 0.5

    frames = [
        frame.detach().to(device="cpu", dtype=torch.float32).numpy()
        for frame in (first, last)
    ]
    scale = min(1.0, 960 / max(height, width))
    flow_width = max(16, round(width * scale))
    flow_height = max(16, round(height * scale))
    gray_frames = []
    for frame in frames:
        gray = (
            cv2.cvtColor(frame[..., :3], cv2.COLOR_RGB2GRAY)
            if channels >= 3
            else frame.mean(axis=2)
        )
        gray = (gray.clip(0, 1) * 255).round().astype(np.uint8)
        gray_frames.append(
            cv2.resize(gray, (flow_width, flow_height), interpolation=cv2.INTER_AREA)
        )

    flow_estimator = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    grid = np.dstack(np.meshgrid(
        np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
    ))
    warped_frames = []
    for index, frame in enumerate(frames):
        flow = flow_estimator.calc(gray_frames[index], gray_frames[1 - index], None)
        flow = cv2.resize(flow, (width, height), interpolation=cv2.INTER_LINEAR)
        flow[..., 0] *= width / flow_width
        flow[..., 1] *= height / flow_height
        warped = cv2.remap(
            frame, grid - 0.5 * flow, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        warped_frames.append(warped.reshape(frame.shape))

    midpoint = (warped_frames[0] + warped_frames[1]) * 0.5
    return torch.from_numpy(midpoint).to(device=first.device, dtype=first.dtype)


class CadenceSkipAssist:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source_images": ("IMAGE", {"tooltip": "Untouched source video frames."}),
                "source_fps": (
                    "FLOAT",
                    {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.001},
                ),
                "strength": (
                    ["gentle", "standard", "strong"],
                    {
                        "default": "standard",
                        "tooltip": "Sensitivity to isolated motion jumps.",
                    },
                ),
            },
            "optional": {
                "motion_interpolated_images": (
                    "IMAGE",
                    {
                        "tooltip": (
                            "Optional even-multiplier VFI batch from the same source, "
                            "such as GIMM at x4. Otherwise the node computes optical-flow "
                            "midpoints only at detected gaps."
                        )
                    },
                ),
                "audio": (
                    "AUDIO",
                    {
                        "tooltip": (
                            "Original audio from the same clip. Stretches short sections "
                            "around repairs while preserving pitch."
                        )
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE", "FLOAT", "STRING", "CADENCE_MAP", "AUDIO")
    RETURN_NAMES = (
        "repaired_images", "output_fps", "repair_info", "cadence_map", "retimed_audio"
    )
    FUNCTION = "repair"
    CATEGORY = "Cadence Retime"
    DESCRIPTION = (
        "Detect likely one-frame gaps and insert one interpolated midpoint per gap. "
        "Keeps the source frames in order and plays the repaired clip at the source FPS. "
        "Optional audio follows the repairs with local, pitch-preserving stretch."
    )

    def repair(
        self, source_images, source_fps, strength, motion_interpolated_images=None, audio=None
    ):
        if source_images.ndim != 4 or any(size == 0 for size in source_images.shape):
            raise ValueError("Skip Assist needs a nonempty ComfyUI IMAGE batch.")

        source_count = len(source_images)
        transitions = detect_skipped_transitions(source_images, strength)
        if not transitions:
            return (
                source_images,
                float(source_fps),
                f"No skips detected. Kept {source_count} source frames at {source_fps:g} fps.",
                [float(index) for index in range(source_count)],
                audio,
            )

        dense = motion_interpolated_images
        if dense is not None:
            multiplier, remainder = divmod(len(dense) - 1, source_count - 1)
            if (
                dense.shape[1:] != source_images.shape[1:]
                or remainder
                or multiplier < 2
                or multiplier % 2
            ):
                raise ValueError(
                    "Connect an even-multiplier VFI batch (for example GIMM x4) "
                    "made from the same untouched source and at the same image size."
                )
            method = f"x{multiplier} VFI"
        else:
            method = "built-in optical flow"

        repaired = source_images.new_empty(
            (source_count + len(transitions), *source_images.shape[1:])
        )
        positions: list[float] = []
        source_start = 0
        for inserted, transition in enumerate(transitions):
            source_stop = transition + 1
            output_middle = source_stop + inserted
            repaired[source_start + inserted:output_middle] = (
                source_images[source_start:source_stop]
            )
            if dense is None:
                midpoint = _flow_midpoint(source_images[transition], source_images[source_stop])
            else:
                midpoint = dense[transition * multiplier + multiplier // 2]
            repaired[output_middle].copy_(midpoint)
            positions.extend(float(index) for index in range(source_start, source_stop))
            positions.append(transition + 0.5)
            source_start = source_stop

        repaired[source_start + len(transitions):] = source_images[source_start:]
        positions.extend(float(index) for index in range(source_start, source_count))
        midpoints = ", ".join(f"{transition + 0.5:g}" for transition in transitions)
        info = (
            f"{source_count} to {len(positions)} frames at {source_fps:g} fps. "
            f"Inserted {len(transitions)} via {method} at source positions {midpoints}."
        )
        retimed_audio = retime_skip_audio(audio, transitions, source_count, source_fps)
        if retimed_audio is not None:
            info += " Audio was stretched locally with pitch preservation."
        return repaired, float(source_fps), info, positions, retimed_audio
