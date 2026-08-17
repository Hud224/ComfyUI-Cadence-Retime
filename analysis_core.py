from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from typing import Sequence


STRENGTH_SETTINGS = {
    "gentle": {
        "linearization": 0.50,
        "target_quantile": 0.62,
        "minimum_duration_ratio": 0.70,
    },
    "standard": {
        "linearization": 0.78,
        "target_quantile": 0.74,
        "minimum_duration_ratio": 0.48,
    },
    "strong": {
        "linearization": 1.00,
        "target_quantile": 0.88,
        "minimum_duration_ratio": 0.25,
    },
}

# Retained for compatibility with workflows or scripts that imported this name.
STRENGTH_QUANTILES = {
    name: settings["target_quantile"]
    for name, settings in STRENGTH_SETTINGS.items()
}


@dataclass(frozen=True)
class CadenceAnalysis:
    positions: list[float]
    raw_motion: list[float]
    smoothed_motion: list[float]
    active_start: int
    active_end: int
    normalized_active_transitions: int
    target_motion: float
    source_fps: float
    output_fps: float
    strength: str

    @property
    def source_count(self) -> int:
        return len(self.raw_motion) + 1

    @property
    def protected_start_frames(self) -> int:
        return self.active_start

    @property
    def protected_end_frames(self) -> int:
        return max(0, self.source_count - 1 - self.active_end)


def _quantile(values: Sequence[float], fraction: float) -> float:
    clean = sorted(float(value) for value in values if math.isfinite(float(value)))
    if not clean:
        return 0.0
    if len(clean) == 1:
        return clean[0]
    position = max(0.0, min(1.0, float(fraction))) * (len(clean) - 1)
    low = int(math.floor(position))
    high = int(math.ceil(position))
    blend = position - low
    return clean[low] + (clean[high] - clean[low]) * blend


def _median_filter(values: Sequence[float], radius: int = 2) -> list[float]:
    result: list[float] = []
    for index in range(len(values)):
        start = max(0, index - radius)
        end = min(len(values), index + radius + 1)
        result.append(_quantile(values[start:end], 0.5))
    return result


def _smooth_motion(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    clean = [max(0.0, float(value)) if math.isfinite(float(value)) else 0.0 for value in values]
    upper = _quantile(clean, 0.99)
    if upper > 0.0:
        clean = [min(value, upper) for value in clean]
    median = _median_filter(clean, radius=2)
    kernel = (1.0, 2.0, 3.0, 2.0, 1.0)
    radius = len(kernel) // 2
    smoothed: list[float] = []
    for index in range(len(median)):
        weighted = 0.0
        weight_sum = 0.0
        for offset, weight in enumerate(kernel):
            sample_index = min(max(index + offset - radius, 0), len(median) - 1)
            weighted += median[sample_index] * weight
            weight_sum += weight
        smoothed.append(weighted / weight_sum)
    return smoothed


def _motion_ratio(sequence):
    import torch

    if sequence.shape[0] < 2:
        return torch.empty((0,), dtype=sequence.dtype, device=sequence.device)

    previous = sequence[:-1]
    following = sequence[1:]
    temporal_delta = following - previous
    temporal_delta = temporal_delta - temporal_delta.mean(dim=(1, 2, 3), keepdim=True)
    temporal_difference = temporal_delta.abs()

    pair_average = (previous + following) * 0.5
    gradient_x = torch.nn.functional.pad(
        (pair_average[:, :, :, 1:] - pair_average[:, :, :, :-1]).abs(),
        (0, 1, 0, 0),
    )
    gradient_y = torch.nn.functional.pad(
        (pair_average[:, :, 1:, :] - pair_average[:, :, :-1, :]).abs(),
        (0, 0, 0, 1),
    )
    gradient = gradient_x + gradient_y
    gradient_mean = gradient.mean(dim=(1, 2, 3), keepdim=True)
    weight = gradient / (gradient + gradient_mean + 1e-6)
    weighted_difference = (temporal_difference * weight).sum(dim=(1, 2, 3))
    weighted_gradient = (gradient * weight).sum(dim=(1, 2, 3))
    return weighted_difference / (weighted_gradient + 1e-6)


def _measure_motion_optical_flow(gray) -> list[float]:
    """Measure robust screen displacement with dense optical flow."""
    import cv2
    import numpy as np
    import torch

    frames = (
        gray.detach()
        .clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .to(dtype=torch.uint8)
        .squeeze(1)
        .cpu()
        .numpy()
    )
    height, width = frames.shape[1:]
    diagonal = max(1.0, math.hypot(float(height), float(width)))

    prepared: list[np.ndarray] = []
    for frame in frames:
        normalized = frame.astype(np.float32)
        mean = float(normalized.mean())
        standard_deviation = max(float(normalized.std()), 1.0)
        normalized = np.clip((normalized - mean) / standard_deviation, -3.0, 3.0)
        normalized = np.round((normalized + 3.0) * (255.0 / 6.0)).astype(np.uint8)
        prepared.append(cv2.GaussianBlur(normalized, (5, 5), 0.0))

    motion: list[float] = []
    for previous, following in zip(prepared, prepared[1:]):
        flow = cv2.calcOpticalFlowFarneback(
            previous,
            following,
            None,
            0.5,
            3,
            21,
            3,
            7,
            1.5,
            0,
        )
        magnitude = cv2.magnitude(flow[..., 0], flow[..., 1])
        pair_average = cv2.addWeighted(previous, 0.5, following, 0.5, 0.0)
        gradient_x = cv2.Sobel(pair_average, cv2.CV_32F, 1, 0, ksize=3)
        gradient_y = cv2.Sobel(pair_average, cv2.CV_32F, 0, 1, ksize=3)
        gradient = cv2.magnitude(gradient_x, gradient_y)
        gradient_threshold = float(np.quantile(gradient, 0.35))
        mask = np.isfinite(magnitude) & (gradient >= gradient_threshold)
        samples = magnitude[mask]
        if samples.size < 64:
            samples = magnitude[np.isfinite(magnitude)]
        if samples.size == 0:
            motion.append(0.0)
            continue

        median = float(np.quantile(samples, 0.50))
        upper_middle = float(np.quantile(samples, 0.70))
        robust_displacement = median * 0.72 + upper_middle * 0.28
        motion.append(max(0.0, robust_displacement / diagonal))
    return motion


def _measure_motion_differential(gray) -> list[float]:
    """Torch-only fallback for installs without OpenCV video support."""
    import torch.nn.functional as functional

    frame_mean = gray.mean(dim=(2, 3), keepdim=True)
    frame_std = gray.std(dim=(2, 3), keepdim=True).clamp_min(1e-4)
    normalized = (gray - frame_mean) / frame_std
    coarse = functional.avg_pool2d(normalized, kernel_size=5, stride=1, padding=2)

    fine_motion = _motion_ratio(normalized)
    coarse_motion = _motion_ratio(coarse)
    motion = coarse_motion * 0.70 + fine_motion * 0.30
    return [max(0.0, float(value)) for value in motion.detach().cpu().tolist()]


def measure_motion(source_images, analysis_resolution: int = 256) -> list[float]:
    """Estimate camera displacement directly from a Comfy IMAGE batch."""
    import torch
    import torch.nn.functional as functional

    if source_images.ndim != 4:
        raise ValueError("source_images must be a Comfy IMAGE batch shaped [frames, height, width, channels].")
    frame_count, height, width, channels = source_images.shape
    if frame_count < 2:
        return []
    if channels < 1:
        raise ValueError("source_images has no color channels.")

    images = source_images.detach().to(dtype=torch.float32).permute(0, 3, 1, 2)
    if channels >= 3:
        gray = (
            images[:, 0:1] * 0.2126
            + images[:, 1:2] * 0.7152
            + images[:, 2:3] * 0.0722
        )
    else:
        gray = images.mean(dim=1, keepdim=True)

    maximum_side = max(int(height), int(width))
    scale = min(1.0, float(analysis_resolution) / max(1, maximum_side))
    resized_height = max(32, int(round(int(height) * scale)))
    resized_width = max(32, int(round(int(width) * scale)))
    gray = functional.interpolate(
        gray,
        size=(resized_height, resized_width),
        mode="bilinear",
        align_corners=False,
    )

    border_y = max(1, int(round(resized_height * 0.04)))
    border_x = max(1, int(round(resized_width * 0.04)))
    if resized_height > border_y * 2 + 8 and resized_width > border_x * 2 + 8:
        gray = gray[:, :, border_y:-border_y, border_x:-border_x]

    try:
        return _measure_motion_optical_flow(gray)
    except (ImportError, AttributeError, RuntimeError):
        return _measure_motion_differential(gray)


def _detect_static_edges(
    raw_motion: Sequence[float],
    minimum_static_frames: int,
) -> tuple[int, int]:
    if not raw_motion:
        return 0, 0
    positive = [value for value in raw_motion if value > 1e-8]
    if not positive:
        return 0, 0

    low = _quantile(positive, 0.10)
    typical = _quantile(positive, 0.65)
    threshold = max(
        1e-8,
        min(
            typical * 0.18,
            low + max(typical - low, 0.0) * 0.12,
        ),
    )

    start_count = 0
    for value in raw_motion:
        if value <= threshold:
            start_count += 1
        else:
            break

    end_count = 0
    for value in reversed(raw_motion):
        if value <= threshold:
            end_count += 1
        else:
            break

    minimum = max(3, int(minimum_static_frames))
    if start_count < minimum:
        start_count = 0
    if end_count < minimum:
        end_count = 0
    return start_count, end_count


def _inverse_cumulative_positions(
    motion: Sequence[float],
    start_frame: int,
    output_transitions: int,
) -> list[float]:
    transition_count = len(motion)
    if transition_count == 0:
        return [float(start_frame)]
    output_transitions = max(1, int(output_transitions))
    cumulative = [0.0]
    for value in motion:
        cumulative.append(cumulative[-1] + max(0.0, float(value)))
    total = cumulative[-1]
    if total <= 1e-10:
        return [
            float(start_frame) + transition_count * index / output_transitions
            for index in range(output_transitions + 1)
        ]

    positions: list[float] = []
    for index in range(output_transitions + 1):
        target = total * index / output_transitions
        if index == output_transitions:
            positions.append(float(start_frame + transition_count))
            continue
        transition = min(
            max(bisect.bisect_right(cumulative, target) - 1, 0),
            transition_count - 1,
        )
        low_distance = cumulative[transition]
        high_distance = cumulative[transition + 1]
        if high_distance <= low_distance + 1e-12:
            blend = 0.0
        else:
            blend = (target - low_distance) / (high_distance - low_distance)
        positions.append(float(start_frame + transition) + max(0.0, min(1.0, blend)))
    return positions


def build_cadence_map(
    motion: Sequence[float],
    source_count: int,
    source_fps: float,
    output_fps: float,
    strength: str = "standard",
    protect_static_edges: bool = False,
    minimum_static_frames: int = 3,
    preserve_start_seconds: float = 0.0,
    preserve_end_seconds: float = 0.0,
) -> CadenceAnalysis:
    if source_count < 1:
        raise ValueError("source_count must be at least 1.")
    if source_fps <= 0.0 or output_fps <= 0.0:
        raise ValueError("source_fps and output_fps must be positive.")
    if source_count == 1:
        return CadenceAnalysis(
            positions=[0.0],
            raw_motion=[],
            smoothed_motion=[],
            active_start=0,
            active_end=0,
            normalized_active_transitions=0,
            target_motion=0.0,
            source_fps=float(source_fps),
            output_fps=float(output_fps),
            strength=strength,
        )
    if len(motion) != source_count - 1:
        raise ValueError(
            f"Expected {source_count - 1} motion samples for {source_count} frames; got {len(motion)}."
        )

    strength_key = str(strength).strip().lower()
    if strength_key not in STRENGTH_SETTINGS:
        raise ValueError(f"Unknown strength '{strength}'.")

    raw = [max(0.0, float(value)) if math.isfinite(float(value)) else 0.0 for value in motion]
    smoothed = _smooth_motion(raw)
    auto_start = 0
    auto_end = 0
    if protect_static_edges:
        auto_start, auto_end = _detect_static_edges(raw, minimum_static_frames)

    last_frame = source_count - 1
    manual_start = max(0, int(round(float(preserve_start_seconds) * source_fps)))
    manual_end = max(0, int(round(float(preserve_end_seconds) * source_fps)))
    active_start = min(last_frame, max(auto_start, manual_start))
    active_end = max(0, min(last_frame - auto_end, last_frame - manual_end))
    if active_end <= active_start:
        active_start = 0
        active_end = last_frame

    active_motion = smoothed[active_start:active_end]
    active_transition_count = max(0, active_end - active_start)
    settings = STRENGTH_SETTINGS[strength_key]
    positive_motion = [value for value in active_motion if value > 1e-10]
    reference_motion = _quantile(positive_motion, 0.5)
    response = float(settings["linearization"])
    if reference_motion > 1e-10:
        mapping_motion = [
            reference_motion * (value / reference_motion) ** response
            if value > 1e-10
            else 0.0
            for value in active_motion
        ]
    else:
        mapping_motion = list(active_motion)

    target_motion = _quantile(mapping_motion, float(settings["target_quantile"]))
    distance = sum(mapping_motion)

    if active_transition_count == 0 or target_motion <= 1e-10 or distance <= 1e-10:
        effective_source_transitions = float(active_transition_count)
    else:
        effective_source_transitions = distance / target_motion
        effective_source_transitions = max(
            active_transition_count * float(settings["minimum_duration_ratio"]),
            min(float(active_transition_count), effective_source_transitions),
        )
    normalized_active_transitions = max(
        1 if active_transition_count else 0,
        int(round(effective_source_transitions * output_fps / source_fps)),
    )

    prefix_transitions = int(round(active_start * output_fps / source_fps))
    suffix_source_transitions = last_frame - active_end
    suffix_transitions = int(round(suffix_source_transitions * output_fps / source_fps))

    if prefix_transitions > 0:
        prefix = [
            active_start * index / prefix_transitions
            for index in range(prefix_transitions + 1)
        ]
    else:
        prefix = [float(active_start)]
    active = _inverse_cumulative_positions(
        mapping_motion,
        start_frame=active_start,
        output_transitions=normalized_active_transitions,
    )
    if suffix_transitions > 0:
        suffix = [
            active_end + suffix_source_transitions * index / suffix_transitions
            for index in range(suffix_transitions + 1)
        ]
    else:
        suffix = [float(active_end)]

    positions = prefix + active[1:] + suffix[1:]
    positions[0] = 0.0
    positions[-1] = float(last_frame)

    return CadenceAnalysis(
        positions=positions,
        raw_motion=raw,
        smoothed_motion=smoothed,
        active_start=active_start,
        active_end=active_end,
        normalized_active_transitions=normalized_active_transitions,
        target_motion=target_motion,
        source_fps=float(source_fps),
        output_fps=float(output_fps),
        strength=strength_key,
    )


def analyze_image_batch(
    source_images,
    source_fps: float,
    output_fps: float,
    strength: str,
    protect_static_edges: bool,
    minimum_static_frames: int,
    preserve_start_seconds: float,
    preserve_end_seconds: float,
    analysis_resolution: int,
) -> CadenceAnalysis:
    motion = measure_motion(source_images, analysis_resolution=analysis_resolution)
    return build_cadence_map(
        motion=motion,
        source_count=int(source_images.shape[0]),
        source_fps=float(source_fps),
        output_fps=float(output_fps),
        strength=strength,
        protect_static_edges=bool(protect_static_edges),
        minimum_static_frames=int(minimum_static_frames),
        preserve_start_seconds=float(preserve_start_seconds),
        preserve_end_seconds=float(preserve_end_seconds),
    )


def format_map_csv(positions: Sequence[float]) -> str:
    rows = ["output_frame,source_frame"]
    rows.extend(f"{index},{float(position):.9f}" for index, position in enumerate(positions))
    return "\n".join(rows)


def format_analysis_info(analysis: CadenceAnalysis) -> str:
    source_active = max(0, analysis.active_end - analysis.active_start)
    compression = (
        analysis.normalized_active_transitions / source_active
        if source_active > 0
        else 1.0
    )
    return (
        f"Analyzed {analysis.source_count} source frames at {analysis.source_fps:g} fps; "
        f"protected start {analysis.protected_start_frames} frames and settle "
        f"{analysis.protected_end_frames} frames; active move {source_active} source "
        f"transitions -> {analysis.normalized_active_transitions} output transitions; "
        f"{len(analysis.positions)} total output frames at {analysis.output_fps:g} fps; "
        f"{analysis.strength} normalization; active duration ratio {compression:.3f}."
    )
