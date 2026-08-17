from __future__ import annotations

import json
import math
import re
from bisect import bisect_left
from dataclasses import dataclass
from typing import Sequence

from .retime_core import RetimeMapError


@dataclass(frozen=True)
class ControlPoint:
    output_time: float
    source_time: float


@dataclass(frozen=True)
class SpeedPoint:
    source_progress: float
    speed: float


PRESETS = [
    "linear",
    "ease in",
    "ease out",
    "ease in + out",
    "slow middle",
]


SPEED_PRESETS = [
    "constant 1x",
    "ease in",
    "ease out",
    "ease in + out",
    "slow middle",
    "fast middle",
    "custom",
]


SPEED_PRESET_POINTS: dict[str, list[list[float]]] = {
    "constant 1x": [[0.0, 1.0], [1.0, 1.0]],
    "ease in": [[0.0, 0.5], [0.25, 0.65], [0.6, 1.2], [1.0, 2.0]],
    "ease out": [[0.0, 2.0], [0.4, 1.2], [0.75, 0.65], [1.0, 0.5]],
    "ease in + out": [
        [0.0, 0.5],
        [0.2, 0.8],
        [0.5, 1.6],
        [0.8, 0.8],
        [1.0, 0.5],
    ],
    "slow middle": [
        [0.0, 1.35],
        [0.2, 1.0],
        [0.5, 0.45],
        [0.8, 1.0],
        [1.0, 1.35],
    ],
    "fast middle": [
        [0.0, 0.75],
        [0.2, 1.0],
        [0.5, 2.0],
        [0.8, 1.0],
        [1.0, 0.75],
    ],
}


_NUMBER_PATTERN = re.compile(
    r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
)


def _resolved_output_count(source_frame_count: int, output_frames: int) -> int:
    if source_frame_count < 1:
        raise RetimeMapError("The source image batch is empty.")
    resolved = source_frame_count if int(output_frames) == 0 else int(output_frames)
    if resolved < 1:
        raise RetimeMapError("The time map needs at least one output frame.")
    return resolved


def _normalized_samples(output_count: int) -> list[float]:
    if output_count < 1:
        raise RetimeMapError("The time map needs at least one output frame.")
    if output_count == 1:
        return [0.0]
    denominator = float(output_count - 1)
    return [index / denominator for index in range(output_count)]


def _validate_points(points: Sequence[ControlPoint]) -> list[ControlPoint]:
    if len(points) < 2:
        raise RetimeMapError("The curve needs at least two control points.")

    ordered = sorted(points, key=lambda point: point.output_time)
    tolerance = 1e-8
    for point in ordered:
        if not math.isfinite(point.output_time) or not math.isfinite(point.source_time):
            raise RetimeMapError("Curve control points must contain finite numbers.")
        if not 0.0 <= point.output_time <= 1.0:
            raise RetimeMapError("Curve output-time values must stay between 0 and 1.")
        if not 0.0 <= point.source_time <= 1.0:
            raise RetimeMapError("Curve source-time values must stay between 0 and 1.")

    for current, following in zip(ordered, ordered[1:]):
        if following.output_time - current.output_time <= tolerance:
            raise RetimeMapError("Curve control points cannot share an output time.")
        if following.source_time + tolerance < current.source_time:
            raise RetimeMapError("The time-map curve cannot run backward.")

    if abs(ordered[0].output_time) > tolerance or abs(ordered[0].source_time) > tolerance:
        raise RetimeMapError("The first curve point must be [0, 0].")
    if (
        abs(ordered[-1].output_time - 1.0) > tolerance
        or abs(ordered[-1].source_time - 1.0) > tolerance
    ):
        raise RetimeMapError("The last curve point must be [1, 1].")

    ordered[0] = ControlPoint(0.0, 0.0)
    ordered[-1] = ControlPoint(1.0, 1.0)
    return ordered


def parse_control_points(value: str | Sequence[Sequence[float]]) -> list[ControlPoint]:
    """Parse normalized [output time, source time] curve points."""
    decoded: object = value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise RetimeMapError("The curve control-point field is empty.")
        try:
            decoded = json.loads(text)
        except json.JSONDecodeError:
            numbers = [float(match) for match in _NUMBER_PATTERN.findall(text)]
            if len(numbers) < 4 or len(numbers) % 2:
                raise RetimeMapError(
                    "Use JSON points such as [[0,0],[0.5,0.3],[1,1]]."
                )
            decoded = [numbers[index : index + 2] for index in range(0, len(numbers), 2)]

    if isinstance(decoded, dict):
        decoded = decoded.get("points")
    if not isinstance(decoded, (list, tuple)):
        raise RetimeMapError("Curve control points must be a list of [x, y] pairs.")

    points: list[ControlPoint] = []
    for index, item in enumerate(decoded):
        if isinstance(item, dict):
            x = item.get("x", item.get("output_time"))
            y = item.get("y", item.get("source_time"))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            x, y = item[0], item[1]
        else:
            raise RetimeMapError(f"Curve point {index + 1} is not an [x, y] pair.")
        try:
            points.append(ControlPoint(float(x), float(y)))
        except (TypeError, ValueError) as exc:
            raise RetimeMapError(
                f"Curve point {index + 1} contains an invalid number."
            ) from exc
    return _validate_points(points)


def _linear_value(points: Sequence[ControlPoint], x: float) -> float:
    for left, right in zip(points, points[1:]):
        if x <= right.output_time:
            width = right.output_time - left.output_time
            amount = 0.0 if width == 0.0 else (x - left.output_time) / width
            return left.source_time + (right.source_time - left.source_time) * amount
    return points[-1].source_time


def _monotone_tangents(points: Sequence[ControlPoint]) -> list[float]:
    xs = [point.output_time for point in points]
    ys = [point.source_time for point in points]
    widths = [following - current for current, following in zip(xs, xs[1:])]
    slopes = [
        (following - current) / width
        for current, following, width in zip(ys, ys[1:], widths)
    ]

    tangents = [0.0] * len(points)
    tangents[0] = slopes[0]
    tangents[-1] = slopes[-1]
    for index in range(1, len(points) - 1):
        if slopes[index - 1] == 0.0 or slopes[index] == 0.0:
            tangents[index] = 0.0
        else:
            tangents[index] = (slopes[index - 1] + slopes[index]) * 0.5

    for index, slope in enumerate(slopes):
        if slope == 0.0:
            tangents[index] = 0.0
            tangents[index + 1] = 0.0
            continue
        left_ratio = tangents[index] / slope
        right_ratio = tangents[index + 1] / slope
        magnitude = left_ratio * left_ratio + right_ratio * right_ratio
        if magnitude > 9.0:
            scale = 3.0 / math.sqrt(magnitude)
            tangents[index] = scale * left_ratio * slope
            tangents[index + 1] = scale * right_ratio * slope
    return tangents


def _smooth_value(
    points: Sequence[ControlPoint], tangents: Sequence[float], x: float
) -> float:
    for index, (left, right) in enumerate(zip(points, points[1:])):
        if x <= right.output_time:
            width = right.output_time - left.output_time
            amount = 0.0 if width == 0.0 else (x - left.output_time) / width
            amount2 = amount * amount
            amount3 = amount2 * amount
            value = (
                (2.0 * amount3 - 3.0 * amount2 + 1.0) * left.source_time
                + (amount3 - 2.0 * amount2 + amount) * width * tangents[index]
                + (-2.0 * amount3 + 3.0 * amount2) * right.source_time
                + (amount3 - amount2) * width * tangents[index + 1]
            )
            return min(max(value, left.source_time), right.source_time)
    return points[-1].source_time


def build_control_point_positions(
    source_frame_count: int,
    output_frames: int,
    control_points: str | Sequence[Sequence[float]],
    interpolation: str = "smooth",
) -> list[float]:
    points = parse_control_points(control_points)
    output_count = _resolved_output_count(source_frame_count, output_frames)
    samples = _normalized_samples(output_count)
    source_last = float(source_frame_count - 1)

    if output_count == 1:
        return [0.0]

    if interpolation == "linear":
        values = [_linear_value(points, sample) for sample in samples]
    elif interpolation == "smooth":
        tangents = _monotone_tangents(points)
        values = [_smooth_value(points, tangents, sample) for sample in samples]
    else:
        raise RetimeMapError(f"Unknown curve interpolation mode: {interpolation}")

    positions = [value * source_last for value in values]
    positions[0] = 0.0
    positions[-1] = source_last
    return positions


def _preset_value(preset: str, x: float, strength: float) -> float:
    amount = min(max(float(strength), 0.0), 1.0)
    if preset == "linear":
        shaped = x
    elif preset == "ease in":
        shaped = x ** (1.0 + 2.5 * amount)
    elif preset == "ease out":
        shaped = 1.0 - (1.0 - x) ** (1.0 + 2.5 * amount)
    elif preset == "ease in + out":
        smoothstep = x * x * (3.0 - 2.0 * x)
        shaped = x + (smoothstep - x) * amount
    elif preset == "slow middle":
        shaped = x + (0.95 * amount * math.sin(2.0 * math.pi * x)) / (
            2.0 * math.pi
        )
    else:
        raise RetimeMapError(f"Unknown speed-ramp preset: {preset}")
    return min(max(shaped, 0.0), 1.0)


def build_preset_positions(
    source_frame_count: int,
    output_frames: int,
    preset: str,
    strength: float,
) -> list[float]:
    output_count = _resolved_output_count(source_frame_count, output_frames)
    samples = _normalized_samples(output_count)
    source_last = float(source_frame_count - 1)
    if output_count == 1:
        return [0.0]
    positions = [
        _preset_value(preset, sample, strength) * source_last for sample in samples
    ]
    positions[0] = 0.0
    positions[-1] = source_last
    return positions


def get_speed_preset_points(preset: str) -> list[list[float]]:
    """Return a copy of the editable control points for a speed preset."""
    if preset == "custom":
        preset = "constant 1x"
    try:
        return [point[:] for point in SPEED_PRESET_POINTS[preset]]
    except KeyError as exc:
        raise RetimeMapError(f"Unknown speed-curve preset: {preset}") from exc


def _validate_speed_points(points: Sequence[SpeedPoint]) -> list[SpeedPoint]:
    if len(points) < 2:
        raise RetimeMapError("The speed curve needs at least two control points.")

    ordered = sorted(points, key=lambda point: point.source_progress)
    tolerance = 1e-8
    for point in ordered:
        if not math.isfinite(point.source_progress) or not math.isfinite(point.speed):
            raise RetimeMapError("Speed control points must contain finite numbers.")
        if not 0.0 <= point.source_progress <= 1.0:
            raise RetimeMapError("Speed-curve time values must stay between 0 and 1.")
        if point.speed <= 0.0:
            raise RetimeMapError("Speed values must be greater than zero.")

    for current, following in zip(ordered, ordered[1:]):
        if following.source_progress - current.source_progress <= tolerance:
            raise RetimeMapError("Speed control points cannot share a time value.")

    if abs(ordered[0].source_progress) > tolerance:
        raise RetimeMapError("The speed curve must begin at time 0.")
    if abs(ordered[-1].source_progress - 1.0) > tolerance:
        raise RetimeMapError("The speed curve must end at time 1.")

    ordered[0] = SpeedPoint(0.0, ordered[0].speed)
    ordered[-1] = SpeedPoint(1.0, ordered[-1].speed)
    return ordered


def parse_speed_points(value: str | Sequence[Sequence[float]]) -> list[SpeedPoint]:
    """Parse normalized [source progress, playback speed] curve points."""
    decoded: object = value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise RetimeMapError("The speed control-point field is empty.")
        try:
            decoded = json.loads(text)
        except json.JSONDecodeError:
            numbers = [float(match) for match in _NUMBER_PATTERN.findall(text)]
            if len(numbers) < 4 or len(numbers) % 2:
                raise RetimeMapError(
                    "Use JSON speed points such as [[0,1],[0.5,0.5],[1,1]]."
                )
            decoded = [numbers[index : index + 2] for index in range(0, len(numbers), 2)]

    if isinstance(decoded, dict):
        decoded = decoded.get("points")
    if not isinstance(decoded, (list, tuple)):
        raise RetimeMapError("Speed control points must be a list of [time, speed] pairs.")

    points: list[SpeedPoint] = []
    for index, item in enumerate(decoded):
        if isinstance(item, dict):
            x = item.get("x", item.get("source_progress", item.get("time")))
            y = item.get("y", item.get("speed"))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            x, y = item[0], item[1]
        else:
            raise RetimeMapError(f"Speed point {index + 1} is not an [x, y] pair.")
        try:
            points.append(SpeedPoint(float(x), float(y)))
        except (TypeError, ValueError) as exc:
            raise RetimeMapError(
                f"Speed point {index + 1} contains an invalid number."
            ) from exc
    return _validate_speed_points(points)


def _speed_linear_value(points: Sequence[SpeedPoint], x: float) -> float:
    for left, right in zip(points, points[1:]):
        if x <= right.source_progress:
            width = right.source_progress - left.source_progress
            amount = 0.0 if width == 0.0 else (x - left.source_progress) / width
            return left.speed + (right.speed - left.speed) * amount
    return points[-1].speed


def _speed_tangents(points: Sequence[SpeedPoint]) -> list[float]:
    tangents = [0.0] * len(points)
    tangents[0] = (
        (points[1].speed - points[0].speed)
        / (points[1].source_progress - points[0].source_progress)
    )
    tangents[-1] = (
        (points[-1].speed - points[-2].speed)
        / (points[-1].source_progress - points[-2].source_progress)
    )
    for index in range(1, len(points) - 1):
        width = points[index + 1].source_progress - points[index - 1].source_progress
        tangents[index] = (points[index + 1].speed - points[index - 1].speed) / width
    return tangents


def _speed_smooth_value(
    points: Sequence[SpeedPoint], tangents: Sequence[float], x: float
) -> float:
    for index, (left, right) in enumerate(zip(points, points[1:])):
        if x <= right.source_progress:
            width = right.source_progress - left.source_progress
            amount = 0.0 if width == 0.0 else (x - left.source_progress) / width
            amount2 = amount * amount
            amount3 = amount2 * amount
            value = (
                (2.0 * amount3 - 3.0 * amount2 + 1.0) * left.speed
                + (amount3 - 2.0 * amount2 + amount) * width * tangents[index]
                + (-2.0 * amount3 + 3.0 * amount2) * right.speed
                + (amount3 - amount2) * width * tangents[index + 1]
            )
            return min(max(value, min(left.speed, right.speed)), max(left.speed, right.speed))
    return points[-1].speed


def _speed_evaluator(points: Sequence[SpeedPoint], interpolation: str):
    if interpolation == "linear":
        return lambda x: _speed_linear_value(points, x)
    if interpolation == "smooth":
        tangents = _speed_tangents(points)
        return lambda x: _speed_smooth_value(points, tangents, x)
    raise RetimeMapError(f"Unknown speed-curve interpolation mode: {interpolation}")


def _integrated_inverse_speed(
    points: Sequence[SpeedPoint], interpolation: str, sample_count: int = 4097
) -> tuple[list[float], list[float]]:
    evaluator = _speed_evaluator(points, interpolation)
    xs = [index / float(sample_count - 1) for index in range(sample_count)]
    inverse_speeds = [1.0 / evaluator(x) for x in xs]
    cumulative = [0.0]
    for index in range(1, sample_count):
        width = xs[index] - xs[index - 1]
        area = 0.5 * (inverse_speeds[index - 1] + inverse_speeds[index]) * width
        cumulative.append(cumulative[-1] + area)
    return xs, cumulative


def speed_curve_duration_ratio(
    speed_points: str | Sequence[Sequence[float]], interpolation: str = "smooth"
) -> float:
    """Return output duration divided by source duration for a speed curve."""
    points = parse_speed_points(speed_points)
    _, cumulative = _integrated_inverse_speed(points, interpolation)
    return cumulative[-1]


def build_speed_curve_positions(
    source_frame_count: int,
    source_fps: float,
    output_fps: float,
    output_frames: int,
    speed_points: str | Sequence[Sequence[float]],
    interpolation: str = "smooth",
    lock_duration: bool = False,
) -> list[float]:
    """Build source-frame positions by integrating an editable playback-speed curve."""
    if source_frame_count < 1:
        raise RetimeMapError("The source image batch is empty.")
    if not math.isfinite(source_fps) or source_fps <= 0.0:
        raise RetimeMapError("Source FPS must be greater than zero.")
    if not math.isfinite(output_fps) or output_fps <= 0.0:
        raise RetimeMapError("Output FPS must be greater than zero.")
    if int(output_frames) < 0:
        raise RetimeMapError("Output frames cannot be negative.")
    if source_frame_count == 1:
        return [0.0] * (int(output_frames) if int(output_frames) > 0 else 1)

    points = parse_speed_points(speed_points)
    xs, cumulative = _integrated_inverse_speed(points, interpolation)
    raw_duration_ratio = cumulative[-1]
    duration_ratio = 1.0 if lock_duration else raw_duration_ratio

    if int(output_frames) > 0:
        output_count = int(output_frames)
    else:
        source_duration = (source_frame_count - 1) / float(source_fps)
        output_count = max(1, int(round(source_duration * duration_ratio * output_fps)) + 1)

    if output_count == 1:
        return [0.0]

    # A global speed scale used by duration locking does not alter the curve's
    # normalized traversal, so the raw cumulative curve can be inverted directly.
    total = cumulative[-1]
    source_last = float(source_frame_count - 1)
    positions: list[float] = []
    for output_index in range(output_count):
        target = total * output_index / float(output_count - 1)
        right_index = bisect_left(cumulative, target)
        if right_index <= 0:
            source_progress = 0.0
        elif right_index >= len(cumulative):
            source_progress = 1.0
        else:
            left_index = right_index - 1
            left_value = cumulative[left_index]
            right_value = cumulative[right_index]
            width = right_value - left_value
            amount = 0.0 if width == 0.0 else (target - left_value) / width
            source_progress = xs[left_index] + (xs[right_index] - xs[left_index]) * amount
        positions.append(source_progress * source_last)

    positions[0] = 0.0
    positions[-1] = source_last
    return positions
