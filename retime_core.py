from __future__ import annotations

import ast
import csv
import io
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


class RetimeMapError(ValueError):
    """Raised when a retime map cannot be parsed or sampled safely."""


@dataclass(frozen=True)
class SamplePoint:
    low: int
    high: int
    blend: float


_NUMBER_PATTERN = re.compile(
    r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
)


def _candidate_path(value: str) -> Path | None:
    if "\n" in value or "\r" in value:
        return None
    candidate = value.strip().strip('"').strip("'")
    if not candidate:
        return None
    try:
        path = Path(candidate).expanduser()
        return path if path.is_file() else None
    except (OSError, ValueError):
        return None


def _parse_csv(text: str) -> list[float] | None:
    first_line = text.splitlines()[0] if text.splitlines() else ""
    if "source_frame" not in first_line.lower():
        return None

    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise RetimeMapError("The CSV has no header row.")

    source_key = next(
        (name for name in reader.fieldnames if name.strip().lower() == "source_frame"),
        None,
    )
    if source_key is None:
        raise RetimeMapError("The CSV does not contain a source_frame column.")

    positions: list[float] = []
    for row_number, row in enumerate(reader, start=2):
        raw = (row.get(source_key) or "").strip()
        if not raw:
            continue
        try:
            positions.append(float(raw))
        except ValueError as exc:
            raise RetimeMapError(
                f"Invalid source_frame value on CSV row {row_number}: {raw!r}"
            ) from exc
    return positions


def _coerce_text(value: object) -> str:
    if isinstance(value, memoryview):
        value = value.tobytes()
    if isinstance(value, (bytes, bytearray)):
        try:
            return bytes(value).decode("utf-8-sig").strip()
        except UnicodeDecodeError as exc:
            raise RetimeMapError("The CSV data is not valid UTF-8 text.") from exc

    text = str(value).strip()

    # Some generic ComfyUI adapters stringify bytes instead of decoding them,
    # producing text such as b'header,...\\r\\n0,...'. Recover the original CSV.
    if len(text) >= 3 and text[0].lower() == "b" and text[1] in ("'", '"'):
        try:
            decoded = ast.literal_eval(text)
        except (SyntaxError, ValueError):
            decoded = None
        if isinstance(decoded, (bytes, bytearray)):
            try:
                return bytes(decoded).decode("utf-8-sig").strip()
            except UnicodeDecodeError as exc:
                raise RetimeMapError("The CSV data is not valid UTF-8 text.") from exc

    return text


def parse_source_positions(
    value: str | bytes | bytearray | memoryview | Sequence[float],
) -> list[float]:
    """Parse a list, raw CSV bytes, CSV text/path, JSON, or frame positions."""
    if isinstance(value, (list, tuple)):
        positions = [float(item) for item in value]
    else:
        text = _coerce_text(value)
        if not text:
            raise RetimeMapError("The retime map is empty.")

        path = _candidate_path(text)
        if path is not None:
            text = path.read_text(encoding="utf-8-sig")
        elif text.lower().endswith(".csv") and "\n" not in text:
            raise RetimeMapError(f"Retime-map file was not found: {text}")

        positions = []
        if text.lstrip().startswith("["):
            try:
                decoded = json.loads(text)
                if not isinstance(decoded, list):
                    raise RetimeMapError("The JSON retime map must be an array.")
                positions = [float(item) for item in decoded]
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                if isinstance(exc, RetimeMapError):
                    raise
                raise RetimeMapError(f"Invalid JSON retime map: {exc}") from exc
        else:
            csv_positions = _parse_csv(text)
            if csv_positions is not None:
                positions = csv_positions
            else:
                positions = [float(match) for match in _NUMBER_PATTERN.findall(text)]

    if not positions:
        raise RetimeMapError("No source-frame positions were found.")
    if any(not math.isfinite(position) for position in positions):
        raise RetimeMapError("Source-frame positions must all be finite numbers.")
    return positions


def build_sample_plan(
    source_positions: Iterable[float],
    source_frame_count: int,
    sample_frame_count: int | None = None,
    motion_multiplier: int = 0,
    clamp_positions: bool = True,
) -> tuple[list[SamplePoint], float, list[float]]:
    """Map original source-frame positions onto a source or dense VFI batch."""
    if source_frame_count < 1:
        raise RetimeMapError("The source image batch is empty.")

    sample_count = source_frame_count if sample_frame_count is None else sample_frame_count
    if sample_count < 1:
        raise RetimeMapError("The interpolation image batch is empty.")

    positions = [float(position) for position in source_positions]
    source_last = float(source_frame_count - 1)
    if clamp_positions:
        positions = [min(max(position, 0.0), source_last) for position in positions]
    else:
        outside = [position for position in positions if position < 0.0 or position > source_last]
        if outside:
            raise RetimeMapError(
                f"Source position {outside[0]:.6f} is outside 0-{source_frame_count - 1}."
            )

    if sample_frame_count is None or sample_count == source_frame_count:
        scale = 1.0
    elif source_frame_count == 1:
        scale = 0.0
    elif motion_multiplier > 0:
        scale = float(motion_multiplier)
    else:
        scale = float(sample_count - 1) / float(source_frame_count - 1)

    sample_last = float(sample_count - 1)
    plan: list[SamplePoint] = []
    for source_position in positions:
        nearest_source = round(source_position)
        if abs(source_position - nearest_source) <= 1e-9:
            source_position = float(nearest_source)
        dense_position = source_position * scale
        nearest_dense = round(dense_position)
        if abs(dense_position - nearest_dense) <= 1e-8:
            dense_position = float(nearest_dense)
        if clamp_positions:
            dense_position = min(max(dense_position, 0.0), sample_last)
        elif dense_position < 0.0 or dense_position > sample_last:
            raise RetimeMapError(
                "The selected motion multiplier maps beyond the interpolation batch."
            )

        low = int(math.floor(dense_position))
        high = min(low + 1, sample_count - 1)
        blend = 0.0 if high == low else dense_position - low
        plan.append(SamplePoint(low=low, high=high, blend=blend))

    return plan, scale, positions
