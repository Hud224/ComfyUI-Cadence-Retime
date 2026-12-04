from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def _correlated_start(
    source: np.ndarray,
    reference: np.ndarray,
    expected: int,
    minimum: int,
    maximum: int,
    search: int,
) -> int:
    """Find one waveform alignment for all channels of a clip."""
    lower = max(minimum, expected - search)
    upper = min(maximum, expected + search)
    if upper <= lower:
        return lower

    overlap = reference.shape[-1]
    reference = reference - reference.mean(axis=-1, keepdims=True)
    reference_energy = np.square(reference).sum(dtype=np.float64)
    if reference_energy < overlap * 1e-12:
        return expected

    candidates = source[:, lower : upper + overlap]
    dot_products = np.zeros(upper - lower + 1)
    candidate_energy = np.zeros_like(dot_products)
    for channel, tail in zip(candidates, reference):
        dot_products += np.correlate(channel, tail, mode="valid")
        sums = np.cumsum(np.r_[0.0, channel])
        squared_sums = np.cumsum(np.r_[0.0, np.square(channel)])
        window_sums = sums[overlap:] - sums[:-overlap]
        candidate_energy += (
            squared_sums[overlap:]
            - squared_sums[:-overlap]
            - np.square(window_sums) / overlap
        )

    valid = candidate_energy > overlap * 1e-12
    if not valid.any():
        return expected

    scores = np.full_like(dot_products, -np.inf)
    scores[valid] = dot_products[valid] / np.sqrt(
        candidate_energy[valid] * reference_energy
    )
    # Prefer the planned timing when several nearly identical periods match.
    scores -= 0.01 * np.abs(np.arange(lower, upper + 1) - expected) / search
    return lower + int(np.argmax(scores))


def _stretch_window(source: np.ndarray, target_length: int, sample_rate: int) -> np.ndarray:
    """Stretch one window with waveform-similarity overlap-add (WSOLA)."""
    original_length = source.shape[-1]
    if target_length == original_length:
        return source
    if original_length == 1:
        return np.repeat(source, target_length, axis=-1)

    hop = max(1, min(round(sample_rate * 0.015), original_length // 3))
    grain_length = 2 * hop
    source_travel = original_length - grain_length
    target_travel = target_length - grain_length
    search = max(1, round(sample_rate * 0.008))
    step_count = math.ceil(target_travel / hop)

    output = np.empty((*source.shape[:-1], target_length), dtype=source.dtype)
    output[..., :grain_length] = source[..., :grain_length]
    prior_output_end = grain_length
    prior_source_starts = [0] * len(source)
    for step in range(1, step_count + 1):
        output_start = round(step * target_travel / step_count)
        output_end = output_start + grain_length
        overlap = prior_output_end - output_start
        fade = np.arange(1, overlap + 1, dtype=source.dtype) / (overlap + 1)
        fade = 0.5 - 0.5 * np.cos(np.pi * fade)
        for batch_index, channels in enumerate(source):
            reference = output[batch_index, :, output_start:prior_output_end]
            earliest = prior_source_starts[batch_index]
            expected = max(earliest, round(output_start * source_travel / target_travel))
            if step == step_count:
                # Keep the window's final samples contiguous with untouched audio.
                source_start = source_travel
            else:
                source_start = _correlated_start(
                    channels, reference, expected, earliest, source_travel, search
                )
            grain = channels[:, source_start : source_start + grain_length]
            reference += (grain[:, :overlap] - reference) * fade
            output[batch_index, :, prior_output_end:output_end] = grain[:, overlap:]
            prior_source_starts[batch_index] = source_start
        prior_output_end = output_end
    return output


def _repair_windows(
    transitions: Sequence[int], audio_length: int, samples_per_frame: float, sample_rate: int
) -> list[tuple[int, int, int]]:
    # Short local windows keep dialogue and transients elsewhere sample-exact.
    radius = max(1, round(0.12 * sample_rate), round(1.5 * samples_per_frame))
    windows: list[tuple[int, int, int]] = []
    for transition in transitions:
        center = round((transition + 0.5) * samples_per_frame)
        start = max(0, center - radius)
        stop = min(audio_length, center + radius)
        if windows and start <= windows[-1][1]:
            prior_start, prior_stop, count = windows[-1]
            windows[-1] = (prior_start, max(prior_stop, stop), count + 1)
        else:
            windows.append((start, stop, 1))
    return windows


def retime_skip_audio(audio, transitions: Sequence[int], source_count: int, source_fps: float):
    """Match Skip Assist's output length using local, pitch-preserving audio stretches."""
    if audio is None or not transitions:
        return audio

    import torch

    try:
        waveform = audio.get("waveform")
    except Exception as error:
        message = str(error)
        details = message.partition("\n")[2]
        if (
            message.startswith("VHS failed to extract audio from ")
            and "does not contain any stream" in details
        ):
            return None
        raise

    sample_rate = int(audio.get("sample_rate", 0))
    if not isinstance(waveform, torch.Tensor) or waveform.ndim != 3:
        raise ValueError("Skip Assist audio must have a [batch, channels, samples] waveform.")
    if not waveform.is_floating_point() or sample_rate <= 0:
        raise ValueError("Skip Assist audio requires a floating waveform and a positive sample rate.")
    if not math.isfinite(source_fps) or source_fps <= 0:
        raise ValueError("Skip Assist audio requires a positive source frame rate.")

    original_length = round(source_count * sample_rate / source_fps)
    target_length = round((source_count + len(transitions)) * sample_rate / source_fps)
    output = waveform.new_zeros((*waveform.shape[:-1], target_length))
    if original_length > 0 and waveform.shape[-1] > 0:
        source = waveform[..., :original_length]
        if source.shape[-1] < original_length:
            source = torch.nn.functional.pad(source, (0, original_length - source.shape[-1]))

        inserted_frames = 0
        source_cursor = 0
        delay = 0
        working_dtype = torch.float64 if waveform.dtype == torch.float64 else torch.float32
        windows = _repair_windows(
            transitions, original_length, sample_rate / source_fps, sample_rate
        )
        for start, stop, gaps in windows:
            target_start = start + delay
            output[..., source_cursor + delay : target_start] = source[..., source_cursor:start]
            inserted_frames += gaps
            next_delay = round((source_count + inserted_frames) * sample_rate / source_fps)
            next_delay -= original_length
            target_stop = stop + next_delay

            local_waveform = source[..., start:stop].detach().to(
                device="cpu", dtype=working_dtype
            )
            stretched = _stretch_window(
                local_waveform.numpy(), target_stop - target_start, sample_rate
            )
            output[..., target_start:target_stop].copy_(torch.from_numpy(stretched))
            source_cursor = stop
            delay = next_delay
        output[..., source_cursor + delay:] = source[..., source_cursor:]

    return {**audio, "waveform": output}
