from __future__ import annotations

import numpy as np


# Median flow, upper-quartile flow, and isolated-peak ratios from frame-audit.
_SKIP_THRESHOLDS = {
    "gentle": (1.70, 1.55, 1.18),
    "standard": (1.45, 1.35, 1.12),
    "strong": (1.30, 1.22, 1.07),
}
_ANALYSIS_SIZE = (480, 270)
_CUT_CHECK_SIZE = (64, 36)


def _analysis_frames(source_images, cv2):
    """Yield small grayscale frames using the standalone analyzer's geometry."""
    import torch

    # Bound transfers even if a source batch is resident on the accelerator.
    for batch in source_images.split(8):
        frames = batch.detach().to(device="cpu", dtype=torch.float32).numpy()
        for frame in frames:
            resized = cv2.resize(
                frame[..., :3], _ANALYSIS_SIZE, interpolation=cv2.INTER_AREA
            )
            pixels = np.rint(np.clip(resized, 0.0, 1.0) * 255.0).astype(np.uint8)
            yield cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY) if pixels.ndim == 3 else pixels


def _flow_metrics(previous, current, cv2) -> tuple[float, float]:
    height, width = previous.shape
    border = max(6, min(height, width) // 40)
    interior = np.s_[border:-border, border:-border]
    gradient_x = cv2.Sobel(previous, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(previous, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(gradient_x, gradient_y)[interior]
    textured = gradient > np.percentile(gradient, 45)
    if not textured.any():
        return 0.0, 0.0

    flow = cv2.calcOpticalFlowFarneback(
        previous,
        current,
        None,
        pyr_scale=0.5,
        levels=4,
        winsize=25,
        iterations=4,
        poly_n=7,
        poly_sigma=1.5,
        flags=cv2.OPTFLOW_FARNEBACK_GAUSSIAN,
    )
    magnitude = cv2.magnitude(flow[..., 0], flow[..., 1])[interior]
    samples = magnitude[textured & np.isfinite(magnitude)]
    if not samples.size:
        return 0.0, 0.0
    median, upper = np.percentile(samples, (50, 75))
    return float(median), float(upper)


def _neighbor_ratios(values: np.ndarray) -> np.ndarray:
    floor = max(float(np.median(values)) * 0.015, 1e-5)
    ratios = np.empty_like(values)
    for index, value in enumerate(values):
        left = values[max(0, index - 4) : index]
        right = values[index + 1 : index + 5]
        baseline = np.median(np.concatenate((left, right)))
        ratios[index] = value / max(float(baseline), floor)
    return ratios


def _has_matching_scene(previous: np.ndarray, current: np.ndarray, cv2) -> bool:
    """Reject obvious hard cuts while allowing some camera movement."""
    center = previous[4:-4, 4:-4]
    matches = cv2.matchTemplate(current, center, cv2.TM_CCOEFF_NORMED)
    return float(matches.max()) >= 0.25


def detect_skipped_transitions(source_images, strength: str = "standard") -> list[int]:
    """Return zero-based left endpoints of likely single-frame gaps."""
    if source_images.ndim != 4 or source_images.shape[-1] not in (1, 3, 4):
        raise ValueError("source_images must be a ComfyUI IMAGE batch.")
    if not source_images.shape[1] or not source_images.shape[2]:
        raise ValueError("source_images must have nonempty spatial dimensions.")
    if strength not in _SKIP_THRESHOLDS:
        raise ValueError(f"Unknown Skip Assist strength: {strength!r}.")
    if source_images.shape[0] < 3:
        return []

    try:
        import cv2
    except ImportError as error:
        raise RuntimeError("Skip Assist needs OpenCV (cv2) to detect frame gaps.") from error

    frames = _analysis_frames(source_images, cv2)
    previous = next(frames)
    thumbnails = [cv2.resize(previous, _CUT_CHECK_SIZE, interpolation=cv2.INTER_AREA)]
    measurements = []
    for current in frames:
        measurements.append(_flow_metrics(previous, current, cv2))
        thumbnails.append(cv2.resize(current, _CUT_CHECK_SIZE, interpolation=cv2.INTER_AREA))
        previous = current

    median, upper = np.asarray(measurements, dtype=np.float32).T
    median_ratios = _neighbor_ratios(median)
    upper_ratios = _neighbor_ratios(upper)
    median_threshold, upper_threshold, peak_threshold = _SKIP_THRESHOLDS[strength]
    # Require a local peak with context on both sides, as in frame-audit.
    neighbors = np.maximum(median_ratios[:-2], median_ratios[2:])
    candidates = (
        (median_ratios[1:-1] >= median_threshold)
        & (upper_ratios[1:-1] >= upper_threshold)
        & (median_ratios[1:-1] >= neighbors * peak_threshold)
    )
    return [
        int(index)
        for index in np.flatnonzero(candidates) + 1
        if _has_matching_scene(thumbnails[index], thumbnails[index + 1], cv2)
    ]
