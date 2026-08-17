# Changelog

All notable changes to Cadence Retime for ComfyUI are documented here.

## [0.1.0] - 2026-08-17

### Added

- In-memory motion analysis and self-contained cadence normalization.
- Gentle, standard, and strong motion-linearization modes.
- Optional protection for intentional static starts and end settles.
- Hybrid source/VFI sampling that preserves exact untouched source frames.
- Preset, source-time, and editable speed-curve map builders.
- Variable picture retiming with optional synchronized audio varispeed.
- Legacy text, JSON, CSV, and direct Cadence map input.
- Interactive source-time and speed-curve editors.

### Changed

- Standardized public node names under the `Cadence:` prefix.
- Renamed the legacy frame-map public label to `Cadence: Apply Frame Map`.
- Preserved existing internal workflow IDs for saved-graph compatibility.
