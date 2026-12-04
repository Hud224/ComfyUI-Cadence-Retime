# Cadence Retime for ComfyUI

Repair isolated frame skips, smooth uneven camera moves, or build a speed ramp from an image batch in ComfyUI. Cadence nodes can return finished frames or a reusable time map that tells other nodes which source frame to use for each output frame.

## Install

From your `ComfyUI/custom_nodes` folder, run the following command.

```sh
git clone https://github.com/Hud224/ComfyUI-Cadence-Retime.git
```

Restart ComfyUI and search for `Cadence:` in the node menu. **Skip Assist** uses OpenCV (`cv2`) in ComfyUI's Python environment. The video examples below use **Load Video** and **Video Combine** from [VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite).

## Choose a node

| What you want to do | Which node to use |
| --- | --- |
| Fill isolated missing-frame jumps | [Cadence: Skip Assist](#cadence-skip-assist) |
| Smooth the pace of a move in one step | [Cadence: Normalize Motion](#cadence-normalize-motion) |
| Inspect or reuse an automatically generated timing map | [Cadence: Analyze Motion](#cadence-analyze-motion) |
| Start with an ease or slow-middle preset | [Cadence: Retime Preset](#cadence-retime-preset) |
| Choose which source moment plays at a specific output time | [Cadence: Source-Time Curve](#cadence-source-time-curve) |
| Draw a playback-speed ramp | [Cadence: Speed Curve](#cadence-speed-curve) |
| Turn a Cadence map into retimed frames | [Cadence: Apply Retime](#cadence-apply-retime) |
| Apply a Cadence map to picture and sync sound | [Cadence: Apply Retime + Audio](#cadence-apply-retime--audio) |
| Apply a pasted frame list, CSV, or JSON map | [Cadence: Apply Frame Map](#cadence-apply-frame-map) |

## Before your first run

1. Load one shot with **Load Video**. For an untouched frame sequence, use `force_rate = 0` and `select_every_nth = 1`.
2. Connect Load Video's `IMAGE` output to `source_images`. Set `source_fps`, where present, to the frame rate of the loaded batch. With the loader settings above, use the clip's frame rate.
3. Connect the last Cadence node's image output to **Video Combine** `images` and its `output_fps` to `frame_rate`. If `frame_rate` appears as a widget without a socket, enter the same value manually. For sound, wire the retimed audio to `audio` and choose a video format such as MP4.

## Repair and normalize motion

### Cadence: Skip Assist

Use this for isolated motion jumps that look like a single missing frame. Each detected gap gets one interpolated midpoint. Every original frame stays in order, and the clip gets one frame longer per repair at the source FPS.

1. Connect the untouched `IMAGE` batch to `source_images`, set `source_fps`, and start with `strength = standard`.
2. Send `repaired_images` and `output_fps` to Video Combine. Preview `repair_info` to see the zero-based source positions where the node inserted frames.
3. For sync sound, connect Load Video's `audio` to Skip Assist's `audio` and use `retimed_audio` in Video Combine. The node stretches short regions around the repairs with pitch preservation and copies the audio between those regions.

A gap between source frames `23` and `24` adds `23.5` to the frame map. Start with the built-in optical flow. To use an external interpolator, branch the same untouched batch through an even multiplier such as 2× or 4× GIMM or RIFE and connect its output to `motion_interpolated_images`. Use `gentle` to flag fewer jumps or `strong` to pick up subtler ones. Review repairs around cuts and occlusions.

### Cadence: Normalize Motion

Use this when a pan, push-in, or subject move changes pace across a shot. It analyzes screen-space motion and renders a more even move in one node. The resulting duration can change even with matching input and output frame rates.

1. Connect the untouched `IMAGE` batch to `source_images`. Start with `strength = standard`, `analysis_resolution = 256`, and `sampling_mode = auto`.
2. Set `source_fps` to the loaded rate and `output_fps` to the delivery rate. Connect `retimed_images` and `output_fps` to Video Combine.
3. For an intentional still opening or end settle, enable `protect_static_edges`. `minimum_static_frames` controls how long a still region needs to be for automatic protection. Set `preserve_start_seconds` or `preserve_end_seconds` to protect a specific interval.

`gentle` keeps more of the original pacing, while `strong` moves closer to constant screen travel. `analysis_resolution` affects analysis cost and detail. The rendered frames use the dimensions of the image batch. For smoother fractional frames, see [Frame interpolation and export FPS](#frame-interpolation-and-export-fps).

<details>
<summary>See the normalization report and frame map</summary>

Send `retime_info` and `source_frame_map_csv` to text previews to inspect the protected frame ranges, output length, and source positions.

<img width="1716" height="940" alt="Text previews showing a normalization report and fractional source-frame positions" src="https://github.com/user-attachments/assets/e4a211b3-d331-477e-a671-4ba872f07019" />

</details>

### Cadence: Analyze Motion

Use this when you want to preview, reuse, or apply the normalization map separately. It has the same analysis controls as **Normalize Motion**.

1. Branch the untouched `IMAGE` batch into Analyze Motion's `source_images` and the `source_images` of **Apply Retime** or **Apply Retime + Audio**.
2. Connect Analyze Motion's `cadence_map` to the Apply node's `time_map`. Use the same `output_fps` in both nodes.
3. Send the Apply node's outputs to Video Combine. Use `analysis_info` for a summary or `source_frame_map_csv` for a text copy of the map.

## Build a creative retime

All three map builders below take the original `IMAGE` batch at `source_images` and output a `time_map`.

```text
Load Video IMAGE ──┬──► Map builder source_images
                   └──► Apply Retime source_images
Map builder time_map ─► Apply Retime time_map
Apply Retime ─────────► Video Combine
```

For sync sound, connect the map and original frames to **Apply Retime + Audio**.

### Cadence: Retime Preset

Choose `linear`, `ease in`, `ease out`, `ease in + out`, or `slow middle`. Start with `strength = 0.65` and `output_frames = 0` to keep the source frame count. With matching playback FPS, this keeps the source duration.

Try `ease in + out` for a slower opening, a faster middle, and a slower finish. Enter a positive `output_frames` value when you want an exact frame count.

### Cadence: Source-Time Curve

Use this when you want a specific source moment to land at a specific output time. Click **Open Curve Editor**. The horizontal axis is progress through the **output** and the vertical axis is position in the **source**. Flatter sections play more slowly. A horizontal section holds on one source frame.

Add a point by clicking the graph, drag it into place, and click **Apply**. Double-click or right-click an interior point to remove it. For a first test, place a point halfway across and one quarter up. The output reaches the first quarter of the source at its halfway point, then moves more quickly through the rest. `output_frames = 0` keeps the source frame count. Choose `smooth` or `linear` to control the shape between points.

### Cadence: Speed Curve

Use this when you think in terms of playback speed. Click **Edit Speed Curve**. The horizontal axis is progress through the **source**. The vertical axis shows speed from 0.25× to 4×, with 1× on the center line.

Start with the `slow middle` preset and enable `lock_duration` to keep the source runtime. To draw a custom curve, click to add points, drag to adjust speed, and click **Apply**. Double-click or right-click an interior point to remove it.

- With `output_frames = 0` and `lock_duration` off, the speed curve determines the output duration.
- With `output_frames = 0` and `lock_duration` on, the node keeps the source duration as closely as the output frame rate allows and preserves the relative speed changes.
- A positive `output_frames` value sets the frame count directly.

Set `source_fps` and `output_fps` on Speed Curve, then use the same `output_fps` on the Apply node. The frame rates affect how the speed curve is converted to a frame map.

<details>
<summary>See the Speed Curve editor</summary>

<img width="1321" height="884" alt="Playback Speed Curve editor with control points above and below the 1× line" src="https://github.com/user-attachments/assets/8d9271f5-7cd4-4404-bc80-062127bc0ca6" />

</details>

## Apply a map and export

### Cadence: Apply Retime

Connect the original `IMAGE` batch to `source_images` and your map to `time_map`. Set `output_fps` to the map builder's output rate if it has one. For a map without FPS, set the intended playback rate. Then connect `retimed_images` and `output_fps` to Video Combine. Start with `sampling_mode = auto`.

### Cadence: Apply Retime + Audio

Use the same picture and map connections as **Apply Retime**, and connect Load Video's `audio` to `audio`. Set `source_fps` to the loaded clip's rate and `output_fps` to the map's delivery rate. Route `retimed_images`, `output_fps`, and `retimed_audio` into Video Combine.

- **`retime (varispeed)`** follows the picture map and changes pitch with playback speed.
- **`passthrough`** passes through the incoming audio as supplied. Use it when that audio already matches the edited picture.

For isolated missing-frame repairs with pitch-preserving sound, use [Skip Assist's audio ports](#cadence-skip-assist).

<details>
<summary>See a Speed Curve, GIMM, and audio workflow</summary>

This screenshot shows the earlier `Apply Time Map + Audio` title. Search for `Cadence: Apply Retime + Audio` and use its `retimed_audio` output in the current version.

<img width="1821" height="1055" alt="Speed Curve and GIMM x4 wired into an audio-aware retime and Video Combine" src="https://github.com/user-attachments/assets/e35a0d3a-1f90-4510-b26d-f9a9138aedbf" />

</details>

### Cadence: Apply Frame Map

Connect the original `IMAGE` batch to `source_images`. The `source_frame_map` field accepts a zero-based list, a JSON array, pasted CSV with a `source_frame` column, or the path to a CSV file on the ComfyUI machine.

For a quick test with a four-frame source, paste `0, 1, 1.5, 2, 3`. This produces five output frames, with `1.5` halfway between source frames `1` and `2`. Set `output_fps` and connect `retimed_images` and `output_fps` to Video Combine.

For a connected map, use `cadence_map` for a native Cadence map or `source_frame_map_csv` for a `CSV` output such as **FL Load CSV**. A connected `cadence_map` takes first priority, followed by the connected CSV and then the text field. To import Analyze Motion's CSV string, paste it into `source_frame_map` or connect Analyze Motion's native `cadence_map` directly.

Turn off `clamp_out_of_range` to catch map positions outside the loaded frame range.

## Frame interpolation and export FPS

**For higher-quality fractional positions**, branch the same untouched source to a VFI node such as RIFE, GMFSS, or GIMM. Connect its denser image batch to `motion_interpolated_images` and keep the untouched batch connected to `source_images`. This preserves exact source images at whole-frame positions and uses the VFI batch at fractional positions. For nodes with `motion_multiplier`, use `0` to infer the spacing or enter the multiplier used by your VFI node.

| `sampling_mode` | What happens |
| --- | --- |
| `auto` | Uses a connected VFI batch or blends adjacent source frames when the socket is empty. |
| `optical-flow batch` | Requires a connected VFI batch and samples it at fractional positions. |
| `linear frame blend` | Blends adjacent source frames. |
| `nearest frame` | Selects the nearest whole source frame. |

Skip Assist has its own built-in midpoint interpolation and uses the optional VFI batch only at detected gaps. It always returns the source rate. For 48 fps delivery at the same playback speed from a 24 fps source, run **Skip Assist → 2× VFI → Video Combine at 48 fps**. Setting a higher `frame_rate` on Video Combine alone plays the existing frames faster.

## Development

Run the test suite from the repository root.

```sh
python -m unittest discover -s tests -v
```

## License

[MIT](LICENSE)
