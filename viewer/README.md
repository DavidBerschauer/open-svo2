# Open SVO2 Viewer

A minimal viewer for SVO2 files, built as a separate project on top of
[open-svo2](../README.md) so that the core library carries no UI dependencies.
The UI uses only `tkinter` from the Python standard library — the viewer adds
**no dependencies** beyond `open-svo2` itself (your Python must include Tk
support, which the standard installers and uv-managed Pythons do).

## Usage

From the repository root:

```sh
uv run --project viewer svo2-viewer recording.svo2
```

The file argument is optional: without it, the viewer starts empty and a file
can be loaded with the **Open…** toolbar button (or `⌘O` / `Ctrl+O`), which
can also be used at any time to switch to another recording.

Options: `--cache-mb` (decoded-frame cache budget, default 1024 MiB) and
`--prefetch` (frames decoded ahead of the playhead, default 8).

## Features

- **Play/Pause**: real-time playback paced by the recording's own timestamps
  (wall-clock anchored). If decoding is slower than real time, display frames
  are dropped so playback never falls behind. Space or the toolbar button
  toggles playback; playing at the end restarts from the beginning. Scrubbing
  or stepping during playback re-anchors it at the new position.
- **Scrubbing**: click or drag on the timeline; decoding happens on a
  background thread via `open_svo2.VideoReader`, so the UI never blocks.
  Cached frames appear instantly; sequential steps decode in ~30 ms.
- **Timeline**: green spans show buffered (cached) frames; the white playhead
  marks the current frame.
- **Loading feedback**: an animated amber notice over the image appears while
  opening a recording or waiting for a requested frame. It shows the requested
  frame, the frame still displayed, and elapsed waiting time. During playback,
  it also shows the recording-time lag as **Playback buffering**. The old image
  stays visible, and the indicator disappears when the requested frame arrives.
  Decode errors stop playback and remain visible in the status bar rather than
  leaving an endless loading notice. The animation indicates a pending request
  and a responsive UI, not a percentage or guarantee of decoder progress.
- **Time display**: the status bar shows the relative time, the wall-clock
  time, and the Unix timestamp from the recording, all with millisecond
  precision. (For full-nanosecond exact timestamps use the library API or the
  CSV image export.)
- **Zoom and pan**: scroll or pinch to zoom at the cursor, drag to pan,
  Shift+drag to zoom into a rectangle, double-click or the Fit button to fit.
  Note: Tk 8.6 on macOS does not deliver native pinch gestures to
  applications; two-finger trackpad scrolling zooms instead and serves as the
  pinch equivalent.
- **View switching**: toolbar buttons (or keys `1`/`2`/`3`) select the
  side-by-side, left, or right view.
- **Rotation**: the ↶ 90° / ↷ 90° buttons beside Fit rotate the entire
  selected view counterclockwise / clockwise in 90-degree steps. Rotation
  persists across frames and view changes; opening a file resets it.
  Rotating fits the image to the window and cancels any active selection.
  Zoom, pan, and rectangle zoom work in the rotated view. Cached images,
  timestamps, and exports remain unchanged.
- **Metadata sidebar**: the Metadata button collapses/expands recording
  details and calibration controls. File name/path/size, frame count, duration,
  average FPS, target FPS, per-camera/stereo resolution, camera serial,
  unconfirmed model code, SDK/format versions, IMU frequency, UTC start/end
  times, and channels are selectable read-only text. Each text pane has
  a Copy all button. Text selection does not trigger playback shortcuts.
  Duration is the last minus the first video timestamp. Average FPS is
  **frame count / duration**, not the target rate or `(frame count - 1) / duration`;
  a single-frame recording shows N/A.

## Factory calibration and optional undistortion

The sidebar's **Fetch factory calibration** button uses the official HTTPS
endpoint `https://calib.stereolabs.com/?SN=<serial_number>`, documented in
[Stereolabs Camera Calibration](https://www.stereolabs.com/docs/video/camera-calibration/).
Nothing is sent automatically: clicking Fetch sends only the camera serial,
not the recording, images, or file path. Fetching and preparing maps run in
background threads. Responses from a previous file are ignored after switching.

Alternatively, **Load .conf…** imports an existing factory configuration for
offline use. Local files must belong to the current camera: their serial
cannot be independently verified from this format. Downloads remain in memory;
no system ZED SDK configuration files are modified.

The sidebar shows the original configuration (all sections) plus the parsed
camera matrices and distortion coefficients for the current resolution, and
stereo extrinsics. Matrix values are in pixels, distortion coefficients are
dimensionless, stereo translation is in millimetres, and rotations in radians.
Rational `LEFT_DISTO` / `RIGHT_DISTO` coefficients are preferred when present,
using the core library's parser. The viewer supports the known Brown-Conrady
5-coefficient and rational 8-coefficient models, not fisheye or thin-prism models.
Unsupported resolutions, missing or invalid parameters produce a visible error;
the raw configuration remains available for copying. No guessed scaling is used.

The default installation can fetch and display calibration **without OpenCV**.
To enable the **Undistort preview (raw images only)** checkbox, start with:

```sh
uv run --project viewer --extra undistort svo2-viewer
```

This installs optional `opencv-python-headless` **only for the viewer**. The
supported wheel range avoids duplicate AVFoundation symbols observed between
newer OpenCV wheels and PyAV on macOS.

Undistortion is off by default. Enable it **only if the recording contains raw,
unrectified images**, not images already corrected by the SDK. It corrects each
camera independently using cached remap tables, preserving the original camera
matrix and dimensions; black borders may appear. This is **not stereo
rectification** or SDK self-calibration, and does not guarantee SDK-identical
output. Raw factory parameters differ from SDK rectified/self-calibrated ones.
Correction precedes left/right selection, rotation, and zoom. Only the displayed
frame's corrected image is retained; raw cached frames and exports are untouched.
Opening another recording clears the calibration and disables correction.

## Exporting frame sequences

Enable **Export mode** in the toolbar to open the export controls:

1. Scrub or step to the desired first image and click **Set start = current frame**.
2. Move to the last image and click **Set end = current frame**.
3. The timeline outlines the selection in amber with **IN/OUT** markers. Both
   endpoints are included; identical start/end exports one frame. The range
   label uses the same one-based frame numbers as the viewer status bar.
   Selecting a start after the end (or an end before the start) collapses the
   range to that frame, so it remains valid. Initially the whole recording is selected.
4. Choose PNG or JPEG and Side-by-side, Left, Right, or Split (two images per
   source frame). PNG compression is **0–9** (0 = fastest/uncompressed,
   9 = strongest lossless compression); JPEG qscale is **2–31**
   (2 = highest quality/largest, 31 = lowest quality/smallest).
   Only the selected format's compression setting affects its encoder.
5. Choose an output folder with **Browse…** or edit its path. The default is
   `<recording-name>_frames` next to the SVO2 file. Choose a new or empty folder;
   existing files are never overwritten.
6. Click **Export**. Progress shows completed source frames, percentage, and ETA.
   Split counts source frames, not individual output images.

The export uses a dedicated decoder/thread and bounded cache, independently of
the preview; scrubbing and playback remain available. Running exports lock the
selection and prevent file changes or hiding export mode. Options and destination
and viewer rotation are captured at the start; edits during a job affect only
the next export.
**Cancel** stops after the current decode/write completes. Closing the viewer
asks before cancelling an active export. Completed images and the partial
`frames.csv` remain after cancellation; failures are reported explicitly and
can also leave partial output. Use another empty folder to retry.

Exports contain decoded images **with the viewer rotation at export start**,
not the zoomed viewport or optional undistortion. Camera selection happens
before rotation; Side-by-side rotates the entire stereo image, while Split
rotates each camera independently. PNG preserves pixels losslessly; JPEG
uses lossy 4:2:0 encoding. Filenames follow
`{camera_serial}_{unix_timestamp_ms}_{left|right|side-by-side}.png` (or `.jpg`).
For example: `45231942_1794486486217_left.png`. Integer Unix milliseconds
are truncated directly from the exact nanosecond timestamp, without rounding
or floating-point conversion. Split writes separate `_left`/`_right` files.
If two images from the same camera fall within the same millisecond, export
fails explicitly rather than overwriting or changing the requested naming scheme.
`frames.csv` records the filename, original index, camera, exact Unix nanoseconds,
and decimal Unix milliseconds for every image. Split images share a timestamp.
No new optional dependencies are required.

## Key bindings

| Key | Action |
| --- | ------ |
| `⌘O` / `Ctrl+O` | Open an SVO2 file |
| `Space` | Play / pause |
| `←` / `→` | Previous / next frame |
| `⇧←` / `⇧→` | Jump 10 frames |
| `Home` / `End` | First / last frame |
| `1` / `2` / `3` | Side-by-side / left / right view |
| Mouse wheel / trackpad scroll | Zoom at cursor |
| Drag | Pan |
| `⇧` + drag | Zoom into the selected rectangle |
| `Esc` | Cancel rectangle selection |
| `f`, `0`, double-click | Fit to window |
| `+` / `-` | Zoom at center |

## Optional YOLO detection and segmentation

Install the viewer's optional **yolo** extra and select a trusted local
Ultralytics PyTorch checkpoint with **Load YOLO…** in the **YOLO settings**
sidebar, or supply it on the CLI:

```sh
uv run --project viewer --extra yolo svo2-viewer recording.svo2 --yolo-model /path/to/best.pt
```

The recording argument remains optional: a model can be loaded first and a
recording opened later. To combine inference with factory-calibration correction:

```sh
uv run --project viewer --extra yolo --extra undistort svo2-viewer recording.svo2 \
  --yolo-model /path/to/best-seg.pt
```

- Models must be **existing local `.pt` files** with Ultralytics task `detect`
  or `segment`. Model-name downloads, cloud URLs, and exported formats such as
  ONNX are not supported. Only load checkpoints from sources you trust:
  PyTorch checkpoints can execute code when opened.
- Loading a model enables automatic analysis of displayed frames. Detection
  models draw boxes, class labels, and confidences; segmentation models also
  draw masks. The model/task, per-camera detection counts, and inference time
  appear in the sidebar. Defaults are confidence 0.25 and inference image size
  640 (Ultralytics preserves aspect ratio and maps overlays back).
- Inference runs **only on the selected camera(s)**: Left or Right submits
  exactly one camera image; Side-by-side submits both cameras separately.
  Changing the view triggers fresh inference and invalidates previous overlays.
  Zooming does not trigger redundant inference.
- Inference uses the full per-camera images after optional undistortion and
  with the selected display rotation. Overlays follow selection, rotation,
  pan, and zoom. Frames in the raw cache, timestamps, and exports are untouched.
- **YOLO overlays** pauses/resumes automatic inference and visualization.
  Loading another model re-enables it. Opening another recording preserves
  the model but clears previous results.
- A dedicated worker owns the model. The newest pending frame replaces older
  requests during scrubbing/playback. Results are displayed only when they
  match the recording, frame, correction settings, orientation, view, model,
  and applied YOLO settings.
  Pending inference shows an unannotated image, never stale boxes on a new
  frame. If inference cannot keep up with playback, pause to inspect a frame;
  decoding/playback does not wait for inference. Only the current annotated
  frame is retained, independently of the raw-frame cache.
- MPS acceleration is selected on supported Macs; elsewhere Ultralytics uses
  its default device selection (CUDA when available, otherwise CPU).
  Model-load and inference failures are shown in the UI.

### YOLO settings sidebar

The **YOLO settings** toolbar button independently collapses/expands a second,
scrollable sidebar next to Metadata. Hiding it does not disable inference.
Model loading, the overlay toggle, inference settings, and visualization
controls are grouped there; numeric fields do not trigger viewer shortcuts.

Changes apply immediately: switches and colors on click, numeric fields as
soon as they contain a valid value. No Apply button or Enter key is needed.

| Setting | Meaning |
| --- | --- |
| Image size | Positive integer for Ultralytics `imgsz`, rounded up to the model stride (usually 32). Larger sizes use more time and memory. |
| Min confidence | Detection threshold from 0 to 1. |
| Boxes / Labels / Confidence scores | Independent box/text visibility; labels and scores are attached to visible boxes. |
| Segmentation masks | Show/hide segmentation overlays without hiding boxes. |
| Line width | Positive pixel width; 0 uses automatic scaling. |
| Mask opacity | 0 = transparent, 1 = opaque. |
| Choose color / Class colors | One custom color for boxes and masks, or restore model/class colors. |

**No model reload is needed**, including for image-size changes with the
supported PyTorch `.pt` models. Applying changed settings re-runs inference
for the current image, including visualization-only changes, without reloading
the weights. Previous results/errors with different settings are ignored.
Invalid or temporarily incomplete numeric inputs show an error and leave the
last applied settings/results intact; correcting the value applies it automatically.
Settings survive file changes and sidebar toggles during the session; they are
not saved across application restarts.

The official [Ultralytics headless distribution](https://docs.ultralytics.com/quickstart/)
provides the same API without a second GUI/OpenCV distribution. PyTorch,
Ultralytics, `dill` (needed by some training checkpoints), and their dependencies
are optional and **not** installed by the
core library or default viewer. Inference is local; the viewer enables
Ultralytics offline mode and disables automatic dependency installation before
importing it. No recordings or images are uploaded and no pretrained weights
are downloaded automatically.
The viewer requires Ultralytics headless 8.4.224 or newer for the tested
class-color and dense/box-local mask rendering APIs.

Ultralytics software/models have their own licensing terms (AGPL-3.0 or a
commercial license); review the [Ultralytics licensing information](https://www.ultralytics.com/license)
for your use/distribution. This optional integration does not relicense the
rest of this repository.

Tests for the worker and UI run without the optional runtime. Ultralytics API
and end-to-end checkpoint tests require the yolo extra; they use bundled
architectures with random weights and synthetic images, not downloaded models:

```sh
uv run --project viewer --extra dev --extra yolo --extra undistort \
  python -m pytest viewer/tests tests
```
