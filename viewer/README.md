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
