"""Copyable recording metadata, independent of Tk widgets."""

from datetime import datetime, timezone
from pathlib import Path

from open_svo2 import Metadata


def recording_details(path: str, metadata: Metadata) -> str:
    file = Path(path)
    topic = f"Camera_SN{metadata.header.serial_number}/side_by_side"
    timestamps = metadata.timestamps[topic]
    count = len(timestamps)
    duration_ns = int(timestamps[-1]) - int(timestamps[0])
    duration = duration_ns / 1e9
    average = f"{count / duration:.6f}" if duration > 0 else "N/A (zero duration)"
    header = metadata.header
    size = file.stat().st_size

    def time_text(ns: int) -> str:
        wall = datetime.fromtimestamp(ns // 10**9, tz=timezone.utc)
        return f"{wall:%Y-%m-%d %H:%M:%S}.{ns % 10**9 // 10**6:03d} UTC"

    return "\n".join([
        f"File: {file.name}", f"Path: {file.resolve()}",
        f"Size: {size:,} bytes ({size / 1024**3:.3f} GiB)",
        f"Frames: {count}", f"Duration (last - first): {duration:.3f} s",
        f"Average FPS (frames / duration): {average}",
        f"Target FPS (header): {header.fps}",
        f"Resolution per camera: {header.width} x {header.height}",
        f"Side-by-side: {header.width * 2} x {header.height}",
        f"Camera serial: {header.serial_number}",
        f"Camera model code (unconfirmed): {header._likely_camera_model}",
        f"SVO format: {metadata.version}", f"ZED SDK: {metadata.zed_sdk_version}",
        f"IMU frequency: {metadata.imu_frequency:g} Hz",
        f"First frame: {time_text(int(timestamps[0]))}",
        f"Last frame: {time_text(int(timestamps[-1]))}",
        "", "Channels:", *metadata.channels,
    ])
