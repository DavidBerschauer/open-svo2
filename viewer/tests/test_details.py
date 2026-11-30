import numpy as np
from open_svo2 import Metadata
from test_video import make_recording

from open_svo2_viewer.details import recording_details


def test_single_frame_metadata_handles_zero_duration(tmp_path):
    path = tmp_path / "single.svo2"
    path.write_bytes(make_recording("h264"))
    metadata = Metadata.from_mcap(str(path))
    topic = f"Camera_SN{metadata.header.serial_number}/side_by_side"
    metadata.timestamps[topic] = metadata.timestamps[topic][:1]
    text = recording_details(str(path), metadata)
    assert "Frames: 1" in text
    assert "Average FPS (frames / duration): N/A (zero duration)" in text
    assert f"Size: {path.stat().st_size:,} bytes" in text
    assert "UTC" in text
    assert metadata.timestamps[topic].dtype == np.uint64
