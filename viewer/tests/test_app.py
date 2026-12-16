from unittest.mock import Mock

import numpy as np
import pytest
from open_svo2 import DecodedFrame

from open_svo2_viewer.app import Viewer


@pytest.fixture
def viewer():
    instance = Viewer.__new__(Viewer)
    instance.frame = DecodedFrame(
        image=np.arange(36, dtype=np.uint8).reshape(2, 6, 3),
        index=0, timestamp=0.0, timestamp_ns=123,
    )
    instance.view_mode = "side_by_side"
    instance._rotation = 0
    instance._undistorter = None
    instance._corrected_frame = None
    instance._corrected_image = None
    instance.zoom = 3.0
    instance._drag = (1, 2)
    instance._rect_start = (0, 0)
    instance._rect_item = 1
    instance.canvas = Mock()
    instance._render_image = Mock()
    instance._render_status = Mock()
    instance._view_var = Mock()
    return instance


@pytest.mark.parametrize("mode", ["side_by_side", "left", "right"])
@pytest.mark.parametrize("turns", [1, -1])
def test_rotation_direction_and_full_cycle(viewer, mode, turns):
    viewer.view_mode = mode
    original = viewer._current_image().copy()
    cached = viewer.frame.image.copy()

    viewer._rotate(turns)

    image = viewer._current_image()
    assert image.shape == (original.shape[1], original.shape[0], 3)
    # Verify direction via the corner mapping, not by calling np.rot90 in the test.
    corner = original[0, -1] if turns == 1 else original[-1, 0]
    np.testing.assert_array_equal(image[0, 0], corner)
    assert viewer.zoom is None
    assert viewer._drag is None
    assert viewer._rect_start is None
    assert viewer._rect_item is None
    viewer.canvas.delete.assert_called_once_with(1)
    viewer._render_image.assert_called_once()
    viewer._render_status.assert_called_once()

    for _ in range(3):
        viewer._rotate(turns)
    np.testing.assert_array_equal(viewer._current_image(), original)
    np.testing.assert_array_equal(viewer.frame.image, cached)
    assert viewer.frame.timestamp_ns == 123


def test_rotation_persists_when_changing_view_and_frame(viewer):
    viewer._rotate(1)
    viewer._set_view_mode("left")
    assert viewer._current_image().shape == (3, 2, 3)
    np.testing.assert_array_equal(viewer._current_image()[0, 0], viewer.frame.left[0, -1])
    viewer.frame = DecodedFrame(
        image=np.full((2, 6, 3), 42, dtype=np.uint8),
        index=1, timestamp=1.0, timestamp_ns=456,
    )
    assert viewer._current_image().shape == (3, 2, 3)
    assert (viewer._current_image() == 42).all()


def test_rotation_without_file_is_noop(viewer):
    viewer.frame = None
    viewer._rotate(1)
    assert viewer._rotation == 0
    assert viewer._current_image() is None
    viewer._render_image.assert_not_called()


def test_undistortion_before_selection_and_rotation_is_cached(viewer):
    original = viewer.frame.image.copy()
    corrected = original + 20
    viewer._undistorter = Mock()
    viewer._undistorter.apply.return_value = corrected
    viewer.view_mode = "right"
    viewer._rotation = 1
    image = viewer._current_image()
    np.testing.assert_array_equal(image[0, 0], corrected[0, -1])
    assert image.shape == (3, 2, 3)
    viewer.view_mode = "left"
    viewer._current_image()
    viewer._undistorter.apply.assert_called_once()
    np.testing.assert_array_equal(viewer.frame.image, original)
    viewer._set_undistorter(None)
    assert viewer._corrected_frame is None
    np.testing.assert_array_equal(viewer._current_image()[0, 0], original[0, 2])


def test_export_timeline_marks_inclusive_selection(viewer):
    viewer.timeline = Mock()
    viewer.timeline.winfo_width.return_value = 101
    viewer.timestamps = np.array([100, 200, 300, 400], dtype=np.uint64)
    viewer.frame_count = 4
    viewer.target = 1
    viewer.cached = [0, 1]
    viewer._export_mode = Mock(get=Mock(return_value=True))
    viewer.export = Mock(start=1, end=2, frame_count=4)
    viewer._render_timeline()
    selection = [
        call for call in viewer.timeline.create_rectangle.call_args_list
        if call.kwargs.get("tags") == "export-range"
    ]
    assert len(selection) == 1
    assert selection[0].args[0] == 33 and selection[0].args[2] == 67
    labels = [
        call.kwargs["text"] for call in viewer.timeline.create_text.call_args_list
        if call.kwargs.get("tags") == "export-range"
    ]
    assert labels == ["IN", "OUT"]


def test_export_mode_cannot_hide_active_job(viewer):
    viewer._export_mode = Mock(get=Mock(return_value=False))
    viewer.export = Mock(active=True)
    viewer._render_timeline = Mock()
    viewer._toggle_export()
    viewer._export_mode.set.assert_called_once_with(True)
    viewer.export.pack_forget.assert_not_called()
    viewer.export.active = False
    viewer._toggle_export()
    viewer.export.pack_forget.assert_called_once()
