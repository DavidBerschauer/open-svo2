import queue
import threading
import time
from unittest.mock import Mock, patch

import pytest

from open_svo2_viewer.export import ExportPanel


@pytest.fixture
def panel():
    instance = ExportPanel.__new__(ExportPanel)
    instance.path = "/tmp/camera.svo2"
    instance.start, instance.end, instance.frame_count = 0, 23, 24
    instance.active = False
    instance._current_frame = Mock(return_value=7)
    instance._changed = Mock()
    instance._range = Mock()
    instance._status = Mock()
    instance._events = queue.Queue()
    instance._cancel = threading.Event()
    instance._progress = Mock()
    instance._start_button = Mock()
    instance._cancel_button = Mock()
    instance._started = time.monotonic() - 10
    instance._total = 20
    instance.after = Mock()
    return instance


def test_marks_use_displayed_frame_and_keep_inclusive_range_ordered(panel):
    panel._mark(False)
    assert (panel.start, panel.end) == (7, 23)
    panel._current_frame.return_value = 10
    panel._mark(True)
    assert (panel.start, panel.end) == (7, 10)
    panel._current_frame.return_value = 3
    panel._mark(True)
    assert (panel.start, panel.end) == (3, 3)
    panel._current_frame.return_value = 5
    panel._mark(False)
    assert (panel.start, panel.end) == (5, 5)
    panel.active = True
    panel._current_frame.return_value = 9
    panel._mark(True)
    assert (panel.start, panel.end) == (5, 5)


@pytest.mark.parametrize("failure,kind", [
    (None, "done"), (InterruptedError("stop"), "cancelled"), (OSError("disk full"), "error"),
])
def test_worker_reports_success_cancellation_and_errors_without_tk_calls(panel, failure, kind):
    def export(*args, **kwargs):
        assert kwargs["start_frame"] == 2 and kwargs["end_frame"] == 4
        assert kwargs["jpeg_qscale"] == 8 and kwargs["stereo"] == "right"
        assert kwargs["rotation"] == 3
        kwargs["progress"](1)
        if failure is not None:
            raise failure
        kwargs["progress"](3)
        return 3

    with patch("open_svo2_viewer.export.images_from_svo2", side_effect=export):
        panel._run("source.svo2", "frames", 2, 4, "jpeg", "right", 6, 8, 3)
    events = []
    while not panel._events.empty():
        events.append(panel._events.get_nowait())
    assert events[0] == ("progress", 1)
    assert events[-1][0] == kind
    panel._status.configure.assert_not_called()


def test_progress_includes_counts_percent_eta_and_completion_unlocks(panel):
    panel.active = True
    panel._events.put(("progress", 5))
    panel._poll()
    text = panel._status.configure.call_args.kwargs["text"]
    assert "5/20 (25%)" in text and "ETA 0:30" in text
    assert panel.active
    panel._events.put(("done", "Exported 20 frames."))
    panel._poll()
    assert not panel.active
    panel._start_button.configure.assert_called_with(state="normal")
    panel._cancel_button.configure.assert_called_with(state="disabled")


def test_export_captures_viewer_rotation_at_start(panel, tmp_path):
    panel._current_rotation = Mock(return_value=3)
    for attribute, value in {
        "_output": str(tmp_path / "frames"), "_compression": "6", "_quality": "2",
        "_format": "png", "_stereo": "side_by_side",
    }.items():
        setattr(panel, attribute, Mock(get=Mock(return_value=value)))
    with patch("open_svo2_viewer.export.threading.Thread") as thread:
        panel._start()
        panel._current_rotation.return_value = 1
    assert panel.active
    assert thread.call_args.kwargs["args"][-1] == 3
    thread.return_value.start.assert_called_once()
