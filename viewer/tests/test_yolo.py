import threading
import time
from unittest.mock import Mock, patch

import numpy as np
import pytest

from open_svo2_viewer.yolo import Event, Prediction, YoloBackend, YoloWorker
from open_svo2_viewer.yolo_ui import YoloPanel


def wait_events(worker, kind, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for event in worker.poll():
            if event.kind == kind:
                return event
            if event.kind == "error":
                raise AssertionError(event.message)
        time.sleep(0.005)
    raise AssertionError(f"Timed out waiting for {kind}.")


@pytest.fixture
def results_type(monkeypatch, tmp_path):
    monkeypatch.setenv("YOLO_OFFLINE", "true")
    monkeypatch.setenv("YOLO_AUTOINSTALL", "false")
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(tmp_path))
    pytest.importorskip("ultralytics")
    from ultralytics.engine.results import Results

    return Results


@pytest.mark.parametrize("rotation", [0, 1, 2, 3])
@pytest.mark.parametrize("view", ["side_by_side", "left", "right"])
def test_selected_cameras_orientation_and_overlay_mapping(rotation, view, results_type):
    stereo = np.arange(90, dtype=np.uint8).reshape(3, 10, 3)
    cameras = (stereo[:, :5], stereo[:, 5:])
    if view == "left":
        cameras = cameras[:1]
    elif view == "right":
        cameras = cameras[1:]
    image = np.concatenate(cameras, axis=1)
    original = image.copy()
    model = Mock()
    sources = []

    def predict(source, **options):
        assert options["conf"] == 0.25
        assert options["save"] is False
        sources.extend(source)
        results = []
        for i, camera in enumerate(source):
            plotted = camera.copy()
            plotted[0, 0] = [7, 8, 9]  # BGR annotation in display orientation
            result = results_type(
                orig_img=camera, path="local", names={0: "object"},
                boxes=np.zeros((i + 1, 6), dtype=np.float32))
            result.plot = Mock(return_value=plotted)
            results.append(result)
        return results

    model.predict.side_effect = predict
    backend = YoloBackend.__new__(YoloBackend)
    backend._model = model
    backend._device = None
    prediction = backend.predict(image, rotation, 0.25, view)
    assert len(sources) == (2 if view == "side_by_side" else 1)
    assert prediction.counts == {
        "side_by_side": (1, 2), "left": (1, None), "right": (None, 1),
    }[view]
    assert prediction.image.shape == image.shape
    annotated_cameras = (
        (prediction.image[:, :5], prediction.image[:, 5:])
        if view == "side_by_side" else (prediction.image,)
    )
    for source, camera, annotated in zip(
        sources, cameras, annotated_cameras, strict=True,
    ):
        np.testing.assert_array_equal(source[..., ::-1], np.rot90(camera, rotation))
        np.testing.assert_array_equal(np.rot90(annotated, rotation)[0, 0], [9, 8, 7])
        assert not np.shares_memory(source, image)
    np.testing.assert_array_equal(image, original)


def test_local_checkpoint_required_before_optional_import(tmp_path):
    with pytest.raises(ValueError, match="existing local"):
        YoloBackend(str(tmp_path / "missing.pt"))
    with pytest.raises(ValueError):
        YoloBackend("https://example.com/model.pt")


def test_missing_optional_dependencies_are_actionable(tmp_path):
    import builtins

    path = tmp_path / "trusted.pt"
    path.touch()
    original_import = builtins.__import__

    def missing_torch(name, *args, **kwargs):
        if name == "torch":
            raise ModuleNotFoundError("No torch", name="torch")
        return original_import(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=missing_torch):
        with pytest.raises(RuntimeError, match="--extra yolo"):
            YoloBackend(str(path))


@pytest.mark.parametrize("keys", [
    [(0, i, 0, "side_by_side") for i in range(3)],
    [(0, 0, 0, view) for view in ("side_by_side", "left", "right")],
])
def test_worker_coalesces_pending_frames_and_discards_obsolete_results(keys):
    started, release = threading.Event(), threading.Event()
    indices = []

    class Model:
        task = "segment"

        def predict(self, image, rotation, confidence, view):
            index = int(image[0, 0, 0])
            indices.append(index)
            if index == 0:
                started.set()
                assert release.wait(5)
            return Prediction(image, (1, 2), 0.01)

    worker = YoloWorker(lambda path: Model())
    try:
        generation = worker.load("model.pt")
        assert wait_events(worker, "loaded").message == "segment"
        worker.request(keys[0], np.zeros((2, 4, 3), np.uint8), 0.25)
        assert started.wait(5)
        worker.request(keys[1], np.full((2, 4, 3), 1, np.uint8), 0.25)
        worker.request(keys[2], np.full((2, 4, 3), 2, np.uint8), 0.25)
        release.set()
        event = wait_events(worker, "prediction")
        assert event.generation == generation and event.key == keys[2]
        assert indices == [0, 2]
    finally:
        release.set()
        worker.close()
        worker._thread.join(5)
        assert not worker._thread.is_alive()


def test_model_change_rejects_running_old_inference():
    started, release = threading.Event(), threading.Event()

    class Model:
        task = "detect"

        def predict(self, image, rotation, confidence, view):
            started.set()
            assert release.wait(5)
            return Prediction(image, (0, 0), 0)

    worker = YoloWorker(lambda path: Model())
    try:
        first = worker.load("first.pt")
        wait_events(worker, "loaded")
        worker.request((0, 0, 0, "side_by_side"), np.zeros((2, 4, 3), np.uint8), 0.25)
        assert started.wait(5)
        second = worker.load("second.pt")
        release.set()
        event = wait_events(worker, "loaded")
        assert event.generation == second != first
        assert worker.poll() == []
    finally:
        release.set()
        worker.close()
        worker._thread.join(5)


def test_worker_reports_inference_failures():
    model = Mock(task="detect")
    model.predict.side_effect = ValueError("invalid output")
    worker = YoloWorker(lambda path: model)
    try:
        worker.load("model.pt")
        wait_events(worker, "loaded")
        worker.request((1, 0, 0, "side_by_side"), np.zeros((2, 4, 3), np.uint8), 0.25)
        event = wait_events(worker, "error")
        assert event.key == (1, 0, 0, "side_by_side")
        assert "invalid output" in event.message
    finally:
        worker.close()
        worker._thread.join(5)


@pytest.fixture
def panel():
    panel = YoloPanel.__new__(YoloPanel)
    panel._worker = Mock()
    panel._ready = True
    panel._generation = 2
    panel._key = None
    panel._requested = None
    panel._prediction = None
    panel._enabled = Mock()
    panel._enabled.get.return_value = True
    panel._redraw = Mock()
    panel._status = Mock()
    panel.after = Mock()
    return panel


def test_panel_never_overlays_a_different_frame_or_model(panel):
    image = np.zeros((2, 4, 3), np.uint8)
    key = (1, 2, 0, "side_by_side")
    panel.display(key, image)
    panel.display(key, image)
    panel._worker.request.assert_called_once()
    prediction = Prediction(image + 10, (1, 1), 0.02)
    panel._worker.poll.return_value = [
        Event(1, "prediction", key, prediction),
        Event(2, "prediction", (1, 1, 0, "side_by_side"), prediction),
    ]
    panel._poll()
    assert panel.display(key, image) is image
    panel._worker.poll.return_value = [Event(2, "prediction", key, prediction)]
    panel._poll()
    assert panel.display(key, image) is prediction.image
    assert panel.display((2, 2, 0, "side_by_side"), image) is image  # recording/correction
    assert panel.display((2, 2, 1, "side_by_side"), image) is image  # orientation
    panel._enabled.get.return_value = False
    assert panel.display(key, image) is image


@pytest.mark.parametrize("view,counts", [("left", (2, None)), ("right", (None, 3))])
def test_view_change_rejects_stale_stereo_overlay_and_reports_selected_camera(panel, view, counts):
    stereo = np.zeros((2, 6, 3), np.uint8)
    old_key = (0, 0, 0, "side_by_side")
    key = (0, 0, 0, view)
    panel.display(old_key, stereo)
    selected = stereo[:, :3] if view == "left" else stereo[:, 3:]
    panel.display(key, selected)
    panel._worker.poll.return_value = [
        Event(2, "prediction", old_key, Prediction(stereo + 10, (1, 1), 0.01)),
    ]
    panel._poll()
    assert panel.display(key, selected) is selected
    prediction = Prediction(selected + 20, counts, 0.01)
    panel._worker.poll.return_value = [Event(2, "prediction", key, prediction)]
    panel._poll()
    assert panel.display(key, selected) is prediction.image
    status = panel._status.configure.call_args.kwargs["text"]
    assert f"{view} camera" in status
    assert ("Right:" if view == "left" else "Left:") not in status


def test_real_ultralytics_segmentation_plot(results_type):
    image = np.zeros((64, 128, 3), np.uint8)
    model = Mock()

    def predict(source, **options):
        results = []
        for camera in source:
            mask = np.zeros((1, 64, 64), np.float32)
            mask[0, 16:48, 16:48] = 1
            results.append(results_type(
                orig_img=camera, path="local", names={0: "object"},
                boxes=np.array([[16, 16, 48, 48, 0.9, 0]], dtype=np.float32), masks=mask,
            ))
        return results

    model.predict.side_effect = predict
    backend = YoloBackend.__new__(YoloBackend)
    backend._model = model
    backend._device = None
    prediction = backend.predict(image, 0, 0.25, "side_by_side")
    assert prediction.counts == (1, 1)
    assert np.any(prediction.image[30:35, 30:35] != 0)
    assert np.any(prediction.image[30:35, 94:99] != 0)
    assert not image.any()


@pytest.mark.parametrize("spec,task", [
    ("yolo11n.yaml", "detect"), ("yolo11n-seg.yaml", "segment"),
])
def test_real_local_checkpoint_loading_and_inference(results_type, tmp_path, spec, task):
    from ultralytics import YOLO

    model = YOLO(spec)  # Bundled architecture, random weights; no model download.
    path = tmp_path / spec.replace(".yaml", ".pt")
    model.save(path)
    backend = YoloBackend(str(path))
    backend._model.overrides["max_det"] = 2
    image = np.random.default_rng(42).integers(0, 256, (64, 128, 3), dtype=np.uint8)
    original = image.copy()
    prediction = backend.predict(image, 1, 1e-6, "side_by_side")
    assert backend.task == task
    assert prediction.image.shape == image.shape
    np.testing.assert_array_equal(image, original)


def test_checkpoint_with_dill_serialized_function_loads(results_type, tmp_path):
    import dill
    import torch
    from ultralytics import YOLO

    model = YOLO("yolo11n.yaml")
    model.model.checkpoint_transform = lambda value: value + 1
    path = tmp_path / "requires-dill.pt"
    torch.save({"model": model.model}, path, pickle_module=dill)
    backend = YoloBackend(str(path))
    assert backend.task == "detect"
    assert backend._model.model.checkpoint_transform(4) == 5
