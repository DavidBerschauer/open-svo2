import threading
import time
from dataclasses import replace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from open_svo2_viewer.yolo import Event, Prediction, YoloBackend, YoloSettings, YoloWorker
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
                orig_img=plotted, path="local", names={0: "object"},
                boxes=np.zeros((i + 1, 6), dtype=np.float32))
            results.append(result)
        return results

    model.predict.side_effect = predict
    backend = YoloBackend.__new__(YoloBackend)
    backend._model = model
    backend._device = None
    backend._plot = Mock(side_effect=lambda result, settings: result.orig_img)
    prediction = backend.predict(image, rotation, view, YoloSettings())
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

        def predict(self, image, rotation, view, settings):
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
        worker.request(keys[0], np.zeros((2, 4, 3), np.uint8), YoloSettings())
        assert started.wait(5)
        worker.request(keys[1], np.full((2, 4, 3), 1, np.uint8), YoloSettings())
        worker.request(keys[2], np.full((2, 4, 3), 2, np.uint8), YoloSettings())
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

        def predict(self, image, rotation, view, settings):
            started.set()
            assert release.wait(5)
            return Prediction(image, (0, 0), 0)

    worker = YoloWorker(lambda path: Model())
    try:
        first = worker.load("first.pt")
        wait_events(worker, "loaded")
        worker.request((0, 0, 0, "side_by_side"), np.zeros((2, 4, 3), np.uint8), YoloSettings())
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
        worker.request((1, 0, 0, "side_by_side"), np.zeros((2, 4, 3), np.uint8), YoloSettings())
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
    panel._settings = YoloSettings()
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
    prediction = backend.predict(image, 0, "side_by_side", YoloSettings())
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
    prediction = backend.predict(image, 1, "side_by_side", YoloSettings(confidence=1e-6))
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


def test_inference_and_visualization_options_are_forwarded(results_type):
    image = np.zeros((64, 64, 3), np.uint8)
    result = results_type(
        orig_img=image.copy(), path="local", names={0: "object"},
        boxes=np.zeros((0, 6), np.float32))
    backend = YoloBackend.__new__(YoloBackend)
    backend._device = None
    backend._model = Mock()
    backend._model.predict.return_value = [result]
    backend._plot = Mock(return_value=image.copy())
    settings = YoloSettings(
        image_size=960, confidence=0.73, show_boxes=False, show_labels=False,
        show_confidence=False, show_masks=False, line_width=5, color=(18, 52, 86),
    )
    backend.predict(image, 0, "left", settings)
    options = backend._model.predict.call_args.kwargs
    assert options["imgsz"] == 960 and options["conf"] == 0.73
    backend._plot.assert_called_once_with(result, settings)


@pytest.mark.parametrize("alpha", [0.0, 0.25, 1.0])
@pytest.mark.parametrize("local", [False, True])
def test_mask_color_opacity_and_visibility(results_type, alpha, local):
    image = np.zeros((64, 64, 3), np.uint8)
    mask = np.zeros((1, 64, 64), np.float32)
    mask[:, 16:48, 16:48] = 1
    result = results_type(
        orig_img=image, path="local", names={0: "object"},
        boxes=np.array([[16, 16, 48, 48, 0.9, 0]], np.float32), masks=mask,
    )
    if local:
        import torch
        from ultralytics.engine.results import Masks

        result.masks = Masks((
            torch.tensor([[16, 16, 48, 48, 0, 0]]),
            [torch.ones((1, 32, 32), dtype=torch.bool)], (64, 64),
        ), (64, 64))
    settings = YoloSettings(show_boxes=False, mask_alpha=alpha, color=(255, 0, 0))
    plotted = YoloBackend._plot(result, settings)
    np.testing.assert_allclose(plotted[32, 32], [0, 0, int(255 * alpha)], atol=1)
    hidden = YoloBackend._plot(result, replace(settings, show_masks=False))
    np.testing.assert_array_equal(hidden, image)
    np.testing.assert_array_equal(image, 0)
    if local:
        assert "data" not in result.masks.__dict__


def test_box_color_without_labels_or_masks(results_type):
    image = np.zeros((64, 64, 3), np.uint8)
    result = results_type(
        orig_img=image, path="local", names={0: "object"},
        boxes=np.array([[16, 16, 48, 48, 0.9, 0]], np.float32),
    )
    settings = YoloSettings(
        show_labels=False, show_confidence=False, show_masks=False,
        line_width=2, color=(255, 0, 0),
    )
    plotted = YoloBackend._plot(result, settings)
    np.testing.assert_array_equal(plotted[16, 32], [0, 0, 255])
    assert not plotted[:12].any()


def test_settings_change_rejects_running_old_inference_without_reloading():
    started, release = threading.Event(), threading.Event()
    calls = []

    class Model:
        task = "detect"

        def predict(self, image, rotation, view, settings):
            calls.append(settings)
            if len(calls) == 1:
                started.set()
                assert release.wait(5)
            return Prediction(image, (0, None), 0)

    factory = Mock(return_value=Model())
    worker = YoloWorker(factory)
    image = np.zeros((2, 3, 3), np.uint8)
    key = (0, 0, 0, "left")
    settings = YoloSettings(image_size=960, confidence=0.7)
    try:
        worker.load("model.pt")
        wait_events(worker, "loaded")
        worker.request(key, image, YoloSettings())
        assert started.wait(5)
        worker.request(key, image, settings)
        release.set()
        event = wait_events(worker, "prediction")
        assert event.settings == settings
        assert calls == [YoloSettings(), settings]
        factory.assert_called_once_with("model.pt")
    finally:
        release.set()
        worker.close()
        worker._thread.join(5)


@pytest.mark.parametrize("values", [
    {"image_size": 0}, {"confidence": -0.1}, {"confidence": float("nan")},
    {"line_width": -1}, {"mask_alpha": 1.1}, {"mask_alpha": float("inf")},
])
def test_invalid_settings_are_rejected(values):
    with pytest.raises(ValueError):
        YoloSettings(**values)


def test_panel_rejects_queued_results_and_errors_from_old_settings(panel):
    image = np.zeros((2, 3, 3), np.uint8)
    key = (0, 0, 0, "left")
    panel._settings = YoloSettings(confidence=0.7)
    panel.display(key, image)
    panel._worker.poll.return_value = [
        Event(2, "prediction", key, Prediction(image + 10, (1, None), 0)),
        Event(2, "error", key, message="obsolete error"),
    ]
    panel._poll()
    assert panel.display(key, image) is image
    panel._enabled.set.assert_not_called()
    panel._worker.request.assert_called_once_with(key, image, panel._settings)


@pytest.mark.parametrize("confidence,valid", [("0.7", True), ("nan", False), ("abc", False)])
def test_apply_settings_validates_before_invalidating_current_prediction(panel, confidence, valid):
    for name, value in {
        "_image_size": "960", "_confidence": confidence, "_line_width": "3",
        "_mask_alpha": "0.4", "_boxes": True, "_labels": False,
        "_scores": False, "_masks": True,
    }.items():
        setattr(panel, name, Mock(get=Mock(return_value=value)))
    panel._color = (18, 52, 86)
    panel._validation = Mock()
    prediction = Prediction(np.zeros((2, 3, 3), np.uint8), (0, None), 0)
    panel._prediction = prediction
    panel._apply_settings()
    panel._worker.load.assert_not_called()
    if valid:
        assert panel._settings == YoloSettings(
            image_size=960, confidence=0.7, line_width=3, mask_alpha=0.4,
            show_labels=False, show_confidence=False, color=(18, 52, 86))
        assert panel._prediction is None
        panel._worker.clear_frame.assert_called_once()
        panel._redraw.assert_called_once()
    else:
        assert panel._settings == YoloSettings()
        assert panel._prediction is prediction
        panel._worker.clear_frame.assert_not_called()
        panel._redraw.assert_not_called()
        assert "Invalid settings" in panel._validation.configure.call_args.kwargs["text"]


@pytest.mark.parametrize("labels,confidence,expected", [
    (True, True, "object 0.90"), (True, False, "object"),
    (False, True, "0.90"), (False, False, ""),
])
def test_label_and_score_visibility_are_independent(results_type, labels, confidence, expected):
    result = results_type(
        orig_img=np.zeros((64, 64, 3), np.uint8), path="local", names={0: "object"},
        boxes=np.array([[16, 16, 48, 48, 0.9, 0]], np.float32),
    )
    with patch("ultralytics.utils.plotting.Annotator.box_label") as draw:
        YoloBackend._plot(result, YoloSettings(show_labels=labels, show_confidence=confidence))
    assert draw.call_args.args[1] == expected


@pytest.fixture
def live_panel(panel):
    import tkinter as tk

    interpreter = tk.Tcl()
    for name, value in {
        "_image_size": "640", "_confidence": "0.25",
        "_line_width": "0", "_mask_alpha": "0.5",
    }.items():
        setattr(panel, name, tk.StringVar(master=interpreter, value=value))
    for name in ("_boxes", "_labels", "_scores", "_masks"):
        setattr(panel, name, tk.BooleanVar(master=interpreter, value=True))
    panel._color = None
    panel._color_label = Mock()
    panel._validation = Mock()
    panel._watch_settings()
    yield panel


@pytest.mark.parametrize("variable,value,setting,expected", [
    ("_image_size", "960", "image_size", 960),
    ("_confidence", "0.7", "confidence", 0.7),
    ("_line_width", "4", "line_width", 4),
    ("_mask_alpha", "0.3", "mask_alpha", 0.3),
    ("_boxes", False, "show_boxes", False),
    ("_labels", False, "show_labels", False),
    ("_scores", False, "show_confidence", False),
    ("_masks", False, "show_masks", False),
])
def test_settings_apply_on_value_change_without_confirmation(
    live_panel, variable, value, setting, expected,
):
    getattr(live_panel, variable).set(value)
    assert getattr(live_panel._settings, setting) == expected
    live_panel._worker.clear_frame.assert_called_once()
    live_panel._redraw.assert_called_once()
    live_panel._worker.load.assert_not_called()


def test_incomplete_live_input_keeps_result_until_value_is_valid(live_panel):
    prediction = Prediction(np.zeros((2, 3, 3), np.uint8), (0, None), 0)
    live_panel._prediction = prediction
    live_panel._confidence.set("")
    assert live_panel._settings == YoloSettings()
    assert live_panel._prediction is prediction
    live_panel._redraw.assert_not_called()
    assert "Invalid settings" in live_panel._validation.configure.call_args.kwargs["text"]
    live_panel._confidence.set("0.8")
    assert live_panel._settings.confidence == 0.8
    assert live_panel._prediction is None
    live_panel._redraw.assert_called_once()


def test_color_selection_and_reset_apply_without_confirmation(live_panel):
    with patch("open_svo2_viewer.yolo_ui.colorchooser.askcolor") as choose:
        choose.return_value = ((18, 52, 86), "#123456")
        live_panel._choose_color()
        assert live_panel._settings.color == (18, 52, 86)
        live_panel._redraw.assert_called_once()
        choose.return_value = (None, None)
        live_panel._choose_color()
        assert live_panel._settings.color == (18, 52, 86)
        live_panel._redraw.assert_called_once()
    live_panel._reset_color()
    assert live_panel._settings.color is None
    assert live_panel._redraw.call_count == 2
