"""Optional local Ultralytics inference, isolated from the Tk thread."""

import os
import queue
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

# Recording/correction revision, original frame index, display rotation, view.
FrameKey = tuple[int, int, int, str]


@dataclass
class Prediction:
    image: NDArray[np.uint8]
    counts: tuple[int | None, int | None]
    seconds: float


class Backend(Protocol):
    task: str

    def predict(
        self, image: NDArray[np.uint8], rotation: int, confidence: float, view: str,
    ) -> Prediction: ...


class YoloBackend:
    """Local trusted .pt checkpoints only; NumPy input/output is RGB.

    Each camera is oriented like the display for inference, then annotations
    are rotated back. Single-camera input is already selected by the viewer.
    """

    def __init__(self, path: str):
        file = Path(path).expanduser().resolve()
        if not file.is_file() or file.suffix.lower() != ".pt":
            raise ValueError("Select an existing local Ultralytics .pt model file.")
        # Do not let optional ML integrations install packages or contact cloud
        # services when a user opens a local recording.
        os.environ["YOLO_AUTOINSTALL"] = "false"
        os.environ["YOLO_OFFLINE"] = "true"
        try:
            import torch
            from ultralytics import YOLO
        except ModuleNotFoundError as e:
            raise RuntimeError(
                "YOLO dependencies are missing. Restart with: "
                "uv run --project viewer --extra yolo svo2-viewer"
            ) from e
        self._model = YOLO(str(file))
        task = self._model.task
        if not isinstance(task, str) or task not in ("detect", "segment"):
            raise ValueError(f"Unsupported YOLO task: {task}; use detect or segment.")
        self.task: str = task
        self._device = "mps" if torch.backends.mps.is_available() else None

    def predict(
        self, image: NDArray[np.uint8], rotation: int, confidence: float, view: str,
    ) -> Prediction:
        from ultralytics.engine.results import Results

        if view not in ("side_by_side", "left", "right"):
            raise ValueError(f"Unsupported YOLO view: {view}.")
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("YOLO requires an RGB image.")
        cameras = (image,)
        if view == "side_by_side":
            if image.shape[1] % 2:
                raise ValueError("YOLO requires even width for a side-by-side stereo image.")
            width = image.shape[1] // 2
            cameras = (image[:, :width], image[:, width:])
        start = perf_counter()
        sources = [
            np.ascontiguousarray(np.rot90(camera, rotation)[..., ::-1])
            for camera in cameras
        ]
        results = self._model.predict(
            source=sources, conf=confidence, device=self._device, imgsz=640,
            verbose=False, save=False, stream=False,
        )
        if not isinstance(results, list) or len(results) != len(sources):
            raise ValueError("YOLO did not return one result per displayed camera.")
        images = []
        counts = []
        for result, source in zip(results, sources, strict=True):
            if not isinstance(result, Results) or result.boxes is None:
                raise ValueError("YOLO result has no detection boxes.")
            # Ultralytics plots BGR pixels; restore RGB and camera orientation.
            plotted = np.asarray(result.plot(pil=False, boxes=True, masks=True), dtype=np.uint8)
            if plotted.shape != source.shape:
                raise ValueError("YOLO overlay dimensions differ from the input camera image.")
            images.append(np.rot90(plotted[..., ::-1], -rotation))
            counts.append(len(result.boxes))
        return Prediction(
            image=np.concatenate(images, axis=1),
            counts=(counts[0] if view != "right" else None,
                    counts[-1] if view != "left" else None),
            seconds=perf_counter() - start,
        )


@dataclass
class Event:
    generation: int
    kind: str
    key: FrameKey | None = None
    prediction: Prediction | None = None
    message: str = ""


class YoloWorker:
    """Single model-owning worker with a latest-frame-only pending slot.

    A running inference cannot be interrupted. Pending frames coalesce, and
    obsolete results are discarded after file/model/correction changes.
    """

    def __init__(self, factory: Callable[[str], Backend] = YoloBackend):
        self._factory = factory
        self._condition = threading.Condition()
        self._generation = 0
        self._load: tuple[int, str] | None = None
        self._pending: tuple[FrameKey, NDArray[np.uint8], float] | None = None
        self._latest_key: FrameKey | None = None
        self._closed = False
        self._events: queue.Queue[Event] = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="svo2-yolo", daemon=True)
        self._thread.start()

    def load(self, path: str) -> int:
        with self._condition:
            self._generation += 1
            self._load = (self._generation, path)
            self._pending = None
            self._latest_key = None
            self._condition.notify()
            return self._generation

    def request(self, key: FrameKey, image: NDArray[np.uint8], confidence: float) -> None:
        with self._condition:
            self._latest_key = key
            self._pending = (key, image, confidence)
            self._condition.notify()

    def clear_frame(self) -> None:
        with self._condition:
            self._pending = None
            self._latest_key = None

    def poll(self) -> list[Event]:
        events = []
        while True:
            try:
                events.append(self._events.get_nowait())
            except queue.Empty:
                return events

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._pending = None
            self._condition.notify()

    def _run(self) -> None:
        model: Backend | None = None
        while True:
            with self._condition:
                self._condition.wait_for(
                    lambda: self._closed or self._load is not None or self._pending is not None)
                if self._closed:
                    return
                load, self._load = self._load, None
                request, self._pending = self._pending, None
                generation = self._generation
            if load is not None:
                model = None
                try:
                    candidate = self._factory(load[1])
                    with self._condition:
                        if self._closed:
                            return
                        if load[0] != self._generation:
                            continue
                        model = candidate
                        self._events.put(Event(generation, "loaded", message=model.task))
                except Exception as e:
                    self._events.put(Event(generation, "error", message=f"Cannot load YOLO: {e}"))
            elif request is not None and model is not None:
                key, image, confidence = request
                try:
                    prediction = model.predict(image, key[2], confidence, key[3])
                    event = Event(generation, "prediction", key, prediction)
                except Exception as e:
                    event = Event(generation, "error", key, message=f"YOLO inference failed: {e}")
                with self._condition:
                    if self._closed:
                        return
                    if generation == self._generation and key == self._latest_key:
                        self._events.put(event)
