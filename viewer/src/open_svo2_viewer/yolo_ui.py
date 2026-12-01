"""Model selection and frame-matched YOLO overlays for the viewer."""

import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from tkinter import filedialog, ttk

import numpy as np
from numpy.typing import NDArray

from .yolo import FrameKey, Prediction, YoloWorker


class YoloPanel(ttk.Frame):
    def __init__(self, parent: tk.Misc, redraw: Callable[[], None]):
        super().__init__(parent)
        self._redraw = redraw
        self._worker = YoloWorker()
        self._generation = 0
        self._ready = False
        self._key: FrameKey | None = None
        self._requested: FrameKey | None = None
        self._prediction: Prediction | None = None
        self._enabled = tk.BooleanVar(value=True)
        ttk.Button(
            self, text="Load YOLO…", takefocus=0, command=self._choose_model,
        ).pack(side="left", padx=8, pady=3)
        ttk.Checkbutton(
            self, text="YOLO overlays", variable=self._enabled,
            command=self._toggle,
        ).pack(side="left")
        self._model_label = ttk.Label(self, text="No model loaded")
        self._model_label.pack(side="left", padx=12)
        self._status = ttk.Label(self, text="Load only trusted .pt files (may execute code).")
        self._status.pack(side="left", padx=8)
        self._poll_job = self.after(30, self._poll)

    def _choose_model(self) -> None:
        path = filedialog.askopenfilename(
            parent=self, title="Load trusted local Ultralytics YOLO model",
            filetypes=[("Ultralytics PyTorch model", "*.pt")],
        )
        if path:
            self.load_model(path)

    def load_model(self, path: str) -> None:
        self._ready = False
        self._enabled.set(True)
        self.clear_frame()
        self._model_label.configure(text=Path(path).name)
        self._status.configure(text="Loading model…", foreground="")
        self._generation = self._worker.load(path)
        self._redraw()

    def clear_frame(self) -> None:
        self._key = None
        self._requested = None
        self._prediction = None
        self._worker.clear_frame()
        if self._ready:
            self._status.configure(text="Ready — waiting for a frame.", foreground="")

    def display(
        self, key: FrameKey, image: NDArray[np.uint8],
    ) -> NDArray[np.uint8]:
        if key != self._key:
            self._key = key
            self._prediction = None
        if not self._ready or not self._enabled.get():
            return image
        if self._prediction is not None:
            return self._prediction.image
        if key != self._requested:
            self._requested = key
            self._worker.request(key, image, confidence=0.25)
            self._status.configure(text="Analyzing current frame…", foreground="")
        return image

    def _toggle(self) -> None:
        self.clear_frame()
        if not self._enabled.get():
            self._status.configure(text="YOLO off; unannotated preview.", foreground="")
        self._redraw()

    def _poll(self) -> None:
        for event in self._worker.poll():
            if event.generation != self._generation:
                continue
            if event.kind == "loaded":
                self._ready = True
                self._model_label.configure(
                    text=f"{self._model_label.cget('text')} ({event.message})")
                self._status.configure(text=f"{event.message} model ready.", foreground="")
                self._redraw()
            elif event.kind == "error":
                if event.key is not None and event.key != self._key:
                    continue
                self._enabled.set(False)
                self._prediction = None
                self._status.configure(text=event.message, foreground="#e06060")
                self._redraw()
            elif (
                event.kind == "prediction" and event.key is not None and event.key == self._key
                and event.prediction is not None and self._enabled.get()
            ):
                self._prediction = event.prediction
                counts = "  ".join(
                    f"{camera}: {count}"
                    for camera, count in zip(("Left", "Right"), event.prediction.counts)
                    if count is not None
                )
                scope = (
                    "both cameras" if event.key[3] == "side_by_side"
                    else f"{event.key[3]} camera"
                )
                self._status.configure(text=(
                    f"{counts}  ·  {event.prediction.seconds * 1000:.0f} ms ({scope})"
                ), foreground="")
                self._redraw()
        self._poll_job = self.after(30, self._poll)

    def close(self) -> None:
        self.after_cancel(self._poll_job)
        self._worker.close()
