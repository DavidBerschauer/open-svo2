"""Model selection and frame-matched YOLO overlays for the viewer."""

import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from tkinter import colorchooser, filedialog, ttk

import numpy as np
from numpy.typing import NDArray

from .yolo import FrameKey, Prediction, YoloSettings, YoloWorker


class YoloPanel(ttk.Frame):
    def __init__(self, parent: tk.Misc, redraw: Callable[[], None]):
        super().__init__(parent, width=310)
        self._redraw = redraw
        self._worker = YoloWorker()
        self._generation = 0
        self._ready = False
        self._key: FrameKey | None = None
        self._requested: FrameKey | None = None
        self._prediction: Prediction | None = None
        self._settings = YoloSettings()
        self._enabled = tk.BooleanVar(value=True)
        self._scroll = tk.Canvas(self, width=300, highlightthickness=0)
        scrollbar = ttk.Scrollbar(self, orient="vertical", command=self._scroll.yview)
        self._scroll.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self._scroll.pack(side="left", fill="both", expand=True)
        form = ttk.Frame(self._scroll, padding=8)
        window = self._scroll.create_window((0, 0), window=form, anchor="nw")
        form.bind("<Configure>", lambda e: self._scroll.configure(
            scrollregion=self._scroll.bbox("all")))
        self._scroll.bind(
            "<Configure>", lambda e: self._scroll.itemconfigure(window, width=e.width))
        ttk.Label(form, text="YOLO settings").pack(anchor="w", pady=(0, 6))
        ttk.Button(
            form, text="Load YOLO…", takefocus=0, command=self._choose_model,
        ).pack(anchor="w", pady=3)
        ttk.Checkbutton(
            form, text="YOLO overlays", variable=self._enabled,
            command=self._toggle,
        ).pack(anchor="w")
        self._model_label = ttk.Label(form, text="No model loaded", wraplength=270)
        self._model_label.pack(fill="x", pady=4)
        self._status = ttk.Label(
            form, text="Load only trusted .pt files (may execute code).", wraplength=270)
        self._status.pack(fill="x", pady=4)

        inference = ttk.LabelFrame(form, text="Inference", padding=6)
        inference.pack(fill="x", pady=6)
        self._image_size = self._entry(inference, "Image size", "640")
        self._confidence = self._entry(inference, "Min confidence (0–1)", "0.25")
        ttk.Label(
            inference, text="No model reload. Size is rounded up to the model stride.",
            wraplength=250,
        ).pack(fill="x", pady=4)
        visualization = ttk.LabelFrame(form, text="Visualization", padding=6)
        visualization.pack(fill="x", pady=6)
        self._boxes = tk.BooleanVar(value=True)
        self._labels = tk.BooleanVar(value=True)
        self._scores = tk.BooleanVar(value=True)
        self._masks = tk.BooleanVar(value=True)
        for label, variable in (
            ("Boxes", self._boxes), ("Labels", self._labels),
            ("Confidence scores", self._scores), ("Segmentation masks", self._masks),
        ):
            ttk.Checkbutton(visualization, text=label, variable=variable).pack(anchor="w")
        self._line_width = self._entry(visualization, "Line width (0 = auto)", "0")
        self._mask_alpha = self._entry(visualization, "Mask opacity (0–1)", "0.5")
        self._color: tuple[int, int, int] | None = None
        self._color_label = ttk.Label(visualization, text="Model/class colors")
        self._color_label.pack(anchor="w", pady=4)
        row = ttk.Frame(visualization)
        row.pack(fill="x")
        ttk.Button(row, text="Choose color…", command=self._choose_color).pack(side="left")
        ttk.Button(row, text="Class colors", command=self._reset_color).pack(side="left", padx=4)
        self._validation = ttk.Label(form, wraplength=270)
        self._validation.pack(fill="x", pady=6)
        self._watch_settings()
        self._protect_inputs(form)
        self._poll_job = self.after(30, self._poll)

    def _watch_settings(self) -> None:
        for variable in (
            self._image_size, self._confidence, self._line_width, self._mask_alpha,
            self._boxes, self._labels, self._scores, self._masks,
        ):
            variable.trace_add("write", self._apply_settings)

    @staticmethod
    def _entry(parent: tk.Misc, label: str, initial: str) -> tk.StringVar:
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=3)
        ttk.Label(row, text=label).pack(side="left")
        variable = tk.StringVar(value=initial)
        ttk.Entry(row, textvariable=variable, width=8).pack(side="right")
        return variable

    def _protect_inputs(self, widget: tk.Misc) -> None:
        # Editing numeric fields must not trigger the viewer's toplevel shortcuts.
        root = str(self.winfo_toplevel())
        widget.bindtags(tuple(tag for tag in widget.bindtags() if tag != root))
        widget.bind("<MouseWheel>", self._on_wheel)
        widget.bind("<Button-4>", lambda e: self._scroll.yview_scroll(-1, "units"))
        widget.bind("<Button-5>", lambda e: self._scroll.yview_scroll(1, "units"))
        for child in widget.winfo_children():
            self._protect_inputs(child)

    def _on_wheel(self, event) -> str:
        if event.delta:
            self._scroll.yview_scroll(-1 if event.delta > 0 else 1, "units")
        return "break"

    def _choose_color(self) -> None:
        _, value = colorchooser.askcolor(parent=self, title="Box and mask color")
        if value:
            self._color = (int(value[1:3], 16), int(value[3:5], 16), int(value[5:7], 16))
            self._color_label.configure(text=value)
            self._apply_settings()

    def _reset_color(self) -> None:
        self._color = None
        self._color_label.configure(text="Model/class colors")
        self._apply_settings()

    def _apply_settings(self, *_args: str) -> None:
        try:
            settings = YoloSettings(
                image_size=int(self._image_size.get()), confidence=float(self._confidence.get()),
                show_boxes=self._boxes.get(), show_labels=self._labels.get(),
                show_confidence=self._scores.get(), show_masks=self._masks.get(),
                line_width=int(self._line_width.get()), mask_alpha=float(self._mask_alpha.get()),
                color=self._color,
            )
        except ValueError as e:
            self._validation.configure(text=f"Invalid settings: {e}", foreground="#e06060")
            return
        self._validation.configure(text="Applied — no model reload.", foreground="")
        if settings != self._settings:
            self._settings = settings
            self.clear_frame()
            self._redraw()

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
            self._worker.request(key, image, self._settings)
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
                if event.key is not None and (
                    event.key != self._key or event.settings != self._settings
                ):
                    continue
                self._enabled.set(False)
                self._prediction = None
                self._status.configure(text=event.message, foreground="#e06060")
                self._redraw()
            elif (
                event.kind == "prediction" and event.key is not None and event.key == self._key
                and event.settings == self._settings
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
