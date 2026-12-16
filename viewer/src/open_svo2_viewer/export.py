"""Sequence selection and asynchronous raw-frame export using the core library."""

import queue
import threading
import time
import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from tkinter import filedialog, ttk
from typing import Literal

from open_svo2 import images_from_svo2


class ExportPanel(ttk.Frame):
    def __init__(
        self, parent: tk.Misc, current_frame: Callable[[], int | None],
        changed: Callable[[], None], current_rotation: Callable[[], int],
    ):
        super().__init__(parent, padding=6)
        self._current_frame = current_frame
        self._current_rotation = current_rotation
        self._changed = changed
        self.path: str | None = None
        self.start = 0
        self.end = 0
        self.frame_count = 0
        self.active = False
        self._events: queue.Queue[tuple[str, int | str]] = queue.Queue()
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self._started = 0.0
        self._total = 0
        selection = ttk.Frame(self)
        selection.pack(fill="x")
        self._controls = ttk.Frame(self)
        self._controls.pack(fill="x")
        for label, end in (("Set start = current frame", False), ("Set end = current frame", True)):
            ttk.Button(
                selection, text=label, command=lambda e=end: self._mark(e),
            ).pack(side="left", padx=3)
        self._range = ttk.Label(selection, text="Open a recording to select frames.")
        self._range.pack(side="left", padx=8)
        self._format = tk.StringVar(value="png")
        self._stereo = tk.StringVar(value="side_by_side")
        self._compression = tk.StringVar(value="6")
        self._quality = tk.StringVar(value="2")
        for label, variable, values in (
            ("Format", self._format, ("png", "jpeg")),
            ("View", self._stereo, ("side_by_side", "left", "right", "split")),
        ):
            ttk.Label(self._controls, text=label).pack(side="left", padx=(6, 2))
            ttk.Combobox(
                self._controls, textvariable=variable, values=values,
                state="readonly", width=13,
            ).pack(side="left")
        for label, variable in (
            ("PNG compression 0–9", self._compression),
            ("JPEG qscale 2–31 (2 = best)", self._quality),
        ):
            ttk.Label(self._controls, text=label).pack(side="left", padx=(8, 2))
            ttk.Entry(self._controls, textvariable=variable, width=4).pack(side="left")
        destination = ttk.Frame(self)
        destination.pack(fill="x", pady=4)
        ttk.Label(destination, text="Output folder").pack(side="left", padx=4)
        self._output = tk.StringVar()
        ttk.Entry(destination, textvariable=self._output).pack(
            side="left", fill="x", expand=True)
        ttk.Button(destination, text="Browse…", command=self._browse).pack(side="left", padx=4)
        self._start_button = ttk.Button(destination, text="Export", command=self._start)
        self._start_button.pack(side="left", padx=4)
        self._cancel_button = ttk.Button(
            destination, text="Cancel", command=self._cancel.set, state="disabled")
        self._cancel_button.pack(side="left", padx=4)
        self._progress = ttk.Progressbar(self, mode="determinate")
        self._progress.pack(fill="x")
        self._status = ttk.Label(
            self, text="Inclusive range · viewer rotation included · no crop/undistortion.")
        self._status.pack(anchor="w", pady=3)
        self._protect_inputs(self)
        self._poll_job = self.after(100, self._poll)

    def _protect_inputs(self, widget: tk.Misc) -> None:
        root = str(self.winfo_toplevel())
        widget.bindtags(tuple(tag for tag in widget.bindtags() if tag != root))
        for child in widget.winfo_children():
            self._protect_inputs(child)

    def set_recording(self, path: str) -> None:
        self.path = str(Path(path).resolve())
        self.frame_count = 0
        self.start = self.end = 0
        source = Path(self.path)
        self._output.set(str(source.with_name(source.stem + "_frames")))
        self._range.configure(text="Waiting for recording metadata…")
        self._progress.configure(value=0)
        self._status.configure(
            text="Inclusive range · viewer rotation included · no crop/undistortion.",
            foreground="",
        )

    def set_frame_count(self, count: int) -> None:
        self.frame_count = count
        self.start, self.end = 0, max(0, count - 1)
        self._show_range()

    def _show_range(self) -> None:
        self._range.configure(text=(
            f"Frames {self.start + 1}–{self.end + 1} inclusive "
            f"({self.end - self.start + 1} frames)"
        ))
        self._changed()

    def _mark(self, end: bool) -> None:
        index = self._current_frame()
        if self.active:
            self._status.configure(
                text="Selection is locked while exporting.", foreground="#e06060")
            return
        if index is None or not self.frame_count:
            self._status.configure(text="Wait for a decoded frame.", foreground="#e06060")
            return
        if end:
            self.end = index
            self.start = min(self.start, index)
        else:
            self.start = index
            self.end = max(self.end, index)
        self._show_range()

    def _browse(self) -> None:
        path = filedialog.askdirectory(
            parent=self, title="Choose image export folder", mustexist=False,
            initialdir=str(Path(self.path).parent) if self.path else None,
        )
        if path:
            self._output.set(path)

    def _start(self) -> None:
        if self.active:
            return
        try:
            if self.path is None or not self.frame_count:
                raise ValueError("Open a recording and wait for metadata first.")
            if not self._output.get().strip():
                raise ValueError("Choose an output folder.")
            compression, quality = int(self._compression.get()), int(self._quality.get())
            if not 0 <= compression <= 9 or not 2 <= quality <= 31:
                raise ValueError("PNG compression must be 0–9 and JPEG qscale 2–31.")
            image_format = self._format.get()
            stereo = self._stereo.get()
            if image_format not in ("png", "jpeg") or stereo not in (
                "side_by_side", "left", "right", "split",
            ):
                raise ValueError("Select a supported format and camera layout.")
            directory = Path(self._output.get()).expanduser().resolve()
            if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
                raise ValueError(
                    "Choose a new or empty output folder; files are never overwritten.")
        except (ValueError, OSError) as e:
            self._status.configure(text=str(e), foreground="#e06060")
            return
        self._cancel.clear()
        self.active = True
        self._total = self.end - self.start + 1
        self._started = time.monotonic()
        self._progress.configure(value=0, maximum=self._total)
        self._start_button.configure(state="disabled")
        self._cancel_button.configure(state="normal")
        self._status.configure(text=f"Exporting 0/{self._total} · ETA calculating…", foreground="")
        rotation = self._current_rotation()
        self._thread = threading.Thread(
            target=self._run,
            args=(self.path, str(directory), self.start, self.end, image_format, stereo,
                  compression, quality, rotation),
            name="svo2-export",
        )
        self._thread.start()

    def _run(
        self, path: str, output: str, start: int, end: int,
        image_format: Literal["png", "jpeg"],
        stereo: Literal["side_by_side", "left", "right", "split"],
        compression: int, quality: int, rotation: int,
    ) -> None:
        last_report = 0.0

        def progress(count: int) -> None:
            nonlocal last_report
            now = time.monotonic()
            if now - last_report >= 0.1 or count == end - start + 1:
                self._events.put(("progress", count))
                last_report = now

        try:
            count = images_from_svo2(
                path, output, start_frame=start, end_frame=end, image_format=image_format,
                stereo=stereo, png_compression=compression, jpeg_qscale=quality,
                rotation=rotation,
                progress=progress, cancelled=self._cancel.is_set,
            )
            self._events.put((
                "done", f"Exported {count} frames to {output} (including frames.csv)."))
        except InterruptedError:
            self._events.put((
                "cancelled", f"Export cancelled. Partial output retained in {output}."))
        except Exception as e:
            self._events.put((
                "error", f"Export failed: {e}. Partial output may remain in {output}."))

    def _poll(self) -> None:
        while True:
            try:
                kind, value = self._events.get_nowait()
            except queue.Empty:
                break
            if kind == "progress" and isinstance(value, int):
                self._progress.configure(value=value)
                elapsed = time.monotonic() - self._started
                eta = round(elapsed / value * (self._total - value))
                self._status.configure(text=(
                    f"Exporting {value}/{self._total} ({value / self._total:.0%}) · "
                    f"ETA {eta // 60}:{eta % 60:02d}"
                ))
            else:
                self.active = False
                self._start_button.configure(state="normal")
                self._cancel_button.configure(state="disabled")
                self._status.configure(
                    text=str(value), foreground="#e06060" if kind == "error" else "")
        self._poll_job = self.after(100, self._poll)

    def close(self) -> None:
        self._cancel.set()
        self.after_cancel(self._poll_job)
