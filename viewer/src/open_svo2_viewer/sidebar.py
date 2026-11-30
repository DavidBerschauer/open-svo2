"""Collapsible recording details and asynchronous factory calibration controls."""

import json
import queue
import threading
import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from tkinter import filedialog, ttk

from open_svo2 import Metadata

from .calibration import (
    CALIBRATION_URL,
    MAX_CONFIG_BYTES,
    FactoryCalibration,
    Undistorter,
    download_calibration,
)


class Sidebar(ttk.Frame):
    def __init__(
        self, parent: tk.Misc, on_undistorter: Callable[[Undistorter | None], None],
    ):
        super().__init__(parent, width=400)
        self._on_undistorter = on_undistorter
        self._metadata: Metadata | None = None
        self._calibration: FactoryCalibration | None = None
        self._undistorter: Undistorter | None = None
        self._generation = 0
        self._results: queue.Queue[
            tuple[int, str, str | FactoryCalibration | Undistorter]
        ] = queue.Queue()
        self._enabled = tk.BooleanVar(value=False)
        ttk.Label(self, text="Recording details").pack(anchor="w", padx=8, pady=4)
        self.details = self._text(height=12)
        self._replace(self.details, "Open an SVO2 file to view metadata.")
        row = ttk.Frame(self)
        row.pack(fill="x", padx=4)
        self.fetch = ttk.Button(row, text="Fetch factory calibration", command=self._fetch)
        self.fetch.pack(side="left")
        self.load = ttk.Button(row, text="Load .conf…", command=self._load)
        self.load.pack(side="left", padx=4)
        ttk.Label(
            self, text="Fetch sends only the camera serial to calib.stereolabs.com.",
            wraplength=380,
        ).pack(anchor="w", padx=8, pady=4)
        self.undistort = ttk.Checkbutton(
            self, text="Undistort preview (raw images only)", variable=self._enabled,
            command=self._toggle_undistortion,
        )
        self.undistort.pack(anchor="w", padx=8)
        self.status = ttk.Label(self, wraplength=380)
        self.status.pack(fill="x", padx=8, pady=4)
        self.parameters = self._text(height=16)
        self._replace(self.parameters, "No calibration loaded.")
        self._update_controls()
        self._poll_job = self.after(30, self._poll)

    def _text(self, height: int) -> tk.Text:
        container = ttk.Frame(self)
        container.pack(fill="both", expand=True, padx=4, pady=4)
        text = tk.Text(container, width=46, height=height, wrap="word", font="TkFixedFont")
        scroll = ttk.Scrollbar(container, command=text.yview)
        text.configure(yscrollcommand=scroll.set)
        text.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        # Keep Text's copy/selection behavior without triggering playback or
        # navigation shortcuts bound to the toplevel.
        text.bindtags((str(text), "Text", "all"))
        for key in ("<Command-a>", "<Control-a>"):
            text.bind(key, lambda e, widget=text: self._select_all(widget))
        ttk.Button(
            self, text="Copy all", takefocus=0,
            command=lambda: self._copy(text),
        ).pack(anchor="e", padx=4)
        return text

    @staticmethod
    def _select_all(text: tk.Text) -> str:
        text.tag_add("sel", "1.0", "end-1c")
        return "break"

    def _copy(self, text: tk.Text) -> None:
        self.clipboard_clear()
        self.clipboard_append(text.get("1.0", "end-1c"))

    @staticmethod
    def _replace(text: tk.Text, value: str) -> None:
        text.configure(state="normal")
        text.delete("1.0", "end")
        text.insert("1.0", value)
        text.configure(state="disabled")

    def reset(self) -> None:
        self._generation += 1
        self._metadata = None
        self._calibration = None
        self._undistorter = None
        self._enabled.set(False)
        self._on_undistorter(None)
        self.status.configure(text="")
        self._replace(self.details, "Loading recording metadata…")
        self._replace(self.parameters, "No calibration loaded.")
        self._update_controls()

    def set_recording(self, metadata: Metadata, details: str) -> None:
        self._metadata = metadata
        self._replace(self.details, details)
        self._update_controls()

    def show_error(self, message: str) -> None:
        if self._metadata is None:
            self._replace(self.details, message)

    def close(self) -> None:
        self._generation += 1
        self.after_cancel(self._poll_job)

    def _update_controls(self, busy: bool = False) -> None:
        state = "normal" if self._metadata is not None and not busy else "disabled"
        self.fetch.configure(state=state)
        self.load.configure(state=state)
        self.undistort.configure(
            state="normal" if self._calibration is not None and not busy else "disabled")

    def _fetch(self) -> None:
        self._start_load(None)

    def _load(self) -> None:
        path = filedialog.askopenfilename(
            parent=self, title="Factory calibration for this camera",
            filetypes=[("Stereolabs calibration", "*.conf"), ("All files", "*")],
        )
        if path:
            self._start_load(path)

    def _start_load(self, path: str | None) -> None:
        if self._metadata is None:
            return
        header = self._metadata.header
        self._generation += 1
        generation = self._generation
        self._calibration = None
        self._undistorter = None
        self._enabled.set(False)
        self._on_undistorter(None)
        self.status.configure(text="Loading calibration…")
        self._replace(self.parameters, "")
        self._update_controls(busy=True)

        def work() -> None:
            try:
                if path is None:
                    raw = download_calibration(header.serial_number)
                    origin = CALIBRATION_URL.format(serial=header.serial_number)
                else:
                    with open(path, "rb") as file:
                        data = file.read(MAX_CONFIG_BYTES + 1)
                    if len(data) > MAX_CONFIG_BYTES:
                        raise ValueError("Calibration file exceeds 1 MiB.")
                    raw = data.decode("utf-8-sig")
                    origin = f"Local file: {Path(path).name}\nCamera serial not verified."
                self._results.put((generation, "raw", f"{origin}\n\n{raw}"))
                calibration = FactoryCalibration.from_text(
                    raw, header.serial_number, header.width, header.height)
                self._results.put((generation, "calibration", calibration))
            except Exception as e:
                self._results.put((generation, "error", f"Calibration failed: {e}"))

        threading.Thread(target=work, daemon=True, name="svo2-calibration").start()

    def _toggle_undistortion(self) -> None:
        if not self._enabled.get():
            self._on_undistorter(None)
            return
        if self._calibration is None:
            self._enabled.set(False)
            return
        if self._undistorter is not None:
            self._on_undistorter(self._undistorter)
            return
        calibration = self._calibration
        generation = self._generation
        self._update_controls(busy=True)
        self.status.configure(text="Preparing undistortion maps…")

        def work() -> None:
            try:
                self._results.put((generation, "maps", Undistorter(calibration)))
            except Exception as e:
                self._results.put((generation, "error", f"Undistortion failed: {e}"))

        threading.Thread(target=work, daemon=True, name="svo2-undistort").start()

    def _poll(self) -> None:
        while True:
            try:
                generation, kind, value = self._results.get_nowait()
            except queue.Empty:
                break
            if generation != self._generation:
                continue
            if kind == "raw" and isinstance(value, str):
                self._replace(self.parameters, value)
            elif kind == "calibration" and isinstance(value, FactoryCalibration):
                self._calibration = value
                raw = self.parameters.get("1.0", "end-1c")
                self._replace(self.parameters, (
                    f"Camera serial (requested): {value.serial}\n"
                    f"Validated mode: {value.mode} ({value.width}x{value.height})\n"
                    "K in pixels; D order: k1,k2,p1,p2,k3[,k4,k5,k6].\n"
                    "Stereo translation: mm; rotation: rad.\n\n"
                    f"{json.dumps(value.intrinsics.as_dict(), indent=2)}\n\n"
                    f"--- Original factory configuration ---\n{raw}"
                ))
                self.status.configure(text=(
                    "Calibration ready. Undistortion is optional; enable only for raw images. "
                    "This is not stereo rectification. Black borders may appear."
                ))
                self._update_controls()
            elif kind == "maps" and isinstance(value, Undistorter):
                self._undistorter = value
                self._on_undistorter(value)
                self.status.configure(text="Undistortion enabled (preview only; no rectification).")
                self._update_controls()
            elif kind == "error" and isinstance(value, str):
                self._enabled.set(False)
                self._on_undistorter(None)
                self.status.configure(text=value)
                self._update_controls()
        self._poll_job = self.after(30, self._poll)
