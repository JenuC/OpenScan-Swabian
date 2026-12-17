#!/usr/bin/env python3
"""Tkinter UI for converting .ttdump / .ttdump.zst files into:
  - Per-pixel TCSPC histogram files (.hist.zst / .hist), shape (C, H, W, B)
  - Time-summed intensity files (.tif multi-channel CYX / .npy), shape (C, H, W)
    maintaining each detector channel separately.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageTk

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from ttdump_to_hist import (  # noqa: E402
    HistogramParams,
    RECORD_SIZE,
    TAG_DTYPE,
    _open_input,
    _pair_pulses,
    default_intensity_path,
    default_output_path,
    histogram_to_intensity,
    ttdump_to_histogram,
    write_histogram,
    write_intensity,
)


@dataclass
class InspectionResult:
    total_tags: int
    duration_s: float
    channel_counts: dict[int, int]
    sync_channel: int | None
    line_clock_channel: int | None
    detector_channels: list[int]
    sync_delay_ns: float | None
    line_count: int | None
    active_line_us: float | None
    suggested_height: int | None
    suggested_pixel_rate_hz: float | None


def inspect_ttdump_file(path: Path) -> InspectionResult:
    """Inspect a .ttdump or .ttdump.zst file to infer channel roles and timing."""
    channel_counts: dict[int, int] = {}
    first_time: int | None = None
    last_time: int | None = None
    total_tags = 0

    # Read entire file in chunks to count channels and collect line/sample tags.
    chunk_bytes = 2_000_000 * RECORD_SIZE
    leftover = b""
    sample_tags: list[np.ndarray] = []
    sample_limit = 2_000_000
    sampled = 0

    with _open_input(path) as f:
        while True:
            raw = f.read(chunk_bytes)
            if not raw:
                break
            if leftover:
                raw = leftover + raw
                leftover = b""
            rem = len(raw) % RECORD_SIZE
            if rem:
                leftover = raw[-rem:]
                raw = raw[:-rem]
            if not raw:
                continue

            tags = np.frombuffer(raw, dtype=TAG_DTYPE)
            tags = tags[tags["type"] == 0]
            if tags.size == 0:
                continue

            total_tags += tags.size
            if first_time is None:
                first_time = int(tags["time"][0])
            last_time = int(tags["time"][-1])

            chs, cnts = np.unique(tags["channel"], return_counts=True)
            for c, cnt in zip(chs.tolist(), cnts.tolist()):
                channel_counts[c] = channel_counts.get(c, 0) + cnt

            if sampled < sample_limit:
                take = min(tags.size, sample_limit - sampled)
                sample_tags.append(tags[:take].copy())
                sampled += take

    duration_s = (
        (last_time - first_time) / 1e12
        if first_time is not None and last_time is not None
        else 0.0
    )

    # Infer roles:
    # - Sync: single-edge channel (opposite edge absent) with highest count.
    # - Dual-edge channels: both +k and -k present.
    #   The dual-edge channel with lowest count (typically << detectors) is line clock;
    #   the others are detectors.
    single_edge = [
        c for c in channel_counts if -c not in channel_counts
    ]
    sync_channel = (
        max(single_edge, key=lambda c: channel_counts[c])
        if single_edge
        else None
    )

    dual_inputs = sorted({abs(c) for c in channel_counts if -c in channel_counts})
    line_input: int | None = None
    detector_inputs: list[int] = []

    if dual_inputs:
        dual_totals = {
            inp: channel_counts.get(inp, 0) + channel_counts.get(-inp, 0)
            for inp in dual_inputs
        }
        if len(dual_inputs) >= 2:
            line_input = min(dual_inputs, key=lambda inp: dual_totals[inp])
            detector_inputs = [inp for inp in dual_inputs if inp != line_input]
        else:
            detector_inputs = list(dual_inputs)

    sample = (
        np.concatenate(sample_tags)
        if sample_tags
        else np.empty(0, dtype=TAG_DTYPE)
    )
    s_ch = sample["channel"]
    s_t = sample["time"]

    # Determine leading edge polarity for each detector (shorter interval = pulse).
    detector_channels: list[int] = []
    for inp in detector_inputs:
        m = (s_ch == inp) | (s_ch == -inp)
        dc, dt = s_ch[m], s_t[m]
        neg_pos = dt[1:][(dc[:-1] == -inp) & (dc[1:] == inp)] - dt[:-1][
            (dc[:-1] == -inp) & (dc[1:] == inp)
        ]
        pos_neg = dt[1:][(dc[:-1] == inp) & (dc[1:] == -inp)] - dt[:-1][
            (dc[:-1] == inp) & (dc[1:] == -inp)
        ]
        med_neg = float(np.median(neg_pos)) if neg_pos.size else float("inf")
        med_pos = float(np.median(pos_neg)) if pos_neg.size else float("inf")
        detector_channels.append(-inp if med_neg <= med_pos else inp)

    # Estimate sync period -> sync_delay_ns = -period_ns.
    # Because of the conditional filter, sync diffs are integer multiples of
    # the laser period; isolate the fundamental (1x) period cluster near min.
    sync_delay_ns: float | None = None
    if sync_channel is not None:
        st = s_t[s_ch == sync_channel]
        if st.size > 10:
            ds = np.diff(st)
            small = ds[(ds > 100) & (ds < 100_000)]
            if small.size > 10:
                min_dt = float(np.percentile(small, 1))
                fundamental = small[small < min_dt * 1.25]
                period_ns = float(np.median(fundamental)) / 1000.0
                # Snap near standard 12.5 ns (80 MHz) if within 0.1 ns
                if abs(period_ns - 12.5) < 0.1:
                    sync_delay_ns = -12.5
                else:
                    sync_delay_ns = -round(period_ns, 3)

    # Line clock analysis.
    line_clock_channel: int | None = None
    line_count: int | None = None
    active_line_us: float | None = None
    suggested_height: int | None = None
    suggested_pixel_rate_hz: float | None = None

    if line_input is not None:
        line_clock_channel = line_input
        line_count = channel_counts.get(line_clock_channel, 0)
        lm = (s_ch == line_input) | (s_ch == -line_input)
        lc, lt = s_ch[lm], s_t[lm]
        p_to_m = lt[1:][(lc[:-1] == line_input) & (lc[1:] == -line_input)] - lt[:-1][
            (lc[:-1] == line_input) & (lc[1:] == -line_input)
        ]
        if p_to_m.size > 0:
            active_line_us = float(np.median(p_to_m)) / 1e6

        # Try to infer frame height via line-count autocorrelation on first detector.
        if detector_channels and active_line_us is not None:
            lines_s = s_t[s_ch == line_clock_channel]
            det0 = detector_channels[0]
            mids, _ = _pair_pulses(s_ch, s_t, det0, -det0, 100_000, None)
            if lines_s.size >= 128 and mids.size > 0:
                li = np.searchsorted(lines_s, mids, side="right") - 1
                v = li >= 0
                li, m = li[v], mids[v]
                in_l = (m - lines_s[li]) < int(active_line_us * 1e6)
                cpl = np.bincount(li[in_l], minlength=lines_s.size).astype(float)
                cpl -= cpl.mean()
                corrs: list[tuple[int, float]] = []
                for h in (64, 128, 256, 512, 1024):
                    if cpl.size >= 2 * h:
                        a, b = cpl[:-h], cpl[h:]
                        if np.std(a) > 0 and np.std(b) > 0:
                            corrs.append((h, float(np.corrcoef(a, b)[0, 1])))
                if corrs:
                    max_corr = max(c for _, c in corrs)
                    if max_corr >= 0.65:
                        # Pick the smallest (fundamental) period close to max_corr,
                        # since integer multiples (2*h, 4*h) also correlate strongly.
                        for h, c in corrs:
                            if c >= max_corr - 0.05 and c >= 0.65:
                                suggested_height = h
                                break

        if suggested_height is not None and active_line_us is not None and active_line_us > 0:
            pixel_time_s = (active_line_us * 1e-6) / suggested_height
            raw_rate = 1.0 / pixel_time_s
            # Snap to nearest 1 kHz if very close
            rounded_khz = round(raw_rate / 1000.0) * 1000.0
            if rounded_khz > 0 and abs(raw_rate - rounded_khz) / rounded_khz < 0.005:
                suggested_pixel_rate_hz = rounded_khz
            else:
                suggested_pixel_rate_hz = round(raw_rate, 1)

    return InspectionResult(
        total_tags=total_tags,
        duration_s=duration_s,
        channel_counts=channel_counts,
        sync_channel=sync_channel,
        line_clock_channel=line_clock_channel,
        detector_channels=detector_channels,
        sync_delay_ns=sync_delay_ns,
        line_count=line_count,
        active_line_us=active_line_us,
        suggested_height=suggested_height,
        suggested_pixel_rate_hz=suggested_pixel_rate_hz,
    )


def parse_mm_metadata(path: Path) -> dict[str, Any]:
    """Extract OpenScan-Swabian parameters from a Micro-Manager *_metadata.txt file."""
    data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    summary = data.get("Summary", {})
    out: dict[str, Any] = {}

    if "Width" in summary:
        out["width"] = int(summary["Width"])
    if "Height" in summary:
        out["height"] = int(summary["Height"])
    if "Frames" in summary:
        out["num_frames"] = int(summary["Frames"])

    frame_keys = [k for k in data if k.startswith("FrameKey")]
    if not frame_keys:
        return out
    fk = data[frame_keys[0]]

    def find_suffix(suffix: str) -> str | None:
        for k, v in fk.items():
            if k.endswith(suffix):
                return str(v)
        return None

    pixel_rate = find_suffix("-PixelRateHz")
    if pixel_rate is not None:
        out["pixel_rate_hz"] = float(pixel_rate)

    for key, suffix, conv in (
        ("line_clock_channel", "-LineClockInput", int),
        ("sync_channel", "-SyncInput", int),
        ("sync_delay_ns", "-SyncDelay_ns", float),
        ("line_delay_ns", "-LineDelay_ns", float),
        ("max_photon_pulse_width_ns", "-MaxPhotonPulseWidth_ns", float),
        ("max_diff_time_ns", "-MaxDiffTime_ns", float),
        ("histogram_bins", "-HistogramBins", int),
        ("histogram_bin_width_ps", "-HistogramBinWidth_ps", int),
    ):
        val = find_suffix(suffix)
        if val is not None:
            out[key] = conv(val)

    detectors: list[int] = []
    for slot in range(4):
        en = find_suffix(f"-EnableDetector{slot}")
        ch = find_suffix(f"-Detector{slot}Input")
        if en is not None and en.lower() in ("yes", "true", "1") and ch is not None:
            detectors.append(int(ch))
    if detectors:
        out["detector_channels"] = detectors

    return out


def _render_channel_image(img_2d: np.ndarray, size: int = 240) -> Image.Image:
    """Normalize a 2D intensity array (1st-99.5th percentile) to a PIL image."""
    arr = img_2d.astype(np.float32)
    nonzero = arr[arr > 0]
    if nonzero.size > 0:
        lo = float(np.percentile(arr, 1.0))
        hi = float(np.percentile(arr, 99.5))
        if hi <= lo:
            hi = float(arr.max())
            lo = 0.0
        scaled = np.clip((arr - lo) / max(hi - lo, 1e-6), 0.0, 1.0) * 255.0
    else:
        scaled = np.zeros_like(arr)
    pil_img = Image.fromarray(scaled.astype(np.uint8), mode="L").convert("RGB")
    pil_img.thumbnail((size, size), Image.Resampling.NEAREST)
    return pil_img


class TTDumpApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("OpenScan-Swabian — TTDump to Histogram & Intensity")
        self.geometry("1120x740")
        self.minsize(960, 660)

        self._queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._busy = False
        self._preview_photos: list[ImageTk.PhotoImage] = []

        self._init_vars()
        self._build_ui()
        self.after(100, self._poll_queue)

        # Pre-fill test-file if present for convenience.
        default_test = TOOLS_DIR.parent / "test-file" / "FLIM2_T0_P8_0000.ttdump.zst"
        if default_test.exists():
            self._set_input_path(default_test)

    def _init_vars(self) -> None:
        self.input_var = tk.StringVar()
        self.save_hist_var = tk.BooleanVar(value=True)
        self.hist_out_var = tk.StringVar()
        self.save_int_var = tk.BooleanVar(value=True)
        self.int_out_var = tk.StringVar()

        # Geometry
        self.width_var = tk.StringVar(value="256")
        self.height_var = tk.StringVar(value="256")
        self.dwell_mode_var = tk.StringVar(value="rate")  # "rate" or "ps"
        self.pixel_rate_var = tk.StringVar(value="200000")
        self.pixel_time_ps_var = tk.StringVar(value="5000000")
        self.num_frames_var = tk.StringVar(value="")  # blank = all complete

        # Channels
        self.line_clock_var = tk.StringVar(value="2")
        self.sync_ch_var = tk.StringVar(value="1")
        self.detectors_var = tk.StringVar(value="-4, -5")

        # Timing
        self.sync_delay_ns_var = tk.StringVar(value="-12.5")
        self.line_delay_ns_var = tk.StringVar(value="0.0")
        self.max_pulse_ns_var = tk.StringVar(value="100.0")
        self.max_diff_ns_var = tk.StringVar(value="12.5")

        # Histogram
        self.hist_bins_var = tk.StringVar(value="256")
        self.hist_bin_width_ps_var = tk.StringVar(value="50")
        self.ignore_errors_var = tk.BooleanVar(value=False)

    def _build_ui(self) -> None:
        outer = ttk.Frame(self, padding=10)
        outer.pack(fill=tk.BOTH, expand=True)

        # --- Top: Input file ---
        file_frame = ttk.LabelFrame(outer, text="Input Tag Stream (.ttdump / .ttdump.zst)", padding=8)
        file_frame.pack(fill=tk.X, pady=(0, 8))

        ttk.Entry(file_frame, textvariable=self.input_var).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6)
        )
        self.browse_in_btn = ttk.Button(
            file_frame, text="Browse...", command=self._browse_input
        )
        self.browse_in_btn.pack(side=tk.LEFT, padx=(0, 6))
        self.detect_btn = ttk.Button(
            file_frame, text="Auto-detect", command=self._start_inspect
        )
        self.detect_btn.pack(side=tk.LEFT, padx=(0, 6))
        self.meta_btn = ttk.Button(
            file_frame, text="Load MM Metadata...", command=self._load_mm_metadata
        )
        self.meta_btn.pack(side=tk.LEFT)

        # --- Middle: Paned left (params + outputs) / right (preview) ---
        body = ttk.Frame(outer)
        body.pack(fill=tk.BOTH, expand=True)

        left = ttk.Frame(body)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=False, padx=(0, 10))

        right = ttk.LabelFrame(body, text="Channel Intensity Preview (Summed Over Time)", padding=8)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self._build_params_panel(left)
        self._build_outputs_panel(left)
        self._build_actions_panel(left)
        self._build_preview_panel(right)

        # --- Bottom: Log ---
        log_frame = ttk.LabelFrame(outer, text="Log", padding=6)
        log_frame.pack(fill=tk.X, pady=(8, 0))

        self.log_text = tk.Text(log_frame, height=6, state=tk.DISABLED, wrap=tk.WORD)
        self.log_text.pack(side=tk.LEFT, fill=tk.X, expand=True)
        log_scroll = ttk.Scrollbar(log_frame, command=self.log_text.yview)
        log_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_text.configure(yscrollcommand=log_scroll.set)

    def _build_params_panel(self, parent: ttk.Frame) -> None:
        # Acquisition geometry
        geo = ttk.LabelFrame(parent, text="Acquisition Geometry", padding=8)
        geo.pack(fill=tk.X, pady=(0, 6))

        ttk.Label(geo, text="Width (px):").grid(row=0, column=0, sticky=tk.W, padx=(0, 4))
        ttk.Entry(geo, textvariable=self.width_var, width=10).grid(row=0, column=1, sticky=tk.W, padx=(0, 12))
        ttk.Label(geo, text="Height (px):").grid(row=0, column=2, sticky=tk.W, padx=(0, 4))
        ttk.Entry(geo, textvariable=self.height_var, width=10).grid(row=0, column=3, sticky=tk.W)

        ttk.Radiobutton(
            geo, text="Pixel rate (Hz):", variable=self.dwell_mode_var, value="rate"
        ).grid(row=1, column=0, sticky=tk.W, pady=(6, 0))
        ttk.Entry(geo, textvariable=self.pixel_rate_var, width=12).grid(
            row=1, column=1, sticky=tk.W, pady=(6, 0), padx=(0, 12)
        )
        ttk.Radiobutton(
            geo, text="Pixel time (ps):", variable=self.dwell_mode_var, value="ps"
        ).grid(row=1, column=2, sticky=tk.W, pady=(6, 0))
        ttk.Entry(geo, textvariable=self.pixel_time_ps_var, width=12).grid(
            row=1, column=3, sticky=tk.W, pady=(6, 0)
        )

        ttk.Label(geo, text="Num frames (blank=all):").grid(
            row=2, column=0, columnspan=2, sticky=tk.W, pady=(6, 0)
        )
        ttk.Entry(geo, textvariable=self.num_frames_var, width=10).grid(
            row=2, column=2, sticky=tk.W, pady=(6, 0)
        )

        # Channels
        ch = ttk.LabelFrame(parent, text="Time Tagger Channels", padding=8)
        ch.pack(fill=tk.X, pady=(0, 6))

        ttk.Label(ch, text="Line clock ch:").grid(row=0, column=0, sticky=tk.W, padx=(0, 4))
        ttk.Entry(ch, textvariable=self.line_clock_var, width=8).grid(row=0, column=1, sticky=tk.W, padx=(0, 12))
        ttk.Label(ch, text="Sync ch:").grid(row=0, column=2, sticky=tk.W, padx=(0, 4))
        ttk.Entry(ch, textvariable=self.sync_ch_var, width=8).grid(row=0, column=3, sticky=tk.W)

        ttk.Label(ch, text="Detector channels (1-4):").grid(
            row=1, column=0, columnspan=2, sticky=tk.W, pady=(6, 0)
        )
        ttk.Entry(ch, textvariable=self.detectors_var, width=22).grid(
            row=1, column=2, columnspan=2, sticky=tk.EW, pady=(6, 0)
        )

        # Timing & Histogram
        timing = ttk.LabelFrame(parent, text="Timing & Histogram Binning", padding=8)
        timing.pack(fill=tk.X, pady=(0, 6))

        rows = [
            ("Sync delay (ns):", self.sync_delay_ns_var, "Line delay (ns):", self.line_delay_ns_var),
            ("Max pulse width (ns):", self.max_pulse_ns_var, "Max diff time (ns):", self.max_diff_ns_var),
            ("Histogram bins:", self.hist_bins_var, "Bin width (ps):", self.hist_bin_width_ps_var),
        ]
        for r, (l1, v1, l2, v2) in enumerate(rows):
            pad = (0, 0) if r == 0 else (6, 0)
            ttk.Label(timing, text=l1).grid(row=r, column=0, sticky=tk.W, padx=(0, 4), pady=pad)
            ttk.Entry(timing, textvariable=v1, width=10).grid(row=r, column=1, sticky=tk.W, padx=(0, 12), pady=pad)
            ttk.Label(timing, text=l2).grid(row=r, column=2, sticky=tk.W, padx=(0, 4), pady=pad)
            ttk.Entry(timing, textvariable=v2, width=10).grid(row=r, column=3, sticky=tk.W, pady=pad)

        ttk.Checkbutton(
            timing,
            text="Ignore non-TimeTag errors / non-monotonic timestamps",
            variable=self.ignore_errors_var,
        ).grid(row=3, column=0, columnspan=4, sticky=tk.W, pady=(6, 0))

    def _build_outputs_panel(self, parent: ttk.Frame) -> None:
        out = ttk.LabelFrame(parent, text="Outputs", padding=8)
        out.pack(fill=tk.X, pady=(0, 6))

        ttk.Checkbutton(
            out, text="Histogram (.hist.zst / .hist):", variable=self.save_hist_var
        ).grid(row=0, column=0, sticky=tk.W)
        ttk.Entry(out, textvariable=self.hist_out_var, width=38).grid(
            row=1, column=0, sticky=tk.EW, padx=(0, 6), pady=(2, 6)
        )
        ttk.Button(out, text="Browse...", command=self._browse_hist_out).grid(
            row=1, column=1, pady=(2, 6)
        )

        ttk.Checkbutton(
            out,
            text="Intensity — summed over time, channels separate (.tif / .npy):",
            variable=self.save_int_var,
        ).grid(row=2, column=0, sticky=tk.W)
        ttk.Entry(out, textvariable=self.int_out_var, width=38).grid(
            row=3, column=0, sticky=tk.EW, padx=(0, 6), pady=(2, 0)
        )
        ttk.Button(out, text="Browse...", command=self._browse_int_out).grid(
            row=3, column=1, pady=(2, 0)
        )
        out.columnconfigure(0, weight=1)

    def _build_actions_panel(self, parent: ttk.Frame) -> None:
        act = ttk.Frame(parent)
        act.pack(fill=tk.X, pady=(4, 0))

        self.run_btn = ttk.Button(
            act, text="Process & Save", command=self._start_process
        )
        self.run_btn.pack(side=tk.LEFT, padx=(0, 6))

        self.view_btn = ttk.Button(
            act, text="Open in Hist Viewer", command=self._open_in_viewer
        )
        self.view_btn.pack(side=tk.LEFT, padx=(0, 10))

        self.progress = ttk.Progressbar(act, mode="indeterminate")
        self.progress.pack(side=tk.LEFT, fill=tk.X, expand=True)

    def _build_preview_panel(self, parent: ttk.LabelFrame) -> None:
        self.preview_container = ttk.Frame(parent)
        self.preview_container.pack(fill=tk.BOTH, expand=True)
        self.preview_placeholder = ttk.Label(
            self.preview_container,
            text="Select a .ttdump[.zst] file and click 'Process & Save'\n"
            "to preview each channel's time-summed intensity image.",
            justify=tk.CENTER,
        )
        self.preview_placeholder.pack(expand=True)

    def _log(self, msg: str) -> None:
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.insert(tk.END, msg + "\n")
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        state = tk.DISABLED if busy else tk.NORMAL
        self.run_btn.configure(state=state)
        self.detect_btn.configure(state=state)
        self.browse_in_btn.configure(state=state)
        self.meta_btn.configure(state=state)
        if busy:
            self.progress.start(12)
        else:
            self.progress.stop()

    def _set_input_path(self, path: Path) -> None:
        self.input_var.set(str(path))
        self.hist_out_var.set(str(default_output_path(path)))
        self.int_out_var.set(str(default_intensity_path(path)))

    def _browse_input(self) -> None:
        initial = Path(self.input_var.get()).parent if self.input_var.get() else TOOLS_DIR.parent
        filename = filedialog.askopenfilename(
            title="Select Time Tagger Dump File",
            initialdir=str(initial),
            filetypes=[
                ("TTDump files", "*.ttdump.zst *.ttdump"),
                ("Zstd files", "*.zst"),
                ("All files", "*.*"),
            ],
        )
        if filename:
            self._set_input_path(Path(filename))
            self._start_inspect()

    def _load_mm_metadata(self) -> None:
        initial = Path(self.input_var.get()).parent if self.input_var.get() else TOOLS_DIR.parent
        filename = filedialog.askopenfilename(
            title="Select Micro-Manager Metadata File (*_metadata.txt)",
            initialdir=str(initial),
            filetypes=[
                ("Micro-Manager metadata", "*_metadata.txt *.txt"),
                ("All files", "*.*"),
            ],
        )
        if not filename:
            return
        try:
            meta = parse_mm_metadata(Path(filename))
        except Exception as exc:
            messagebox.showerror("Metadata error", f"Failed to parse metadata:\n{exc}")
            return
        self._apply_mm_metadata(meta, Path(filename).name)

    def _apply_mm_metadata(self, meta: dict[str, Any], source_name: str) -> None:
        if "width" in meta:
            self.width_var.set(str(meta["width"]))
        if "height" in meta:
            self.height_var.set(str(meta["height"]))
        if "num_frames" in meta:
            self.num_frames_var.set(str(meta["num_frames"]))
        if "pixel_rate_hz" in meta:
            self.dwell_mode_var.set("rate")
            self.pixel_rate_var.set(f"{meta['pixel_rate_hz']:g}")
            self.pixel_time_ps_var.set(str(round(1e12 / meta["pixel_rate_hz"])))
        if "line_clock_channel" in meta:
            self.line_clock_var.set(str(meta["line_clock_channel"]))
        if "sync_channel" in meta:
            self.sync_ch_var.set(str(meta["sync_channel"]))
        if "detector_channels" in meta:
            self.detectors_var.set(", ".join(str(c) for c in meta["detector_channels"]))
        if "sync_delay_ns" in meta:
            self.sync_delay_ns_var.set(f"{meta['sync_delay_ns']:g}")
        if "line_delay_ns" in meta:
            self.line_delay_ns_var.set(f"{meta['line_delay_ns']:g}")
        if "max_photon_pulse_width_ns" in meta:
            self.max_pulse_ns_var.set(f"{meta['max_photon_pulse_width_ns']:g}")
        if "max_diff_time_ns" in meta:
            self.max_diff_ns_var.set(f"{meta['max_diff_time_ns']:g}")
        if "histogram_bins" in meta:
            self.hist_bins_var.set(str(meta["histogram_bins"]))
        if "histogram_bin_width_ps" in meta:
            self.hist_bin_width_ps_var.set(str(meta["histogram_bin_width_ps"]))
        self._log(f"Loaded settings from {source_name}: {meta}")

    def _open_in_viewer(self) -> None:
        hist_str = self.hist_out_var.get().strip()
        if not hist_str or not Path(hist_str).is_file():
            messagebox.showwarning(
                "No histogram file",
                "Save a histogram file first (or set its path in Outputs).",
            )
            return
        cmd = [
            sys.executable,
            str(TOOLS_DIR / "hist_viewer.py"),
            hist_str,
            "--bin-width-ps",
            self.hist_bin_width_ps_var.get().strip() or "50",
        ]
        subprocess.Popen(cmd)

    def _browse_hist_out(self) -> None:
        initial = self.hist_out_var.get() or self.input_var.get()
        init_dir = str(Path(initial).parent) if initial else str(TOOLS_DIR.parent)
        init_file = Path(initial).name if initial else "output.hist.zst"
        filename = filedialog.asksaveasfilename(
            title="Save Histogram File",
            initialdir=init_dir,
            initialfile=init_file,
            defaultextension=".hist.zst",
            filetypes=[
                ("Compressed histogram (.hist.zst)", "*.hist.zst"),
                ("Raw histogram (.hist)", "*.hist"),
                ("All files", "*.*"),
            ],
        )
        if filename:
            self.hist_out_var.set(filename)

    def _browse_int_out(self) -> None:
        initial = self.int_out_var.get() or self.input_var.get()
        init_dir = str(Path(initial).parent) if initial else str(TOOLS_DIR.parent)
        init_file = Path(initial).name if initial else "output_intensity.tif"
        filename = filedialog.asksaveasfilename(
            title="Save Intensity File (Multi-Channel)",
            initialdir=init_dir,
            initialfile=init_file,
            defaultextension=".tif",
            filetypes=[
                ("Multi-channel TIFF (.tif)", "*.tif *.tiff"),
                ("NumPy array (.npy)", "*.npy"),
                ("All files", "*.*"),
            ],
        )
        if filename:
            self.int_out_var.set(filename)

    def _parse_params(self) -> HistogramParams:
        width = int(self.width_var.get().strip())
        height = int(self.height_var.get().strip())
        if self.dwell_mode_var.get() == "rate":
            rate = float(self.pixel_rate_var.get().strip())
            if rate <= 0:
                raise ValueError("Pixel rate must be positive")
            pixel_time_ps = round(1e12 / rate)
        else:
            pixel_time_ps = int(self.pixel_time_ps_var.get().strip())

        nf_str = self.num_frames_var.get().strip()
        num_frames = int(nf_str) if nf_str else None

        line_clock = int(self.line_clock_var.get().strip())
        sync_ch = int(self.sync_ch_var.get().strip())

        raw_dets = self.detectors_var.get().replace(",", " ").split()
        detectors = tuple(int(x) for x in raw_dets)
        if not detectors:
            raise ValueError("Specify at least one detector channel")

        params = HistogramParams(
            width=width,
            height=height,
            pixel_time_ps=pixel_time_ps,
            num_frames=num_frames,
            line_clock_channel=line_clock,
            sync_channel=sync_ch,
            detector_channels=detectors,
            sync_delay_ps=round(float(self.sync_delay_ns_var.get().strip()) * 1000.0),
            line_delay_ps=round(float(self.line_delay_ns_var.get().strip()) * 1000.0),
            max_photon_pulse_width_ps=round(
                float(self.max_pulse_ns_var.get().strip()) * 1000.0
            ),
            max_diff_time_ps=round(
                float(self.max_diff_ns_var.get().strip()) * 1000.0
            ),
            histogram_bins=int(self.hist_bins_var.get().strip()),
            histogram_bin_width_ps=int(self.hist_bin_width_ps_var.get().strip()),
            ignore_tag_errors=bool(self.ignore_errors_var.get()),
        )
        params.validate()
        return params

    def _start_inspect(self) -> None:
        if self._busy:
            return
        in_str = self.input_var.get().strip()
        if not in_str:
            messagebox.showwarning("No file", "Please select a .ttdump or .ttdump.zst file first.")
            return
        path = Path(in_str)
        if not path.is_file():
            messagebox.showerror("File not found", f"File does not exist:\n{path}")
            return

        self._set_busy(True)
        self._log(f"Inspecting {path.name}...")

        def worker() -> None:
            try:
                res = inspect_ttdump_file(path)
                self._queue.put(("inspect_ok", res))
            except Exception as exc:
                self._queue.put(("error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _start_process(self) -> None:
        if self._busy:
            return
        in_str = self.input_var.get().strip()
        if not in_str:
            messagebox.showwarning("No file", "Please select a .ttdump or .ttdump.zst file first.")
            return
        in_path = Path(in_str)
        if not in_path.is_file():
            messagebox.showerror("File not found", f"File does not exist:\n{in_path}")
            return

        save_hist = self.save_hist_var.get()
        save_int = self.save_int_var.get()
        hist_out = Path(self.hist_out_var.get().strip()) if save_hist else None
        int_out = Path(self.int_out_var.get().strip()) if save_int else None
        if save_hist and not self.hist_out_var.get().strip():
            messagebox.showwarning("Output path", "Specify a histogram output path or uncheck Save Histogram.")
            return
        if save_int and not self.int_out_var.get().strip():
            messagebox.showwarning("Output path", "Specify an intensity output path or uncheck Save Intensity.")
            return

        try:
            params = self._parse_params()
        except Exception as exc:
            messagebox.showerror("Invalid parameters", str(exc))
            return

        self._set_busy(True)
        self._log(f"Processing {in_path.name}...")

        def worker() -> None:
            try:
                hist, frames = ttdump_to_histogram(in_path, params)
                intensity = histogram_to_intensity(hist)
                saved: list[str] = []
                if hist_out is not None:
                    write_histogram(hist, hist_out)
                    saved.append(
                        f"Histogram -> {hist_out} ({hist_out.stat().st_size:,} bytes, shape={hist.shape})"
                    )
                if int_out is not None:
                    write_intensity(intensity, int_out)
                    saved.append(
                        f"Intensity -> {int_out} ({int_out.stat().st_size:,} bytes, shape={intensity.shape})"
                    )
                self._queue.put(("process_ok", (hist, intensity, frames, params, saved)))
            except Exception as exc:
                self._queue.put(("error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _poll_queue(self) -> None:
        try:
            while True:
                kind, payload = self._queue.get_nowait()
                self._set_busy(False)
                if kind == "error":
                    self._log(f"ERROR: {payload}")
                    messagebox.showerror("Error", str(payload))
                elif kind == "inspect_ok":
                    self._apply_inspection(payload)
                elif kind == "process_ok":
                    self._show_results(*payload)
        except queue.Empty:
            pass
        self.after(100, self._poll_queue)

    def _apply_inspection(self, res: InspectionResult) -> None:
        self._log(
            f"Inspected {res.total_tags:,} tags ({res.duration_s:.2f} s). "
            f"Channels: {res.channel_counts}"
        )
        if res.sync_channel is not None:
            self.sync_ch_var.set(str(res.sync_channel))
        if res.line_clock_channel is not None:
            self.line_clock_var.set(str(res.line_clock_channel))
        if res.detector_channels:
            self.detectors_var.set(", ".join(str(c) for c in res.detector_channels))
        if res.sync_delay_ns is not None:
            self.sync_delay_ns_var.set(f"{res.sync_delay_ns:g}")
            self.max_diff_ns_var.set(f"{abs(res.sync_delay_ns):g}")
        if res.suggested_height is not None:
            self.width_var.set(str(res.suggested_height))
            self.height_var.set(str(res.suggested_height))
        if res.suggested_pixel_rate_hz is not None:
            self.dwell_mode_var.set("rate")
            self.pixel_rate_var.set(f"{res.suggested_pixel_rate_hz:g}")
            self.pixel_time_ps_var.set(str(round(1e12 / res.suggested_pixel_rate_hz)))

        summary_parts = []
        if res.line_count is not None:
            summary_parts.append(f"lines={res.line_count}")
        if res.active_line_us is not None:
            summary_parts.append(f"active_line={res.active_line_us:.1f} us")
        if res.suggested_height is not None:
            summary_parts.append(f"inferred_size={res.suggested_height}x{res.suggested_height}")
        if res.suggested_pixel_rate_hz is not None:
            summary_parts.append(f"inferred_rate={res.suggested_pixel_rate_hz:g} Hz")
        if summary_parts:
            self._log("Auto-detected: " + ", ".join(summary_parts))

    def _show_results(
        self,
        hist: np.ndarray,
        intensity: np.ndarray,
        frames: int,
        params: HistogramParams,
        saved: list[str],
    ) -> None:
        self._log(f"Processed {frames} frame(s).")
        for line in saved:
            self._log("  " + line)

        for widget in self.preview_container.winfo_children():
            widget.destroy()
        self._preview_photos.clear()

        num_ch = intensity.shape[0]
        cols = 2 if num_ch > 1 else 1
        img_size = 240 if num_ch > 1 else 360

        for ch_idx in range(num_ch):
            det = params.detector_channels[ch_idx]
            cell = ttk.Frame(self.preview_container, padding=6)
            cell.grid(row=ch_idx // cols, column=ch_idx % cols, sticky=tk.NSEW)

            pil_img = _render_channel_image(intensity[ch_idx], size=img_size)
            photo = ImageTk.PhotoImage(pil_img)
            self._preview_photos.append(photo)

            decay = hist[ch_idx].sum(axis=(0, 1), dtype=np.uint64)
            peak_bin = int(np.argmax(decay)) if decay.size else 0
            total_p = int(decay.sum())
            max_int = int(intensity[ch_idx].max())

            ttk.Label(
                cell,
                text=f"Channel {ch_idx} (det {det:+d})",
                font=("TkDefaultFont", 10, "bold"),
            ).pack()
            ttk.Label(cell, image=photo).pack(pady=4)
            ttk.Label(
                cell,
                text=(
                    f"Photons: {total_p:,}  |  Max pixel: {max_int:,}\n"
                    f"Decay peak: bin {peak_bin} ({peak_bin * params.histogram_bin_width_ps} ps)"
                ),
                justify=tk.CENTER,
            ).pack()

            self._log(
                f"  Ch {ch_idx} (det {det:+d}): photons={total_p:,}, "
                f"max_intensity={max_int:,}, peak_bin={peak_bin}"
            )

        for c in range(cols):
            self.preview_container.columnconfigure(c, weight=1)


def main() -> int:
    app = TTDumpApp()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
