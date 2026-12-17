#!/usr/bin/env python3
"""Interactive Tkinter + Matplotlib viewer for OpenScan-Swabian .hist / .hist.zst files.

Displays:
  - Per-channel 2D intensity images (summed along the time/bin axis)
  - Spatial-summed TCSPC decay curves along the time axis for all channels
  - Optional click-to-inspect single pixel or drag-ROI decay curve
  - Export of multi-channel time-summed intensity (.tif / .npy)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Sequence

import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import (  # noqa: E402
    FigureCanvasTkAgg,
    NavigationToolbar2Tk,
)
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
import numpy as np  # noqa: E402

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from ttdump_to_hist import (  # noqa: E402
    _open_input,
    histogram_to_intensity,
    write_intensity,
)

COMMON_DIMS = (64, 128, 256, 512, 1024)
COMMON_BINS = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)


def guess_shapes(num_u16: int) -> list[tuple[int, int, int, int]]:
    """Return plausible (channels, height, width, bins) shapes for num_u16 elements."""
    candidates: list[tuple[int, int, int, int]] = []
    for c in (2, 1, 4, 3):
        for b in (256, 512, 128, 64, 1024, 32, 16, 2048, 4096):
            if num_u16 % (c * b) != 0:
                continue
            pixels = num_u16 // (c * b)
            side = int(round(pixels**0.5))
            if side * side == pixels and side in COMMON_DIMS:
                candidates.append((c, side, side, b))
    # Prioritize common default (2, 256, 256, 256) or (1, 256, 256, 256)
    candidates.sort(
        key=lambda s: (
            0 if s[3] == 256 else 1,
            0 if s[1] == 256 else 1,
            0 if s[0] in (1, 2) else 1,
            s,
        )
    )
    return candidates


def read_raw_u16(path: Path) -> np.ndarray:
    with _open_input(path) as f:
        raw = f.read()
    if len(raw) % 2 != 0:
        raise ValueError(
            f"File byte length ({len(raw)}) is not a multiple of 2 (uint16)"
        )
    return np.frombuffer(raw, dtype="<u2")


class HistViewerApp(tk.Tk):
    def __init__(
        self,
        initial_file: Path | None = None,
        *,
        channels: int | None = None,
        height: int | None = None,
        width: int | None = None,
        bins: int | None = None,
        bin_width_ps: int = 50,
    ) -> None:
        super().__init__()
        self.title("OpenScan-Swabian — Histogram (.hist.zst) Viewer")
        self.geometry("1220x820")
        self.minsize(960, 680)

        self._raw_u16: np.ndarray | None = None
        self._hist: np.ndarray | None = None  # (C, H, W, B)
        self._intensity: np.ndarray | None = None  # (C, H, W)
        self._roi: tuple[int, int, int, int] | None = None  # (x0, y0, x1, y1)
        self._drag_start: tuple[int, int] | None = None
        self._img_axes: list[Any] = []
        self._roi_patches: list[Rectangle] = []

        self._init_vars(channels, height, width, bins, bin_width_ps)
        self._build_ui()

        if initial_file is not None and initial_file.is_file():
            self._load_file(initial_file, preserve_shape=all(
                v is not None for v in (channels, height, width, bins)
            ))
        else:
            for candidate in (
                TOOLS_DIR.parent / "test-file" / "trial1" / "FLIM_0004.hist.zst",
                TOOLS_DIR.parent / "test-file" / "FLIM2_T0_P8_0000.hist.zst",
            ):
                if candidate.is_file():
                    self._load_file(candidate)
                    break

    def _init_vars(
        self,
        channels: int | None,
        height: int | None,
        width: int | None,
        bins: int | None,
        bin_width_ps: int,
    ) -> None:
        self.file_var = tk.StringVar()
        self.channels_var = tk.StringVar(value=str(channels or 2))
        self.height_var = tk.StringVar(value=str(height or 256))
        self.width_var = tk.StringVar(value=str(width or 256))
        self.bins_var = tk.StringVar(value=str(bins or 256))
        self.bin_width_ps_var = tk.StringVar(value=str(bin_width_ps))

        self.shape_preset_var = tk.StringVar()
        self.cmap_var = tk.StringVar(value="inferno")
        self.scale_var = tk.StringVar(value="Auto (1-99.5%)")
        self.log_decay_var = tk.BooleanVar(value=True)
        self.xaxis_mode_var = tk.StringVar(value="ns")
        self.status_var = tk.StringVar(value="Open a .hist or .hist.zst file to begin.")

    def _build_ui(self) -> None:
        top = ttk.Frame(self, padding=(10, 8, 10, 4))
        top.pack(fill=tk.X)

        # Row 1: File selector
        file_row = ttk.Frame(top)
        file_row.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(file_row, text="Histogram file:").pack(side=tk.LEFT, padx=(0, 6))
        ttk.Entry(file_row, textvariable=self.file_var).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6)
        )
        ttk.Button(file_row, text="Browse...", command=self._browse_file).pack(
            side=tk.LEFT, padx=(0, 6)
        )
        ttk.Button(
            file_row, text="Save Intensity...", command=self._save_intensity
        ).pack(side=tk.LEFT)

        # Row 2: Shape & display controls
        ctrl_row = ttk.Frame(top)
        ctrl_row.pack(fill=tk.X, pady=(0, 4))

        ttk.Label(ctrl_row, text="Preset:").pack(side=tk.LEFT, padx=(0, 4))
        self.preset_combo = ttk.Combobox(
            ctrl_row,
            textvariable=self.shape_preset_var,
            state="readonly",
            width=18,
        )
        self.preset_combo.pack(side=tk.LEFT, padx=(0, 10))
        self.preset_combo.bind("<<ComboboxSelected>>", self._on_preset_selected)

        for label, var, w in (
            ("Ch:", self.channels_var, 4),
            ("H:", self.height_var, 5),
            ("W:", self.width_var, 5),
            ("Bins:", self.bins_var, 5),
            ("Bin (ps):", self.bin_width_ps_var, 5),
        ):
            ttk.Label(ctrl_row, text=label).pack(side=tk.LEFT, padx=(0, 2))
            ttk.Entry(ctrl_row, textvariable=var, width=w).pack(
                side=tk.LEFT, padx=(0, 8)
            )

        ttk.Button(ctrl_row, text="Apply Shape", command=self._apply_shape).pack(
            side=tk.LEFT, padx=(0, 12)
        )

        # Row 3: View controls
        view_row = ttk.Frame(top)
        view_row.pack(fill=tk.X)

        ttk.Label(view_row, text="Colormap:").pack(side=tk.LEFT, padx=(0, 4))
        cmap_cb = ttk.Combobox(
            view_row,
            textvariable=self.cmap_var,
            values=("inferno", "viridis", "magma", "gray", "turbo"),
            state="readonly",
            width=10,
        )
        cmap_cb.pack(side=tk.LEFT, padx=(0, 10))
        cmap_cb.bind("<<ComboboxSelected>>", lambda _e: self._redraw())

        ttk.Label(view_row, text="Contrast:").pack(side=tk.LEFT, padx=(0, 4))
        scale_cb = ttk.Combobox(
            view_row,
            textvariable=self.scale_var,
            values=("Auto (1-99.5%)", "Min-Max", "Log1p"),
            state="readonly",
            width=15,
        )
        scale_cb.pack(side=tk.LEFT, padx=(0, 10))
        scale_cb.bind("<<ComboboxSelected>>", lambda _e: self._redraw())

        ttk.Checkbutton(
            view_row,
            text="Log Y (decay)",
            variable=self.log_decay_var,
            command=self._redraw,
        ).pack(side=tk.LEFT, padx=(0, 10))

        ttk.Label(view_row, text="Time axis:").pack(side=tk.LEFT, padx=(0, 4))
        x_cb = ttk.Combobox(
            view_row,
            textvariable=self.xaxis_mode_var,
            values=("ns", "bins"),
            state="readonly",
            width=6,
        )
        x_cb.pack(side=tk.LEFT, padx=(0, 12))
        x_cb.bind("<<ComboboxSelected>>", lambda _e: self._redraw())

        ttk.Button(
            view_row, text="Reset ROI (Full Image)", command=self._reset_roi
        ).pack(side=tk.LEFT)

        ttk.Label(
            view_row,
            text="  Tip: click or drag on any channel image to inspect pixel/ROI decay",
            foreground="#555555",
        ).pack(side=tk.LEFT)

        # Matplotlib canvas
        plot_frame = ttk.Frame(self, padding=(10, 4, 10, 4))
        plot_frame.pack(fill=tk.BOTH, expand=True)

        self.fig = Figure(figsize=(11, 7), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        toolbar = NavigationToolbar2Tk(self.canvas, plot_frame, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(side=tk.BOTTOM, fill=tk.X)

        self.canvas.mpl_connect("button_press_event", self._on_press)
        self.canvas.mpl_connect("button_release_event", self._on_release)

        # Status bar
        status_bar = ttk.Label(
            self, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W, padding=(8, 3)
        )
        status_bar.pack(fill=tk.X, side=tk.BOTTOM)

    def _browse_file(self) -> None:
        initial = (
            Path(self.file_var.get()).parent
            if self.file_var.get()
            else TOOLS_DIR.parent
        )
        filename = filedialog.askopenfilename(
            title="Select Histogram File (.hist / .hist.zst)",
            initialdir=str(initial),
            filetypes=[
                ("Histogram files", "*.hist.zst *.hist"),
                ("Zstd files", "*.zst"),
                ("All files", "*.*"),
            ],
        )
        if filename:
            self._load_file(Path(filename))

    def _load_file(self, path: Path, *, preserve_shape: bool = False) -> None:
        try:
            raw_u16 = read_raw_u16(path)
        except Exception as exc:
            messagebox.showerror("Load error", f"Failed to read {path.name}:\n{exc}")
            return

        self._raw_u16 = raw_u16
        self._roi = None
        self.file_var.set(str(path))

        guesses = guess_shapes(raw_u16.size)
        preset_labels = [f"{c}x{h}x{w}x{b}" for (c, h, w, b) in guesses]
        self.preset_combo["values"] = preset_labels

        if not preserve_shape and guesses:
            c, h, w, b = guesses[0]
            self.channels_var.set(str(c))
            self.height_var.set(str(h))
            self.width_var.set(str(w))
            self.bins_var.set(str(b))
            self.shape_preset_var.set(preset_labels[0])
        elif preset_labels:
            cur = (
                f"{self.channels_var.get()}x{self.height_var.get()}"
                f"x{self.width_var.get()}x{self.bins_var.get()}"
            )
            self.shape_preset_var.set(cur if cur in preset_labels else "")

        self._apply_shape()

    def _on_preset_selected(self, _event: object) -> None:
        val = self.shape_preset_var.get()
        if not val:
            return
        parts = val.split("x")
        if len(parts) == 4:
            self.channels_var.set(parts[0])
            self.height_var.set(parts[1])
            self.width_var.set(parts[2])
            self.bins_var.set(parts[3])
            self._apply_shape()

    def _apply_shape(self) -> None:
        if self._raw_u16 is None:
            return
        try:
            c = int(self.channels_var.get().strip())
            h = int(self.height_var.get().strip())
            w = int(self.width_var.get().strip())
            b = int(self.bins_var.get().strip())
            if c <= 0 or h <= 0 or w <= 0 or b <= 0:
                raise ValueError("All shape dimensions must be positive")
            expected = c * h * w * b
            if expected != self._raw_u16.size:
                raise ValueError(
                    f"Shape ({c}, {h}, {w}, {b}) has {expected:,} uint16 values, "
                    f"but file contains {self._raw_u16.size:,}"
                )
        except Exception as exc:
            messagebox.showerror("Invalid shape", str(exc))
            return

        self._hist = self._raw_u16.reshape((c, h, w, b))
        self._intensity = histogram_to_intensity(self._hist)
        self._roi = None
        self._redraw()

    def _reset_roi(self) -> None:
        self._roi = None
        self._redraw()

    def _on_press(self, event: object) -> None:
        if self._hist is None or event.inaxes not in self._img_axes:  # type: ignore[attr-defined]
            return
        if event.button != 1 or event.xdata is None or event.ydata is None:  # type: ignore[attr-defined]
            return
        self._drag_start = (int(round(event.xdata)), int(round(event.ydata)))  # type: ignore[attr-defined]

    def _on_release(self, event: object) -> None:
        if self._hist is None or self._drag_start is None:
            return
        x0, y0 = self._drag_start
        self._drag_start = None
        if event.inaxes not in self._img_axes or event.xdata is None or event.ydata is None:  # type: ignore[attr-defined]
            return
        _, h, w, _ = self._hist.shape
        x1 = int(round(event.xdata))  # type: ignore[attr-defined]
        y1 = int(round(event.ydata))  # type: ignore[attr-defined]
        xa, xb = max(0, min(x0, x1)), min(w - 1, max(x0, x1))
        ya, yb = max(0, min(y0, y1)), min(h - 1, max(y0, y1))
        self._roi = (xa, ya, xb, yb)
        self._redraw()

    def _redraw(self) -> None:
        if self._hist is None or self._intensity is None:
            return

        try:
            bin_width_ps = max(1, int(self.bin_width_ps_var.get().strip()))
        except ValueError:
            bin_width_ps = 50

        num_ch, h, w, num_bins = self._hist.shape
        cmap = self.cmap_var.get()
        scale_mode = self.scale_var.get()
        use_log = self.log_decay_var.get()
        x_mode = self.xaxis_mode_var.get()

        self.fig.clear()
        self._img_axes = []
        self._roi_patches = []

        gs = self.fig.add_gridspec(2, num_ch, height_ratios=[1.35, 1.0], hspace=0.32, wspace=0.25)

        # Top row: intensity image per channel (summed over time)
        for ch in range(num_ch):
            ax = self.fig.add_subplot(gs[0, ch])
            self._img_axes.append(ax)
            img = self._intensity[ch].astype(np.float64)

            if scale_mode == "Log1p":
                disp = np.log1p(img)
                vmin, vmax = float(disp.min()), float(disp.max())
                cbar_label = "log1p(counts)"
            elif scale_mode == "Min-Max":
                disp = img
                vmin, vmax = float(disp.min()), float(disp.max())
                cbar_label = "counts"
            else:  # Auto (1-99.5%)
                disp = img
                vmin = float(np.percentile(disp, 1.0))
                vmax = float(np.percentile(disp, 99.5))
                if vmax <= vmin:
                    vmin, vmax = float(disp.min()), float(disp.max())
                cbar_label = "counts"

            if vmax <= vmin:
                vmax = vmin + 1.0

            im = ax.imshow(disp, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper", interpolation="nearest")
            total_ch = int(self._intensity[ch].sum(dtype=np.uint64))
            max_px = int(self._intensity[ch].max())
            ax.set_title(f"Channel {ch} Intensity (sum={total_ch:,}, max={max_px:,})", fontsize=10)
            ax.set_xlabel("x (px)")
            ax.set_ylabel("y (px)")
            cbar = self.fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label(cbar_label, fontsize=8)

            if self._roi is not None:
                xa, ya, xb, yb = self._roi
                rect = Rectangle(
                    (xa - 0.5, ya - 0.5),
                    xb - xa + 1,
                    yb - ya + 1,
                    linewidth=1.5,
                    edgecolor="cyan",
                    facecolor="none",
                )
                ax.add_patch(rect)
                self._roi_patches.append(rect)

        # Bottom row: decay curve along time axis for all channels
        ax_decay = self.fig.add_subplot(gs[1, :])
        if x_mode == "ns":
            x_vals = np.arange(num_bins, dtype=np.float64) * (bin_width_ps / 1000.0)
            ax_decay.set_xlabel(f"Time (ns)  [{bin_width_ps} ps/bin]")
        else:
            x_vals = np.arange(num_bins, dtype=np.float64)
            ax_decay.set_xlabel("Histogram bin")

        colors = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728")
        if self._roi is not None:
            xa, ya, xb, yb = self._roi
            region_label = (
                f"Pixel ({xa}, {ya})"
                if (xa == xb and ya == yb)
                else f"ROI x=[{xa}..{xb}], y=[{ya}..{yb}]"
            )
        else:
            region_label = "Full image"

        stats_parts: list[str] = []
        for ch in range(num_ch):
            if self._roi is not None:
                xa, ya, xb, yb = self._roi
                decay = self._hist[ch, ya : yb + 1, xa : xb + 1, :].sum(
                    axis=(0, 1), dtype=np.uint64
                )
            else:
                decay = self._hist[ch].sum(axis=(0, 1), dtype=np.uint64)

            peak_bin = int(np.argmax(decay)) if decay.size else 0
            peak_ns = peak_bin * bin_width_ps / 1000.0
            ch_total = int(decay.sum())
            label = (
                f"Ch {ch}: {ch_total:,} photons "
                f"(peak bin {peak_bin} / {peak_ns:.2f} ns)"
            )
            ax_decay.plot(
                x_vals,
                decay,
                label=label,
                color=colors[ch % len(colors)],
                linewidth=1.4,
            )
            stats_parts.append(f"Ch{ch}={ch_total:,} (peak={peak_bin})")

        ax_decay.set_title(f"Time-Axis Decay Histogram — {region_label}", fontsize=10)
        ax_decay.set_ylabel("Photon counts")
        if use_log:
            ax_decay.set_yscale("log")
        ax_decay.grid(True, alpha=0.3)
        ax_decay.legend(loc="upper right", fontsize=9)

        self.canvas.draw_idle()
        self.status_var.set(
            f"{Path(self.file_var.get()).name}  |  shape=({num_ch}, {h}, {w}, {num_bins})  |  "
            f"{region_label}  |  " + ", ".join(stats_parts)
        )

    def _save_intensity(self) -> None:
        if self._intensity is None:
            messagebox.showwarning("No data", "Load a histogram file first.")
            return
        src = Path(self.file_var.get()) if self.file_var.get() else TOOLS_DIR.parent / "output"
        stem = src.name
        for ext in (".hist.zst", ".hist"):
            if stem.endswith(ext):
                stem = stem[: -len(ext)]
                break
        filename = filedialog.asksaveasfilename(
            title="Save Time-Summed Intensity (Multi-Channel)",
            initialdir=str(src.parent),
            initialfile=f"{stem}_intensity.tif",
            defaultextension=".tif",
            filetypes=[
                ("Multi-channel TIFF (.tif)", "*.tif *.tiff"),
                ("NumPy array (.npy)", "*.npy"),
                ("All files", "*.*"),
            ],
        )
        if not filename:
            return
        try:
            write_intensity(self._intensity, filename)
        except Exception as exc:
            messagebox.showerror("Save error", str(exc))
            return
        self.status_var.set(f"Saved intensity {self._intensity.shape} to {filename}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Interactive viewer for OpenScan-Swabian .hist / .hist.zst files."
    )
    parser.add_argument("file", nargs="?", type=Path, default=None, help="Optional .hist / .hist.zst file")
    parser.add_argument("--channels", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--bins", type=int, default=None)
    parser.add_argument("--bin-width-ps", type=int, default=50)
    args = parser.parse_args(argv)

    app = HistViewerApp(
        initial_file=args.file,
        channels=args.channels,
        height=args.height,
        width=args.width,
        bins=args.bins,
        bin_width_ps=args.bin_width_ps,
    )
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
