#!/usr/bin/env python3
"""Tkinter GUI for batch-converting .hist / .hist.zst files into lossless
compressed TIFF files (ImageJ-compatible hyperstacks).

Supports:
  - Adding multiple files or scanning an entire folder (optionally recursively)
  - Auto-detecting (C, H, W, B) shape per file or specifying a manual shape
  - Lossless TIFF compression: zlib (DEFLATE, universally compatible with
    ImageJ/Fiji/Bio-Formats), zstd, lzma, or none
  - Combined 4D ImageJ hyperstack (TCYX: bins x channels x height x width)
    or split per-channel 3D stacks (TYX: bins x height x width)
  - Optional time-summed multi-channel intensity TIFF (CYX) alongside each file
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import queue
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any

import numpy as np
import tifffile

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from hist_viewer import guess_shapes, read_raw_u16  # noqa: E402
from ttdump_to_hist import histogram_to_intensity  # noqa: E402


@dataclass(frozen=True)
class ConvertOptions:
    auto_shape: bool
    channels: int
    height: int
    width: int
    bins: int
    compression: str  # "zlib", "zstd", "lzma", "none"
    compression_level: int
    split_channels: bool
    save_intensity: bool
    output_dir: Path | None  # None = same folder as each input file
    overwrite: bool


def _hist_stem(path: Path) -> str:
    name = path.name
    for ext in (".hist.zst", ".hist"):
        if name.endswith(ext):
            return name[: -len(ext)]
    return path.stem


def _write_lossless_tiff(
    path: Path,
    data: np.ndarray,
    *,
    axes: str,
    compression: str,
    compression_level: int,
) -> None:
    comp: str | None = None if compression == "none" else compression
    kwargs: dict[str, Any] = {
        "compression": comp,
        "metadata": {"axes": axes},
    }
    if comp in ("zlib", "zstd"):
        kwargs["compressionargs"] = {"level": compression_level}

    if data.dtype == np.uint16:
        kwargs["imagej"] = True
        tifffile.imwrite(path, np.ascontiguousarray(data, dtype=np.uint16), **kwargs)
    else:
        kwargs["photometric"] = "minisblack"
        tifffile.imwrite(path, np.ascontiguousarray(data, dtype=np.uint32), **kwargs)


def convert_one_hist_file(
    src: Path,
    opts: ConvertOptions,
) -> tuple[tuple[int, int, int, int], list[Path], int]:
    """Convert a single .hist / .hist.zst file to lossless compressed TIFF(s).

    Returns:
        (shape_chwb, written_paths, total_written_bytes)
    """
    raw_u16 = read_raw_u16(src)

    if opts.auto_shape:
        guesses = guess_shapes(raw_u16.size)
        if not guesses:
            raise ValueError(
                f"Could not auto-detect (C, H, W, B) shape for {raw_u16.size:,} "
                f"uint16 values in {src.name}; uncheck Auto-detect and set shape manually."
            )
        c, h, w, b = guesses[0]
    else:
        c, h, w, b = opts.channels, opts.height, opts.width, opts.bins
        expected = c * h * w * b
        if expected != raw_u16.size:
            raise ValueError(
                f"Manual shape ({c}, {h}, {w}, {b}) expects {expected:,} uint16 "
                f"values, but {src.name} has {raw_u16.size:,}"
            )

    hist = raw_u16.reshape((c, h, w, b))
    out_dir = opts.output_dir if opts.output_dir is not None else src.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = _hist_stem(src)

    written: list[Path] = []
    total_bytes = 0

    if opts.split_channels:
        for ch_idx in range(c):
            out_path = out_dir / f"{stem}_ch{ch_idx}.tif"
            if out_path.exists() and not opts.overwrite:
                raise FileExistsError(f"Output exists (enable Overwrite): {out_path.name}")
            # (H, W, B) -> (B, H, W) for ImageJ TYX
            tyx = np.moveaxis(hist[ch_idx], -1, 0)
            _write_lossless_tiff(
                out_path,
                tyx,
                axes="TYX",
                compression=opts.compression,
                compression_level=opts.compression_level,
            )
            written.append(out_path)
            total_bytes += out_path.stat().st_size
    else:
        out_path = out_dir / f"{stem}.tif"
        if out_path.exists() and not opts.overwrite:
            raise FileExistsError(f"Output exists (enable Overwrite): {out_path.name}")
        # (C, H, W, B) -> (B, C, H, W) for ImageJ TCYX hyperstack
        tcyx = np.moveaxis(hist, -1, 0)
        _write_lossless_tiff(
            out_path,
            tcyx,
            axes="TCYX",
            compression=opts.compression,
            compression_level=opts.compression_level,
        )
        written.append(out_path)
        total_bytes += out_path.stat().st_size

    if opts.save_intensity:
        int_path = out_dir / f"{stem}_intensity.tif"
        if int_path.exists() and not opts.overwrite:
            raise FileExistsError(f"Output exists (enable Overwrite): {int_path.name}")
        intensity = histogram_to_intensity(hist)
        int_arr = (
            intensity.astype(np.uint16)
            if intensity.size == 0 or int(intensity.max()) <= 65535
            else intensity
        )
        _write_lossless_tiff(
            int_path,
            int_arr,
            axes="CYX",
            compression=opts.compression,
            compression_level=opts.compression_level,
        )
        written.append(int_path)
        total_bytes += int_path.stat().st_size

    return (c, h, w, b), written, total_bytes


class HistToTiffApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("OpenScan-Swabian — Batch .hist.zst to Lossless TIFF Converter")
        self.geometry("980x700")
        self.minsize(840, 600)

        self._files: list[Path] = []
        self._item_ids: dict[Path, str] = {}
        self._queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._cancel_event = threading.Event()
        self._busy = False

        self._init_vars()
        self._build_ui()
        self.after(100, self._poll_queue)

    def _init_vars(self) -> None:
        self.recursive_var = tk.BooleanVar(value=True)
        self.auto_shape_var = tk.BooleanVar(value=True)
        self.channels_var = tk.StringVar(value="2")
        self.height_var = tk.StringVar(value="256")
        self.width_var = tk.StringVar(value="256")
        self.bins_var = tk.StringVar(value="256")

        self.compression_var = tk.StringVar(value="zlib")
        self.level_var = tk.StringVar(value="6")
        self.split_channels_var = tk.BooleanVar(value=False)
        self.save_intensity_var = tk.BooleanVar(value=False)
        self.same_dir_var = tk.BooleanVar(value=True)
        self.out_dir_var = tk.StringVar(value="")
        self.overwrite_var = tk.BooleanVar(value=True)

    def _build_ui(self) -> None:
        outer = ttk.Frame(self, padding=10)
        outer.pack(fill=tk.BOTH, expand=True)

        # --- File list section ---
        files_frame = ttk.LabelFrame(
            outer, text="Input Histogram Files (.hist.zst / .hist)", padding=8
        )
        files_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 8))

        btn_row = ttk.Frame(files_frame)
        btn_row.pack(fill=tk.X, pady=(0, 6))

        self.add_files_btn = ttk.Button(
            btn_row, text="Add Files...", command=self._add_files
        )
        self.add_files_btn.pack(side=tk.LEFT, padx=(0, 6))

        self.add_dir_btn = ttk.Button(
            btn_row, text="Add Folder...", command=self._add_folder
        )
        self.add_dir_btn.pack(side=tk.LEFT, padx=(0, 6))

        ttk.Checkbutton(
            btn_row, text="Include subfolders", variable=self.recursive_var
        ).pack(side=tk.LEFT, padx=(0, 14))

        self.remove_btn = ttk.Button(
            btn_row, text="Remove Selected", command=self._remove_selected
        )
        self.remove_btn.pack(side=tk.LEFT, padx=(0, 6))

        self.clear_btn = ttk.Button(
            btn_row, text="Clear All", command=self._clear_files
        )
        self.clear_btn.pack(side=tk.LEFT)

        tree_wrap = ttk.Frame(files_frame)
        tree_wrap.pack(fill=tk.BOTH, expand=True)

        cols = ("file", "size", "status")
        self.tree = ttk.Treeview(
            tree_wrap, columns=cols, show="headings", selectmode="extended", height=10
        )
        self.tree.heading("file", text="Input File")
        self.tree.heading("size", text="Input Size")
        self.tree.heading("status", text="Status")
        self.tree.column("file", width=540, anchor=tk.W)
        self.tree.column("size", width=110, anchor=tk.E)
        self.tree.column("status", width=240, anchor=tk.W)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        tree_scroll = ttk.Scrollbar(tree_wrap, command=self.tree.yview)
        tree_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.configure(yscrollcommand=tree_scroll.set)

        # --- Options section ---
        opts_row = ttk.Frame(outer)
        opts_row.pack(fill=tk.X, pady=(0, 8))

        # Shape frame
        shape_frame = ttk.LabelFrame(opts_row, text="Array Shape (C, H, W, B)", padding=8)
        shape_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))

        ttk.Checkbutton(
            shape_frame,
            text="Auto-detect shape from file size",
            variable=self.auto_shape_var,
            command=self._toggle_shape_entries,
        ).grid(row=0, column=0, columnspan=4, sticky=tk.W, pady=(0, 6))

        self._shape_entries: list[ttk.Entry] = []
        for idx, (lbl, var) in enumerate(
            (
                ("Channels:", self.channels_var),
                ("Height:", self.height_var),
                ("Width:", self.width_var),
                ("Bins:", self.bins_var),
            )
        ):
            r = 1 + idx // 2
            c = (idx % 2) * 2
            ttk.Label(shape_frame, text=lbl).grid(row=r, column=c, sticky=tk.W, padx=(0, 4), pady=2)
            ent = ttk.Entry(shape_frame, textvariable=var, width=8)
            ent.grid(row=r, column=c + 1, sticky=tk.W, padx=(0, 12), pady=2)
            self._shape_entries.append(ent)

        # TIFF output frame
        tiff_frame = ttk.LabelFrame(opts_row, text="Lossless TIFF Output", padding=8)
        tiff_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        ttk.Label(tiff_frame, text="Compression:").grid(row=0, column=0, sticky=tk.W, padx=(0, 4))
        comp_cb = ttk.Combobox(
            tiff_frame,
            textvariable=self.compression_var,
            values=("zlib", "zstd", "lzma", "none"),
            state="readonly",
            width=10,
        )
        comp_cb.grid(row=0, column=1, sticky=tk.W, padx=(0, 12))

        ttk.Label(tiff_frame, text="Level (1-9):").grid(row=0, column=2, sticky=tk.W, padx=(0, 4))
        ttk.Entry(tiff_frame, textvariable=self.level_var, width=5).grid(row=0, column=3, sticky=tk.W)

        ttk.Checkbutton(
            tiff_frame,
            text="Split channels into separate files (_ch0.tif, _ch1.tif, ... TYX)",
            variable=self.split_channels_var,
        ).grid(row=1, column=0, columnspan=4, sticky=tk.W, pady=(6, 0))

        ttk.Checkbutton(
            tiff_frame,
            text="Also save time-summed intensity TIFF (_intensity.tif, CYX)",
            variable=self.save_intensity_var,
        ).grid(row=2, column=0, columnspan=4, sticky=tk.W, pady=(4, 0))

        ttk.Checkbutton(
            tiff_frame,
            text="Overwrite existing TIFF files",
            variable=self.overwrite_var,
        ).grid(row=3, column=0, columnspan=4, sticky=tk.W, pady=(4, 0))

        # --- Output directory ---
        out_frame = ttk.LabelFrame(outer, text="Output Folder", padding=8)
        out_frame.pack(fill=tk.X, pady=(0, 8))

        ttk.Checkbutton(
            out_frame,
            text="Save alongside each input file",
            variable=self.same_dir_var,
            command=self._toggle_out_dir,
        ).pack(side=tk.LEFT, padx=(0, 10))

        self.out_dir_entry = ttk.Entry(out_frame, textvariable=self.out_dir_var)
        self.out_dir_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))

        self.out_dir_btn = ttk.Button(
            out_frame, text="Browse...", command=self._browse_out_dir
        )
        self.out_dir_btn.pack(side=tk.LEFT)

        # --- Actions & Progress ---
        act = ttk.Frame(outer)
        act.pack(fill=tk.X, pady=(0, 8))

        self.convert_btn = ttk.Button(
            act, text="Convert All to Lossless TIFF", command=self._start_convert
        )
        self.convert_btn.pack(side=tk.LEFT, padx=(0, 8))

        self.cancel_btn = ttk.Button(
            act, text="Cancel", command=self._cancel_convert, state=tk.DISABLED
        )
        self.cancel_btn.pack(side=tk.LEFT, padx=(0, 12))

        self.progress = ttk.Progressbar(act, mode="determinate")
        self.progress.pack(side=tk.LEFT, fill=tk.X, expand=True)

        # --- Log ---
        log_frame = ttk.LabelFrame(outer, text="Log", padding=6)
        log_frame.pack(fill=tk.X)

        self.log_text = tk.Text(log_frame, height=6, state=tk.DISABLED, wrap=tk.WORD)
        self.log_text.pack(side=tk.LEFT, fill=tk.X, expand=True)
        log_scroll = ttk.Scrollbar(log_frame, command=self.log_text.yview)
        log_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_text.configure(yscrollcommand=log_scroll.set)

        self._toggle_shape_entries()
        self._toggle_out_dir()

    def _toggle_shape_entries(self) -> None:
        state = tk.DISABLED if self.auto_shape_var.get() else tk.NORMAL
        for ent in self._shape_entries:
            ent.configure(state=state)

    def _toggle_out_dir(self) -> None:
        state = tk.DISABLED if self.same_dir_var.get() else tk.NORMAL
        self.out_dir_entry.configure(state=state)
        self.out_dir_btn.configure(state=state)

    def _log(self, msg: str) -> None:
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.insert(tk.END, msg + "\n")
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def _add_path(self, path: Path) -> None:
        resolved = path.resolve()
        if resolved in self._item_ids:
            return
        size_mb = resolved.stat().st_size / (1024 * 1024)
        iid = self.tree.insert(
            "", tk.END, values=(str(resolved), f"{size_mb:.2f} MB", "Pending")
        )
        self._files.append(resolved)
        self._item_ids[resolved] = iid

    def _add_files(self) -> None:
        initial = (
            self._files[-1].parent
            if self._files
            else (TOOLS_DIR.parent / "test-file" if (TOOLS_DIR.parent / "test-file").is_dir() else TOOLS_DIR.parent)
        )
        filenames = filedialog.askopenfilenames(
            title="Select .hist / .hist.zst Files",
            initialdir=str(initial),
            filetypes=[
                ("Histogram files", "*.hist.zst *.hist"),
                ("Zstd files", "*.zst"),
                ("All files", "*.*"),
            ],
        )
        added = 0
        for fn in filenames:
            p = Path(fn)
            if p.resolve() not in self._item_ids:
                self._add_path(p)
                added += 1
        if added:
            self._log(f"Added {added} file(s) (total: {len(self._files)}).")

    def _add_folder(self) -> None:
        initial = (
            self._files[-1].parent
            if self._files
            else (TOOLS_DIR.parent / "test-file" if (TOOLS_DIR.parent / "test-file").is_dir() else TOOLS_DIR.parent)
        )
        folder = filedialog.askdirectory(
            title="Select Folder Containing .hist / .hist.zst Files",
            initialdir=str(initial),
        )
        if not folder:
            return
        root = Path(folder)
        glob_fn = root.rglob if self.recursive_var.get() else root.glob
        found = sorted(set(glob_fn("*.hist.zst")) | set(glob_fn("*.hist")))
        added = 0
        for p in found:
            if p.is_file() and p.resolve() not in self._item_ids:
                self._add_path(p)
                added += 1
        self._log(f"Scanned {root}: added {added} file(s) (total: {len(self._files)}).")

    def _remove_selected(self) -> None:
        selected = set(self.tree.selection())
        if not selected:
            return
        for iid in selected:
            self.tree.delete(iid)
        self._files = [p for p in self._files if self._item_ids[p] not in selected]
        self._item_ids = {p: iid for p, iid in self._item_ids.items() if iid not in selected}

    def _clear_files(self) -> None:
        for iid in self.tree.get_children():
            self.tree.delete(iid)
        self._files.clear()
        self._item_ids.clear()

    def _browse_out_dir(self) -> None:
        folder = filedialog.askdirectory(
            title="Select Output Folder",
            initialdir=self.out_dir_var.get() or str(TOOLS_DIR.parent),
        )
        if folder:
            self.out_dir_var.set(folder)

    def _parse_options(self) -> ConvertOptions:
        auto_shape = self.auto_shape_var.get()
        c = int(self.channels_var.get().strip()) if not auto_shape else 2
        h = int(self.height_var.get().strip()) if not auto_shape else 256
        w = int(self.width_var.get().strip()) if not auto_shape else 256
        b = int(self.bins_var.get().strip()) if not auto_shape else 256
        if not auto_shape and min(c, h, w, b) <= 0:
            raise ValueError("All manual shape dimensions must be positive")

        comp = self.compression_var.get()
        level = int(self.level_var.get().strip())
        if not (1 <= level <= 22):
            raise ValueError("Compression level must be between 1 and 22")

        out_dir: Path | None = None
        if not self.same_dir_var.get():
            od = self.out_dir_var.get().strip()
            if not od:
                raise ValueError("Specify an output folder or check 'Save alongside each input file'")
            out_dir = Path(od)

        return ConvertOptions(
            auto_shape=auto_shape,
            channels=c,
            height=h,
            width=w,
            bins=b,
            compression=comp,
            compression_level=level,
            split_channels=self.split_channels_var.get(),
            save_intensity=self.save_intensity_var.get(),
            output_dir=out_dir,
            overwrite=self.overwrite_var.get(),
        )

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        state = tk.DISABLED if busy else tk.NORMAL
        for btn in (
            self.add_files_btn,
            self.add_dir_btn,
            self.remove_btn,
            self.clear_btn,
            self.convert_btn,
        ):
            btn.configure(state=state)
        self.cancel_btn.configure(state=tk.NORMAL if busy else tk.DISABLED)

    def _start_convert(self) -> None:
        if self._busy:
            return
        if not self._files:
            messagebox.showwarning("No files", "Add one or more .hist / .hist.zst files first.")
            return
        try:
            opts = self._parse_options()
        except Exception as exc:
            messagebox.showerror("Invalid options", str(exc))
            return

        files = list(self._files)
        self._cancel_event.clear()
        self._set_busy(True)
        self.progress.configure(maximum=len(files), value=0)
        self._log(
            f"Starting batch conversion of {len(files)} file(s) "
            f"[compression={opts.compression}, split_channels={opts.split_channels}, "
            f"save_intensity={opts.save_intensity}]..."
        )

        def worker() -> None:
            ok_count = 0
            err_count = 0
            for idx, src in enumerate(files, start=1):
                if self._cancel_event.is_set():
                    self._queue.put(("cancelled", (ok_count, err_count)))
                    return
                self._queue.put(("file_status", (src, "Converting...")))
                try:
                    shape, written, nbytes = convert_one_hist_file(src, opts)
                    ok_count += 1
                    names = ", ".join(p.name for p in written)
                    status = f"Done {shape} ({nbytes / (1024 * 1024):.2f} MB)"
                    self._queue.put(("file_done", (src, idx, status, f"{src.name} -> {names} ({status})")))
                except Exception as exc:
                    err_count += 1
                    self._queue.put(("file_error", (src, idx, f"Error: {exc}")))
            self._queue.put(("all_done", (ok_count, err_count)))

        threading.Thread(target=worker, daemon=True).start()

    def _cancel_convert(self) -> None:
        if self._busy:
            self._cancel_event.set()
            self._log("Cancelling after current file...")

    def _poll_queue(self) -> None:
        try:
            while True:
                kind, payload = self._queue.get_nowait()
                if kind == "file_status":
                    src, status = payload
                    if src in self._item_ids:
                        vals = list(self.tree.item(self._item_ids[src], "values"))
                        vals[2] = status
                        self.tree.item(self._item_ids[src], values=vals)
                elif kind == "file_done":
                    src, idx, status, log_msg = payload
                    if src in self._item_ids:
                        vals = list(self.tree.item(self._item_ids[src], "values"))
                        vals[2] = status
                        self.tree.item(self._item_ids[src], values=vals)
                    self.progress.configure(value=idx)
                    self._log("  " + log_msg)
                elif kind == "file_error":
                    src, idx, err_msg = payload
                    if src in self._item_ids:
                        vals = list(self.tree.item(self._item_ids[src], "values"))
                        vals[2] = err_msg
                        self.tree.item(self._item_ids[src], values=vals)
                    self.progress.configure(value=idx)
                    self._log(f"  ERROR ({src.name}): {err_msg}")
                elif kind == "cancelled":
                    ok_count, err_count = payload
                    self._set_busy(False)
                    self._log(f"Cancelled. Completed: {ok_count}, Errors: {err_count}.")
                elif kind == "all_done":
                    ok_count, err_count = payload
                    self._set_busy(False)
                    self._log(f"Batch complete. Converted: {ok_count}, Errors: {err_count}.")
        except queue.Empty:
            pass
        self.after(100, self._poll_queue)


def main() -> int:
    app = HistToTiffApp()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
