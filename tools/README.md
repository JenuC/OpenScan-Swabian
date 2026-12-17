# OpenScan-Swabian Tools

Offline utilities for inspecting and converting tag stream dumps (`.ttdump` / `.ttdump.zst`) produced by the OpenScan-Swabian driver into per-pixel TCSPC histograms (`.hist` / `.hist.zst`) and time-summed multi-channel intensity images (`.tif` / `.npy`).

## Requirements

- **Python 3.14+** (uses stdlib `compression.zstd`; older Python versions fall back to the `zstandard` package if installed)
- **NumPy** (`ttdump_to_hist.py`, `ttdump_gui.py`)
- **Pillow** and **tifffile** (`ttdump_gui.py` and multi-channel `.tif` intensity export)

---

## Tools Overview

### 1. `ttdump_to_hist.py` — CLI & Python Library

Converts a `.ttdump` or `.ttdump.zst` file into a `.hist` or `.hist.zst` file by replicating the C++ processing pipeline in `src/Processing.cpp` using chunked, vectorized NumPy.

#### How the pipeline works
1. **Tag decoding**: Streams 16-byte little-endian `Tag` records (`type`, `reserved`, `missed_events`, `channel`, `time` in picoseconds). Non-`TimeTag` records (errors, overflows, missed events) and non-monotonic timestamps raise an error unless `--ignore-tag-errors` is passed.
2. **Pulse pairing**: For each enabled detector leading channel `L` (and its trailing edge `-L`), pairs consecutive `(L, -L)` edges within `MaxPhotonPulseWidth_ns` and timestamps each photon at the pulse midpoint `t_start + (t_stop - t_start) // 2`.
3. **Sync correlation**: Shifts sync timestamps by `SyncDelay_ns` (typically minus one laser period, e.g. `-12.5 ns` for 80 MHz, compensating for the Time Tagger's conditional filter) and pairs each photon midpoint with all delayed sync tags within `[0, MaxDiffTime_ns]`.
4. **Pixel assignment**: Each `LineClockInput` event at `t_line` defines `width` contiguous pixel windows starting at `t_line + LineDelay_ns`, each `pixel_time_ps` wide. Photons outside active line windows (e.g., flyback) are dropped.
5. **Histogram binning**: Bins `difftime // HistogramBinWidth_ps` into `[0, HistogramBins)` (dropping out-of-range difftimes), accumulates across all frames, and saturates counts at `65535` (`uint16`).
6. **Output format**: Headerless little-endian `uint16` array with C-order shape `(num_detectors, height, width, histogram_bins)`. Files ending in `.zst` are compressed as a single zstd frame (level 3).

#### CLI Example
```bash
python tools/ttdump_to_hist.py path/to/data_0000.ttdump.zst \
    --width 256 --height 256 --pixel-rate 200000 \
    --line-clock-channel 2 --sync-channel 1 \
    --detectors -4 -5 \
    --sync-delay-ns -12.5 --max-diff-time-ns 12.5 \
    --histogram-bins 256 --histogram-bin-width-ps 50
```

Run `python tools/ttdump_to_hist.py --help` for all options.

#### Python API Example
```python
from tools.ttdump_to_hist import (
    HistogramParams,
    histogram_to_intensity,
    read_histogram,
    ttdump_to_histogram,
    write_histogram,
    write_intensity,
)

params = HistogramParams(
    width=256,
    height=256,
    pixel_time_ps=round(1e12 / 200_000),
    line_clock_channel=2,
    sync_channel=1,
    detector_channels=(-4, -5),
    histogram_bins=256,
    histogram_bin_width_ps=50,
)
hist, frames = ttdump_to_histogram("data_0000.ttdump.zst", params)
write_histogram(hist, "data_0000.hist.zst")

# Sum across the time/bin axis while keeping channels separate: shape (C, H, W)
intensity = histogram_to_intensity(hist)
write_intensity(intensity, "data_0000_intensity.tif")
```

---

### 2. `ttdump_gui.py` — Tkinter GUI

Interactive desktop UI for selecting a `.ttdump` / `.ttdump.zst` file, inspecting/editing acquisition parameters, and exporting both:
- **Histogram** (`.hist.zst` or `.hist`): `(C, H, W, B)` `uint16`
- **Intensity** (`.tif` multi-channel ImageJ `CYX` stack or `.npy`): `(C, H, W)` summed across time bins with each detector channel kept separate

#### Launch
```bash
python tools/ttdump_gui.py
```

#### Features
- **Auto-detect** (runs automatically when browsing for a file): Scans the selected `.ttdump[.zst]` file to infer sync channel, line clock channel, detector channels and pulse polarity, sync period (`SyncDelay_ns`), active line duration, frame height (via fundamental line-count autocorrelation), and pixel rate.
- **Load MM Metadata...**: Loads exact acquisition parameters directly from a Micro-Manager `*_metadata.txt` file (including `HistogramBinWidth_ps`, `SyncInput`, `PixelRateHz`, `Frames`, etc.).
- **Parameter editor**: Adjust geometry, channel mapping, timing delays, and histogram binning before processing.
- **Channel preview & Open in Hist Viewer**: Displays each detector channel's time-summed intensity image side-by-side and lets you open the saved `.hist.zst` directly in `hist_viewer.py`.

---

### 3. `hist_viewer.py` — Interactive `.hist.zst` Viewer

Tkinter + Matplotlib viewer for inspecting `.hist` / `.hist.zst` files directly:
- Displays all detector channels' **2D intensity images** (summed over time bins) side-by-side with colormap and contrast controls (`Auto 1-99.5%`, `Min-Max`, `Log1p`).
- Plots the **time-axis decay histogram** summed spatially across all pixels for every channel overlaid (linear or log Y-axis, nanoseconds or bin index).
- Click or drag on any channel image to inspect the decay curve of a single pixel or rectangular ROI, or reset to the full image.
- Auto-suggests valid `(channels, height, width, bins)` shapes from the decompressed file size and lets you export multi-channel time-summed intensity images (`.tif` / `.npy`).

#### Launch
```bash
python tools/hist_viewer.py
# Or open a specific file directly:
python tools/hist_viewer.py test-file/trial1/FLIM_0004.hist.zst
```

---

### 4. `hist_to_tiff_gui.py` — Batch `.hist.zst` to Lossless TIFF Converter

Tkinter GUI for batch-converting multiple `.hist` / `.hist.zst` files (selected individually or scanned from a folder/subfolders) into lossless compressed ImageJ-compatible TIFFs:
- **Lossless compression**: `zlib` (DEFLATE, default — opens directly in ImageJ/Fiji, Bio-Formats, FLIMJ, Python, MATLAB), `zstd`, `lzma`, or `none`.
- **Output layouts**:
  - Combined 4D ImageJ hyperstack (`TCYX`: `bins × channels × height × width`)
  - Or split per-channel 3D stacks (`_ch0.tif`, `_ch1.tif`, ... in `TYX`)
  - Optional time-summed multi-channel intensity TIFF (`_intensity.tif`, `CYX`)
- **Shape detection**: Auto-detects `(C, H, W, B)` per file or uses a manual shape.

#### Launch
```bash
python tools/hist_to_tiff_gui.py
```

---

### 5. `print_ttdump.py` — Human-Readable Tag Dumper

Prints raw `.ttdump` or `.ttdump.zst` records as text for low-level debugging:

```bash
python tools/print_ttdump.py path/to/data_0000.ttdump.zst -n 50
```

---

### 6. `dump_graph.cpp` — Processing Graph Visualizer

Built by Meson into `builddir/dump_graph.exe`; outputs the C++ `libtcspc` processing graph in Graphviz DOT format (see the root `README.md` for build instructions).
