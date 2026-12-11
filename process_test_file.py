#!/usr/bin/env python3
"""Process test-file/*.ttdump.zst into .hist.zst (256 bins x 50 ps)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

from ttdump_to_hist import (  # noqa: E402
    HistogramParams,
    default_output_path,
    ttdump_to_histogram,
    write_histogram,
)

# Parameters inferred from test-file/FLIM2_T0_P8_0000.ttdump.zst
# (adjust if your acquisition settings differed):
PARAMS = HistogramParams(
    width=256,
    height=256,
    pixel_time_ps=round(1e12 / 200_000),  # 200 kHz pixel rate (5 us/px, 1280 us/line)
    num_frames=None,  # process all complete frames (16 frames = 4096 lines)
    line_clock_channel=2,
    sync_channel=1,
    detector_channels=(-4, -5),
    sync_delay_ps=-12_500,  # -12.5 ns (~80 MHz laser)
    line_delay_ps=0,
    max_photon_pulse_width_ps=100_000,  # 100 ns
    max_diff_time_ps=12_500,  # 12.5 ns
    histogram_bins=256,
    histogram_bin_width_ps=50,
)


def main() -> int:
    test_dir = REPO_ROOT / "test-file"
    if len(sys.argv) > 1:
        inputs = [Path(arg) for arg in sys.argv[1:]]
    else:
        inputs = sorted(test_dir.glob("*.ttdump.zst"))
        if not inputs:
            sys.exit(f"No *.ttdump.zst files found in {test_dir}")

    for inp in inputs:
        out = default_output_path(inp)
        print(f"Processing {inp.name} -> {out.name} ...")
        hist, frames = ttdump_to_histogram(inp, PARAMS)
        write_histogram(hist, out)

        print(
            f"  Done: shape={hist.shape}, dtype={hist.dtype}, "
            f"frames={frames}, output_bytes={out.stat().st_size:,}"
        )
        for ch_idx, det in enumerate(PARAMS.detector_channels):
            ch_hist = hist[ch_idx]
            decay = ch_hist.sum(axis=(0, 1), dtype=np.uint64)
            peak_bin = int(np.argmax(decay))
            print(
                f"  Channel {ch_idx} (det {det:+d}): "
                f"total_photons={int(decay.sum()):,}, "
                f"max_pixel_bin={int(ch_hist.max())}, "
                f"peak_bin={peak_bin} ({peak_bin * PARAMS.histogram_bin_width_ps} ps)"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
