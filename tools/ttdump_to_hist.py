#!/usr/bin/env python3
"""Convert a Time Tagger tag stream dump (.ttdump / .ttdump.zst) into a
per-pixel TCSPC histogram file (.hist / .hist.zst).

Replicates the histogramming pipeline in src/Processing.cpp:
  1. Decode 16-byte little-endian Tag records (the vendor SDK's Dump format).
  2. Pair each detector's leading and trailing edges within
     --max-photon-pulse-width-ns and stamp each photon at the pulse midpoint.
  3. Delay sync tags by --sync-delay-ns and correlate every photon midpoint
     with all delayed sync tags within [0, --max-diff-time-ns].
  4. Derive per-pixel windows from --line-clock-channel, --line-delay-ns,
     --width, and pixel dwell time (--pixel-rate or --pixel-time-ps / -ns).
  5. Bin correlated photons into --histogram-bins bins of width
     --histogram-bin-width-ps (dropping photons outside [0, bins * width))
     and accumulate across frames (saturating at 65535).
  6. Write a headerless little-endian uint16 array of shape
     (num_detectors, height, width, histogram_bins), optionally zstd-compressed
     (level 3) when the output filename ends in .zst.

Requires Python 3.14+ (for compression.zstd) and NumPy.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import BinaryIO, Sequence

import numpy as np

if sys.version_info >= (3, 14):
    import compression.zstd as _zstd
else:  # pragma: no cover
    _zstd = None
    try:
        import zstandard as _zstandard  # type: ignore[import-not-found]
    except ImportError:
        _zstandard = None

RECORD_SIZE = 16
TAG_DTYPE = np.dtype(
    [
        ("type", "<u1"),
        ("reserved", "<u1"),
        ("missed_events", "<u2"),
        ("channel", "<i4"),
        ("time", "<i8"),
    ],
    align=False,
)

ZSTD_COMPRESSION_LEVEL = 3
DEFAULT_CHUNK_TAGS = 2_000_000  # 32 MB of uncompressed tags per chunk

TAG_TYPE_NAMES = {
    0: "TimeTag",
    1: "Error",
    2: "OverflowBegin",
    3: "OverflowEnd",
    4: "MissedEvents",
}


@dataclass(frozen=True)
class HistogramParams:
    """Parameters matching ProcessingParams in src/Processing.h."""

    width: int
    height: int
    pixel_time_ps: int
    num_frames: int | None = None  # None = all complete frames in the file

    line_clock_channel: int = 1
    sync_channel: int = 2
    detector_channels: tuple[int, ...] = (-3,)

    sync_delay_ps: int = -12_500
    line_delay_ps: int = 0
    max_photon_pulse_width_ps: int = 100_000
    max_diff_time_ps: int = 12_500

    histogram_bins: int = 256
    histogram_bin_width_ps: int = 50

    ignore_tag_errors: bool = False

    def validate(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("width and height must be positive")
        if self.pixel_time_ps <= 0:
            raise ValueError("pixel_time_ps must be positive")
        if self.num_frames is not None and self.num_frames <= 0:
            raise ValueError("num_frames must be positive when specified")
        if not (1 <= len(self.detector_channels) <= 4):
            raise ValueError("detector_channels must have 1 to 4 entries")
        if self.max_photon_pulse_width_ps < 0:
            raise ValueError("max_photon_pulse_width_ps must be non-negative")
        if self.max_diff_time_ps < 0:
            raise ValueError("max_diff_time_ps must be non-negative")
        if self.histogram_bins <= 0:
            raise ValueError("histogram_bins must be positive")
        if self.histogram_bin_width_ps <= 0:
            raise ValueError("histogram_bin_width_ps must be positive")

        physical_inputs = [abs(self.line_clock_channel), abs(self.sync_channel)]
        physical_inputs.extend(abs(ch) for ch in self.detector_channels)
        if 0 in physical_inputs:
            raise ValueError("channel numbers must be non-zero")
        if len(set(physical_inputs)) != len(physical_inputs):
            raise ValueError(
                "line_clock_channel, sync_channel, and detector_channels must "
                "use distinct physical inputs"
            )


def _open_input(path: Path) -> BinaryIO:
    if path.suffix == ".zst":
        if _zstd is not None:
            return _zstd.open(path, "rb")
        if _zstandard is not None:  # pragma: no cover
            return _zstandard.open(path, "rb")
        raise RuntimeError(
            "Reading .zst files requires Python 3.14+ (compression.zstd) "
            "or the 'zstandard' package"
        )
    return open(path, "rb")


def _open_output(path: Path) -> BinaryIO:
    if path.suffix == ".zst":
        if _zstd is not None:
            return _zstd.open(path, "wb", level=ZSTD_COMPRESSION_LEVEL)
        if _zstandard is not None:  # pragma: no cover
            cctx = _zstandard.ZstdCompressor(level=ZSTD_COMPRESSION_LEVEL)
            return cctx.stream_writer(open(path, "wb"), closefd=True)
        raise RuntimeError(
            "Writing .zst files requires Python 3.14+ (compression.zstd) "
            "or the 'zstandard' package"
        )
    return open(path, "wb")


def _pair_pulses(
    channels: np.ndarray,
    times: np.ndarray,
    leading: int,
    trailing: int,
    max_width_ps: int,
    pending_leading: int | None,
) -> tuple[np.ndarray, int | None]:
    """Pair each leading edge with the immediately following trailing edge
    within max_width_ps, returning midpoint timestamps and any trailing
    unpaired leading edge timestamp.
    """
    mask = (channels == leading) | (channels == trailing)
    if not np.any(mask):
        return np.empty(0, dtype=np.int64), pending_leading

    det_ch = channels[mask]
    det_t = times[mask]

    if pending_leading is not None:
        det_ch = np.concatenate(
            (np.array([leading], dtype=np.int32), det_ch)
        )
        det_t = np.concatenate(
            (np.array([pending_leading], dtype=np.int64), det_t)
        )

    is_pair = (det_ch[:-1] == leading) & (det_ch[1:] == trailing)
    if np.any(is_pair):
        t_start = det_t[:-1][is_pair]
        t_stop = det_t[1:][is_pair]
        dt = t_stop - t_start
        valid = (dt >= 0) & (dt <= max_width_ps)
        midpoints = t_start[valid] + (dt[valid] // 2)
    else:
        midpoints = np.empty(0, dtype=np.int64)

    new_pending = int(det_t[-1]) if det_ch[-1] == leading else None
    return midpoints, new_pending


def _correlate_and_bin(
    hist_d: np.ndarray,
    photon_times: np.ndarray,
    sync_times: np.ndarray,
    line_starts: np.ndarray,
    params: HistogramParams,
) -> None:
    """Correlate photon_times against sorted sync_times and accumulate into
    hist_d (shape: height * width * histogram_bins, flat uint32 view).
    """
    if photon_times.size == 0 or sync_times.size == 0 or line_starts.size == 0:
        return

    line_duration = params.width * params.pixel_time_ps

    # First filter photons to those falling inside a valid pixel window.
    line_idx = np.searchsorted(line_starts, photon_times, side="right") - 1
    in_bounds = line_idx >= 0
    if not np.any(in_bounds):
        return

    line_idx = line_idx[in_bounds]
    pt = photon_times[in_bounds]
    offset = pt - line_starts[line_idx]
    in_line = offset < line_duration
    if not np.any(in_line):
        return

    pt = pt[in_line]
    line_idx = line_idx[in_line]
    offset = offset[in_line]

    # Pair all delayed syncs within [pt - max_diff_time_ps, pt].
    lo = np.searchsorted(sync_times, pt - params.max_diff_time_ps, side="left")
    hi = np.searchsorted(sync_times, pt, side="right")
    counts = hi - lo

    has_match = counts > 0
    if not np.any(has_match):
        return

    pt = pt[has_match]
    line_idx = line_idx[has_match]
    offset = offset[has_match]
    lo = lo[has_match]
    counts = counts[has_match]

    # Fast path when every matched photon has exactly one sync in window.
    if np.all(counts == 1):
        difftimes = pt - sync_times[lo]
        matched_line = line_idx
        matched_offset = offset
    else:
        # Expand photons that matched multiple sync pulses.
        total = int(counts.sum())
        rep_idx = np.repeat(np.arange(counts.size, dtype=np.intp), counts)
        group_starts = np.cumsum(counts) - counts
        intra = np.arange(total, dtype=np.intp) - np.repeat(
            group_starts, counts
        )
        sync_idx = np.repeat(lo, counts) + intra
        difftimes = pt[rep_idx] - sync_times[sync_idx]
        matched_line = line_idx[rep_idx]
        matched_offset = offset[rep_idx]

    bin_idx = difftimes // params.histogram_bin_width_ps
    in_bin = (bin_idx >= 0) & (bin_idx < params.histogram_bins)
    if not np.any(in_bin):
        return

    bin_idx = bin_idx[in_bin]
    x = matched_offset[in_bin] // params.pixel_time_ps
    y = matched_line[in_bin] % params.height

    flat_idx = (y * params.width + x) * params.histogram_bins + bin_idx
    np.add.at(hist_d, flat_idx, 1)


def ttdump_to_histogram(
    ttdump_path: str | Path,
    params: HistogramParams,
    *,
    chunk_tags: int = DEFAULT_CHUNK_TAGS,
) -> tuple[np.ndarray, int]:
    """Read a .ttdump or .ttdump.zst file and build the TCSPC histogram array.

    Returns:
        (histogram, num_frames_processed)
        histogram has shape (num_detectors, height, width, histogram_bins)
        and dtype '<u2' (little-endian uint16, saturated at 65535).
    """
    params.validate()
    if chunk_tags <= 0:
        raise ValueError("chunk_tags must be positive")

    path = Path(ttdump_path)
    num_detectors = len(params.detector_channels)
    hist_u32 = np.zeros(
        (num_detectors, params.height, params.width, params.histogram_bins),
        dtype=np.uint32,
    )
    hist_flat = [hist_u32[d].ravel() for d in range(num_detectors)]

    line_duration = params.width * params.pixel_time_ps
    max_lines = (
        params.num_frames * params.height
        if params.num_frames is not None
        else None
    )

    pending_leading: list[int | None] = [None] * num_detectors
    carry_sync = np.empty(0, dtype=np.int64)
    carry_photons: list[np.ndarray] = [
        np.empty(0, dtype=np.int64) for _ in range(num_detectors)
    ]
    line_starts_chunks: list[np.ndarray] = []
    total_lines = 0
    last_line_start: int | None = None
    last_raw_time: int | None = None
    total_tags = 0

    chunk_bytes = chunk_tags * RECORD_SIZE
    leftover = b""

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
            total_tags += tags.size

            # Check for non-TimeTag records (Error, Overflow, MissedEvents).
            non_tag_mask = tags["type"] != 0
            if np.any(non_tag_mask):
                if not params.ignore_tag_errors:
                    first_idx = int(np.argmax(non_tag_mask))
                    rec = tags[first_idx]
                    tname = TAG_TYPE_NAMES.get(
                        int(rec["type"]), f"Unknown({int(rec['type'])})"
                    )
                    raise ValueError(
                        f"Tag stream error at tag {total_tags - tags.size + first_idx}: "
                        f"{tname} at t={int(rec['time'])} ps "
                        "(pass --ignore-tag-errors to skip non-TimeTag records)"
                    )
                tags = tags[~non_tag_mask]
                if tags.size == 0:
                    continue

            times = tags["time"]
            channels = tags["channel"]

            # Check monotonicity (matches check_monotonic in Processing.cpp).
            if (last_raw_time is not None and int(times[0]) < last_raw_time) or (
                times.size > 1 and np.any(times[1:] < times[:-1])
            ):
                if not params.ignore_tag_errors:
                    raise ValueError(
                        "Non-monotonic timestamps in tag stream "
                        "(pass --ignore-tag-errors to ignore)"
                    )
            chunk_max_raw_t = int(times[-1])
            last_raw_time = chunk_max_raw_t

            # Extract line clocks (capped at max_lines if num_frames is fixed).
            if max_lines is None or total_lines < max_lines:
                new_lines = times[channels == params.line_clock_channel]
                if new_lines.size > 0:
                    new_starts = new_lines + params.line_delay_ps
                    if max_lines is not None:
                        remaining = max_lines - total_lines
                        if new_starts.size > remaining:
                            new_starts = new_starts[:remaining]

                    # Enforce non-overlapping lines (matches check_alternating).
                    if last_line_start is not None and (
                        int(new_starts[0]) < last_line_start + line_duration
                    ):
                        raise ValueError(
                            "pixel time is such that pixel stop occurs after "
                            "next pixel start"
                        )
                    if new_starts.size > 1 and np.any(
                        new_starts[1:] < new_starts[:-1] + line_duration
                    ):
                        raise ValueError(
                            "pixel time is such that pixel stop occurs after "
                            "next pixel start"
                        )

                    last_line_start = int(new_starts[-1])
                    line_starts_chunks.append(new_starts)
                    total_lines += new_starts.size

            # Extract delayed sync timestamps.
            new_sync = times[channels == params.sync_channel]
            if new_sync.size > 0:
                new_sync_delayed = new_sync + params.sync_delay_ps
                all_sync = (
                    np.concatenate((carry_sync, new_sync_delayed))
                    if carry_sync.size > 0
                    else new_sync_delayed
                )
            else:
                all_sync = carry_sync

            # Pair photon pulses per detector.
            all_photons: list[np.ndarray] = []
            for d, leading in enumerate(params.detector_channels):
                midpoints, pending_leading[d] = _pair_pulses(
                    channels,
                    times,
                    leading,
                    -leading,
                    params.max_photon_pulse_width_ps,
                    pending_leading[d],
                )
                if carry_photons[d].size > 0 and midpoints.size > 0:
                    merged = np.concatenate((carry_photons[d], midpoints))
                elif carry_photons[d].size > 0:
                    merged = carry_photons[d]
                else:
                    merged = midpoints
                all_photons.append(merged)

            # Determine the safe watermark up to which photons have seen all
            # possible syncs and line clocks.
            safe_photon_t = (
                chunk_max_raw_t
                + min(0, params.sync_delay_ps, params.line_delay_ps)
                - 1
            )

            # When num_frames is not fixed, only commit photons belonging to
            # complete frames so a trailing partial frame is not included.
            if max_lines is None:
                usable_lines = (total_lines // params.height) * params.height
            else:
                usable_lines = total_lines

            if usable_lines > 0:
                line_starts = (
                    line_starts_chunks[0]
                    if len(line_starts_chunks) == 1
                    else np.concatenate(line_starts_chunks)
                )
                # Keep consolidated array to avoid repeated concatenation.
                line_starts_chunks = [line_starts]
                active_lines = line_starts[:usable_lines]

                if max_lines is None and usable_lines < total_lines:
                    # Do not process photons at or after the first line of the
                    # incomplete frame yet; wait until that frame finishes.
                    frame_boundary_t = int(line_starts[usable_lines]) - 1
                    process_t = min(safe_photon_t, frame_boundary_t)
                else:
                    process_t = safe_photon_t

                for d in range(num_detectors):
                    pts = all_photons[d]
                    if pts.size == 0:
                        carry_photons[d] = pts
                        continue
                    ready_mask = pts <= process_t
                    if np.any(ready_mask):
                        _correlate_and_bin(
                            hist_flat[d],
                            pts[ready_mask],
                            all_sync,
                            active_lines,
                            params,
                        )
                    carry_photons[d] = pts[~ready_mask]
            else:
                carry_photons = all_photons
                process_t = (
                    min(
                        safe_photon_t,
                        int(line_starts_chunks[0][0]) - 1,
                    )
                    if line_starts_chunks
                    else safe_photon_t
                )

            # Retain sync tags that might still pair with carried or future
            # photons (accounting for midpoint shift of pulses spanning chunks).
            min_future_photon_t = min(
                process_t + 1,
                chunk_max_raw_t - (params.max_photon_pulse_width_ps // 2),
            )
            if all_sync.size > 0:
                keep_from = int(
                    np.searchsorted(
                        all_sync,
                        min_future_photon_t - params.max_diff_time_ps,
                        side="left",
                    )
                )
                carry_sync = all_sync[keep_from:]
            else:
                carry_sync = all_sync

            # Early exit once all requested frames' pixel windows are past.
            if (
                max_lines is not None
                and total_lines >= max_lines
                and last_line_start is not None
                and min_future_photon_t >= last_line_start + line_duration
            ):
                break

    if leftover:
        print(
            f"warning: ignoring trailing {len(leftover)} byte(s) after "
            f"{total_tags} complete {RECORD_SIZE}-byte record(s)",
            file=sys.stderr,
        )

    # Flush remaining carried photons at EOF.
    line_starts = (
        np.concatenate(line_starts_chunks)
        if line_starts_chunks
        else np.empty(0, dtype=np.int64)
    )
    if params.num_frames is not None:
        if line_starts.size < params.num_frames * params.height:
            raise ValueError(
                f"Expected at least {params.num_frames * params.height} line "
                f"clock events ({params.num_frames} frames x {params.height} "
                f"lines), found only {line_starts.size}"
            )
        frames_processed = params.num_frames
        active_lines = line_starts[: frames_processed * params.height]
    else:
        frames_processed = line_starts.size // params.height
        if frames_processed == 0:
            raise ValueError(
                f"Found only {line_starts.size} line clock event(s), which is "
                f"fewer than 1 complete frame (height={params.height})"
            )
        trailing_lines = line_starts.size % params.height
        if trailing_lines:
            print(
                f"note: ignoring {trailing_lines} trailing line(s) after "
                f"{frames_processed} complete frame(s)",
                file=sys.stderr,
            )
        active_lines = line_starts[: frames_processed * params.height]

    for d in range(num_detectors):
        if carry_photons[d].size > 0:
            _correlate_and_bin(
                hist_flat[d],
                carry_photons[d],
                carry_sync,
                active_lines,
                params,
            )

    hist_u16 = np.minimum(hist_u32, 65535).astype("<u2", copy=False)
    return hist_u16, frames_processed


def write_histogram(hist: np.ndarray, output_path: str | Path) -> None:
    """Write a uint16 histogram array to a .hist or .hist.zst file."""
    path = Path(output_path)
    arr = np.ascontiguousarray(hist, dtype="<u2")
    with _open_output(path) as f:
        f.write(memoryview(arr).cast("B"))


def histogram_to_intensity(hist: np.ndarray) -> np.ndarray:
    """Sum a (channel, y, x, bin) histogram over the time/bin axis, preserving
    each channel separately as a (channel, y, x) uint32 array.
    """
    return hist.sum(axis=-1, dtype=np.uint32)


def write_intensity(intensity: np.ndarray, output_path: str | Path) -> None:
    """Write a (channel, y, x) intensity array to .tif/.tiff, .npy, or raw.

    For TIFF files, writes a multi-channel CYX stack (ImageJ uint16 when all
    values fit in uint16, otherwise uint32).
    """
    path = Path(output_path)
    suffix = path.suffix.lower()
    if suffix == ".npy":
        np.save(path, intensity)
        return
    if suffix in (".tif", ".tiff"):
        import tifffile

        if intensity.size == 0 or int(intensity.max()) <= 65535:
            tifffile.imwrite(
                path,
                np.ascontiguousarray(intensity, dtype=np.uint16),
                imagej=True,
                metadata={"axes": "CYX"},
            )
        else:
            tifffile.imwrite(
                path,
                np.ascontiguousarray(intensity, dtype=np.uint32),
                photometric="minisblack",
                metadata={"axes": "CYX"},
            )
        return
    arr = np.ascontiguousarray(intensity, dtype="<u4")
    with _open_output(path) as f:
        f.write(memoryview(arr).cast("B"))


def default_intensity_path(input_path: Path) -> Path:
    name = input_path.name
    for ext in (".ttdump.zst", ".ttdump"):
        if name.endswith(ext):
            stem = name[: -len(ext)]
            return input_path.with_name(f"{stem}_intensity.tif")
    return input_path.with_name(f"{name}_intensity.tif")


def read_histogram(
    hist_path: str | Path,
    *,
    num_detectors: int,
    height: int,
    width: int,
    histogram_bins: int,
) -> np.ndarray:
    """Read a .hist or .hist.zst file into a (channel, y, x, bin) uint16 array."""
    path = Path(hist_path)
    with _open_input(path) as f:
        raw = f.read()
    expected_bytes = num_detectors * height * width * histogram_bins * 2
    if len(raw) != expected_bytes:
        raise ValueError(
            f"Expected {expected_bytes} bytes for shape "
            f"({num_detectors}, {height}, {width}, {histogram_bins}), "
            f"got {len(raw)}"
        )
    return np.frombuffer(raw, dtype="<u2").reshape(
        (num_detectors, height, width, histogram_bins)
    )


def default_output_path(input_path: Path) -> Path:
    name = input_path.name
    if name.endswith(".ttdump.zst"):
        return input_path.with_name(name[: -len(".ttdump.zst")] + ".hist.zst")
    if name.endswith(".ttdump"):
        return input_path.with_name(name[: -len(".ttdump")] + ".hist")
    return input_path.with_name(name + ".hist.zst")


def _ns_to_ps(value_ns: float) -> int:
    return round(value_ns * 1000.0)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a Time Tagger .ttdump / .ttdump.zst file into a "
            "per-pixel TCSPC .hist / .hist.zst file."
        )
    )
    parser.add_argument(
        "input", type=Path, help="Input .ttdump or .ttdump.zst file"
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help=(
            "Output .hist or .hist.zst file (default: replace .ttdump[.zst] "
            "with .hist[.zst])"
        ),
    )

    acq = parser.add_argument_group("Acquisition geometry (from OpenScan)")
    acq.add_argument(
        "--width", type=int, required=True, help="Image width in pixels"
    )
    acq.add_argument(
        "--height", type=int, required=True, help="Image height in pixels"
    )
    dwell = acq.add_mutually_exclusive_group(required=True)
    dwell.add_argument(
        "--pixel-rate",
        type=float,
        help="Pixel rate in Hz (pixel time = round(1e12 / pixel_rate) ps)",
    )
    dwell.add_argument(
        "--pixel-time-ns",
        type=float,
        help="Pixel dwell time in nanoseconds",
    )
    dwell.add_argument(
        "--pixel-time-ps",
        type=int,
        help="Pixel dwell time in picoseconds",
    )
    acq.add_argument(
        "--num-frames",
        type=int,
        default=None,
        help="Number of frames to process (default: all complete frames)",
    )

    ch = parser.add_argument_group("Time Tagger channels")
    ch.add_argument(
        "--line-clock-channel",
        type=int,
        default=1,
        help="Line clock channel (default: 1)",
    )
    ch.add_argument(
        "--sync-channel",
        type=int,
        default=2,
        help="Laser sync channel (default: 2)",
    )
    ch.add_argument(
        "--detectors",
        type=int,
        nargs="+",
        default=[-3],
        metavar="CH",
        help=(
            "1 to 4 enabled detector leading-edge channels in slot order "
            "(default: -3; e.g. --detectors -3 -4)"
        ),
    )

    timing = parser.add_argument_group("Timing settings (matching driver)")
    timing.add_argument(
        "--sync-delay-ns",
        type=float,
        default=-12.5,
        help="Software sync delay in ns (default: -12.5)",
    )
    timing.add_argument(
        "--line-delay-ns",
        type=float,
        default=0.0,
        help="Line clock delay in ns (default: 0.0)",
    )
    timing.add_argument(
        "--max-photon-pulse-width-ns",
        type=float,
        default=100.0,
        help="Max leading-to-trailing pulse width in ns (default: 100.0)",
    )
    timing.add_argument(
        "--max-diff-time-ns",
        type=float,
        default=12.5,
        help="Max sync-to-photon difftime in ns (default: 12.5)",
    )

    hist = parser.add_argument_group("Histogram binning")
    hist.add_argument(
        "--histogram-bins",
        type=int,
        default=256,
        help="Number of difftime bins per pixel (default: 256)",
    )
    hist.add_argument(
        "--histogram-bin-width-ps",
        type=int,
        default=50,
        help="Width of each histogram bin in ps (default: 50)",
    )

    parser.add_argument(
        "--ignore-tag-errors",
        action="store_true",
        help="Skip non-TimeTag records and non-monotonic timestamps instead of failing",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.pixel_rate is not None:
        if args.pixel_rate <= 0:
            parser.error("--pixel-rate must be positive")
        pixel_time_ps = round(1e12 / args.pixel_rate)
    elif args.pixel_time_ns is not None:
        pixel_time_ps = _ns_to_ps(args.pixel_time_ns)
    else:
        pixel_time_ps = args.pixel_time_ps

    params = HistogramParams(
        width=args.width,
        height=args.height,
        pixel_time_ps=pixel_time_ps,
        num_frames=args.num_frames,
        line_clock_channel=args.line_clock_channel,
        sync_channel=args.sync_channel,
        detector_channels=tuple(args.detectors),
        sync_delay_ps=_ns_to_ps(args.sync_delay_ns),
        line_delay_ps=_ns_to_ps(args.line_delay_ns),
        max_photon_pulse_width_ps=_ns_to_ps(args.max_photon_pulse_width_ns),
        max_diff_time_ps=_ns_to_ps(args.max_diff_time_ns),
        histogram_bins=args.histogram_bins,
        histogram_bin_width_ps=args.histogram_bin_width_ps,
        ignore_tag_errors=args.ignore_tag_errors,
    )

    output_path = args.output or default_output_path(args.input)

    try:
        hist, frames_processed = ttdump_to_histogram(args.input, params)
    except ValueError as exc:
        sys.exit(f"error: {exc}")

    write_histogram(hist, output_path)
    total_counts = int(hist.sum(dtype=np.uint64))
    print(
        f"Wrote {output_path} "
        f"(shape={hist.shape}, frames={frames_processed}, "
        f"total_photons={total_counts})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
