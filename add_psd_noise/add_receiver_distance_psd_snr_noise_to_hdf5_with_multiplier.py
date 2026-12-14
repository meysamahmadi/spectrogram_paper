#!/usr/bin/env python3
"""
Add PSD-shaped, receiver-distance-scaled colored noise to VB2025 HDF5 waveform data.

This script is designed for the dataset structure:

    <root>/training/*.hdf5
    <root>/validation/*.hdf5
    <root>/testing/*.hdf5

and each file containing:

    data_after_utils/waveforms_r30    shape = (N, 24, 1000)

The script copies each HDF5 file to the output root, preserving the same
folder/file/group/dataset structure, then overwrites only:

    data_after_utils/waveforms_r30

with noisy waveforms.

Noise generation:
    PSD(f) -> A(f) = sqrt(PSD(f))
    X(f) = A(f) * exp(i * random_phase)
    irFFT(X(f)) -> unscaled time-domain colored noise
    receiver distance from hit location -> interpolate SNR/noise ratio
    scale noise RMS trace-by-trace
    multiply target noise RMS by --noise_multiplier
    noisy trace = original trace + scaled noise trace

Receiver geometry from Vantassel & Bhochhibhoya (2025):
    24 receivers total
    12 on each side of the source/hit
    offsets from hit location: 1, 3, 5, ..., 23 m on both sides

Default receiver distance vector, in HDF5 receiver order:
    [23,21,19,17,15,13,11,9,7,5,3,1,1,3,5,7,9,11,13,15,17,19,21,23]

Note:
    The SNR CSV starts at 5 m in the user's previous run. Distances below
    the CSV minimum are clamped to the first available SNR value.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# Utilities
# ============================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def rms(x: np.ndarray, eps: float = 1e-12) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(x * x) + eps))


def discover_hdf5_files(folder: Path) -> List[Path]:
    files = sorted(folder.glob("*.hdf5"))
    if not files:
        files = sorted(folder.glob("*.h5"))
    if not files:
        raise FileNotFoundError(f"No .hdf5 or .h5 files found in {folder}")
    return files


def read_csv_columns(csv_path: Path, required_cols: Sequence[str]) -> Dict[str, np.ndarray]:
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {csv_path}")

        # Strip whitespace around column names.
        col_map = {name.strip(): name for name in reader.fieldnames}
        missing = [c for c in required_cols if c not in col_map]
        if missing:
            raise ValueError(
                f"{csv_path} missing columns {missing}. Found columns: {reader.fieldnames}"
            )

        rows = list(reader)

    out = {c: [] for c in required_cols}
    for row in rows:
        for col in required_cols:
            raw = row.get(col_map[col], "")
            try:
                out[col].append(float(raw))
            except Exception:
                out[col].append(np.nan)

    arrays = {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}
    good = np.ones(len(next(iter(arrays.values()))), dtype=bool)
    for arr in arrays.values():
        good &= np.isfinite(arr)

    arrays = {k: v[good] for k, v in arrays.items()}
    if len(next(iter(arrays.values()))) == 0:
        raise ValueError(f"No valid numeric rows in {csv_path}")

    return arrays


def collapse_duplicate_x(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    order = np.argsort(x)
    x = np.asarray(x, dtype=np.float64)[order]
    y = np.asarray(y, dtype=np.float64)[order]

    x_unique = []
    y_unique = []
    for val in np.unique(x):
        mask = x == val
        x_unique.append(float(val))
        y_unique.append(float(np.mean(y[mask])))

    return np.asarray(x_unique, dtype=np.float64), np.asarray(y_unique, dtype=np.float64)


def load_psd_shape(psd_csv: Path) -> Tuple[np.ndarray, np.ndarray]:
    data = read_csv_columns(psd_csv, ["frequency_hz", "median_of_distance_medians"])
    freq, psd = collapse_duplicate_x(data["frequency_hz"], data["median_of_distance_medians"])
    psd = np.maximum(psd, 0.0)
    return freq, psd


def load_snr_curve(snr_csv: Path) -> Tuple[np.ndarray, np.ndarray]:
    data = read_csv_columns(snr_csv, ["distance_m", "median"])
    dist, val = collapse_duplicate_x(data["distance_m"], data["median"])
    return dist, val


def default_receiver_distances() -> np.ndarray:
    return np.asarray(
        [23, 21, 19, 17, 15, 13, 11, 9, 7, 5, 3, 1,
          1,  3,  5,  7,  9, 11, 13, 15, 17, 19, 21, 23],
        dtype=np.float64,
    )


def get_receiver_distances(args) -> np.ndarray:
    if args.receiver_distances_m is not None and len(args.receiver_distances_m) > 0:
        distances = np.asarray(args.receiver_distances_m, dtype=np.float64)
    else:
        distances = default_receiver_distances()

    if distances.shape != (args.expected_receivers,):
        raise ValueError(
            f"Expected {args.expected_receivers} receiver distances, got {distances.shape}. "
            f"Distances: {distances}"
        )

    if np.any(~np.isfinite(distances)) or np.any(distances < 0):
        raise ValueError(f"Receiver distances must be finite and nonnegative: {distances}")

    return distances


# ============================================================
# Noise scaling definitions
# ============================================================

def snr_value_to_noise_over_signal(snr_value: float, definition: str) -> float:
    """
    Return target noise_rms / signal_rms.

    Options:
      noise_over_signal_linear:
          median column already equals noise_rms / signal_rms.
          This matches the user's diagram note: RMS of noise/signal.

      signal_over_noise_linear:
          median column equals signal_rms / noise_rms.

      signal_over_noise_db:
          median column equals 20*log10(signal_rms / noise_rms).

      noise_over_signal_db:
          median column equals 20*log10(noise_rms / signal_rms).
    """
    snr_value = float(snr_value)

    if definition == "noise_over_signal_linear":
        return float(max(snr_value, 0.0))

    if definition == "signal_over_noise_linear":
        return float(1.0 / max(snr_value, 1e-12))

    if definition == "signal_over_noise_db":
        return float(10.0 ** (-snr_value / 20.0))

    if definition == "noise_over_signal_db":
        return float(10.0 ** (snr_value / 20.0))

    raise ValueError(f"Unknown SNR definition: {definition}")


def interpolate_snr_by_receiver(
    receiver_distances_m: np.ndarray,
    snr_distance_m: np.ndarray,
    snr_values: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Interpolate SNR/noise-ratio values for all receivers.
    Distances outside the CSV range are clamped to edge values.
    """
    values = np.interp(
        receiver_distances_m,
        snr_distance_m,
        snr_values,
        left=float(snr_values[0]),
        right=float(snr_values[-1]),
    )

    clamped = np.zeros_like(receiver_distances_m, dtype=bool)
    clamped |= receiver_distances_m < float(snr_distance_m[0])
    clamped |= receiver_distances_m > float(snr_distance_m[-1])

    return values.astype(np.float64), clamped


# ============================================================
# PSD-shaped random-phase noise
# ============================================================

def interpolate_psd_to_rfft_grid(
    rfft_freqs: np.ndarray,
    psd_freq_hz: np.ndarray,
    psd_values: np.ndarray,
    *,
    outside: str,
) -> np.ndarray:
    if outside == "zero":
        psd_interp = np.interp(rfft_freqs, psd_freq_hz, psd_values, left=0.0, right=0.0)
    elif outside == "edge":
        psd_interp = np.interp(
            rfft_freqs,
            psd_freq_hz,
            psd_values,
            left=float(psd_values[0]),
            right=float(psd_values[-1]),
        )
    else:
        raise ValueError("--psd_outside must be 'zero' or 'edge'")

    return np.maximum(psd_interp, 0.0).astype(np.float64)


def generate_unscaled_colored_noise(
    *,
    n_receivers: int,
    n_time: int,
    amplitude_spectrum: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Generate independent colored noise traces for all receivers.

    amplitude_spectrum is A(f)=sqrt(PSD(f)) on the rFFT frequency grid.
    """
    n_freq = n_time // 2 + 1
    if amplitude_spectrum.shape[0] != n_freq:
        raise ValueError(
            f"Amplitude spectrum has length {amplitude_spectrum.shape[0]}, "
            f"expected {n_freq} for n_time={n_time}"
        )

    phase = rng.uniform(0.0, 2.0 * np.pi, size=(n_receivers, n_freq))
    x_freq = amplitude_spectrum[None, :] * np.exp(1j * phase)

    # No DC shift.
    x_freq[:, 0] = 0.0 + 0.0j

    # Nyquist term must be real for even-length irFFT.
    if n_time % 2 == 0:
        signs = rng.choice(np.array([-1.0, 1.0]), size=n_receivers)
        x_freq[:, -1] = amplitude_spectrum[-1] * signs + 0.0j

    noise = np.fft.irfft(x_freq, n=n_time, axis=-1).astype(np.float32)
    noise -= np.mean(noise, axis=-1, keepdims=True)
    return noise.astype(np.float32)


def scale_noise_trace_by_trace(
    signal_rt: np.ndarray,
    unscaled_noise_rt: np.ndarray,
    *,
    receiver_distances_m: np.ndarray,
    receiver_snr_values: np.ndarray,
    receiver_noise_over_signal: np.ndarray,
    eps: float = 1e-12,
) -> Tuple[np.ndarray, List[Dict[str, float]]]:
    """
    Scale each receiver trace so:
        rms(noise_r) / rms(signal_r) = target ratio from SNR(distance_r)
    """
    n_receivers, n_time = signal_rt.shape
    scaled = np.zeros_like(unscaled_noise_rt, dtype=np.float32)
    rows: List[Dict[str, float]] = []

    for r in range(n_receivers):
        sig_rms = rms(signal_rt[r], eps=eps)
        raw_noise_rms = rms(unscaled_noise_rt[r], eps=eps)

        target_ratio = float(receiver_noise_over_signal[r])
        target_noise_rms = sig_rms * target_ratio
        scale = target_noise_rms / max(raw_noise_rms, eps)

        scaled[r] = (unscaled_noise_rt[r] * scale).astype(np.float32)

        actual_noise_rms = rms(scaled[r], eps=eps)
        actual_ratio = actual_noise_rms / max(sig_rms, eps)

        rows.append(
            {
                "receiver_index": int(r),
                "receiver_distance_m": float(receiver_distances_m[r]),
                "snr_value": float(receiver_snr_values[r]),
                "target_noise_over_signal": float(target_ratio),
                "signal_rms": float(sig_rms),
                "unscaled_noise_rms": float(raw_noise_rms),
                "target_noise_rms": float(target_noise_rms),
                "actual_noise_rms": float(actual_noise_rms),
                "actual_noise_over_signal": float(actual_ratio),
                "noise_scale_factor": float(scale),
            }
        )

    return scaled, rows


# ============================================================
# HDF5 shape handling
# ============================================================

def waveform_sample_to_rt(
    sample: np.ndarray,
    *,
    expected_receivers: int,
    expected_time: int,
) -> Tuple[np.ndarray, str]:
    """
    Convert one sample to receiver-time shape (24, 1000).
    Returns the converted array and orientation code.
    """
    arr = np.asarray(sample)
    squeezed = np.squeeze(arr)

    if squeezed.ndim != 2:
        raise ValueError(f"Expected 2D waveform sample after squeeze, got {arr.shape} -> {squeezed.shape}")

    if squeezed.shape == (expected_receivers, expected_time):
        return squeezed.astype(np.float32, copy=False), "R_T"

    if squeezed.shape == (expected_time, expected_receivers):
        return squeezed.T.astype(np.float32, copy=False), "T_R"

    raise ValueError(
        f"Unexpected waveform sample shape {squeezed.shape}. "
        f"Expected ({expected_receivers},{expected_time}) or ({expected_time},{expected_receivers})."
    )


def rt_to_original_orientation(arr_rt: np.ndarray, orientation: str, original_shape: Tuple[int, ...]) -> np.ndarray:
    if orientation == "R_T":
        arr = arr_rt
    elif orientation == "T_R":
        arr = arr_rt.T
    else:
        raise ValueError(f"Unknown orientation: {orientation}")

    if arr.size != int(np.prod(original_shape)):
        raise ValueError(f"Cannot restore shape {original_shape} from array shape {arr.shape}")

    return arr.reshape(original_shape).astype(np.float32)


# ============================================================
# Plotting
# ============================================================

def plot_psd_snr_receiver_geometry(
    output_dir: Path,
    *,
    psd_freq_hz: np.ndarray,
    psd_values: np.ndarray,
    rfft_freqs: np.ndarray,
    psd_interp: np.ndarray,
    snr_distance_m: np.ndarray,
    snr_values: np.ndarray,
    receiver_distances_m: np.ndarray,
    receiver_snr_values: np.ndarray,
    receiver_noise_over_signal: np.ndarray,
    snr_definition: str,
) -> None:
    ensure_dir(output_dir)

    plt.figure(figsize=(8, 5))
    plt.plot(psd_freq_hz, psd_values, marker="o", label="CSV normalized PSD")
    plt.plot(rfft_freqs, psd_interp, label="Interpolated PSD on rFFT grid")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Normalized PSD")
    plt.title("PSD shape used for colored noise")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "noise_psd_shape.png", dpi=220)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(snr_distance_m, snr_values, marker="o", label="CSV median")
    plt.scatter(receiver_distances_m, receiver_snr_values, label="Receiver interpolated values")
    plt.xlabel("Distance from hit location (m)")
    plt.ylabel(f"SNR/noise statistic ({snr_definition})")
    plt.title("SNR/noise statistic vs receiver offset")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "snr_vs_receiver_distance.png", dpi=220)
    plt.close()

    plt.figure(figsize=(9, 5))
    plt.bar(np.arange(len(receiver_distances_m)), receiver_noise_over_signal)
    plt.xlabel("Receiver index")
    plt.ylabel("Target noise RMS / signal RMS")
    plt.title("Target noise ratio by receiver")
    plt.tight_layout()
    plt.savefig(output_dir / "target_noise_ratio_by_receiver.png", dpi=220)
    plt.close()


def plot_example_trace(
    output_dir: Path,
    *,
    split: str,
    file_stem: str,
    sample_index: int,
    receiver_index: int,
    fs: float,
    before_rt: np.ndarray,
    noise_rt: np.ndarray,
    after_rt: np.ndarray,
    scale_info: Dict[str, float],
    freq_plot_max_hz: float,
) -> None:
    ensure_dir(output_dir)

    r = int(receiver_index)
    n_time = before_rt.shape[1]
    t = np.arange(n_time, dtype=np.float64) / float(fs)
    freqs = np.fft.rfftfreq(n_time, d=1.0 / float(fs))
    fmask = freqs <= float(freq_plot_max_hz)

    before_fft = np.abs(np.fft.rfft(before_rt[r], n=n_time))
    noise_fft = np.abs(np.fft.rfft(noise_rt[r], n=n_time))
    after_fft = np.abs(np.fft.rfft(after_rt[r], n=n_time))

    fig, axes = plt.subplots(2, 1, figsize=(11, 8))

    axes[0].plot(t, before_rt[r], label="Before")
    axes[0].plot(t, after_rt[r], label="After noisy", alpha=0.85)
    axes[0].plot(t, noise_rt[r], label="Added noise", alpha=0.75)
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude")
    axes[0].set_title(
        f"{split} | {file_stem} | sample {sample_index} | receiver {r} | "
        f"distance={scale_info['receiver_distance_m']:.1f} m | "
        f"noise/signal={scale_info['actual_noise_over_signal']:.4g}"
    )
    axes[0].legend()

    axes[1].plot(freqs[fmask], before_fft[fmask], label="Before")
    axes[1].plot(freqs[fmask], after_fft[fmask], label="After noisy", alpha=0.85)
    axes[1].plot(freqs[fmask], noise_fft[fmask], label="Added noise", alpha=0.75)
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Amplitude spectrum")
    axes[1].set_title("Frequency-domain comparison")
    axes[1].legend()

    plt.tight_layout()
    out = output_dir / f"{split}_{file_stem}_sample{sample_index:05d}_receiver{r:02d}_time_freq.png"
    plt.savefig(out, dpi=220)
    plt.close(fig)


def plot_example_gather(
    output_dir: Path,
    *,
    split: str,
    file_stem: str,
    sample_index: int,
    fs: float,
    before_rt: np.ndarray,
    noise_rt: np.ndarray,
    after_rt: np.ndarray,
) -> None:
    ensure_dir(output_dir)

    extent = [0.0, before_rt.shape[1] / float(fs), before_rt.shape[0] - 0.5, -0.5]
    vmax = float(np.nanmax(np.abs(before_rt))) + 1e-12
    nmax = float(np.nanmax(np.abs(noise_rt))) + 1e-12
    amax = float(np.nanmax(np.abs(after_rt))) + 1e-12

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    im0 = axes[0].imshow(before_rt, aspect="auto", extent=extent, vmin=-vmax, vmax=vmax)
    axes[0].set_title("Before")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Receiver index")
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(noise_rt, aspect="auto", extent=extent, vmin=-nmax, vmax=nmax)
    axes[1].set_title("Added noise")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Receiver index")
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = axes[2].imshow(after_rt, aspect="auto", extent=extent, vmin=-amax, vmax=amax)
    axes[2].set_title("After noisy")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Receiver index")
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    plt.suptitle(f"{split} | {file_stem} | sample {sample_index}")
    plt.tight_layout()
    out = output_dir / f"{split}_{file_stem}_sample{sample_index:05d}_gather.png"
    plt.savefig(out, dpi=220)
    plt.close(fig)


# ============================================================
# HDF5 processing
# ============================================================

def process_one_file(
    *,
    input_file: Path,
    output_file: Path,
    split: str,
    waveform_dataset: str,
    expected_receivers: int,
    expected_time: int,
    fs: float,
    amplitude_spectrum: np.ndarray,
    receiver_distances_m: np.ndarray,
    receiver_snr_values: np.ndarray,
    receiver_noise_over_signal: np.ndarray,
    rng: np.random.Generator,
    overwrite: bool,
    example_dir: Path,
    example_samples_remaining: int,
    example_receivers: Sequence[int],
    freq_plot_max_hz: float,
    save_float32: bool,
) -> Tuple[List[Dict[str, object]], int]:
    ensure_dir(output_file.parent)

    if output_file.exists():
        if overwrite:
            output_file.unlink()
        else:
            raise FileExistsError(f"Output exists. Use --overwrite to replace: {output_file}")

    shutil.copy2(input_file, output_file)

    rows: List[Dict[str, object]] = []

    with h5py.File(output_file, "r+") as f:
        if waveform_dataset not in f:
            raise KeyError(f"Waveform dataset not found in {output_file}: {waveform_dataset}")

        dset = f[waveform_dataset]
        if dset.ndim != 3:
            raise ValueError(
                f"Expected waveform dataset shape (N,24,1000) or (N,1000,24), got {dset.shape}"
            )

        n_samples = int(dset.shape[0])

        # Metadata group in copied output file.
        if "psd_snr_noise_metadata" in f:
            del f["psd_snr_noise_metadata"]
        meta = f.create_group("psd_snr_noise_metadata")
        meta.attrs["created_by"] = "add_receiver_distance_psd_snr_noise_to_hdf5_with_multiplier.py"
        meta.attrs["created_unix_time"] = time.time()
        meta.attrs["input_file"] = str(input_file)
        meta.attrs["waveform_dataset"] = waveform_dataset
        meta.attrs["receiver_distances_m"] = receiver_distances_m
        meta.attrs["receiver_snr_values"] = receiver_snr_values
        meta.attrs["receiver_noise_over_signal"] = receiver_noise_over_signal
        meta.attrs["fs_hz"] = float(fs)
        meta.attrs["expected_time"] = int(expected_time)
        meta.attrs["expected_receivers"] = int(expected_receivers)

        for sample_index in range(n_samples):
            original = dset[sample_index][()]
            original_shape = tuple(original.shape)

            before_rt, orientation = waveform_sample_to_rt(
                original,
                expected_receivers=expected_receivers,
                expected_time=expected_time,
            )

            unscaled_noise_rt = generate_unscaled_colored_noise(
                n_receivers=expected_receivers,
                n_time=expected_time,
                amplitude_spectrum=amplitude_spectrum,
                rng=rng,
            )

            noise_rt, scale_rows = scale_noise_trace_by_trace(
                before_rt,
                unscaled_noise_rt,
                receiver_distances_m=receiver_distances_m,
                receiver_snr_values=receiver_snr_values,
                receiver_noise_over_signal=receiver_noise_over_signal,
            )

            after_rt = (before_rt + noise_rt).astype(np.float32 if save_float32 else before_rt.dtype)

            dset[sample_index] = rt_to_original_orientation(
                after_rt,
                orientation=orientation,
                original_shape=original_shape,
            )

            # Store compact log rows for each receiver.
            for rinfo in scale_rows:
                rows.append(
                    {
                        "split": split,
                        "file": input_file.name,
                        "sample_index": int(sample_index),
                        **rinfo,
                    }
                )

            if example_samples_remaining > 0:
                file_stem = input_file.stem
                plot_example_gather(
                    example_dir,
                    split=split,
                    file_stem=file_stem,
                    sample_index=sample_index,
                    fs=fs,
                    before_rt=before_rt,
                    noise_rt=noise_rt,
                    after_rt=after_rt,
                )

                by_receiver = {int(r["receiver_index"]): r for r in scale_rows}
                for r in example_receivers:
                    r = int(r)
                    if r < 0 or r >= expected_receivers:
                        continue
                    plot_example_trace(
                        example_dir,
                        split=split,
                        file_stem=file_stem,
                        sample_index=sample_index,
                        receiver_index=r,
                        fs=fs,
                        before_rt=before_rt,
                        noise_rt=noise_rt,
                        after_rt=after_rt,
                        scale_info=by_receiver[r],
                        freq_plot_max_hz=freq_plot_max_hz,
                    )

                example_samples_remaining -= 1

    return rows, example_samples_remaining


def write_rows_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return

    ensure_dir(path.parent)
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


# ============================================================
# Main
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input_root", type=str, default="/projects/genfwiml/models_with_waveforms")
    parser.add_argument("--output_root", type=str, default="/projects/genfwiml/models_with_waveforms_psd_snr_noise_before")
    parser.add_argument("--splits", type=str, nargs="*", default=["training", "validation", "testing"])

    parser.add_argument("--psd_csv", type=str, default="/projects/genfwiml/meysam/psd(before).csv")
    parser.add_argument("--snr_csv", type=str, default="/projects/genfwiml/meysam/snr_stats_by_distance(before).csv")

    parser.add_argument("--waveform_dataset", type=str, default="data_after_utils/waveforms_r30")
    parser.add_argument("--fs", type=float, default=1000.0)
    parser.add_argument("--expected_receivers", type=int, default=24)
    parser.add_argument("--expected_time", type=int, default=1000)

    parser.add_argument(
        "--receiver_distances_m",
        type=float,
        nargs="*",
        default=None,
        help=(
            "Optional explicit receiver distances from the hit location. "
            "Default is 23 21 ... 1 1 ... 21 23 m."
        ),
    )

    parser.add_argument(
        "--snr_definition",
        type=str,
        default="signal_over_noise_linear",
        choices=[
            "noise_over_signal_linear",
            "signal_over_noise_linear",
            "signal_over_noise_db",
            "noise_over_signal_db",
        ],
        help=(
            "How to interpret snr_stats_by_distance median. "
            "Default uses median as SNR = signal_rms/noise_rms, so noise_rms = signal_rms / SNR."
        ),
    )

    parser.add_argument(
        "--psd_outside",
        type=str,
        default="zero",
        choices=["zero", "edge"],
        help="How to define PSD outside the PSD CSV frequency range.",
    )
    parser.add_argument(
        "--noise_multiplier",
        type=float,
        default=1.0,
        help=(
            "Multiplier applied to the receiver-distance target noise_rms/signal_rms ratios. "
            "Use this to create low/medium/high noisy test sets while keeping the exact PSD/SNR method."
        ),
    )

    parser.add_argument("--num_example_samples", type=int, default=4)
    parser.add_argument("--example_receivers", type=int, nargs="*", default=[0, 10, 11, 12, 13, 23])
    parser.add_argument("--freq_plot_max_hz", type=float, default=150.0)

    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max_files_per_split", type=int, default=0, help="0 means all files.")
    parser.add_argument("--save_float32", action="store_true", default=True)
    parser.add_argument("--dry_run", action="store_true")

    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    input_root = Path(args.input_root).resolve()
    output_root = Path(args.output_root).resolve()
    psd_csv = Path(args.psd_csv)
    snr_csv = Path(args.snr_csv)

    if input_root == output_root:
        raise ValueError("input_root and output_root must be different. Refusing to overwrite source data.")

    ensure_dir(output_root)
    diag_dir = output_root / "diagnostics"
    example_dir = diag_dir / "before_after_examples"
    ensure_dir(example_dir)

    rng = np.random.default_rng(args.seed)

    psd_freq_hz, psd_values = load_psd_shape(psd_csv)
    snr_distance_m, snr_values = load_snr_curve(snr_csv)

    receiver_distances_m = get_receiver_distances(args)
    receiver_snr_values, receiver_snr_clamped = interpolate_snr_by_receiver(
        receiver_distances_m,
        snr_distance_m,
        snr_values,
    )
    receiver_noise_over_signal = np.asarray(
        [snr_value_to_noise_over_signal(v, args.snr_definition) for v in receiver_snr_values],
        dtype=np.float64,
    )
    receiver_noise_over_signal = receiver_noise_over_signal * float(args.noise_multiplier)

    rfft_freqs = np.fft.rfftfreq(args.expected_time, d=1.0 / args.fs)
    psd_interp = interpolate_psd_to_rfft_grid(
        rfft_freqs,
        psd_freq_hz,
        psd_values,
        outside=args.psd_outside,
    )
    amplitude_spectrum = np.sqrt(psd_interp).astype(np.float64)

    if not np.any(amplitude_spectrum > 0):
        raise ValueError(
            "Interpolated PSD is all zero. Check PSD frequency range, expected_time, fs, or --psd_outside."
        )

    plot_psd_snr_receiver_geometry(
        diag_dir,
        psd_freq_hz=psd_freq_hz,
        psd_values=psd_values,
        rfft_freqs=rfft_freqs,
        psd_interp=psd_interp,
        snr_distance_m=snr_distance_m,
        snr_values=snr_values,
        receiver_distances_m=receiver_distances_m,
        receiver_snr_values=receiver_snr_values,
        receiver_noise_over_signal=receiver_noise_over_signal,
        snr_definition=args.snr_definition,
    )

    config = vars(args).copy()
    config.update(
        {
            "input_root_resolved": str(input_root),
            "output_root_resolved": str(output_root),
            "receiver_geometry_note": (
                "24 receivers, 12 on each side of hit/source, offsets 1 to 23 m at 2 m spacing."
            ),
            "receiver_distances_m_used": receiver_distances_m.tolist(),
            "receiver_snr_values_used": receiver_snr_values.tolist(),
            "receiver_snr_clamped_to_csv_edge": receiver_snr_clamped.astype(bool).tolist(),
            "noise_multiplier": float(args.noise_multiplier),
            "receiver_noise_over_signal_used": receiver_noise_over_signal.tolist(),
            "psd_frequency_min_hz": float(np.min(psd_freq_hz)),
            "psd_frequency_max_hz": float(np.max(psd_freq_hz)),
            "snr_distance_min_m": float(np.min(snr_distance_m)),
            "snr_distance_max_m": float(np.max(snr_distance_m)),
            "rfft_num_bins": int(len(rfft_freqs)),
            "nonzero_psd_bins": int(np.sum(amplitude_spectrum > 0)),
            "method": (
                "PSD -> sqrt(PSD) amplitude spectrum -> random phase -> irFFT -> "
                "receiver-distance SNR/noise scaling -> add to data_after_utils/waveforms_r30"
            ),
        }
    )
    with open(output_root / "noise_generation_config.json", "w") as f:
        json.dump(config, f, indent=2)

    print("============================================================")
    print("Receiver-distance PSD/SNR colored-noise generation")
    print("============================================================")
    print(f"Input root          : {input_root}")
    print(f"Output root         : {output_root}")
    print(f"Splits              : {args.splits}")
    print(f"Waveform dataset    : {args.waveform_dataset}")
    print(f"PSD CSV             : {psd_csv}")
    print(f"SNR CSV             : {snr_csv}")
    print(f"SNR definition      : {args.snr_definition}")
    print(f"Noise multiplier    : {args.noise_multiplier}")
    if args.snr_definition == "signal_over_noise_linear":
        print("SNR scaling         : noise_rms = signal_rms / median")
    elif args.snr_definition == "signal_over_noise_db":
        print("SNR scaling         : noise_rms = signal_rms / 10^(median_dB/20)")
    elif args.snr_definition == "noise_over_signal_linear":
        print("SNR scaling         : noise_rms = signal_rms * median")
    elif args.snr_definition == "noise_over_signal_db":
        print("SNR scaling         : noise_rms = signal_rms * 10^(median_dB/20)")
    print(f"Expected shape      : (N, {args.expected_receivers}, {args.expected_time})")
    print(f"Receiver distances  : {receiver_distances_m}")
    print(f"Receiver SNR values : {receiver_snr_values}")
    print(f"Noise/signal ratios : {receiver_noise_over_signal}")
    print(f"PSD freq range      : {psd_freq_hz.min():.3f} to {psd_freq_hz.max():.3f} Hz")
    print(f"SNR dist range      : {snr_distance_m.min():.3f} to {snr_distance_m.max():.3f} m")
    print(f"Nonzero PSD bins    : {int(np.sum(amplitude_spectrum > 0))} / {len(amplitude_spectrum)}")
    print("============================================================", flush=True)

    if args.dry_run:
        print("Dry run requested. Diagnostics/config saved; no HDF5 files copied or modified.")
        return

    all_rows: List[Dict[str, object]] = []
    example_samples_remaining = int(args.num_example_samples)

    for split in args.splits:
        split_in = input_root / split
        split_out = output_root / split

        if not split_in.exists():
            raise FileNotFoundError(f"Input split directory not found: {split_in}")

        files = discover_hdf5_files(split_in)
        if args.max_files_per_split and args.max_files_per_split > 0:
            files = files[: args.max_files_per_split]

        print("============================================================")
        print(f"Processing split: {split}")
        print(f"Input dir        : {split_in}")
        print(f"Output dir       : {split_out}")
        print(f"Files            : {len(files)}")
        print("============================================================", flush=True)

        split_rows: List[Dict[str, object]] = []

        for file_index, input_file in enumerate(files, start=1):
            output_file = split_out / input_file.name
            print(f"[{split}] file {file_index}/{len(files)}: {input_file.name}", flush=True)

            rows, example_samples_remaining = process_one_file(
                input_file=input_file,
                output_file=output_file,
                split=split,
                waveform_dataset=args.waveform_dataset,
                expected_receivers=args.expected_receivers,
                expected_time=args.expected_time,
                fs=args.fs,
                amplitude_spectrum=amplitude_spectrum,
                receiver_distances_m=receiver_distances_m,
                receiver_snr_values=receiver_snr_values,
                receiver_noise_over_signal=receiver_noise_over_signal,
                rng=rng,
                overwrite=args.overwrite,
                example_dir=example_dir,
                example_samples_remaining=example_samples_remaining,
                example_receivers=args.example_receivers,
                freq_plot_max_hz=args.freq_plot_max_hz,
                save_float32=args.save_float32,
            )

            split_rows.extend(rows)
            all_rows.extend(rows)
            print(f"  receiver-trace log rows: {len(rows)}", flush=True)

        write_rows_csv(split_out / "noise_application_log.csv", split_rows)

    write_rows_csv(output_root / "noise_application_log_all_splits.csv", all_rows)

    ratios = np.asarray([float(r["actual_noise_over_signal"]) for r in all_rows], dtype=np.float64)
    sig_rms = np.asarray([float(r["signal_rms"]) for r in all_rows], dtype=np.float64)
    noise_rms = np.asarray([float(r["actual_noise_rms"]) for r in all_rows], dtype=np.float64)

    summary = {
        "num_receiver_trace_rows": int(len(all_rows)),
        "output_root": str(output_root),
        "diagnostics_dir": str(diag_dir),
        "example_dir": str(example_dir),
        "actual_noise_over_signal_min": float(np.min(ratios)),
        "actual_noise_over_signal_median": float(np.median(ratios)),
        "actual_noise_over_signal_max": float(np.max(ratios)),
        "signal_rms_median": float(np.median(sig_rms)),
        "noise_rms_median": float(np.median(noise_rms)),
    }
    with open(output_root / "noise_generation_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("============================================================")
    print("DONE")
    print("============================================================")
    print(json.dumps(summary, indent=2))
    print("============================================================", flush=True)


if __name__ == "__main__":
    main()
