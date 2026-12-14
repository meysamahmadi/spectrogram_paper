#!/usr/bin/env python3
"""
Train the Vantassel et al. (2022) CNN architecture
using the same 2025 robustness preprocessing + on-the-fly data augmentation package.

This is the PyTorch version of the VB2025 final/robust synthetic case reported
at about 24% average MAPE in the paper.

Implemented from the paper and the public fwiprepostai GitHub settings:
- Architecture: Vantassel et al. (2022) single time-wavefield CNN, adapted to input 24x500 and output 20x50.
- Target: Vs directly in m/s, no Vs normalization.
- Loss: MAE/L1 in m/s.
- Optimizer: Adam, lr=0.001, Keras-like eps=1e-7.
- LR schedule: Step decay by 0.1 every 10 epochs.
- Epochs: 60 by default.

Robust preprocessing, matching fwiprepostai VantasselAndBhochhibhoya2025.pre_processing_params:
- DC correction: True
- cosine_taper_ms: 20
- order_filter/order_norm/order_fft: 1/2/3, i.e. filter -> norm -> FFT in the repo code
- 5th-order Butterworth bandpass: 20-50 Hz
- norm_x: max_abs with min=0, excluding receiver indices [11, 12] from scale computation
- norm_x_fft: False
- norm_vs: False
- fft_option: time_abs
- fft_size_eq_time: False
- norm_each_time_domain: False

Training augmentations, applied only to train samples before preprocessing:
- horizontal flip with p=0.5: reverse receiver order and flip Vs horizontally
- waveform negation with p=0.5
- time-domain padding/shift with random integer shift in [-50, 50] ms
- optional PSD/SNR colored noise augmentation:
  PSD(f) -> A(f)=sqrt(PSD(f)), random phase, inverse FFT, and receiver-distance
  SNR scaling using the same procedure as the standalone noisy-HDF5 generator.
  This replaces the original white-noise jitter when --psd_snr_noise is used.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import scipy.signal

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed: int = 7, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True)
        except Exception as exc:
            print(f"Warning: deterministic algorithms not fully available: {exc}")
    else:
        torch.backends.cudnn.benchmark = True


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# ============================================================
# Vs cropping/pooling: target is 20 x 50 in m/s
# ============================================================

def get_trunc_y_or_z_index(y_or_z_lim, del_yz, trunc_start_yz, trunc_end_yz):
    curr_yz_index = np.arange(0, y_or_z_lim + del_yz / 2, del_yz)
    condition = (curr_yz_index >= trunc_start_yz) & (curr_yz_index < trunc_end_yz)
    return np.argwhere(condition).flatten()


def truncate_read_files_vs(
    vs,
    y_lim=60,
    del_y=0.25,
    trunc_start_y=5,
    trunc_end_y=55,
    z_lim=25,
    del_z=0.25,
    trunc_start_z=0,
    trunc_end_z=20,
):
    trunc_y_index = get_trunc_y_or_z_index(y_lim, del_y, trunc_start_y, trunc_end_y)
    trunc_z_index = get_trunc_y_or_z_index(z_lim, del_z, trunc_start_z, trunc_end_z)
    return vs[:, :, trunc_y_index][:, trunc_z_index, :]


def pooling_multi(array, kernel_size_2d=(4, 4), method="mean", dtype="float32"):
    assert array.ndim == 3, f"Expected array shape (N,Z,Y), got {array.shape}"
    kz, ky = kernel_size_2d
    n, z, y = array.shape
    if z % kz != 0 or y % ky != 0:
        raise ValueError(f"Array shape {array.shape} is not divisible by {kernel_size_2d}")

    array = array.reshape(n, z // kz, kz, y // ky, ky)
    if method == "mean":
        pooled = np.nanmean(array, axis=(2, 4))
    elif method == "max":
        pooled = np.nanmax(array, axis=(2, 4))
    elif method is None:
        pooled = array
    else:
        raise ValueError("method must be 'mean', 'max', or None")
    return pooled.astype(dtype)


def preprocess_vs(vs_raw: np.ndarray) -> np.ndarray:
    vs = np.asarray(vs_raw)
    if vs.ndim == 2:
        vs = vs[None, ...]

    vs = truncate_read_files_vs(vs)
    vs = pooling_multi(vs, kernel_size_2d=(4, 4), method="mean")[0]

    if vs.shape != (20, 50):
        raise ValueError(f"Expected Vs target shape (20,50), got {vs.shape}")
    return vs.astype(np.float32)


# ============================================================
# Waveform preprocessing, matching fwiprepostai/pre_process_waveform.py
# ============================================================

def sanitize_waveform_shape(waveform, expected_receivers=24, expected_time=500) -> np.ndarray:
    """Return waveform as (24, expected_time), trimming/padding at the end."""
    waveform = np.asarray(waveform)
    waveform = np.squeeze(waveform)

    if waveform.ndim != 2:
        raise ValueError(f"Expected waveform to be 2D after squeeze, got {waveform.shape}")

    if waveform.shape[0] == expected_receivers:
        pass
    elif waveform.shape[1] == expected_receivers:
        waveform = waveform.T
    else:
        raise ValueError(f"Cannot identify receiver dimension in waveform shape {waveform.shape}")

    if waveform.shape[1] > expected_time:
        waveform = waveform[:, :expected_time]
    elif waveform.shape[1] < expected_time:
        pad_width = expected_time - waveform.shape[1]
        waveform = np.pad(waveform, ((0, 0), (0, pad_width)), mode="constant")

    return waveform.astype(np.float32)


def get_dc_corrected(data_np: np.ndarray) -> np.ndarray:
    assert data_np.ndim == 3
    mean = np.mean(data_np, axis=2, keepdims=True)
    return data_np - mean


def cosine_taper(n: int, p: float) -> np.ndarray:
    if p <= 0 or p >= 0.5:
        raise ValueError("Proportion p must be between 0 and 0.5.")
    taper_length = int(p * n)
    taper = 0.5 * (1 - np.cos(np.linspace(0, np.pi, taper_length)))
    window = np.ones(n, dtype=np.float32)
    window[:taper_length] = taper
    window[-taper_length:] = taper[::-1]
    return window


def apply_taper_repo_style(waveforms: np.ndarray, cosine_taper_ms: float) -> np.ndarray:
    # This follows the public fwiprepostai code exactly:
    # window = cosine_taper(T, cosine_taper_ms*2/T)
    if cosine_taper_ms <= 0:
        return waveforms
    t = waveforms.shape[-1]
    window = cosine_taper(t, cosine_taper_ms * 2 / t)
    return (waveforms * window[np.newaxis, np.newaxis, :]).astype(np.float32)


def butter_bandpass_sos(waveforms: np.ndarray, low_hz: float, high_hz: float, fs: float = 1000.0, order: int = 5) -> np.ndarray:
    sos = scipy.signal.butter(N=order, Wn=[low_hz, high_hz], btype="bandpass", fs=fs, output="sos")
    return scipy.signal.sosfiltfilt(sos, waveforms, axis=-1).astype(np.float32)


def max_abs_normalize_waveform(waveform_batch: np.ndarray, exclude_receivers=None, eps=1e-12) -> np.ndarray:
    """
    Normalize each sample by max absolute value. Relative amplitude between traces is preserved.
    Excluded receivers are ignored for computing the scale, but are still scaled.
    waveform_batch shape: (N, 24, T)
    """
    if exclude_receivers is None:
        exclude_receivers = []

    if len(exclude_receivers) > 0:
        include = [i for i in range(waveform_batch.shape[1]) if i not in exclude_receivers]
        ref = waveform_batch[:, include, :]
    else:
        ref = waveform_batch

    scale = np.max(np.abs(ref), axis=(1, 2), keepdims=True)
    return (waveform_batch / (scale + eps)).astype(np.float32)


def rfft_scaled(amplitude: np.ndarray, n: Optional[int] = None) -> np.ndarray:
    """Same rFFT scaling used in fwiprepostai: rfft * 2/min(T,n)."""
    if n is None:
        n = amplitude.shape[-1]
    fft = np.fft.rfft(amplitude, n=n, axis=-1)
    fft *= 2.0 / min(amplitude.shape[-1], n)
    return fft


def make_time_abs_input_from_processed(waveform_batch: np.ndarray, fft_size_eq_time: bool = False) -> np.ndarray:
    """
    Create model input as (N, 2, 24, 500):
      channel 0 = processed time waveform
      channel 1 = absolute rFFT amplitude placed into first frequency bins.
    """
    if waveform_batch.ndim != 3:
        raise ValueError(f"Expected waveform batch shape (N,24,T), got {waveform_batch.shape}")

    t = waveform_batch.shape[-1]
    n_fft = (t * 2 - 1) if fft_size_eq_time else t
    fft_abs = np.abs(rfft_scaled(waveform_batch, n=n_fft)).astype(np.float32)

    out = np.zeros(waveform_batch.shape + (2,), dtype=np.float32)
    out[..., 0] = waveform_batch.astype(np.float32)
    out[..., :fft_abs.shape[-1], 1] = fft_abs

    if out.shape[1:] != (24, 500, 2):
        raise ValueError(f"Expected preprocessed input shape (N,24,500,2), got {out.shape}")

    return np.transpose(out, (0, 3, 1, 2)).astype(np.float32)  # (N,2,24,500)


def robust_preprocess_to_model_input(
    waveform_24xt: np.ndarray,
    *,
    dc_correction: bool = True,
    cosine_taper_ms: float = 20.0,
    filter_low: float = 20.0,
    filter_high: float = 50.0,
    norm_x_excl_receivers: Sequence[int] = (11, 12),
    fft_size_eq_time: bool = False,
) -> np.ndarray:
    """
    Apply the repo-style robust preprocessing chain to one sample and return (2,24,500).
    This uses order_filter/order_norm/order_fft = 1/2/3: DC -> taper -> filter -> norm -> FFT.
    """
    waveform = waveform_24xt[None, :, :].astype(np.float32)

    if dc_correction:
        waveform = get_dc_corrected(waveform)

    waveform = apply_taper_repo_style(waveform, cosine_taper_ms)
    waveform = butter_bandpass_sos(waveform, low_hz=filter_low, high_hz=filter_high, fs=1000.0, order=5)
    waveform = max_abs_normalize_waveform(waveform, exclude_receivers=list(norm_x_excl_receivers))
    x = make_time_abs_input_from_processed(waveform, fft_size_eq_time=fft_size_eq_time)
    return x[0]



# ============================================================
# PSD/SNR colored-noise augmentation
# ============================================================

def rms_np(x: np.ndarray, eps: float = 1e-12) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(x * x) + eps))


def read_csv_columns(csv_path: str, required_cols: Sequence[str]) -> Dict[str, np.ndarray]:
    if not csv_path:
        raise ValueError("CSV path is empty.")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {csv_path}")

        col_map = {name.strip(): name for name in reader.fieldnames}
        missing = [c for c in required_cols if c not in col_map]
        if missing:
            raise ValueError(
                f"{csv_path} missing required columns {missing}. Found columns: {reader.fieldnames}"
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
    valid = np.ones(len(next(iter(arrays.values()))), dtype=bool)
    for arr in arrays.values():
        valid &= np.isfinite(arr)

    arrays = {k: v[valid] for k, v in arrays.items()}
    if len(next(iter(arrays.values()))) == 0:
        raise ValueError(f"No valid numeric rows found in {csv_path}")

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


def load_psd_shape_csv(psd_csv: str) -> Tuple[np.ndarray, np.ndarray]:
    data = read_csv_columns(psd_csv, ["frequency_hz", "median_of_distance_medians"])
    freq_hz, psd = collapse_duplicate_x(data["frequency_hz"], data["median_of_distance_medians"])
    return freq_hz, np.maximum(psd, 0.0)


def load_snr_curve_csv(snr_csv: str) -> Tuple[np.ndarray, np.ndarray]:
    data = read_csv_columns(snr_csv, ["distance_m", "median"])
    return collapse_duplicate_x(data["distance_m"], data["median"])


def default_receiver_distances_m() -> np.ndarray:
    # HDF5 receiver order, with source/hitting location in the middle:
    # 12 receivers on each side; offsets 1, 3, 5, ..., 23 m.
    return np.asarray(
        [23, 21, 19, 17, 15, 13, 11, 9, 7, 5, 3, 1,
          1,  3,  5,  7,  9, 11, 13, 15, 17, 19, 21, 23],
        dtype=np.float64,
    )


def snr_value_to_noise_over_signal(snr_value: float, definition: str) -> float:
    """Return target noise_rms / signal_rms."""
    snr_value = float(snr_value)

    if definition == "noise_over_signal_linear":
        return float(max(snr_value, 0.0))

    if definition == "signal_over_noise_linear":
        return float(1.0 / max(snr_value, 1e-12))

    if definition == "signal_power_over_noise_power_linear":
        return float(1.0 / np.sqrt(max(snr_value, 1e-12)))

    if definition == "signal_over_noise_db":
        return float(10.0 ** (-snr_value / 20.0))

    if definition == "noise_over_signal_db":
        return float(10.0 ** (snr_value / 20.0))

    raise ValueError(f"Unknown SNR definition: {definition}")


def interpolate_psd_to_rfft_grid(
    rfft_freqs: np.ndarray,
    psd_freq_hz: np.ndarray,
    psd_values: np.ndarray,
    *,
    outside: str = "zero",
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


def build_psd_snr_noise_config(
    *,
    psd_csv: str,
    snr_csv: str,
    receiver_distances_m: Sequence[float],
    expected_receivers: int,
    expected_time: int,
    fs: float,
    snr_definition: str,
    psd_outside: str,
    noise_multiplier: float,
) -> Dict[str, object]:
    psd_freq_hz, psd_values = load_psd_shape_csv(psd_csv)
    snr_distance_m, snr_values = load_snr_curve_csv(snr_csv)

    receiver_distances = np.asarray(receiver_distances_m, dtype=np.float64)
    if receiver_distances.size == 0:
        receiver_distances = default_receiver_distances_m()

    if receiver_distances.shape != (expected_receivers,):
        raise ValueError(
            f"Expected {expected_receivers} receiver distances, got {receiver_distances.shape}."
        )

    receiver_snr_values = np.interp(
        receiver_distances,
        snr_distance_m,
        snr_values,
        left=float(snr_values[0]),
        right=float(snr_values[-1]),
    ).astype(np.float64)

    receiver_noise_over_signal = np.asarray(
        [snr_value_to_noise_over_signal(v, snr_definition) for v in receiver_snr_values],
        dtype=np.float64,
    )
    receiver_noise_over_signal *= float(noise_multiplier)

    rfft_freqs = np.fft.rfftfreq(expected_time, d=1.0 / fs)
    psd_interp = interpolate_psd_to_rfft_grid(
        rfft_freqs,
        psd_freq_hz,
        psd_values,
        outside=psd_outside,
    )
    amplitude_spectrum = np.sqrt(psd_interp).astype(np.float64)

    if not np.any(amplitude_spectrum > 0):
        raise ValueError(
            "Interpolated PSD amplitude spectrum is all zero. "
            "Check PSD frequency range, expected_time, fs, or --psd_outside."
        )

    return {
        "enabled": True,
        "psd_csv": psd_csv,
        "snr_csv": snr_csv,
        "fs": float(fs),
        "expected_time": int(expected_time),
        "expected_receivers": int(expected_receivers),
        "snr_definition": str(snr_definition),
        "psd_outside": str(psd_outside),
        "noise_multiplier": float(noise_multiplier),
        "receiver_distances_m": receiver_distances.astype(np.float64),
        "receiver_snr_values": receiver_snr_values.astype(np.float64),
        "receiver_noise_over_signal": receiver_noise_over_signal.astype(np.float64),
        "psd_frequency_min_hz": float(np.min(psd_freq_hz)),
        "psd_frequency_max_hz": float(np.max(psd_freq_hz)),
        "snr_distance_min_m": float(np.min(snr_distance_m)),
        "snr_distance_max_m": float(np.max(snr_distance_m)),
        "amplitude_spectrum": amplitude_spectrum,
        "nonzero_psd_bins": int(np.sum(amplitude_spectrum > 0)),
        "rfft_num_bins": int(len(rfft_freqs)),
    }


def generate_unscaled_colored_noise(
    *,
    n_receivers: int,
    n_time: int,
    amplitude_spectrum: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    n_freq = n_time // 2 + 1
    amplitude_spectrum = np.asarray(amplitude_spectrum, dtype=np.float64)
    if amplitude_spectrum.shape[0] != n_freq:
        raise ValueError(
            f"Amplitude spectrum length {amplitude_spectrum.shape[0]} does not match "
            f"rFFT length {n_freq} for n_time={n_time}."
        )

    phase = rng.uniform(0.0, 2.0 * np.pi, size=(n_receivers, n_freq))
    x_freq = amplitude_spectrum[None, :] * np.exp(1j * phase)
    x_freq[:, 0] = 0.0 + 0.0j

    if n_time % 2 == 0:
        signs = rng.choice(np.array([-1.0, 1.0]), size=n_receivers)
        x_freq[:, -1] = amplitude_spectrum[-1] * signs + 0.0j

    noise = np.fft.irfft(x_freq, n=n_time, axis=-1).astype(np.float32)
    noise -= np.mean(noise, axis=-1, keepdims=True)
    return noise.astype(np.float32)


def add_psd_snr_colored_noise(
    waveform: np.ndarray,
    rng: np.random.Generator,
    noise_config: Dict[str, object],
) -> Tuple[np.ndarray, Dict[str, object]]:
    waveform = waveform.astype(np.float32, copy=True)
    n_receivers, n_time = waveform.shape

    if n_receivers != int(noise_config["expected_receivers"]):
        raise ValueError(f"Expected {noise_config['expected_receivers']} receivers, got {n_receivers}.")
    if n_time != int(noise_config["expected_time"]):
        raise ValueError(f"Expected time length {noise_config['expected_time']}, got {n_time}.")

    unscaled = generate_unscaled_colored_noise(
        n_receivers=n_receivers,
        n_time=n_time,
        amplitude_spectrum=np.asarray(noise_config["amplitude_spectrum"], dtype=np.float64),
        rng=rng,
    )

    ratios = np.asarray(noise_config["receiver_noise_over_signal"], dtype=np.float64)
    scaled = np.zeros_like(unscaled, dtype=np.float32)

    actual_ratios = []
    for r in range(n_receivers):
        sig_rms = rms_np(waveform[r])
        raw_noise_rms = rms_np(unscaled[r])
        target_noise_rms = sig_rms * float(ratios[r])
        scale = target_noise_rms / max(raw_noise_rms, 1e-12)
        scaled[r] = (unscaled[r] * scale).astype(np.float32)
        actual_ratios.append(rms_np(scaled[r]) / max(sig_rms, 1e-12))

    out = waveform + scaled
    info = {
        "target_noise_over_signal_mean": float(np.mean(ratios)),
        "target_noise_over_signal_min": float(np.min(ratios)),
        "target_noise_over_signal_max": float(np.max(ratios)),
        "actual_noise_over_signal_mean": float(np.mean(actual_ratios)),
        "actual_noise_over_signal_min": float(np.min(actual_ratios)),
        "actual_noise_over_signal_max": float(np.max(actual_ratios)),
    }
    return out.astype(np.float32), info


# ============================================================
# Training augmentation, applied before robust preprocessing
# ============================================================

JITTER_STD_VALUES = np.array([0.01, 0.02, 0.03, 0.04, 0.05], dtype=np.float32)
JITTER_STD_PROBS = np.array([0.30, 0.20, 0.20, 0.15, 0.15], dtype=np.float32)
JITTER_STD_PROBS = JITTER_STD_PROBS / JITTER_STD_PROBS.sum()


def shift_waveform_global(waveform: np.ndarray, shift_samples: int) -> np.ndarray:
    """
    Shift all receiver traces by the same number of samples.
    Positive shift: delay signal by padding zeros at the start and trimming the end.
    Negative shift: advance signal by trimming the start and padding zeros at the end.
    """
    if shift_samples == 0:
        return waveform.astype(np.float32, copy=False)

    out = np.zeros_like(waveform, dtype=np.float32)
    t = waveform.shape[-1]

    if shift_samples > 0:
        s = min(shift_samples, t)
        out[:, s:] = waveform[:, : t - s]
    else:
        s = min(-shift_samples, t)
        out[:, : t - s] = waveform[:, s:]

    return out.astype(np.float32)


def add_time_jitter(
    waveform: np.ndarray,
    rng: np.random.Generator,
    values: np.ndarray = JITTER_STD_VALUES,
    probs: np.ndarray = JITTER_STD_PROBS,
) -> np.ndarray:
    """Add per-trace white noise with PMF from Figure 6."""
    amp_ref = float(np.max(np.abs(waveform)))
    if amp_ref <= 0 or not np.isfinite(amp_ref):
        return waveform.astype(np.float32, copy=False)

    out = waveform.astype(np.float32, copy=True)
    n_receivers, n_time = out.shape
    norm_stds = rng.choice(values, size=n_receivers, replace=True, p=probs)
    for i in range(n_receivers):
        sigma = float(norm_stds[i] * amp_ref)
        out[i] += rng.normal(loc=0.0, scale=sigma, size=n_time).astype(np.float32)
    return out.astype(np.float32)


def apply_training_augmentations(
    waveform: np.ndarray,
    vs: np.ndarray,
    rng: np.random.Generator,
    *,
    p_flip: float = 0.5,
    p_negate: float = 0.5,
    max_time_shift_ms: float = 50.0,
    enable_jitter: bool = True,
    psd_snr_noise_config: Optional[Dict[str, object]] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Apply VB2025 training augmentations before preprocessing.

    If psd_snr_noise_config is provided, the old white-noise jitter is replaced
    by PSD-shaped, receiver-distance-scaled colored noise.
    """
    info: Dict[str, object] = {}

    waveform = waveform.astype(np.float32, copy=True)
    vs = vs.astype(np.float32, copy=True)

    do_flip = bool(rng.random() < p_flip)
    if do_flip:
        waveform = waveform[::-1, :].copy()
        vs = vs[:, ::-1].copy()
    info["horizontal_flip"] = do_flip

    do_negate = bool(rng.random() < p_negate)
    if do_negate:
        waveform = -waveform
    info["negate_waveform"] = do_negate

    max_shift_samples = int(round(max_time_shift_ms))  # fs=1000 Hz => 1 sample per ms
    if max_shift_samples > 0:
        shift_samples = int(rng.integers(-max_shift_samples, max_shift_samples + 1))
        waveform = shift_waveform_global(waveform, shift_samples)
    else:
        shift_samples = 0
    info["time_shift_samples"] = shift_samples

    if psd_snr_noise_config is not None:
        waveform, noise_info = add_psd_snr_colored_noise(waveform, rng, psd_snr_noise_config)
        info["time_jitter"] = False
        info["psd_snr_colored_noise"] = True
        info["psd_snr_noise_info"] = noise_info
    elif enable_jitter:
        waveform = add_time_jitter(waveform, rng)
        info["time_jitter"] = True
        info["psd_snr_colored_noise"] = False
    else:
        info["time_jitter"] = False
        info["psd_snr_colored_noise"] = False

    return waveform.astype(np.float32), vs.astype(np.float32), info


# ============================================================
# Model architecture
# ============================================================

class Vantassel2022ArchitectureTorch(nn.Module):
    """Adapted Vantassel et al. (2022) CNN architecture for the current dataset.

    Paper architecture summary:
      input  : 25 x 400 x 1 seismic wavefield
      encoder: Conv2D/MaxPool stack with kernels mostly (1,3), then (3,3)
      decoder: Flatten + one Dense layer
      output : 1 x 24 x 60 seismic image

    This implementation keeps the *same data pipeline* used by the 2025
    pre-processing/augmentation script, but changes only the network architecture.
    The dataset still returns x with shape (N, 2, 24, 500):
      channel 0 = robust-preprocessed time waveform
      channel 1 = FFT-amplitude channel

    The 2022 architecture is time-wavefield based, so the forward pass uses only
    channel 0 and ignores channel 1. The output is adapted to the current target
    shape (20, 50), matching the existing 2025 data/labels.
    """

    def __init__(self):
        super().__init__()

        self.name = "Vantassel2022Architecture_adapted_to_2025_data"
        self.input_shape = (2, 24, 500)
        self.time_input_shape = (1, 24, 500)
        self.output_shape = (20, 50)

        # 2022 paper-style encoder:
        # Conv(1x3) -> Pool(1x3) -> Conv(1x3) -> Pool(1x3) ->
        # Conv(1x3) -> Pool(2x3) -> Conv(3x3) -> Pool(2x2) -> Conv(3x3)
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(1, 3)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 3)),

            nn.Conv2d(32, 32, kernel_size=(1, 3)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 3)),

            nn.Conv2d(32, 64, kernel_size=(1, 3)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 3)),

            nn.Conv2d(64, 128, kernel_size=(3, 3)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2)),

            nn.Conv2d(128, 128, kernel_size=(3, 3)),
            nn.ReLU(),
        )

        # For the current input (24 receivers, 500 samples):
        # (24,500) -> conv/pool stack -> (3,5,128), so flattened width is 1920.
        with torch.no_grad():
            dummy = torch.zeros(1, *self.time_input_shape)
            encoded = self.encoder(dummy)
            flat_features = int(encoded.numel())

        self.flatten = nn.Flatten()
        self.decoder = nn.Linear(flat_features, self.output_shape[0] * self.output_shape[1])

        self.apply(init_keras_he_uniform)

    def forward(self, x):
        assert x.ndim == 4, f"Expected 4D input, got {x.shape}"
        assert x.shape[1:] == self.input_shape, (
            f"Expected input shape (batch,{self.input_shape}), got {x.shape}"
        )

        # 2022 architecture uses a single time-domain wavefield image.
        # Keep the same preprocessing/dataset, but ignore the FFT channel here.
        x_time = x[:, 0:1, :, :]  # (N, 1, 24, 500)

        z = self.encoder(x_time)
        z = self.flatten(z)
        out = self.decoder(z)
        return out.view(-1, self.output_shape[0], self.output_shape[1])


def init_keras_he_uniform(module):
    """Closer to Keras kernel_initializer='he_uniform' + zero bias."""
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.kaiming_uniform_(module.weight, a=0.0, mode="fan_in", nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)


# ============================================================
# Dataset
# ============================================================

def discover_hdf5_files(folder: str) -> List[str]:
    files = sorted(glob.glob(os.path.join(folder, "*.hdf5")))
    if len(files) == 0:
        files = sorted(glob.glob(os.path.join(folder, "*.h5")))
    if len(files) == 0:
        raise FileNotFoundError(f"No .hdf5 or .h5 files found in {folder}")
    return files


def build_sample_index(files: Sequence[str]) -> List[Tuple[str, int]]:
    sample_index = []
    for file_path in files:
        with h5py.File(file_path, "r") as f:
            n_samples = f["data_after_utils"]["waveforms_r30"].shape[0]
        for i in range(n_samples):
            sample_index.append((file_path, i))
    return sample_index


class FWIDataset(Dataset):
    def __init__(
        self,
        files: Sequence[str],
        *,
        expected_time: int = 500,
        training: bool = False,
        augment: bool = False,
        base_seed: int = 7,
        dc_correction: bool = True,
        cosine_taper_ms: float = 20.0,
        filter_low: float = 20.0,
        filter_high: float = 50.0,
        norm_x_excl_receivers: Sequence[int] = (11, 12),
        fft_size_eq_time: bool = False,
        p_flip: float = 0.5,
        p_negate: float = 0.5,
        max_time_shift_ms: float = 50.0,
        enable_jitter: bool = True,
        psd_snr_noise_config: Optional[Dict[str, object]] = None,
    ):
        self.files = list(files)
        self.sample_index = build_sample_index(files)
        self.expected_time = expected_time
        self.training = bool(training)
        self.augment = bool(augment)
        self.base_seed = int(base_seed)

        self.dc_correction = dc_correction
        self.cosine_taper_ms = cosine_taper_ms
        self.filter_low = filter_low
        self.filter_high = filter_high
        self.norm_x_excl_receivers = tuple(norm_x_excl_receivers)
        self.fft_size_eq_time = fft_size_eq_time

        self.p_flip = p_flip
        self.p_negate = p_negate
        self.max_time_shift_ms = max_time_shift_ms
        self.enable_jitter = enable_jitter
        self.psd_snr_noise_config = psd_snr_noise_config

        self._h5_handles = {}
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.sample_index)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_h5_handles"] = {}
        return state

    def _get_h5(self, file_path):
        handle = self._h5_handles.get(file_path)
        if handle is None:
            handle = h5py.File(file_path, "r")
            self._h5_handles[file_path] = handle
        return handle

    def close(self):
        for handle in self._h5_handles.values():
            try:
                handle.close()
            except Exception:
                pass
        self._h5_handles = {}

    def __del__(self):
        self.close()

    def _rng_for_idx(self, idx: int) -> np.random.Generator:
        # Deterministic per index per epoch, independent of DataLoader worker order.
        # Uses large primes to avoid obvious seed collisions.
        seed = (self.base_seed + 1000003 * self.epoch + 9176 * idx) % (2**32 - 1)
        return np.random.default_rng(seed)

    def __getitem__(self, idx):
        file_path, local_idx = self.sample_index[idx]
        f = self._get_h5(file_path)

        waveform_raw = f["data_after_utils"]["waveforms_r30"][local_idx]
        vs_raw = f["data_after_utils"]["vs"][local_idx]

        waveform = sanitize_waveform_shape(
            waveform_raw,
            expected_receivers=24,
            expected_time=self.expected_time,
        )
        if self.expected_time != 500:
            raise ValueError("This architecture expects expected_time=500.")

        y_np = preprocess_vs(vs_raw)  # Vs in m/s; no normalization.

        if self.training and self.augment:
            # Use the worker-local NumPy RNG seeded by seed_worker(). This is important
            # with persistent_workers=True: a dataset attribute like self.epoch does not
            # reliably update inside already-spawned workers, but the worker-local RNG
            # state advances continuously across batches and epochs.
            rng_seed = int(np.random.randint(0, 2**32 - 1))
            rng = np.random.default_rng(rng_seed)
            waveform, y_np, _ = apply_training_augmentations(
                waveform,
                y_np,
                rng,
                p_flip=self.p_flip,
                p_negate=self.p_negate,
                max_time_shift_ms=self.max_time_shift_ms,
                enable_jitter=self.enable_jitter,
                psd_snr_noise_config=self.psd_snr_noise_config,
            )

        x_np = robust_preprocess_to_model_input(
            waveform,
            dc_correction=self.dc_correction,
            cosine_taper_ms=self.cosine_taper_ms,
            filter_low=self.filter_low,
            filter_high=self.filter_high,
            norm_x_excl_receivers=self.norm_x_excl_receivers,
            fft_size_eq_time=self.fft_size_eq_time,
        )

        return torch.from_numpy(x_np).float(), torch.from_numpy(y_np).float()


# ============================================================
# Metrics, training, evaluation, plotting
# ============================================================

def regression_metrics_np(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    err = y_pred - y_true
    abs_err = np.abs(err)

    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mape = float(np.mean(abs_err / np.maximum(np.abs(y_true), 1e-12)) * 100.0)
    bias = float(np.mean(err))
    median_ae = float(np.median(abs_err))

    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / (ss_tot + 1e-12))

    if np.std(y_true.reshape(-1)) > 0 and np.std(y_pred.reshape(-1)) > 0:
        pearson_r = float(np.corrcoef(y_true.reshape(-1), y_pred.reshape(-1))[0, 1])
    else:
        pearson_r = None

    return {
        "mae_mps": mae,
        "rmse_mps": rmse,
        "mape_percent": mape,
        "bias_mps_pred_minus_true": bias,
        "median_absolute_error_mps": median_ae,
        "r2": r2,
        "pearson_r": pearson_r,
    }


def depthwise_metrics_np(y_true, y_pred):
    err = y_pred - y_true
    abs_err = np.abs(err)
    depth_mae = np.mean(abs_err, axis=(0, 2))
    depth_mape = np.mean(abs_err / np.maximum(np.abs(y_true), 1e-12), axis=(0, 2)) * 100.0
    depth_bias = np.mean(err, axis=(0, 2))
    return depth_mae, depth_mape, depth_bias


def get_lr(optimizer):
    return optimizer.param_groups[0]["lr"]


def train_one_epoch(model, loader, optimizer, criterion, device, epoch, print_every=100, use_amp=False):
    model.train()
    total_loss = 0.0
    total_samples = 0
    t0 = time.time()
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    for batch_idx, (x, y) in enumerate(loader, start=1):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            pred = model(x)
            loss = criterion(pred, y)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        bs = x.shape[0]
        total_loss += float(loss.item()) * bs
        total_samples += bs

        if print_every > 0 and (batch_idx % print_every == 0 or batch_idx == len(loader)):
            elapsed = time.time() - t0
            print(
                f"  epoch {epoch:03d} | train batch {batch_idx:05d}/{len(loader):05d} | "
                f"MAE_loss={total_loss / total_samples:.6e} m/s | "
                f"samples/s={total_samples / max(elapsed, 1e-12):.1f}",
                flush=True,
            )

    return {"loss": total_loss / total_samples, "mae_mps": total_loss / total_samples}


@torch.no_grad()
def evaluate(model, loader, criterion, device, label="val", print_every=0, collect=False):
    model.eval()
    total_loss = 0.0
    total_samples = 0
    y_true_all = []
    y_pred_all = []
    t0 = time.time()

    for batch_idx, (x, y) in enumerate(loader, start=1):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        pred = model(x)
        loss = criterion(pred, y)

        bs = x.shape[0]
        total_loss += float(loss.item()) * bs
        total_samples += bs

        if collect:
            y_true_all.append(y.cpu().numpy())
            y_pred_all.append(pred.cpu().numpy())

        if print_every > 0 and (batch_idx % print_every == 0 or batch_idx == len(loader)):
            elapsed = time.time() - t0
            print(
                f"  {label} batch {batch_idx:05d}/{len(loader):05d} | "
                f"MAE_loss={total_loss / total_samples:.6e} m/s | "
                f"samples/s={total_samples / max(elapsed, 1e-12):.1f}",
                flush=True,
            )

    result = {"loss": total_loss / total_samples, "mae_mps": total_loss / total_samples}
    if collect:
        result["y_true"] = np.concatenate(y_true_all, axis=0)
        result["y_pred"] = np.concatenate(y_pred_all, axis=0)
    return result


def plot_history(history_path, output_dir):
    if not os.path.exists(history_path):
        return
    data = np.genfromtxt(history_path, delimiter=",", names=True)
    if data.size == 0:
        return
    epochs = np.atleast_1d(data["epoch"])

    plt.figure(figsize=(7, 5))
    plt.plot(epochs, np.atleast_1d(data["train_mae_mps"]), label="train MAE")
    plt.plot(epochs, np.atleast_1d(data["val_mae_mps"]), label="val MAE")
    plt.xlabel("Epoch")
    plt.ylabel("MAE (m/s)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "training_validation_mae_mps.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.plot(epochs, np.atleast_1d(data["lr"]), label="learning rate")
    plt.xlabel("Epoch")
    plt.ylabel("Learning rate")
    plt.yscale("log")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "learning_rate.png"), dpi=200)
    plt.close()


def plot_test_predictions(y_true, y_pred, output_dir, max_examples=12):
    os.makedirs(output_dir, exist_ok=True)
    n = min(max_examples, y_true.shape[0])
    for i in range(n):
        err = y_pred[i] - y_true[i]
        vmin = float(min(np.nanmin(y_true[i]), np.nanmin(y_pred[i])))
        vmax = float(max(np.nanmax(y_true[i]), np.nanmax(y_pred[i])))
        emax = float(np.nanmax(np.abs(err))) + 1e-12

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        im0 = axes[0].imshow(y_true[i], aspect="auto", origin="upper", vmin=vmin, vmax=vmax)
        axes[0].set_title("True Vs (m/s)")
        plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

        im1 = axes[1].imshow(y_pred[i], aspect="auto", origin="upper", vmin=vmin, vmax=vmax)
        axes[1].set_title("Predicted Vs (m/s)")
        plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

        im2 = axes[2].imshow(err, aspect="auto", origin="upper", vmin=-emax, vmax=emax)
        axes[2].set_title("Pred - True (m/s)")
        plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

        for ax in axes:
            ax.set_xlabel("Horizontal cell")
            ax.set_ylabel("Depth row")

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"test_prediction_{i:03d}.png"), dpi=200)
        plt.close(fig)


def plot_depthwise_metrics(depth_mae, depth_mape, depth_bias, output_dir):
    rows = np.arange(len(depth_mae))
    with open(os.path.join(output_dir, "test_depthwise_metrics.csv"), "w") as f:
        f.write("depth_row,mae_mps,mape_percent,bias_mps_pred_minus_true\n")
        for i, (mae_i, mape_i, bias_i) in enumerate(zip(depth_mae, depth_mape, depth_bias)):
            f.write(f"{i},{float(mae_i)},{float(mape_i)},{float(bias_i)}\n")

    plt.figure(figsize=(7, 5))
    plt.plot(rows, depth_mae, marker="o", label="MAE")
    plt.xlabel("Depth row")
    plt.ylabel("MAE (m/s)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "test_depthwise_mae_mps.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.plot(rows, depth_mape, marker="o", label="MAPE")
    plt.xlabel("Depth row")
    plt.ylabel("MAPE (%)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "test_depthwise_mape_percent.png"), dpi=200)
    plt.close()


# ============================================================
# Optional real-field inference
# ============================================================

def standardize_real_waveform_array(array, expected_receivers=24, expected_time=500):
    arr = np.asarray(array)
    arr = np.squeeze(arr)

    if arr.ndim == 2:
        samples = [sanitize_waveform_shape(arr, expected_receivers, expected_time)]
    elif arr.ndim == 3:
        samples = []
        if arr.shape[1] == expected_receivers or arr.shape[2] == expected_receivers:
            for i in range(arr.shape[0]):
                samples.append(sanitize_waveform_shape(arr[i], expected_receivers, expected_time))
        elif arr.shape[0] == expected_receivers:
            for i in range(arr.shape[2]):
                samples.append(sanitize_waveform_shape(arr[:, :, i], expected_receivers, expected_time))
        else:
            raise ValueError(
                f"Cannot interpret real-field array shape {arr.shape}. Expected (24,T), (N,24,T), or (N,T,24)."
            )
    else:
        raise ValueError(f"Real-field array must be 2D or 3D after squeeze, got {arr.shape}")

    return np.stack(samples, axis=0).astype(np.float32)


@torch.no_grad()
def predict_real_field_file(
    model,
    npy_path: str,
    device,
    output_dir: str,
    label: str,
    expected_time: int,
    batch_size: int,
    preprocess_kwargs: dict,
    max_plots: int = 20,
):
    if not npy_path or not os.path.exists(npy_path):
        print(f"Real-field file not found or not provided, skipping: {npy_path}")
        return {"label": label, "path": npy_path, "status": "missing"}

    os.makedirs(output_dir, exist_ok=True)
    raw = np.load(npy_path, allow_pickle=False)
    waveforms = standardize_real_waveform_array(raw, expected_receivers=24, expected_time=expected_time)

    xs = []
    for i in range(waveforms.shape[0]):
        xs.append(robust_preprocess_to_model_input(waveforms[i], **preprocess_kwargs))
    x_np = np.stack(xs, axis=0).astype(np.float32)

    model.eval()
    preds = []
    for start in range(0, x_np.shape[0], batch_size):
        xb = torch.from_numpy(x_np[start:start + batch_size]).float().to(device)
        preds.append(model(xb).cpu().numpy())
    preds = np.concatenate(preds, axis=0).astype(np.float32)

    np.save(os.path.join(output_dir, f"{label}_predictions_mps.npy"), preds)

    n_plot = min(max_plots, preds.shape[0])
    for i in range(n_plot):
        plt.figure(figsize=(7, 4))
        im = plt.imshow(preds[i], aspect="auto", origin="upper")
        plt.title(f"{label} predicted Vs, sample {i} (m/s)")
        plt.xlabel("Horizontal cell")
        plt.ylabel("Depth row")
        plt.colorbar(im, fraction=0.046, pad=0.04)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{label}_prediction_{i:03d}.png"), dpi=200)
        plt.close()

    if preds.shape[0] > 1:
        mean_pred = np.mean(preds, axis=0)
        plt.figure(figsize=(7, 4))
        im = plt.imshow(mean_pred, aspect="auto", origin="upper")
        plt.title(f"{label} mean predicted Vs (m/s)")
        plt.xlabel("Horizontal cell")
        plt.ylabel("Depth row")
        plt.colorbar(im, fraction=0.046, pad=0.04)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{label}_prediction_mean.png"), dpi=200)
        plt.close()

    return {
        "label": label,
        "path": npy_path,
        "status": "completed",
        "input_shape_original": list(raw.shape),
        "waveform_shape_standardized": list(waveforms.shape),
        "model_input_shape": list(x_np.shape),
        "prediction_shape": list(preds.shape),
        "prediction_min_mps": float(np.min(preds)),
        "prediction_max_mps": float(np.max(preds)),
        "prediction_mean_mps": float(np.mean(preds)),
        "prediction_std_mps": float(np.std(preds)),
    }


# ============================================================
# Main
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--train_dir", type=str, default="/projects/genfwiml/models_with_waveforms/training")
    parser.add_argument("--val_dir", type=str, default="/projects/genfwiml/models_with_waveforms/validation")
    parser.add_argument("--test_dir", type=str, default="/projects/genfwiml/models_with_waveforms/testing")
    parser.add_argument("--output_dir", type=str, default="./vantassel_paper24_preaug_output")

    parser.add_argument("--real_field_raw", type=str, default="")
    parser.add_argument("--real_field_lisousi", type=str, default="")
    parser.add_argument("--max_real_field_plots", type=int, default=20)

    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--adam_eps", type=float, default=1e-7, help="Keras Adam default epsilon is 1e-7.")
    parser.add_argument("--lr_step_epochs", type=int, default=10)
    parser.add_argument("--lr_gamma", type=float, default=0.1)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--prefetch_factor", type=int, default=2)
    parser.add_argument("--print_every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--expected_time", type=int, default=500)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--max_test_plots", type=int, default=12)
    parser.add_argument("--save_all_test_predictions", action="store_true")

    # Robust preprocessing parameters from fwiprepostai
    parser.add_argument("--dc_correction", action="store_true", default=True)
    parser.add_argument("--no_dc_correction", action="store_true")
    parser.add_argument("--cosine_taper_ms", type=float, default=20.0)
    parser.add_argument("--filter_low", type=float, default=20.0)
    parser.add_argument("--filter_high", type=float, default=50.0)
    parser.add_argument("--norm_x_excl_receivers", type=int, nargs="*", default=[11, 12])
    parser.add_argument("--fft_size_eq_time", action="store_true", help="Default False, matching fwiprepostai.")

    # Augmentation parameters from the paper
    parser.add_argument("--augment", action="store_true", default=True)
    parser.add_argument("--no_augment", action="store_true")
    parser.add_argument("--p_flip", type=float, default=0.5)
    parser.add_argument("--p_negate", type=float, default=0.5)
    parser.add_argument("--max_time_shift_ms", type=float, default=50.0)
    parser.add_argument("--no_jitter", action="store_true")

    # PSD/SNR colored-noise augmentation. When enabled, this replaces the original
    # white-noise jitter augmentation, but keeps flip/negate/time-shift unchanged.
    parser.add_argument("--psd_snr_noise", action="store_true")
    parser.add_argument("--psd_csv", type=str, default="/projects/genfwiml/meysam/global_representative_psd_comparison.csv")
    parser.add_argument("--snr_csv", type=str, default="/projects/genfwiml/meysam/snr_stats_by_distance.csv")
    parser.add_argument("--receiver_distances_m", type=float, nargs="*", default=[])
    parser.add_argument(
        "--snr_definition",
        type=str,
        default="signal_over_noise_linear",
        choices=[
            "noise_over_signal_linear",
            "signal_over_noise_linear",
            "signal_power_over_noise_power_linear",
            "signal_over_noise_db",
            "noise_over_signal_db",
        ],
    )
    parser.add_argument("--psd_outside", type=str, default="zero", choices=["zero", "edge"])
    parser.add_argument("--noise_multiplier", type=float, default=1.0)

    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed, deterministic=args.deterministic)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    augment = bool(args.augment and not args.no_augment)
    dc_correction = False if args.no_dc_correction else True
    fft_size_eq_time = bool(args.fft_size_eq_time)  # default False
    enable_jitter = not args.no_jitter
    use_psd_snr_noise = bool(args.psd_snr_noise)
    if use_psd_snr_noise:
        # PSD/SNR colored noise replaces the original white-noise jitter.
        enable_jitter = False

    psd_snr_noise_config = None
    if use_psd_snr_noise:
        receiver_distances = args.receiver_distances_m if len(args.receiver_distances_m) > 0 else default_receiver_distances_m()
        psd_snr_noise_config = build_psd_snr_noise_config(
            psd_csv=args.psd_csv,
            snr_csv=args.snr_csv,
            receiver_distances_m=receiver_distances,
            expected_receivers=24,
            expected_time=args.expected_time,
            fs=1000.0,
            snr_definition=args.snr_definition,
            psd_outside=args.psd_outside,
            noise_multiplier=args.noise_multiplier,
        )

    preprocess_kwargs = {
        "dc_correction": dc_correction,
        "cosine_taper_ms": args.cosine_taper_ms,
        "filter_low": args.filter_low,
        "filter_high": args.filter_high,
        "norm_x_excl_receivers": args.norm_x_excl_receivers,
        "fft_size_eq_time": fft_size_eq_time,
    }

    preprocess_config = {
        "source": "fwiprepostai VantasselAndBhochhibhoya2025.pre_processing_params",
        "norm_x": {"norm": True, "max": "max_abs", "min": 0},
        "norm_x_fft": {"norm": False},
        "norm_vs": {"norm": False},
        "fft_option": "time_abs",
        "dc_correction": dc_correction,
        "cosine_taper_ms": args.cosine_taper_ms,
        "order_filter": 1,
        "order_norm": 2,
        "order_fft": 3,
        "filter_wn": [args.filter_low, args.filter_high],
        "norm_x_excl_receivers": args.norm_x_excl_receivers,
        "fft_size_eq_time": fft_size_eq_time,
        "norm_each_time_domain": False,
        "target_units": "m/s",
    }

    augment_config = {
        "enabled_train_only": augment,
        "horizontal_flip_probability": args.p_flip,
        "negate_waveform_probability": args.p_negate,
        "time_domain_padding_shift_range_ms": [-args.max_time_shift_ms, args.max_time_shift_ms],
        "original_white_jitter_enabled": enable_jitter,
        "psd_snr_colored_noise_enabled": use_psd_snr_noise,
    }
    if use_psd_snr_noise:
        augment_config["psd_snr_noise"] = {
            "psd_csv": args.psd_csv,
            "snr_csv": args.snr_csv,
            "snr_definition": args.snr_definition,
            "psd_outside": args.psd_outside,
            "noise_multiplier": args.noise_multiplier,
            "receiver_distances_m": np.asarray(psd_snr_noise_config["receiver_distances_m"]).tolist(),
            "receiver_snr_values": np.asarray(psd_snr_noise_config["receiver_snr_values"]).tolist(),
            "receiver_noise_over_signal": np.asarray(psd_snr_noise_config["receiver_noise_over_signal"]).tolist(),
            "psd_frequency_min_hz": psd_snr_noise_config["psd_frequency_min_hz"],
            "psd_frequency_max_hz": psd_snr_noise_config["psd_frequency_max_hz"],
            "snr_distance_min_m": psd_snr_noise_config["snr_distance_min_m"],
            "snr_distance_max_m": psd_snr_noise_config["snr_distance_max_m"],
            "nonzero_psd_bins": psd_snr_noise_config["nonzero_psd_bins"],
            "rfft_num_bins": psd_snr_noise_config["rfft_num_bins"],
            "applied_stage": "training only, on the fly, after flip/negate/time-shift and before robust preprocessing",
        }
    else:
        augment_config["time_domain_jitter_normalized_std_values"] = JITTER_STD_VALUES.tolist()
        augment_config["time_domain_jitter_probabilities"] = JITTER_STD_PROBS.tolist()

    print("============================================================")
    print("VANTASSEL ET AL. 2022 ARCHITECTURE - SAME 2025 PREAUG DATA")
    print("Robust preprocessing + data augmentation; architecture changed to Vantassel et al. 2022 CNN")
    print("============================================================")
    print(f"Device      : {device}")
    print(f"Train dir   : {args.train_dir}")
    print(f"Val dir     : {args.val_dir}")
    print(f"Test dir    : {args.test_dir}")
    print(f"Output dir  : {args.output_dir}")
    print(f"Preprocess  : {json.dumps(preprocess_config, indent=2)}")
    print(f"Augment     : {json.dumps(augment_config, indent=2)}")
    print("============================================================", flush=True)

    train_files = discover_hdf5_files(args.train_dir)
    val_files = discover_hdf5_files(args.val_dir)
    test_files = discover_hdf5_files(args.test_dir)

    train_dataset = FWIDataset(
        train_files,
        expected_time=args.expected_time,
        training=True,
        augment=augment,
        base_seed=args.seed,
        **preprocess_kwargs,
        p_flip=args.p_flip,
        p_negate=args.p_negate,
        max_time_shift_ms=args.max_time_shift_ms,
        enable_jitter=enable_jitter,
        psd_snr_noise_config=psd_snr_noise_config,
    )
    val_dataset = FWIDataset(
        val_files,
        expected_time=args.expected_time,
        training=False,
        augment=False,
        base_seed=args.seed,
        **preprocess_kwargs,
    )
    test_dataset = FWIDataset(
        test_files,
        expected_time=args.expected_time,
        training=False,
        augment=False,
        base_seed=args.seed,
        **preprocess_kwargs,
    )

    print(f"Train files   : {len(train_files)}")
    print(f"Val files     : {len(val_files)}")
    print(f"Test files    : {len(test_files)}")
    print(f"Train samples : {len(train_dataset)}")
    print(f"Val samples   : {len(val_dataset)}")
    print(f"Test samples  : {len(test_dataset)}")

    generator = torch.Generator()
    generator.manual_seed(args.seed)

    loader_common = {
        "num_workers": args.num_workers,
        "pin_memory": torch.cuda.is_available(),
        "drop_last": False,
        "worker_init_fn": seed_worker,
    }
    if args.num_workers > 0:
        loader_common.update({"persistent_workers": True, "prefetch_factor": args.prefetch_factor})

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        **loader_common,
    )
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, **loader_common)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, **loader_common)

    model = Vantassel2022ArchitectureTorch().to(device)

    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        eps=args.adam_eps,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=args.lr_step_epochs,
        gamma=args.lr_gamma,
    )

    config = vars(args).copy()
    config.update(
        {
            "device": str(device),
            "train_files": train_files,
            "val_files": val_files,
            "test_files": test_files,
            "preprocess_config": preprocess_config,
            "augment_config": augment_config,
            "criterion": "L1Loss/MAE in m/s",
            "optimizer": "Adam",
            "architecture": "Vantassel et al. 2022 single time-wavefield CNN adapted to current 20x50 target",
        }
    )
    with open(output_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    history_path = output_dir / "history.csv"
    with open(history_path, "w") as f:
        f.write("epoch,train_mae_mps,val_mae_mps,lr\n")

    best_val = math.inf
    best_epoch = -1

    for epoch in range(1, args.epochs + 1):
        train_dataset.set_epoch(epoch)
        t0 = time.time()
        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            epoch=epoch,
            print_every=args.print_every,
            use_amp=args.amp and torch.cuda.is_available(),
        )
        val_metrics = evaluate(
            model,
            val_loader,
            criterion,
            device,
            label="val",
            print_every=max(args.print_every, 0),
            collect=False,
        )

        current_lr = get_lr(optimizer)
        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train_MAE={train_metrics['mae_mps']:.6e} m/s | "
            f"val_MAE={val_metrics['mae_mps']:.6e} m/s | "
            f"lr={current_lr:.3e} | "
            f"epoch_time={time.time() - t0:.1f}s",
            flush=True,
        )

        with open(history_path, "a") as f:
            f.write(f"{epoch},{train_metrics['mae_mps']},{val_metrics['mae_mps']},{current_lr}\n")

        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "config": config,
        }
        torch.save(state, output_dir / "last_model.pt")

        if val_metrics["mae_mps"] < best_val:
            best_val = val_metrics["mae_mps"]
            best_epoch = epoch
            torch.save(state, output_dir / "best_model.pt")
            print(f"  New best model saved at epoch {epoch} | best_val_MAE={best_val:.6e} m/s")

        scheduler.step()

    print("============================================================")
    print("Loading best model for final test evaluation")
    print("============================================================")
    checkpoint = torch.load(output_dir / "best_model.pt", map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_eval = evaluate(
        model,
        test_loader,
        criterion,
        device,
        label="test",
        print_every=max(args.print_every, 0),
        collect=True,
    )
    y_true = test_eval.pop("y_true")
    y_pred = test_eval.pop("y_pred")

    test_metrics = regression_metrics_np(y_true, y_pred)
    depth_mae, depth_mape, depth_bias = depthwise_metrics_np(y_true, y_pred)
    test_metrics.update(
        {
            "loss_mae_mps": float(test_eval["loss"]),
            "num_test_samples": int(y_true.shape[0]),
            "best_epoch": int(best_epoch),
            "best_val_mae_mps": float(best_val),
        }
    )

    print("============================================================")
    print("TEST RESULTS")
    print("============================================================")
    print(f"Best epoch          : {best_epoch}")
    print(f"Best val MAE        : {best_val:.6e} m/s")
    print(f"Test MAE            : {test_metrics['mae_mps']:.6e} m/s")
    print(f"Test RMSE           : {test_metrics['rmse_mps']:.6e} m/s")
    print(f"Test MAPE           : {test_metrics['mape_percent']:.3f} %")
    print(f"Test median AE      : {test_metrics['median_absolute_error_mps']:.6e} m/s")
    print(f"Test bias pred-true : {test_metrics['bias_mps_pred_minus_true']:.6e} m/s")
    print(f"Test R2             : {test_metrics['r2']:.6e}")
    print("============================================================")

    with open(output_dir / "test_metrics.json", "w") as f:
        json.dump(test_metrics, f, indent=2)

    plot_depthwise_metrics(depth_mae, depth_mape, depth_bias, str(output_dir))
    plot_history(str(history_path), str(output_dir))
    plot_test_predictions(
        y_true,
        y_pred,
        output_dir=str(output_dir / "test_prediction_plots"),
        max_examples=args.max_test_plots,
    )

    np.savez_compressed(
        output_dir / "test_predictions_preview.npz",
        y_true=y_true[: min(256, y_true.shape[0])].astype(np.float32),
        y_pred=y_pred[: min(256, y_pred.shape[0])].astype(np.float32),
    )
    if args.save_all_test_predictions:
        np.savez_compressed(
            output_dir / "test_predictions_all.npz",
            y_true=y_true.astype(np.float32),
            y_pred=y_pred.astype(np.float32),
        )

    real_reports = []
    if args.real_field_raw or args.real_field_lisousi:
        real_dir = output_dir / "real_field_predictions"
        real_reports.append(
            predict_real_field_file(
                model,
                args.real_field_raw,
                device,
                str(real_dir),
                "drillfield_June28_raw",
                expected_time=args.expected_time,
                batch_size=args.batch_size,
                preprocess_kwargs=preprocess_kwargs,
                max_plots=args.max_real_field_plots,
            )
        )
        real_reports.append(
            predict_real_field_file(
                model,
                args.real_field_lisousi,
                device,
                str(real_dir),
                "drillfield_June28_lisousi",
                expected_time=args.expected_time,
                batch_size=args.batch_size,
                preprocess_kwargs=preprocess_kwargs,
                max_plots=args.max_real_field_plots,
            )
        )
        with open(real_dir / "real_field_prediction_report.json", "w") as f:
            json.dump(real_reports, f, indent=2)

    print(f"Outputs saved in: {output_dir}")


if __name__ == "__main__":
    main()
