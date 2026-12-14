#!/usr/bin/env python3
"""
Train the Vantassel & Bhochhibhoya (2025) proposed time+frequency CNN
with the robustness preprocessing + on-the-fly data augmentation package,
and a true 2D-CNN spectrogram branch with a Section-4 fixed-overlap
learnable STFT (Leiber et al. 2022). This version keeps branch gates
but disables auxiliary heads and branch dropout by default.

This starts from the PyTorch VB2025 robust/pre-augmentation setup and adds
a spectrogram branch. Because the spectrogram branch is not part of the paper,
this is an experimental extension, not an exact paper reproduction.

Implemented from the paper and the public fwiprepostai GitHub settings:
- Architecture: proposed time + frequency branch CNN plus an STFT spectrogram branch.
- Target: Vs directly in m/s, no Vs normalization.
- Training loss: differentiable 1 - mean image SSIM (minimized).
- Monitoring: per-image SSIM and MAE in m/s (same SSIM definition).
- Best checkpoint: maximum validation SSIM.
- Optimizer: Adam, CNN lr from --lr, theta lr=0.001, eps=1e-7.
- LR schedule: StepLR controlled by --lr_step_epochs and --lr_gamma.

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
import torch.nn.functional as F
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


def robust_preprocess_waveform_only(
    waveform_24xt: np.ndarray,
    *,
    dc_correction: bool = True,
    cosine_taper_ms: float = 20.0,
    filter_low: float = 20.0,
    filter_high: float = 50.0,
    norm_x_excl_receivers: Sequence[int] = (11, 12),
) -> np.ndarray:
    """Return the robust-preprocessed time waveform as (24,500).

    This is the same preprocessing used before forming the original time/FFT input.
    We expose it so the spectrogram is computed from the exact same processed waveform,
    without running the preprocessing chain twice.
    """
    waveform = waveform_24xt[None, :, :].astype(np.float32)

    if dc_correction:
        waveform = get_dc_corrected(waveform)

    waveform = apply_taper_repo_style(waveform, cosine_taper_ms)
    waveform = butter_bandpass_sos(waveform, low_hz=filter_low, high_hz=filter_high, fs=1000.0, order=5)
    waveform = max_abs_normalize_waveform(waveform, exclude_receivers=list(norm_x_excl_receivers))
    return waveform[0].astype(np.float32)


def preprocess_waveform_for_spectrogram(
    waveform_24xt: np.ndarray,
    *,
    spec_source: str = "preband",
    dc_correction: bool = True,
    cosine_taper_ms: float = 20.0,
    filter_low: float = 20.0,
    filter_high: float = 50.0,
    norm_x_excl_receivers: Sequence[int] = (11, 12),
    spec_filter_low: float = 5.0,
    spec_filter_high: float = 120.0,
) -> np.ndarray:
    """Return waveform used only by the spectrogram branch as (24,500).

    Motivation:
    The original spectrogram was computed after the 20-50 Hz bandpass, which made
    it narrow-band and mostly redundant with the time waveform. This function lets
    the spectrogram branch see richer time-frequency content while the original
    time/FFT branches still use the VB2025 robust 20-50 Hz preprocessing.

    spec_source options:
      - processed: exact same 20-50 Hz processed waveform as time/FFT branches.
      - preband:   DC correction + taper + max-abs normalization, no bandpass.
      - wideband:  DC correction + taper + wide bandpass + max-abs normalization.
      - raw_norm:  raw waveform + max-abs normalization only.
    """
    spec_source = str(spec_source).lower()

    if spec_source == "processed":
        return robust_preprocess_waveform_only(
            waveform_24xt,
            dc_correction=dc_correction,
            cosine_taper_ms=cosine_taper_ms,
            filter_low=filter_low,
            filter_high=filter_high,
            norm_x_excl_receivers=norm_x_excl_receivers,
        )

    waveform = waveform_24xt[None, :, :].astype(np.float32)

    if spec_source in {"preband", "wideband"}:
        if dc_correction:
            waveform = get_dc_corrected(waveform)
        waveform = apply_taper_repo_style(waveform, cosine_taper_ms)

        if spec_source == "wideband":
            waveform = butter_bandpass_sos(
                waveform,
                low_hz=spec_filter_low,
                high_hz=spec_filter_high,
                fs=1000.0,
                order=5,
            )

        waveform = max_abs_normalize_waveform(
            waveform,
            exclude_receivers=list(norm_x_excl_receivers),
        )
        return waveform[0].astype(np.float32)

    if spec_source == "raw_norm":
        waveform = max_abs_normalize_waveform(
            waveform,
            exclude_receivers=list(norm_x_excl_receivers),
        )
        return waveform[0].astype(np.float32)

    raise ValueError(
        f"Unknown spec_source={spec_source!r}. Use processed, preband, wideband, or raw_norm."
    )


def section4_frame_count(time_samples: int, theta_samples: float, alpha: float) -> int:
    """Number of forward Eq. (8) windows whose effective Hann support intersects
    at least one original signal sample, with the first window centered at t=0.
    The extra right-edge windows are zero-padded as in Section 4 of the paper.
    """
    if theta_samples <= 0 or not (0.0 < alpha <= 1.0):
        raise ValueError("Section 4 expects theta>0 and 0<alpha<=1")
    # Center of frame i relative to the original 500-sample signal is
    # i*alpha*theta - 0.5 for even N and symmetric N/2 left padding.
    last_index = math.floor((time_samples - 0.5 + 0.5 * theta_samples) / (alpha * theta_samples))
    # If the last support just touches a sample at a zero-Hann endpoint,
    # its zero-valued column can remain present harmlessly.
    return max(1, int(last_index) + 1)


def spectrogram_shape(
    expected_time: int = 500,
    *,
    fs: float = 1000.0,
    nperseg: int = 256,
    noverlap: int = 224,
    nfft: int = 256,
    freq_min: Optional[float] = None,
    freq_max: Optional[float] = None,
    theta_initial: float = 96.0,
) -> Tuple[int, int, int]:
    """INITIAL Section-4 spectrogram dimensions; time axis later varies with theta."""
    if nperseg != nfft:
        raise ValueError('Section 4 requires numerical support N=spec_nfft=spec_nperseg')
    initial_hop = nperseg - noverlap
    alpha = initial_hop / theta_initial
    if not 0.0 < alpha <= 1.0:
        raise ValueError('Initial alpha=initial_hop/theta_initial must be in (0,1]')
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    mask = np.ones_like(freqs, dtype=bool)
    if freq_min is not None:
        mask &= freqs >= float(freq_min)
    if freq_max is not None:
        mask &= freqs <= float(freq_max)
    n_freq = int(np.sum(mask))
    n_frames = section4_frame_count(expected_time, theta_initial, alpha)
    return n_freq, n_frames, n_freq * n_frames


def make_spectrogram_input_from_processed(
    waveform_batch: np.ndarray,
    *,
    fs: float = 1000.0,
    nperseg: int = 64,
    noverlap: int = 48,
    nfft: int = 64,
    freq_min: Optional[float] = None,
    freq_max: Optional[float] = None,
    log_scale: float = 100.0,
    normalize: bool = True,
) -> np.ndarray:
    """Create a true 2D spectrogram branch input as (N,24,F,STFT_time).

    This is the only intentional architecture/input change in this version.
    The previous version flattened frequency and STFT-time into one long width:
        (N,1,24,F*T)
    That made the spectrogram branch behave like a receiver-vs-flattened-axis image.

    This version keeps frequency and STFT-time as two separate spatial dimensions:
        (N,24,F,T_stft)
    The model then treats the 24 receiver traces as input channels and applies a
    real 2D CNN over the frequency-time plane. Receivers 11 and 12 are removed
    inside the model, giving a spectrogram tensor of (N,22,F,T_stft) before the
    2D CNN.
    """
    if waveform_batch.ndim != 3:
        raise ValueError(f"Expected waveform batch shape (N,24,T), got {waveform_batch.shape}")

    freqs, times, zxx = scipy.signal.stft(
        waveform_batch,
        fs=fs,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        axis=-1,
        boundary=None,
        padded=False,
    )
    spec = np.abs(zxx).astype(np.float32)  # (N,24,F,STFT_frames)

    mask = np.ones_like(freqs, dtype=bool)
    if freq_min is not None:
        mask &= freqs >= float(freq_min)
    if freq_max is not None:
        mask &= freqs <= float(freq_max)
    spec = spec[:, :, mask, :]

    if log_scale > 0:
        spec = np.log1p(float(log_scale) * spec).astype(np.float32)

    if normalize:
        denom = np.max(np.abs(spec), axis=(1, 2, 3), keepdims=True)
        spec = spec / (denom + 1e-12)

    return spec.astype(np.float32)  # (N,24,F,STFT_frames)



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

class ScalingTorch(nn.Module):
    def __init__(self, fft_scale: float):
        super().__init__()
        self.fft_scale = float(fft_scale)

    def forward(self, x):
        return self.fft_scale * x


class VantasselAndBhochhibhoya2025Torch(nn.Module):
    def __init__(self):
        super().__init__()

        self.name = "VantasselAndBhochhibhoya2025"
        self.input_shape = (2, 24, 500)
        self.output_shape = (20, 50)
        self.coeff = 2
        self.coeff_2 = 2
        self.rfft_n = [1, 251]
        self.fft_scale = 1000

        c32 = int(32 * self.coeff)     # 64
        c64 = int(64 * self.coeff)     # 128
        c128 = int(128 * self.coeff)   # 256

        self.scale_fft = ScalingTorch(self.fft_scale)

        self.branch1 = nn.Sequential(
            nn.Conv2d(1, c32, kernel_size=(1, 3)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 3)),
            nn.Conv2d(c32, c64, kernel_size=(1, 3)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 3)),
            nn.Conv2d(c64, c128, kernel_size=(1, 3)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(3, 3)),
        )

        self.branch2 = nn.Sequential(
            nn.Conv2d(1, c32, kernel_size=(1, 3)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 3)),
            nn.Conv2d(c32, c64, kernel_size=(1, 3)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 3)),
            nn.Conv2d(c64, c128, kernel_size=(1, 3)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(3, 3)),
        )

        merged_channels = c128 * 2
        self.after_merge = nn.Sequential(
            nn.Conv2d(merged_channels, 512 * self.coeff_2, kernel_size=(1, 3)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2)),
            nn.Conv2d(512 * self.coeff_2, 1024 * self.coeff_2, kernel_size=(3, 3)),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(1024 * self.coeff_2, 500 * self.coeff_2),
            nn.ReLU(),
            nn.Linear(500 * self.coeff_2, self.output_shape[0] * self.output_shape[1]),
        )

        self.apply(init_keras_he_uniform)

    def forward(self, x):
        assert x.ndim == 4, f"Expected 4D input, got {x.shape}"
        assert x.shape[1:] == self.input_shape, (
            f"Expected input shape (batch,{self.input_shape}), got {x.shape}"
        )

        # Remove receiver indices 11 and 12: the two receivers nearest the source.
        x_keep = torch.cat([x[:, :, :11, :], x[:, :, 13:, :]], dim=2)

        input_1 = x_keep[:, 0:1, :, ::2]  # (N, 1, 22, 250)
        input_2 = x_keep[:, 1:2, :, self.rfft_n[0]: self.rfft_n[1]]
        input_2 = self.scale_fft(input_2)

        x1 = self.branch1(input_1)
        x2 = self.branch2(input_2)
        merged = torch.cat([x1, x2], dim=1)
        out = self.after_merge(merged)
        return out.view(-1, self.output_shape[0], self.output_shape[1])


def init_keras_he_uniform(module):
    """Closer to Keras kernel_initializer='he_uniform' + zero bias."""
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.kaiming_uniform_(module.weight, a=0.0, mode="fan_in", nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class DifferentiableFixedOverlapSTFT(nn.Module):
    """Leiber, Barrau, Marnissi & Abboud (EUSIPCO 2022), Section 4, Eq. (8).

    Fixed N and fixed alpha; theta alone is learned:
      b_i      = floor(i * alpha * theta)
      frac_i   = i * alpha * theta - b_i
      S[i,f]   = sum_{k=0}^{N-1} h_{N,theta}(k-frac_i) * x[b_i+k]
                   * exp(-2*pi*j*(k+b_i)*f/N).

    Nonintegral shifts of the Hann window plus absolute-time Fourier phase
    produce a differentiable STFT when floor(i alpha theta) changes.

    The signal is zero-padded at the ends. All analysis windows whose *effective*
    support intersects any original sample are included; the number of columns
    changes with theta exactly as discussed in Section 4. The downstream 2D CNN
    uses adaptive pooling to handle this variable number of frames.

    Relative to Eq. (8), spectrum magnitude is divided by each window's sum,
    followed by the SAME log1p and per-sample max normalization used in the
    user's Section-3 experiment. This preserves preprocessing comparability;
    it does not change the learned physical quantity or the moving-window rule.
    """

    def __init__(
        self,
        n_support: int = 256,
        alpha: float = 1.0 / 3.0,
        fs: float = 1000.0,
        freq_min: Optional[float] = 5.0,
        freq_max: Optional[float] = 150.0,
        log_scale: float = 50.0,
        normalize: bool = True,
        theta_initial: float = 96.0,
    ):
        super().__init__()
        if n_support < 4 or not 0.0 < alpha <= 1.0:
            raise ValueError('Requires N >= 4, 0 < alpha <= 1')
        if not 2.0 < theta_initial < float(n_support):
            raise ValueError('Initial theta must lie strictly between 2 and N')
        self.n_support = int(n_support)
        self.alpha = float(alpha)  # fixed frame-step/window-width RATIO (not learned)
        self.fs = float(fs)
        self.log_scale = float(log_scale)
        self.normalize = bool(normalize)
        self.theta_min = 2.0
        self.theta_initial = float(theta_initial)
        q = (self.theta_initial - self.theta_min) / (self.n_support - self.theta_min)
        self.theta_raw = nn.Parameter(torch.tensor(math.log(q / (1.0 - q)), dtype=torch.float32))

        self.register_buffer('sample_indices', torch.arange(self.n_support, dtype=torch.float32))
        freqs = torch.fft.rfftfreq(self.n_support, d=1.0 / self.fs)
        mask = torch.ones_like(freqs, dtype=torch.bool)
        if freq_min is not None:
            mask &= freqs >= float(freq_min)
        if freq_max is not None:
            mask &= freqs <= float(freq_max)
        selected = torch.nonzero(mask, as_tuple=True)[0]
        if selected.numel() == 0:
            raise ValueError('No frequencies selected by the current band')
        self.register_buffer('frequency_bin_indices', selected)
        self.register_buffer('frequency_hz', freqs[selected])

    def theta_samples(self):
        return self.theta_min + (self.n_support - self.theta_min) * torch.sigmoid(self.theta_raw)

    def effective_hop_samples(self):
        # The *continuous* mean hop is alpha*theta. Integer b_i may have hops
        # floor/ceil(alpha*theta), per the paper.
        return self.alpha * self.theta_samples()

    def n_frames_for_length(self, time_samples: int) -> int:
        # .item() only controls the NON-differentiable number of tensor columns;
        # theta itself stays connected to autograd for each spectrogram value.
        return section4_frame_count(time_samples, float(self.theta_samples().detach().cpu()), self.alpha)

    def forward(self, waveform):
        if waveform.ndim != 3 or waveform.shape[1] != 24:
            raise ValueError(f'Expected (batch,24,time) waveform, got {waveform.shape}')
        waveform = waveform.float()  # safe with AMP; FFT runs in fp32
        T = int(waveform.shape[-1])
        theta = self.theta_samples()
        k = self.sample_indices
        n_frames = self.n_frames_for_length(T)

        # Exact Eq. (8) positions, keeping the theta-dependent fractional part
        # differentiable. b_i is discrete, but frac_i carries d/dtheta = i*alpha.
        frame_ids = torch.arange(n_frames, device=waveform.device, dtype=waveform.dtype)
        continuous_pos = frame_ids * self.alpha * theta
        b_float = torch.floor(continuous_pos)
        b_int = b_float.to(torch.long)
        fractional = continuous_pos - b_float

        # Eq. (4) continuous centered Hann evaluated at k-frac(i*alpha*theta).
        # Each window has its OWN shift (unlike Section 3).
        u = (k[None, :] - fractional[:, None]) - (self.n_support - 1.0 - theta) / 2.0
        inside = (u >= 0.0) & (u <= theta)
        window = torch.where(
            inside,
            0.5 - 0.5 * torch.cos(2.0 * math.pi * u / theta),
            torch.zeros_like(u),
        )
        window = window / window.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        # Center first frame at the first measured sample. The right-side N
        # padding allows every final (possibly fractional) Eq.(8) window to
        # overlap the measured waveform without reading outside memory.
        left_pad = self.n_support // 2
        waveform_padded = torch.nn.functional.pad(
            waveform, (left_pad, self.n_support), mode='constant', value=0.0
        )
        # b_i are defined in the padded signal's time coordinates. Advanced
        # indexing supplies tensor of shape (B,24,variable_frames,N).
        gather_indices = b_int[:, None] + k.to(torch.long)[None, :]
        if torch.any(gather_indices >= waveform_padded.shape[-1]):
            raise RuntimeError('Insufficient right zero-padding for Section 4 windows')
        frames = waveform_padded[..., gather_indices]

        # The rFFT provides exp(-2*pi*j*k*f/N); Eq.(8) also multiplies by
        # exp(-2*pi*j*b_i*f/N). This phase has magnitude one but is explicitly
        # included for faithful implementation of the paper's complex STFT.
        z = torch.fft.rfft(frames * window[None, None, :, :], n=self.n_support, dim=-1)
        z = z.index_select(dim=-1, index=self.frequency_bin_indices)
        bins = self.frequency_bin_indices.to(dtype=waveform.dtype)
        phase = torch.exp((-2j * math.pi / self.n_support) * (b_float[:, None] * bins[None, :]))
        z = z * phase[None, None, :, :]

        spec = z.abs().transpose(-2, -1)  # (B,24,freq,variable_frames)
        if self.log_scale > 0:
            spec = torch.log1p(self.log_scale * spec)
        if self.normalize:
            denom = spec.abs().amax(dim=(1, 2, 3), keepdim=True)
            spec = spec / (denom + 1e-12)
        return spec


class VantasselAndBhochhibhoya2025SpectrogramTorch(nn.Module):
    """VB2025 time+FFT model with a true 2D-CNN spectrogram branch.

    Only the spectrogram representation/branch is changed here:
      - Previous spectrogram input: (N,1,24,F*T), with frequency and STFT-time flattened.
      - New spectrogram input     : (N,24,F,T_stft), with receivers as channels and
        frequency/time kept as the two CNN spatial axes.

    Everything else is kept from the 2D-CNN script: same time branch, same FFT branch,
    same branch gates, same diagnostics, but auxiliary heads and branch dropout are disabled by default.
    """
    def __init__(
        self,
        spec_n_freq: int,
        spec_n_frames: int,
        *,
        spec_fs: float = 1000.0,
        spec_nperseg: int = 128,
        spec_noverlap: int = 96,
        spec_nfft: int = 128,
        spec_freq_min: Optional[float] = 5.0,
        spec_freq_max: Optional[float] = 150.0,
        spec_log_scale: float = 50.0,
        spec_normalize: bool = True,
        use_branch_gates: bool = True,
        use_aux_heads: bool = True,
    ):
        super().__init__()

        self.name = "VantasselAndBhochhibhoya2025_plus_fixed_overlap_STFT_2dcnn_noaux"
        self.input_shape = (2, 24, 500)
        self.spec_input_shape = (24, int(spec_n_freq), int(spec_n_frames))
        if spec_nfft != spec_nperseg:
            raise ValueError('Section 4 fixed numerical support N requires spec_nfft == spec_nperseg')
        self.learnable_stft = DifferentiableFixedOverlapSTFT(
            n_support=spec_nfft,
            alpha=(spec_nperseg - spec_noverlap) / 96.0,
            theta_initial=96.0,
            fs=spec_fs,
            freq_min=spec_freq_min,
            freq_max=spec_freq_max,
            log_scale=spec_log_scale,
            normalize=spec_normalize,
        )
        self.output_shape = (20, 50)
        self.coeff = 2
        self.coeff_2 = 2
        self.rfft_n = [1, 251]
        self.fft_scale = 1000
        self.use_branch_gates = bool(use_branch_gates)
        self.use_aux_heads = bool(use_aux_heads)

        c32 = int(32 * self.coeff)
        c64 = int(64 * self.coeff)
        c128 = int(128 * self.coeff)

        self.scale_fft = ScalingTorch(self.fft_scale)

        self.branch1 = nn.Sequential(
            nn.Conv2d(1, c32, kernel_size=(1, 3)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 3)),
            nn.Conv2d(c32, c64, kernel_size=(1, 3)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 3)),
            nn.Conv2d(c64, c128, kernel_size=(1, 3)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(3, 3)),
        )

        self.branch2 = nn.Sequential(
            nn.Conv2d(1, c32, kernel_size=(1, 3)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 3)),
            nn.Conv2d(c32, c64, kernel_size=(1, 3)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 3)),
            nn.Conv2d(c64, c128, kernel_size=(1, 3)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(3, 3)),
        )

        # True 2D spectrogram branch.
        # Input to this branch after receiver removal: (N,22,F,T_stft).
        # Receivers are channels; frequency and STFT-time are the two spatial axes.
        self.branch3 = nn.Sequential(
            nn.Conv2d(22, c32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(c32, c32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)),

            nn.Conv2d(c32, c64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(c64, c64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2)),

            nn.Conv2d(c64, c128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(c128, c128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((7, 8)),
        )

        if self.use_branch_gates:
            # Softplus gates are positive and initialized at ~1 for all branches.
            self.branch_gate_raw = nn.Parameter(torch.ones(3))
        else:
            self.register_buffer("branch_gate_raw", torch.ones(3))

        merged_channels = c128 * 3
        self.after_merge = nn.Sequential(
            nn.Conv2d(merged_channels, 512 * self.coeff_2, kernel_size=(1, 3)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2)),
            nn.Conv2d(512 * self.coeff_2, 1024 * self.coeff_2, kernel_size=(3, 3)),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(1024 * self.coeff_2, 500 * self.coeff_2),
            nn.ReLU(),
            nn.Linear(500 * self.coeff_2, self.output_shape[0] * self.output_shape[1]),
        )

        def make_aux_head():
            return nn.Sequential(
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(c128, 256),
                nn.ReLU(),
                nn.Linear(256, self.output_shape[0] * self.output_shape[1]),
            )

        self.time_aux_head = make_aux_head()
        self.fft_aux_head = make_aux_head()
        self.spec_aux_head = make_aux_head()

        self.apply(init_keras_he_uniform)

    def get_branch_gates(self):
        if not self.use_branch_gates:
            return torch.ones(3, device=self.branch_gate_raw.device)
        return torch.nn.functional.softplus(self.branch_gate_raw)

    def forward(self, x, x_spec, branch_masks=None, return_aux: bool = False):
        assert x.ndim == 4, f"Expected 4D time/FFT input, got {x.shape}"
        assert x.shape[1:] == self.input_shape, (
            f"Expected input shape (batch,{self.input_shape}), got {x.shape}"
        )
        # x_spec now contains *preprocessed time traces* (batch,24,500),
        # NOT a precomputed SciPy spectrogram. This creates the differentiable path.
        assert x_spec.ndim == 3 and x_spec.shape[1:] == (24, 500), (
            f"Expected STFT-source waveform (batch,24,500), got {x_spec.shape}"
        )
        x_spec = self.learnable_stft(x_spec)
        # Section 4 varies its number of time frames with theta. Only the
        # receiver and frequency dimensions remain fixed; adaptive pooling in
        # branch3 handles the variable time dimension.
        assert x_spec.shape[1] == 24 and x_spec.shape[2] == self.spec_input_shape[1], (
            f"Unexpected Section-4 spectrogram frequency/receiver shape: {x_spec.shape}"
        )

        # Time/FFT input: (N,2,24,500). Remove receivers along receiver dimension=2.
        x_keep = torch.cat([x[:, :, :11, :], x[:, :, 13:, :]], dim=2)

        # Spectrogram input: (N,24,F,T). Receivers are channels, so remove along dim=1.
        spec_keep = torch.cat([x_spec[:, :11, :, :], x_spec[:, 13:, :, :]], dim=1)

        input_1 = x_keep[:, 0:1, :, ::2]
        input_2 = x_keep[:, 1:2, :, self.rfft_n[0]: self.rfft_n[1]]
        input_2 = self.scale_fft(input_2)

        x1 = self.branch1(input_1)
        x2 = self.branch2(input_2)
        x3 = self.branch3(spec_keep)

        gates = self.get_branch_gates()
        x1 = x1 * gates[0]
        x2 = x2 * gates[1]
        x3 = x3 * gates[2]

        # Auxiliary heads see real branch features, not branch-dropped features.
        aux_x1, aux_x2, aux_x3 = x1, x2, x3

        fuse_x1, fuse_x2, fuse_x3 = x1, x2, x3
        if branch_masks is not None:
            if "time" in branch_masks:
                fuse_x1 = fuse_x1 * branch_masks["time"]
            if "fft" in branch_masks:
                fuse_x2 = fuse_x2 * branch_masks["fft"]
            if "spectrogram" in branch_masks:
                fuse_x3 = fuse_x3 * branch_masks["spectrogram"]

        merged = torch.cat([fuse_x1, fuse_x2, fuse_x3], dim=1)
        out = self.after_merge(merged)
        out = out.view(-1, self.output_shape[0], self.output_shape[1])

        if not return_aux:
            return out

        aux = {
            "time": self.time_aux_head(aux_x1).view(-1, self.output_shape[0], self.output_shape[1]),
            "fft": self.fft_aux_head(aux_x2).view(-1, self.output_shape[0], self.output_shape[1]),
            "spectrogram": self.spec_aux_head(aux_x3).view(-1, self.output_shape[0], self.output_shape[1]),
        }
        return out, aux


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
        spec_fs: float = 1000.0,
        spec_nperseg: int = 64,
        spec_noverlap: int = 48,
        spec_nfft: int = 64,
        spec_freq_min: Optional[float] = None,
        spec_freq_max: Optional[float] = None,
        spec_log_scale: float = 100.0,
        spec_normalize: bool = True,
        spec_source: str = "preband",
        spec_filter_low: float = 5.0,
        spec_filter_high: float = 120.0,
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
        self.spec_fs = float(spec_fs)
        self.spec_nperseg = int(spec_nperseg)
        self.spec_noverlap = int(spec_noverlap)
        self.spec_nfft = int(spec_nfft)
        self.spec_freq_min = spec_freq_min
        self.spec_freq_max = spec_freq_max
        self.spec_log_scale = float(spec_log_scale)
        self.spec_normalize = bool(spec_normalize)
        self.spec_source = str(spec_source)
        self.spec_filter_low = float(spec_filter_low)
        self.spec_filter_high = float(spec_filter_high)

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
        # __init__ can fail before _h5_handles is created, so guard this.
        for handle in getattr(self, "_h5_handles", {}).values():
            try:
                handle.close()
            except Exception:
                pass
        self._h5_handles = {}

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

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

        processed_waveform = robust_preprocess_waveform_only(
            waveform,
            dc_correction=self.dc_correction,
            cosine_taper_ms=self.cosine_taper_ms,
            filter_low=self.filter_low,
            filter_high=self.filter_high,
            norm_x_excl_receivers=self.norm_x_excl_receivers,
        )
        x_np = make_time_abs_input_from_processed(
            processed_waveform[None, :, :],
            fft_size_eq_time=self.fft_size_eq_time,
        )[0]
        spec_waveform = preprocess_waveform_for_spectrogram(
            waveform,
            spec_source=self.spec_source,
            dc_correction=self.dc_correction,
            cosine_taper_ms=self.cosine_taper_ms,
            filter_low=self.filter_low,
            filter_high=self.filter_high,
            norm_x_excl_receivers=self.norm_x_excl_receivers,
            spec_filter_low=self.spec_filter_low,
            spec_filter_high=self.spec_filter_high,
        )

        # Do NOT compute STFT in SciPy: gradients to theta would be disconnected.
        # Preserve identical spectrogram-branch waveform preprocessing.
        x_spec_np = np.asarray(spec_waveform, dtype=np.float32)

        return (torch.from_numpy(x_np).float(), torch.from_numpy(x_spec_np).float()), torch.from_numpy(y_np).float()


# ============================================================
# Metrics, training, evaluation, plotting
# ============================================================

# ============================================================
# Structural Similarity Index (SSIM) for predicted Vs fields
# ============================================================
# Match skimage.metrics.structural_similarity with:
#   data_range=1000.0, win_size=7, gaussian_weights=False,
#   use_sample_covariance=True (defaults).
# Each 20x50 field is a separate image; SSIM is averaged across images.
# Valid 7x7 pooling is mathematically equivalent to skimage's default
# uniform-filter + 3-pixel edge crop (with no NaNs in Vs arrays).
SSIM_DATA_RANGE_MPS = 1000.0
SSIM_WIN_SIZE = 7


def ssim_per_image_torch(
    y_true: torch.Tensor, y_pred: torch.Tensor, *, detach_pred: bool = True
) -> torch.Tensor:
    """Return one SSIM score per 20x50 Vs image, shape (B,).

    By default, detach prediction for evaluation/monitoring. With
    detach_pred=False, the SAME SSIM definition is differentiable and
    its gradient flows into the CNN and Section-4 theta parameter.
    Float64 accumulation closely matches standard skimage SSIM.
    """
    if y_true.shape != y_pred.shape or y_true.ndim != 3:
        raise ValueError(f"SSIM expects matching (B,H,W) tensors, got {y_true.shape} and {y_pred.shape}")
    if min(y_true.shape[1:]) < SSIM_WIN_SIZE:
        raise ValueError("SSIM image dimensions must be >= win_size")

    x = y_true.detach().to(torch.float64).unsqueeze(1)
    y = (y_pred.detach() if detach_pred else y_pred).to(torch.float64).unsqueeze(1)
    w = SSIM_WIN_SIZE
    mu_x = F.avg_pool2d(x, kernel_size=w, stride=1)
    mu_y = F.avg_pool2d(y, kernel_size=w, stride=1)
    ux2 = mu_x * mu_x
    uy2 = mu_y * mu_y
    uxy = mu_x * mu_y
    cov_norm = (w * w) / (w * w - 1.0)
    var_x = (cov_norm * (F.avg_pool2d(x * x, w, stride=1) - ux2)).clamp_min(0.0)
    var_y = (cov_norm * (F.avg_pool2d(y * y, w, stride=1) - uy2)).clamp_min(0.0)
    covariance = cov_norm * (F.avg_pool2d(x * y, w, stride=1) - uxy)

    c1 = (0.01 * SSIM_DATA_RANGE_MPS) ** 2
    c2 = (0.03 * SSIM_DATA_RANGE_MPS) ** 2
    numerator = (2.0 * uxy + c1) * (2.0 * covariance + c2)
    denominator = (ux2 + uy2 + c1) * (var_x + var_y + c2)
    return (numerator / denominator).mean(dim=(1, 2, 3))


def ssim_per_depth_profile_torch(y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    """Return SSIM for each horizontal row, shape (B,20).

    This uses 1D SSIM on each 50-point horizontal Vs profile, NOT 2D image
    SSIM. It is intended only for depthwise diagnostics.
    """
    if y_true.shape != y_pred.shape or y_true.ndim != 3:
        raise ValueError("Expected matching (B,depth,lateral) tensors")
    b, depth, lateral = y_true.shape
    if lateral < SSIM_WIN_SIZE:
        raise ValueError("Horizontal profile shorter than SSIM window")
    x = y_true.detach().to(torch.float64).reshape(b * depth, 1, lateral)
    y = y_pred.detach().to(torch.float64).reshape(b * depth, 1, lateral)
    w = SSIM_WIN_SIZE
    mu_x = F.avg_pool1d(x, w, stride=1)
    mu_y = F.avg_pool1d(y, w, stride=1)
    ux2, uy2, uxy = mu_x.square(), mu_y.square(), mu_x * mu_y
    factor = w / (w - 1.0)
    var_x = (factor * (F.avg_pool1d(x.square(), w, stride=1) - ux2)).clamp_min(0.0)
    var_y = (factor * (F.avg_pool1d(y.square(), w, stride=1) - uy2)).clamp_min(0.0)
    covariance = factor * (F.avg_pool1d(x * y, w, stride=1) - uxy)
    c1 = (0.01 * SSIM_DATA_RANGE_MPS) ** 2
    c2 = (0.03 * SSIM_DATA_RANGE_MPS) ** 2
    ssim = ((2.0 * uxy + c1) * (2.0 * covariance + c2)
            / ((ux2 + uy2 + c1) * (var_x + var_y + c2)))
    return ssim.mean(dim=(1, 2)).reshape(b, depth)


def mean_ssim_np(y_true: np.ndarray, y_pred: np.ndarray, batch_size: int = 128) -> float:
    """Average per-image SSIM, computed in bounded batches on CPU."""
    y_true = np.asarray(y_true, dtype=np.float32)
    y_pred = np.asarray(y_pred, dtype=np.float32)
    if y_true.shape != y_pred.shape or y_true.ndim != 3:
        raise ValueError("Expected matching (samples,20,50) predictions and labels")
    if len(y_true) == 0:
        raise ValueError("Cannot calculate SSIM on empty arrays")
    score_sum = 0.0
    with torch.no_grad():
        for i in range(0, len(y_true), batch_size):
            a = torch.from_numpy(y_true[i:i + batch_size])
            b = torch.from_numpy(y_pred[i:i + batch_size])
            score_sum += float(ssim_per_image_torch(a, b).sum().item())
    return score_sum / len(y_true)


def regression_metrics_np(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    err = y_pred - y_true
    abs_err = np.abs(err)

    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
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
        "ssim": mean_ssim_np(y_true, y_pred),
        "bias_mps_pred_minus_true": bias,
        "median_absolute_error_mps": median_ae,
        "r2": r2,
        "pearson_r": pearson_r,
    }


def depthwise_metrics_np(y_true, y_pred):
    """Per-depth MAE, 1D SSIM across horizontal Vs profiles, and bias."""
    y_true = np.asarray(y_true, dtype=np.float32)
    y_pred = np.asarray(y_pred, dtype=np.float32)
    err = y_pred.astype(np.float64) - y_true.astype(np.float64)
    depth_mae = np.mean(np.abs(err), axis=(0, 2))
    depth_bias = np.mean(err, axis=(0, 2))
    ssim_sum = np.zeros(y_true.shape[1], dtype=np.float64)
    with torch.no_grad():
        for start in range(0, len(y_true), 128):
            a = torch.from_numpy(y_true[start:start + 128])
            b = torch.from_numpy(y_pred[start:start + 128])
            score = ssim_per_depth_profile_torch(a, b)
            ssim_sum += score.sum(dim=0).cpu().numpy()
    depth_ssim = ssim_sum / len(y_true)
    return depth_mae, depth_ssim, depth_bias


def get_lr(optimizer):
    return optimizer.param_groups[0]["lr"]


def make_branch_dropout_masks(
    batch_size: int,
    device,
    *,
    p_drop_time: float = 0.0,
    p_drop_fft: float = 0.0,
    p_drop_spec: float = 0.0,
) -> Optional[Dict[str, torch.Tensor]]:
    """Return feature-level branch masks with shape (B,1,1,1).

    We deliberately drop the time branch more often than the spectrogram branch so
    the network is forced to learn useful features from FFT/spectrogram.
    """
    if p_drop_time <= 0 and p_drop_fft <= 0 and p_drop_spec <= 0:
        return None

    keep_time = (torch.rand(batch_size, device=device) >= p_drop_time)
    keep_fft = (torch.rand(batch_size, device=device) >= p_drop_fft)
    keep_spec = (torch.rand(batch_size, device=device) >= p_drop_spec)

    # Never let all branches be dropped for a sample. Prefer keeping spectrogram
    # in that rare case because this experiment is trying to test whether it can help.
    none_kept = ~(keep_time | keep_fft | keep_spec)
    keep_spec[none_kept] = True

    def shape_mask(v):
        return v.float().view(batch_size, 1, 1, 1)

    return {
        "time": shape_mask(keep_time),
        "fft": shape_mask(keep_fft),
        "spectrogram": shape_mask(keep_spec),
    }


def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
    epoch,
    print_every=100,
    use_amp=False,
    *,
    aux_time_weight: float = 0.0,
    aux_fft_weight: float = 0.0,
    aux_spec_weight: float = 0.0,
    p_drop_time_branch: float = 0.0,
    p_drop_fft_branch: float = 0.0,
    p_drop_spec_branch: float = 0.0,
):
    model.train()
    total_loss = 0.0
    total_main_loss = 0.0
    total_ssim = 0.0
    total_samples = 0
    t0 = time.time()
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    use_aux = (aux_time_weight > 0) or (aux_fft_weight > 0) or (aux_spec_weight > 0)

    for batch_idx, (x, y) in enumerate(loader, start=1):
        if isinstance(x, (list, tuple)):
            x = tuple(xi.to(device, non_blocking=True) for xi in x)
        else:
            x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        batch_size = y.shape[0]
        branch_masks = make_branch_dropout_masks(
            batch_size,
            device,
            p_drop_time=p_drop_time_branch,
            p_drop_fft=p_drop_fft_branch,
            p_drop_spec=p_drop_spec_branch,
        )

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            if isinstance(x, tuple):
                if use_aux:
                    pred, aux = model(*x, branch_masks=branch_masks, return_aux=True)
                else:
                    pred = model(*x, branch_masks=branch_masks)
                    aux = None
            else:
                pred = model(x)
                aux = None

            # IMPORTANT: actually optimize SSIM, not just select by SSIM.
            # Loss = 1 - mean per-image 7x7 SSIM; gradients flow to theta.
            main_loss = 1.0 - ssim_per_image_torch(y, pred, detach_pred=False).mean()
            loss = main_loss
            if aux is not None:
                if aux_time_weight > 0:
                    loss = loss + aux_time_weight * (1.0 - ssim_per_image_torch(y, aux["time"], detach_pred=False).mean())
                if aux_fft_weight > 0:
                    loss = loss + aux_fft_weight * (1.0 - ssim_per_image_torch(y, aux["fft"], detach_pred=False).mean())
                if aux_spec_weight > 0:
                    loss = loss + aux_spec_weight * (1.0 - ssim_per_image_torch(y, aux["spectrogram"], detach_pred=False).mean())
            # Retain MAE for benchmarking against the earlier 89.49 m/s run.
            mae_monitor = criterion(pred, y)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        bs = y.shape[0]
        total_loss += float(loss.item()) * bs
        total_main_loss += float(mae_monitor.item()) * bs
        # Avoid recomputing SSIM for metrics; main_loss is 1-mean(SSIM).
        total_ssim += float(1.0 - main_loss.detach().item()) * bs
        total_samples += bs

        if print_every > 0 and (batch_idx % print_every == 0 or batch_idx == len(loader)):
            elapsed = time.time() - t0
            print(
                f"  epoch {epoch:03d} | train batch {batch_idx:05d}/{len(loader):05d} | "
                f"total_1_minus_SSIM_loss={total_loss / total_samples:.6e} | "
                f"main_MAE={total_main_loss / total_samples:.6e} m/s | "
                f"train_SSIM={total_ssim / total_samples:.6f} | "
                f"samples/s={total_samples / max(elapsed, 1e-12):.1f}",
                flush=True,
            )

    return {
        "loss": total_loss / total_samples,
        "mae_mps": total_main_loss / total_samples,
        "ssim": total_ssim / total_samples,
    }


@torch.no_grad()
def evaluate(model, loader, criterion, device, label="val", print_every=0, collect=False):
    model.eval()
    total_loss = 0.0
    total_ssim = 0.0
    total_samples = 0
    y_true_all = []
    y_pred_all = []
    t0 = time.time()

    for batch_idx, (x, y) in enumerate(loader, start=1):
        if isinstance(x, (list, tuple)):
            x = tuple(xi.to(device, non_blocking=True) for xi in x)
        else:
            x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        pred = model(*x) if isinstance(x, tuple) else model(x)
        loss = criterion(pred, y)

        bs = y.shape[0]
        total_loss += float(loss.item()) * bs
        total_ssim += float(ssim_per_image_torch(y, pred).sum().item())
        total_samples += bs

        if collect:
            y_true_all.append(y.cpu().numpy())
            y_pred_all.append(pred.cpu().numpy())

        if print_every > 0 and (batch_idx % print_every == 0 or batch_idx == len(loader)):
            elapsed = time.time() - t0
            print(
                f"  {label} batch {batch_idx:05d}/{len(loader):05d} | "
                f"MAE_loss={total_loss / total_samples:.6e} m/s | "
                f"SSIM={total_ssim / total_samples:.6f} | "
                f"samples/s={total_samples / max(elapsed, 1e-12):.1f}",
                flush=True,
            )

    result = {
        "loss": total_loss / total_samples,
        "mae_mps": total_loss / total_samples,
        "ssim": total_ssim / total_samples,
    }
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
    plt.plot(epochs, np.atleast_1d(data["train_ssim"]), label="train SSIM")
    plt.plot(epochs, np.atleast_1d(data["val_ssim"]), label="val SSIM")
    plt.xlabel("Epoch")
    plt.ylabel("Mean per-image SSIM (data_range=1000 m/s)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "training_validation_ssim.png"), dpi=200)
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

    if "theta_samples" in data.dtype.names:
        plt.figure(figsize=(7, 5))
        plt.plot(epochs, np.atleast_1d(data["theta_samples"]))
        plt.xlabel("Epoch")
        plt.ylabel("Learned effective STFT window length theta (samples)")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "learned_stft_theta_history.png"), dpi=200)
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


def plot_depthwise_metrics(depth_mae, depth_ssim, depth_bias, output_dir):
    rows = np.arange(len(depth_mae))
    with open(os.path.join(output_dir, "test_depthwise_metrics.csv"), "w") as f:
        f.write("depth_row,mae_mps,ssim_horizontal_profile,bias_mps_pred_minus_true\n")
        for i, (mae_i, ssim_i, bias_i) in enumerate(zip(depth_mae, depth_ssim, depth_bias)):
            f.write(f"{i},{float(mae_i)},{float(ssim_i)},{float(bias_i)}\n")

    plt.figure(figsize=(7, 5))
    plt.plot(rows, depth_mae, marker="o", label="MAE")
    plt.xlabel("Depth row")
    plt.ylabel("MAE (m/s)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "test_depthwise_mae_mps.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.plot(rows, depth_ssim, marker="o", label="1D horizontal-profile SSIM")
    plt.xlabel("Depth row")
    plt.ylabel("SSIM (mean over horizontal profiles)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "test_depthwise_ssim.png"), dpi=200)
    plt.close()




def save_example_branch_input_figures(
    dataset,
    output_dir: str,
    *,
    model,
    device,
    example_index: int = 0,
    n_spec_freq: int,
    n_spec_frames: int,
    spec_freq_min: Optional[float] = None,
    spec_freq_max: Optional[float] = None,
    spec_fs: float = 1000.0,
    spec_nfft: int = 128,
    expected_time: int = 500,
    receiver_after_removal: int = 10,
):
    """Save time, FFT, and true 2D spectrogram inputs for one test example."""
    os.makedirs(output_dir, exist_ok=True)

    (x, x_spec), y = dataset[example_index]
    x_np = x.numpy()              # (2,24,500)
    # Generate the actual spectrogram using the TRAINED learnable theta.
    model.eval()
    with torch.no_grad():
        x_spec_np = model.learnable_stft(x_spec.unsqueeze(0).to(device))[0].cpu().numpy()

    # Remove center receivers exactly as the model does.
    time_all = np.concatenate([x_np[0, :11, :], x_np[0, 13:, :]], axis=0)
    fft_all = np.concatenate([x_np[1, :11, :], x_np[1, 13:, :]], axis=0)
    spec_all = np.concatenate([x_spec_np[:11, :, :], x_spec_np[13:, :, :]], axis=0)

    time_model = time_all[:, ::2]
    time_axis = np.arange(time_model.shape[1]) * 2.0 / 1000.0

    freqs = np.fft.rfftfreq(expected_time, d=1.0 / 1000.0)
    fft_model = fft_all[:, 1:251]
    fft_freqs = freqs[1:251]

    # Build STFT axes from settings.
    raw_freqs = np.fft.rfftfreq(spec_nfft, d=1.0 / spec_fs)
    mask = np.ones_like(raw_freqs, dtype=bool)
    if spec_freq_min is not None:
        mask &= raw_freqs >= float(spec_freq_min)
    if spec_freq_max is not None:
        mask &= raw_freqs <= float(spec_freq_max)
    spec_freqs = raw_freqs[mask]
    if len(spec_freqs) != n_spec_freq:
        spec_freqs = np.arange(n_spec_freq)
    r = min(receiver_after_removal, time_model.shape[0] - 1)
    spec_r = spec_all[r]  # (F, variable STFT frames)
    theta_now = float(model.learnable_stft.theta_samples().detach().cpu())
    spec_times = (np.arange(spec_r.shape[-1]) * model.learnable_stft.alpha * theta_now) / spec_fs

    # Combined figure for one receiver.
    fig, axes = plt.subplots(1, 3, figsize=(17, 4))
    axes[0].plot(time_axis, time_model[r])
    axes[0].set_title(f"Time trace, receiver {r}")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Normalized amplitude")

    axes[1].plot(fft_freqs, fft_model[r])
    axes[1].set_title(f"FFT amplitude, receiver {r}")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Amplitude")

    im = axes[2].imshow(
        spec_r,
        aspect="auto",
        origin="lower",
        extent=[float(spec_times[0]), float(spec_times[-1]), float(spec_freqs[0]), float(spec_freqs[-1])],
    )
    axes[2].set_title(f"2D spectrogram, receiver {r}")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Frequency (Hz)")
    fig.colorbar(im, ax=axes[2], label="STFT amplitude")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "example_time_fft_spectrogram_receiver.png"), dpi=250)
    plt.close(fig)

    # Gather-level time and FFT images.
    plt.figure(figsize=(10, 5))
    vmax = float(np.max(np.abs(time_model))) + 1e-12
    plt.imshow(time_model, aspect="auto", vmin=-vmax, vmax=vmax, cmap="seismic")
    plt.colorbar(label="Normalized amplitude")
    plt.xlabel("Downsampled time sample")
    plt.ylabel("Receiver index after removing 11 and 12")
    plt.title("Model time branch input")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "example_time_branch_gather.png"), dpi=250)
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.imshow(fft_model, aspect="auto", extent=[fft_freqs[0], fft_freqs[-1], fft_model.shape[0]-1, 0])
    plt.colorbar(label="FFT amplitude")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Receiver index after removing 11 and 12")
    plt.title("Model FFT branch input")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "example_fft_branch_gather.png"), dpi=250)
    plt.close()

    # Receiver-averaged spectrogram image, useful for a quick sanity check.
    plt.figure(figsize=(8, 5))
    spec_mean = np.mean(spec_all, axis=0)
    plt.imshow(
        spec_mean,
        aspect="auto",
        origin="lower",
        extent=[float(spec_times[0]), float(spec_times[-1]), float(spec_freqs[0]), float(spec_freqs[-1])],
    )
    plt.colorbar(label="Mean STFT amplitude")
    plt.xlabel("STFT frame")
    plt.ylabel("Frequency (Hz)")
    plt.title("Receiver-averaged 2D spectrogram input")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "example_spectrogram_mean_over_receivers.png"), dpi=250)
    plt.close()

    with open(os.path.join(output_dir, "example_branch_input_shapes.json"), "w") as f:
        json.dump(
            {
                "example_index": int(example_index),
                "time_model_shape": list(time_model.shape),
                "fft_model_shape": list(fft_model.shape),
                "spectrogram_2d_shape_after_receiver_removal": list(spec_all.shape),
                "spectrogram_receiver_shape": list(spec_r.shape),
                "target_shape": list(y.shape),
            },
            f,
            indent=2,
        )


def _permute_one_branch(x_tuple, branch_name: str, device):
    x, x_spec = x_tuple
    batch_size = x.shape[0]
    perm = torch.randperm(batch_size, device=device)
    x_perm = x.clone()
    x_spec_perm = x_spec.clone()

    if branch_name == "time":
        x_perm[:, 0:1, :, :] = x_perm[perm, 0:1, :, :]
    elif branch_name == "fft":
        x_perm[:, 1:2, :, :] = x_perm[perm, 1:2, :, :]
    elif branch_name == "spectrogram":
        x_spec_perm = x_spec_perm[perm]
    else:
        raise ValueError(branch_name)
    return (x_perm, x_spec_perm)


@torch.no_grad()
def evaluate_with_branch_permutation(
    model,
    loader,
    device,
    *,
    branch_name: Optional[str] = None,
    criterion=None,
):
    model.eval()
    y_true_all = []
    y_pred_all = []
    total_loss = 0.0
    total_samples = 0

    for x, y in loader:
        x = tuple(xi.to(device, non_blocking=True) for xi in x)
        y = y.to(device, non_blocking=True)

        if branch_name is not None:
            x = _permute_one_branch(x, branch_name, device)

        pred = model(*x)
        if criterion is not None:
            loss = criterion(pred, y)
            total_loss += float(loss.item()) * y.shape[0]
        total_samples += y.shape[0]
        y_true_all.append(y.cpu().numpy())
        y_pred_all.append(pred.cpu().numpy())

    y_true = np.concatenate(y_true_all, axis=0)
    y_pred = np.concatenate(y_pred_all, axis=0)
    metrics = regression_metrics_np(y_true, y_pred)
    if criterion is not None:
        metrics["loss_mae_mps"] = float(total_loss / total_samples)
    metrics["num_samples"] = int(total_samples)
    return metrics


def run_branch_permutation_test(
    model,
    loader,
    criterion,
    device,
    output_dir: str,
    *,
    repeats: int = 5,
):
    os.makedirs(output_dir, exist_ok=True)
    baseline = evaluate_with_branch_permutation(
        model, loader, device, branch_name=None, criterion=criterion
    )

    branches = ["time", "fft", "spectrogram"]
    rows = []
    for branch in branches:
        for rep in range(1, repeats + 1):
            metrics = evaluate_with_branch_permutation(
                model, loader, device, branch_name=branch, criterion=criterion
            )
            row = {
                "branch": branch,
                "repeat": rep,
                "baseline_ssim": baseline["ssim"],
                "permuted_ssim": metrics["ssim"],
                "ssim_drop": baseline["ssim"] - metrics["ssim"],
                "baseline_mae_mps": baseline["mae_mps"],
                "permuted_mae_mps": metrics["mae_mps"],
                "delta_mae_mps": metrics["mae_mps"] - baseline["mae_mps"],
            }
            rows.append(row)

    # Save repeats CSV.
    csv_path = os.path.join(output_dir, "branch_permutation_repeats.csv")
    keys = list(rows[0].keys())
    with open(csv_path, "w") as f:
        f.write(",".join(keys) + "\n")
        for row in rows:
            f.write(",".join(str(row[k]) for k in keys) + "\n")

    # Summary by branch.
    summary_rows = []
    for branch in branches:
        b_rows = [r for r in rows if r["branch"] == branch]
        summary_rows.append({
            "branch": branch,
            "baseline_ssim": baseline["ssim"],
            "mean_permuted_ssim": float(np.mean([r["permuted_ssim"] for r in b_rows])),
            "mean_ssim_drop": float(np.mean([r["ssim_drop"] for r in b_rows])),
            "baseline_mae_mps": baseline["mae_mps"],
            "mean_delta_mae_mps": float(np.mean([r["delta_mae_mps"] for r in b_rows])),
        })

    summary_path = os.path.join(output_dir, "branch_permutation_summary.csv")
    keys = list(summary_rows[0].keys())
    with open(summary_path, "w") as f:
        f.write(",".join(keys) + "\n")
        for row in summary_rows:
            f.write(",".join(str(row[k]) for k in keys) + "\n")

    with open(os.path.join(output_dir, "branch_permutation_baseline.json"), "w") as f:
        json.dump(baseline, f, indent=2)

    labels = [r["branch"] for r in summary_rows]
    vals = [r["mean_ssim_drop"] for r in summary_rows]
    plt.figure(figsize=(8, 5))
    plt.bar(labels, vals)
    plt.ylabel("SSIM decrease relative to baseline")
    plt.xlabel("Permuted branch")
    plt.title("Branch permutation importance (larger drop = more important)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "branch_permutation_ssim_drop.png"), dpi=250)
    plt.close()

    vals = [r["mean_permuted_ssim"] for r in summary_rows]
    plt.figure(figsize=(8, 5))
    plt.bar(labels, vals)
    plt.axhline(baseline["ssim"], linestyle="--", label="Unpermuted baseline SSIM")
    plt.ylabel("Mean SSIM after permutation")
    plt.xlabel("Permuted branch")
    plt.title("Branch permutation SSIM")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "branch_permutation_ssim_permuted.png"), dpi=250)
    plt.close()

    return {"baseline": baseline, "summary": summary_rows, "repeats": rows}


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
    time_preprocess_kwargs: dict,
    spec_preprocess_kwargs: dict,
    spec_kwargs: dict,
    max_plots: int = 20,
):
    if not npy_path or not os.path.exists(npy_path):
        print(f"Real-field file not found or not provided, skipping: {npy_path}")
        return {"label": label, "path": npy_path, "status": "missing"}

    os.makedirs(output_dir, exist_ok=True)
    raw = np.load(npy_path, allow_pickle=False)
    waveforms = standardize_real_waveform_array(raw, expected_receivers=24, expected_time=expected_time)

    xs = []
    xspecs = []
    for i in range(waveforms.shape[0]):
        processed = robust_preprocess_waveform_only(waveforms[i], **time_preprocess_kwargs)
        spec_waveform = preprocess_waveform_for_spectrogram(waveforms[i], **spec_preprocess_kwargs)
        xs.append(make_time_abs_input_from_processed(processed[None, :, :], fft_size_eq_time=time_preprocess_kwargs.get("fft_size_eq_time", False))[0])
        xspecs.append(spec_waveform.astype(np.float32))
    x_np = np.stack(xs, axis=0).astype(np.float32)
    x_spec_np = np.stack(xspecs, axis=0).astype(np.float32)

    model.eval()
    preds = []
    for start in range(0, x_np.shape[0], batch_size):
        xb = torch.from_numpy(x_np[start:start + batch_size]).float().to(device)
        xsb = torch.from_numpy(x_spec_np[start:start + batch_size]).float().to(device)
        preds.append(model(xb, xsb).cpu().numpy())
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
        "spectrogram_source_waveform_shape": list(x_spec_np.shape),
        "spectrogram_shape_after_learnable_stft": [24, int(model.spec_input_shape[1]), model.learnable_stft.n_frames_for_length(expected_time)],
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

    # Spectrogram branch parameters
    parser.add_argument("--spec_fs", type=float, default=1000.0)
    parser.add_argument("--spec_nperseg", type=int, default=64)
    parser.add_argument("--spec_noverlap", type=int, default=48)
    parser.add_argument("--spec_nfft", type=int, default=64)
    parser.add_argument("--spec_freq_min", type=float, default=None)
    parser.add_argument("--spec_freq_max", type=float, default=None)
    parser.add_argument("--spec_log_scale", type=float, default=100.0)
    parser.add_argument("--no_spec_normalize", action="store_true")
    parser.add_argument(
        "--spec_source",
        type=str,
        default="preband",
        choices=["processed", "preband", "wideband", "raw_norm"],
        help="Waveform used for spectrogram branch. preband/wideband usually gives more independent information than processed.",
    )
    parser.add_argument("--spec_filter_low", type=float, default=5.0)
    parser.add_argument("--spec_filter_high", type=float, default=120.0)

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

    # Spectrogram-contribution controls
    parser.add_argument("--use_branch_gates", action="store_true", default=True)
    parser.add_argument("--no_branch_gates", action="store_true")
    parser.add_argument("--use_aux_heads", action="store_true", default=False)
    parser.add_argument("--no_aux_heads", action="store_true")
    parser.add_argument("--aux_time_weight", type=float, default=0.0)
    parser.add_argument("--aux_fft_weight", type=float, default=0.0)
    parser.add_argument("--aux_spec_weight", type=float, default=0.0)
    parser.add_argument("--p_drop_time_branch", type=float, default=0.0)
    parser.add_argument("--p_drop_fft_branch", type=float, default=0.0)
    parser.add_argument("--p_drop_spec_branch", type=float, default=0.00)

    # Diagnostics
    parser.add_argument("--save_branch_example", action="store_true", default=True)
    parser.add_argument("--branch_example_index", type=int, default=0)
    parser.add_argument("--branch_example_receiver", type=int, default=10)
    parser.add_argument("--run_branch_permutation", action="store_true", default=True)
    parser.add_argument("--no_branch_permutation", action="store_true")
    parser.add_argument("--perm_repeats", type=int, default=5)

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
            fs=args.spec_fs,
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

    spec_normalize = not args.no_spec_normalize
    use_branch_gates = bool(args.use_branch_gates and not args.no_branch_gates)
    use_aux_heads = bool(args.use_aux_heads and not args.no_aux_heads)
    run_branch_permutation = bool(args.run_branch_permutation and not args.no_branch_permutation)

    n_spec_freq, n_spec_frames, spec_flat_width = spectrogram_shape(
        expected_time=args.expected_time,
        fs=args.spec_fs,
        nperseg=args.spec_nperseg,
        noverlap=args.spec_noverlap,
        nfft=args.spec_nfft,
        freq_min=args.spec_freq_min,
        freq_max=args.spec_freq_max,
    )
    # Retained for configuration and historical reporting; the actual STFT now
    # runs INSIDE the model with the learnable theta.
    spec_function_kwargs = {
        "fs": args.spec_fs,
        "nperseg": args.spec_nperseg,
        "noverlap": args.spec_noverlap,
        "nfft": args.spec_nfft,
        "freq_min": args.spec_freq_min,
        "freq_max": args.spec_freq_max,
        "log_scale": args.spec_log_scale,
        "normalize": spec_normalize,
    }

    # Dataset kwargs must match FWIDataset.__init__ names.
    spec_dataset_kwargs = {
        "spec_fs": args.spec_fs,
        "spec_nperseg": args.spec_nperseg,
        "spec_noverlap": args.spec_noverlap,
        "spec_nfft": args.spec_nfft,
        "spec_freq_min": args.spec_freq_min,
        "spec_freq_max": args.spec_freq_max,
        "spec_log_scale": args.spec_log_scale,
        "spec_normalize": spec_normalize,
        "spec_source": args.spec_source,
        "spec_filter_low": args.spec_filter_low,
        "spec_filter_high": args.spec_filter_high,
    }

    spec_preprocess_kwargs = {
        "spec_source": args.spec_source,
        "dc_correction": dc_correction,
        "cosine_taper_ms": args.cosine_taper_ms,
        "filter_low": args.filter_low,
        "filter_high": args.filter_high,
        "norm_x_excl_receivers": args.norm_x_excl_receivers,
        "spec_filter_low": args.spec_filter_low,
        "spec_filter_high": args.spec_filter_high,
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

    spectrogram_config = {
        "enabled": True,
        "computed_from": "spectrogram-specific preprocessed waveform fed into differentiable STFT inside model; default preband",
        "fs": args.spec_fs,
        "nperseg": args.spec_nperseg,
        "noverlap": args.spec_noverlap,
        "nfft": args.spec_nfft,
        "freq_min": args.spec_freq_min,
        "freq_max": args.spec_freq_max,
        "log_scale": args.spec_log_scale,
        "normalize_per_sample": spec_normalize,
        "spec_source": args.spec_source,
        "spec_filter_low": args.spec_filter_low,
        "spec_filter_high": args.spec_filter_high,
        "n_frequency_bins": n_spec_freq,
        "n_stft_frames_at_initial_theta": n_spec_frames,
        "flat_width_previous_flattened_version": spec_flat_width,
        "model_spectrogram_input_shape_initial": [24, n_spec_freq, n_spec_frames],
        "learnable_stft": "Leiber et al. 2022 Section 4 Eq(8): fixed overlap parameter alpha, theta-dependent floor starts and fractional shifts, Fourier phase correction; variable frames",
        "alpha_fixed": float((args.spec_nperseg - args.spec_noverlap) / 96.0),
        "initial_hop_samples": int(args.spec_nperseg - args.spec_noverlap),
        "theta_dependent_hop": True,
        "section4_zero_padding": "N/2 zeros on left, N on right; all Hann supports intersecting original input",
        "theta_initial_samples": 96.0,
        "learnable_parameter": "theta only; N and alpha fixed",
        "stft_computed_in_pytorch_model": True,
        "model_spectrogram_representation": "true_2d_cnn_receivers_as_channels_frequency_by_stft_time",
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

    contribution_config = {
        "use_branch_gates": use_branch_gates,
        "use_aux_heads": use_aux_heads,
        "aux_time_weight": args.aux_time_weight,
        "aux_fft_weight": args.aux_fft_weight,
        "aux_spec_weight": args.aux_spec_weight,
        "p_drop_time_branch": args.p_drop_time_branch,
        "p_drop_fft_branch": args.p_drop_fft_branch,
        "p_drop_spec_branch": args.p_drop_spec_branch,
        "reason": "time branch is dropped more often and spectrogram auxiliary loss is larger, so the model is forced to learn spectrogram features",
    }

    print("============================================================")
    print("VANTASSEL & BHOCHHIBHOYA 2025 - PROPOSED MODEL")
    print("Robust preprocessing + PSD/SNR augmentation | Section 4 validation SSIM checkpoint monitoring")
    print("============================================================")
    print(f"Device      : {device}")
    print(f"Train dir   : {args.train_dir}")
    print(f"Val dir     : {args.val_dir}")
    print(f"Test dir    : {args.test_dir}")
    print(f"Output dir  : {args.output_dir}")
    print(f"Preprocess  : {json.dumps(preprocess_config, indent=2)}")
    print(f"Augment     : {json.dumps(augment_config, indent=2)}")
    print(f"Spectrogram : {json.dumps(spectrogram_config, indent=2)}")
    print(f"Contribution: {json.dumps(contribution_config, indent=2)}")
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
        **spec_dataset_kwargs,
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
        **spec_dataset_kwargs,
    )
    test_dataset = FWIDataset(
        test_files,
        expected_time=args.expected_time,
        training=False,
        augment=False,
        base_seed=args.seed,
        **preprocess_kwargs,
        **spec_dataset_kwargs,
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

    model = VantasselAndBhochhibhoya2025SpectrogramTorch(
        spec_n_freq=n_spec_freq,
        spec_n_frames=n_spec_frames,
        spec_fs=args.spec_fs,
        spec_nperseg=args.spec_nperseg,
        spec_noverlap=args.spec_noverlap,
        spec_nfft=args.spec_nfft,
        spec_freq_min=args.spec_freq_min,
        spec_freq_max=args.spec_freq_max,
        spec_log_scale=args.spec_log_scale,
        spec_normalize=spec_normalize,
        use_branch_gates=use_branch_gates,
        use_aux_heads=use_aux_heads,
    ).to(device)

    # MAE criterion is for REPORTING and benchmarking only.
    # train_one_epoch() explicitly computes differentiable 1-SSIM as the objective.
    criterion = nn.L1Loss()
    theta_param = model.learnable_stft.theta_raw

    optimizer = torch.optim.Adam(
        [
            {
                "params": [
                    p for p in model.parameters()
                    if p is not theta_param
                ],
                "lr": args.lr,
            },
            {
                "params": [theta_param],
                "lr": 0.001,
            },
        ],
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
            "spectrogram_config": spectrogram_config,
            "contribution_config": contribution_config,
            "criterion": "1 - differentiable mean per-image SSIM (data_range=1000 m/s, win=7); MAE monitoring only",
            "checkpoint_selection_metric": "val_ssim",
            "checkpoint_selection_mode": "max",
            "ssim_data_range_mps": SSIM_DATA_RANGE_MPS,
            "ssim_win_size": SSIM_WIN_SIZE,
            "training_optimizes_ssim": True,
            "train_loss_formula": "1 - mean(ssim_per_image_torch(y_true, y_pred, detach_pred=False))",
            "ssim_gaussian_weights": False,
            "ssim_use_sample_covariance": True,
            "optimizer": "Adam",
            "architecture": "VantasselAndBhochhibhoya2025 time+frequency CNN plus fixed-overlap differentiable STFT spectrogram (Leiber 2022 Sec. 4 Eq. 8)",
        }
    )
    with open(output_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    history_path = output_dir / "history.csv"
    with open(history_path, "w") as f:
        f.write("epoch,train_mae_mps,train_ssim,val_mae_mps,val_ssim,lr,theta_samples,continuous_hop_samples,n_stft_frames,train_1_minus_ssim_loss\n")

    best_val_ssim = -math.inf
    best_val_mae_at_best_ssim = math.inf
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
            aux_time_weight=args.aux_time_weight if use_aux_heads else 0.0,
            aux_fft_weight=args.aux_fft_weight if use_aux_heads else 0.0,
            aux_spec_weight=args.aux_spec_weight if use_aux_heads else 0.0,
            p_drop_time_branch=args.p_drop_time_branch,
            p_drop_fft_branch=args.p_drop_fft_branch,
            p_drop_spec_branch=args.p_drop_spec_branch,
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
            f"train_SSIM={train_metrics['ssim']:.6f} | "
            f"val_MAE={val_metrics['mae_mps']:.6e} m/s | "
            f"val_SSIM={val_metrics['ssim']:.6f} | "
            f"lr={current_lr:.3e} | "
            f"theta={model.learnable_stft.theta_samples().item():.6f} samples | "
            f"section4_hop={model.learnable_stft.effective_hop_samples().item():.4f} samples | "
            f"STFT_frames={model.learnable_stft.n_frames_for_length(args.expected_time)} | "
            f"epoch_time={time.time() - t0:.1f}s",
            flush=True,
        )

        with open(history_path, "a") as f:
            f.write(
                f"{epoch},{train_metrics['mae_mps']},{train_metrics['ssim']},"
                f"{val_metrics['mae_mps']},{val_metrics['ssim']},{current_lr},"
                f"{model.learnable_stft.theta_samples().item()},"
                f"{model.learnable_stft.effective_hop_samples().item()},"
                f"{model.learnable_stft.n_frames_for_length(args.expected_time)},"
                f"{train_metrics['loss']}\n"
            )

        state = {
            "theta_samples": float(model.learnable_stft.theta_samples().item()),
            "section4_alpha": float(model.learnable_stft.alpha),
            "section4_effective_hop_samples": float(model.learnable_stft.effective_hop_samples().item()),
            "section4_stft_frames": model.learnable_stft.n_frames_for_length(args.expected_time),
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "config": config,
        }
        torch.save(state, output_dir / "last_model.pt")

        # Training optimizes 1-SSIM; select by best validation SSIM.
        # The test set is not involved in checkpoint selection.
        if not math.isfinite(val_metrics["ssim"]):
            raise RuntimeError(f"Non-finite validation SSIM at epoch {epoch}")
        if val_metrics["ssim"] > best_val_ssim:
            best_val_ssim = val_metrics["ssim"]
            best_val_mae_at_best_ssim = val_metrics["mae_mps"]
            best_epoch = epoch
            torch.save(state, output_dir / "best_model.pt")
            print(
                f"  New best model saved at epoch {epoch} | "
                f"best_val_SSIM={best_val_ssim:.6f} | "
                f"val_MAE_at_best_SSIM={best_val_mae_at_best_ssim:.6e} m/s",
                flush=True,
            )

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
    depth_mae, depth_ssim, depth_bias = depthwise_metrics_np(y_true, y_pred)
    test_metrics.update(
        {
            "loss_mae_mps": float(test_eval["loss"]),
            "test_1_minus_ssim": float(1.0 - test_eval["ssim"]),
            "num_test_samples": int(y_true.shape[0]),
            "best_epoch": int(best_epoch),
            "checkpoint_selection_metric": "val_ssim",
            "best_val_ssim": float(best_val_ssim),
            "best_val_mae_mps_at_best_ssim": float(best_val_mae_at_best_ssim),
        }
    )

    print("============================================================")
    print("TEST RESULTS")
    print("============================================================")
    print(f"Best epoch          : {best_epoch}")
    print(f"Best val SSIM       : {best_val_ssim:.6f} (selection metric)")
    print(f"Val MAE at best SSIM: {best_val_mae_at_best_ssim:.6e} m/s")
    print(f"Test MAE            : {test_metrics['mae_mps']:.6e} m/s")
    print(f"Test RMSE           : {test_metrics['rmse_mps']:.6e} m/s")
    print(f"Test SSIM           : {test_metrics['ssim']:.6f}")
    print(f"Test median AE      : {test_metrics['median_absolute_error_mps']:.6e} m/s")
    print(f"Test bias pred-true : {test_metrics['bias_mps_pred_minus_true']:.6e} m/s")
    print(f"Test R2             : {test_metrics['r2']:.6e}")
    if hasattr(model, "get_branch_gates"):
        gates = model.get_branch_gates().detach().cpu().numpy().tolist()
        print(f"Learned branch gates [time, fft, spectrogram]: {gates}")
        test_metrics["learned_branch_gates_time_fft_spectrogram"] = gates
    test_metrics["learned_stft_theta_samples"] = float(model.learnable_stft.theta_samples().item())
    test_metrics["section4_alpha"] = float(model.learnable_stft.alpha)
    test_metrics["section4_effective_hop_samples"] = float(model.learnable_stft.effective_hop_samples().item())
    test_metrics["section4_n_stft_frames"] = model.learnable_stft.n_frames_for_length(args.expected_time)
    print(f"Best-checkpoint learned STFT theta : {test_metrics['learned_stft_theta_samples']:.6f} samples")
    print("============================================================")

    with open(output_dir / "test_metrics.json", "w") as f:
        json.dump(test_metrics, f, indent=2)

    plot_depthwise_metrics(depth_mae, depth_ssim, depth_bias, str(output_dir))
    plot_history(str(history_path), str(output_dir))
    plot_test_predictions(
        y_true,
        y_pred,
        output_dir=str(output_dir / "test_prediction_plots"),
        max_examples=args.max_test_plots,
    )

    if args.save_branch_example:
        save_example_branch_input_figures(
            test_dataset,
            str(output_dir / "branch_input_example"),
            model=model,
            device=device,
            example_index=args.branch_example_index,
            n_spec_freq=n_spec_freq,
            n_spec_frames=n_spec_frames,
            spec_freq_min=args.spec_freq_min,
            spec_freq_max=args.spec_freq_max,
            spec_fs=args.spec_fs,
            spec_nfft=args.spec_nfft,
            expected_time=args.expected_time,
            receiver_after_removal=args.branch_example_receiver,
        )

    if run_branch_permutation:
        perm_report = run_branch_permutation_test(
            model,
            test_loader,
            criterion,
            device,
            str(output_dir / "branch_permutation"),
            repeats=args.perm_repeats,
        )
        with open(output_dir / "branch_permutation_report.json", "w") as f:
            json.dump(perm_report, f, indent=2)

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
        time_preprocess_kwargs = dict(preprocess_kwargs)
        time_preprocess_kwargs.pop("fft_size_eq_time", None)
        real_reports.append(
            predict_real_field_file(
                model,
                args.real_field_raw,
                device,
                str(real_dir),
                "drillfield_June28_raw",
                expected_time=args.expected_time,
                batch_size=args.batch_size,
                time_preprocess_kwargs=dict(time_preprocess_kwargs),
                spec_preprocess_kwargs=dict(spec_preprocess_kwargs),
                spec_kwargs=dict(spec_function_kwargs),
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
                time_preprocess_kwargs=dict(time_preprocess_kwargs),
                spec_preprocess_kwargs=dict(spec_preprocess_kwargs),
                spec_kwargs=dict(spec_function_kwargs),
                max_plots=args.max_real_field_plots,
            )
        )
        with open(real_dir / "real_field_prediction_report.json", "w") as f:
            json.dump(real_reports, f, indent=2)

    print(f"Outputs saved in: {output_dir}")


if __name__ == "__main__":
    main()
