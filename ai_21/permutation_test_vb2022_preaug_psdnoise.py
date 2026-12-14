#!/usr/bin/env python3
"""
Permutation-importance test for the Vantassel et al. (2022) architecture
trained with the VB2025 robust preprocessing + PSD/SNR colored-noise augmentation.

This script is designed for the model trained by:
  train_vantassel_2022_arch_preaug_same_data_psd_snr_noise.py

What it does
------------
1. Loads the trained best_model.pt checkpoint.
2. Loads the synthetic test HDF5 files.
3. Applies the same robust preprocessing used during training:
   DC correction -> repo-style 20 ms cosine taper -> 20-50 Hz Butterworth bandpass
   -> max-abs normalization excluding receivers 11 and 12 -> time+FFT input.
4. Evaluates baseline test MAE/RMSE/MAPE.
5. Runs permutation-importance tests on the actual model input used by this
   architecture: the preprocessed time-wavefield channel.

Permutation tests included
--------------------------
A. Receiver permutation:
   For each receiver, replace that receiver's preprocessed time trace in each
   test sample with the same receiver trace from another randomly selected test sample.

B. Time-window permutation:
   For each time window, replace that preprocessed time window, across all receivers,
   with the same window from another randomly selected test sample.

The 2022 architecture ignores the FFT channel in its forward pass, so the
permutation is intentionally applied to channel 0 only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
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


# ============================================================
# Constants
# ============================================================

FS_HZ = 1000.0
EXPECTED_RECEIVERS = 24
EXPECTED_TIME = 500
EPS = 1e-12

DEFAULT_RECEIVER_DISTANCES_M = np.asarray(
    [23, 21, 19, 17, 15, 13, 11, 9, 7, 5, 3, 1,
      1,  3,  5,  7,  9, 11, 13, 15, 17, 19, 21, 23],
    dtype=np.float64,
)


# ============================================================
# Model architecture copied to match the training script
# ============================================================

def init_keras_he_uniform(module):
    """Closer to Keras kernel_initializer='he_uniform' + zero bias."""
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.kaiming_uniform_(module.weight, a=0.0, mode="fan_in", nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class Vantassel2022ArchitectureTorch(nn.Module):
    """Adapted Vantassel et al. (2022) CNN architecture for the current dataset."""

    def __init__(self):
        super().__init__()

        self.name = "Vantassel2022Architecture_adapted_to_2025_data"
        self.input_shape = (2, 24, 500)
        self.time_input_shape = (1, 24, 500)
        self.output_shape = (20, 50)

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
        # The FFT channel is ignored by design.
        x_time = x[:, 0:1, :, :]

        z = self.encoder(x_time)
        z = self.flatten(z)
        out = self.decoder(z)
        return out.view(-1, self.output_shape[0], self.output_shape[1])


# ============================================================
# Data discovery and target preprocessing
# ============================================================

def discover_hdf5_files(folder: str) -> List[str]:
    folder = str(folder)
    files = sorted(Path(folder).glob("*.hdf5"))
    if len(files) == 0:
        files = sorted(Path(folder).glob("*.h5"))
    if len(files) == 0:
        files = sorted(Path(folder).glob("**/*.hdf5")) + sorted(Path(folder).glob("**/*.h5"))
    if len(files) == 0:
        raise FileNotFoundError(f"No .hdf5 or .h5 files found in {folder}")
    return [str(p) for p in files]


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


def preprocess_vs_one(vs_raw: np.ndarray) -> np.ndarray:
    vs = np.asarray(vs_raw)
    if vs.ndim == 2:
        vs = vs[None, ...]

    vs = truncate_read_files_vs(vs)
    vs = pooling_multi(vs, kernel_size_2d=(4, 4), method="mean")[0]

    if vs.shape != (20, 50):
        raise ValueError(f"Expected Vs target shape (20,50), got {vs.shape}")
    return vs.astype(np.float32)


def preprocess_vs_batch(vs_batch: np.ndarray) -> np.ndarray:
    vs_batch = np.asarray(vs_batch)
    if vs_batch.ndim == 2:
        vs_batch = vs_batch[None, ...]
    return np.stack([preprocess_vs_one(vs_batch[i]) for i in range(vs_batch.shape[0])], axis=0)


# ============================================================
# Waveform preprocessing copied to match the training script
# ============================================================

def standardize_waveform_batch(waveforms, expected_receivers=24, expected_time=500) -> np.ndarray:
    x = np.asarray(waveforms)
    x = np.squeeze(x)

    if x.ndim == 2:
        x = x[None, :, :]

    if x.ndim != 3:
        raise ValueError(f"Expected waveform batch to be 3D after squeeze, got {x.shape}")

    if x.shape[1] == expected_receivers:
        pass
    elif x.shape[2] == expected_receivers:
        x = np.transpose(x, (0, 2, 1))
    else:
        raise ValueError(f"Cannot identify receiver dimension in waveform shape {x.shape}")

    if x.shape[2] > expected_time:
        x = x[:, :, :expected_time]
    elif x.shape[2] < expected_time:
        pad_width = expected_time - x.shape[2]
        x = np.pad(x, ((0, 0), (0, 0), (0, pad_width)), mode="constant")

    return x.astype(np.float32)


def get_dc_corrected(data_np: np.ndarray) -> np.ndarray:
    assert data_np.ndim == 3
    mean = np.mean(data_np, axis=2, keepdims=True)
    return data_np - mean


def cosine_taper(n: int, p: float) -> np.ndarray:
    if p <= 0:
        return np.ones(n, dtype=np.float32)
    if p >= 0.5:
        raise ValueError("Proportion p must be between 0 and 0.5.")
    taper_length = int(p * n)
    if taper_length <= 0:
        return np.ones(n, dtype=np.float32)
    taper = 0.5 * (1 - np.cos(np.linspace(0, np.pi, taper_length)))
    window = np.ones(n, dtype=np.float32)
    window[:taper_length] = taper
    window[-taper_length:] = taper[::-1]
    return window


def apply_taper_repo_style(waveforms: np.ndarray, cosine_taper_ms: float) -> np.ndarray:
    # Matches the training script:
    # window = cosine_taper(T, cosine_taper_ms * 2 / T)
    if cosine_taper_ms <= 0:
        return waveforms.astype(np.float32)
    t = waveforms.shape[-1]
    window = cosine_taper(t, cosine_taper_ms * 2.0 / t)
    return (waveforms * window[np.newaxis, np.newaxis, :]).astype(np.float32)


def butter_bandpass_sos(waveforms: np.ndarray, low_hz: float, high_hz: float, fs: float = 1000.0, order: int = 5) -> np.ndarray:
    sos = scipy.signal.butter(N=order, Wn=[low_hz, high_hz], btype="bandpass", fs=fs, output="sos")
    return scipy.signal.sosfiltfilt(sos, waveforms, axis=-1).astype(np.float32)


def max_abs_normalize_waveform(waveform_batch: np.ndarray, exclude_receivers=None, eps=1e-12) -> np.ndarray:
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
    if n is None:
        n = amplitude.shape[-1]
    fft = np.fft.rfft(amplitude, n=n, axis=-1)
    fft *= 2.0 / min(amplitude.shape[-1], n)
    return fft


def make_time_abs_input_from_processed(waveform_batch: np.ndarray, fft_size_eq_time: bool = False) -> np.ndarray:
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

    return np.transpose(out, (0, 3, 1, 2)).astype(np.float32)


def robust_preprocess_to_model_input_batch(
    waveform_batch: np.ndarray,
    *,
    dc_correction: bool = True,
    cosine_taper_ms: float = 20.0,
    filter_low: float = 20.0,
    filter_high: float = 50.0,
    norm_x_excl_receivers: Sequence[int] = (11, 12),
    fft_size_eq_time: bool = False,
) -> np.ndarray:
    waveform = standardize_waveform_batch(
        waveform_batch,
        expected_receivers=EXPECTED_RECEIVERS,
        expected_time=EXPECTED_TIME,
    )

    if dc_correction:
        waveform = get_dc_corrected(waveform)

    waveform = apply_taper_repo_style(waveform, cosine_taper_ms)
    waveform = butter_bandpass_sos(waveform, low_hz=filter_low, high_hz=filter_high, fs=FS_HZ, order=5)
    waveform = max_abs_normalize_waveform(waveform, exclude_receivers=list(norm_x_excl_receivers))
    x = make_time_abs_input_from_processed(waveform, fft_size_eq_time=fft_size_eq_time)
    return x.astype(np.float32)


# ============================================================
# Loading checkpoint and test arrays
# ============================================================

def load_checkpoint_into_model(checkpoint_path: str, device: torch.device) -> nn.Module:
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = Vantassel2022ArchitectureTorch().to(device)

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict):
        state_dict = checkpoint
    else:
        raise ValueError(f"Unsupported checkpoint format: {type(checkpoint)}")

    if any(k.startswith("module.") for k in state_dict.keys()):
        state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}

    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def load_preprocessed_test_arrays(
    test_dir: str,
    *,
    batch_size_for_preprocess: int = 256,
    max_samples: Optional[int] = None,
    dc_correction: bool = True,
    cosine_taper_ms: float = 20.0,
    filter_low: float = 20.0,
    filter_high: float = 50.0,
    norm_x_excl_receivers: Sequence[int] = (11, 12),
    fft_size_eq_time: bool = False,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    files = discover_hdf5_files(test_dir)

    x_parts = []
    y_parts = []
    total = 0

    print("Loading and preprocessing test data...")
    print(f"Test files: {len(files)}")

    for file_i, file_path in enumerate(files, start=1):
        with h5py.File(file_path, "r") as f:
            wave_ds = f["data_after_utils"]["waveforms_r30"]
            vs_ds = f["data_after_utils"]["vs"]
            n = int(wave_ds.shape[0])

            for start in range(0, n, batch_size_for_preprocess):
                stop = min(start + batch_size_for_preprocess, n)

                if max_samples is not None:
                    remaining = int(max_samples) - total
                    if remaining <= 0:
                        break
                    if stop - start > remaining:
                        stop = start + remaining

                waveforms = np.asarray(wave_ds[start:stop])
                vs_raw = np.asarray(vs_ds[start:stop])

                x_np = robust_preprocess_to_model_input_batch(
                    waveforms,
                    dc_correction=dc_correction,
                    cosine_taper_ms=cosine_taper_ms,
                    filter_low=filter_low,
                    filter_high=filter_high,
                    norm_x_excl_receivers=norm_x_excl_receivers,
                    fft_size_eq_time=fft_size_eq_time,
                )
                y_np = preprocess_vs_batch(vs_raw)

                x_parts.append(x_np.astype(np.float32))
                y_parts.append(y_np.astype(np.float32))

                total += int(x_np.shape[0])

                print(
                    f"  file {file_i:03d}/{len(files):03d} | "
                    f"samples loaded = {total}",
                    flush=True,
                )

        if max_samples is not None and total >= int(max_samples):
            break

    x_all = np.concatenate(x_parts, axis=0).astype(np.float32)
    y_all = np.concatenate(y_parts, axis=0).astype(np.float32)

    print(f"Finished loading test data: x={x_all.shape}, y={y_all.shape}")
    return x_all, y_all, files


# ============================================================
# Metrics and evaluation
# ============================================================

def init_accumulator() -> Dict[str, float]:
    return {
        "n_images": 0,
        "n_pixels": 0,
        "abs_sum": 0.0,
        "sq_sum": 0.0,
        "mape_sum": 0.0,
    }


def update_accumulator(acc: Dict[str, float], y_true: np.ndarray, y_pred: np.ndarray) -> None:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    err = y_pred - y_true
    abs_err = np.abs(err)

    acc["n_images"] += int(y_true.shape[0])
    acc["n_pixels"] += int(y_true.size)
    acc["abs_sum"] += float(np.sum(abs_err))
    acc["sq_sum"] += float(np.sum(err ** 2))
    acc["mape_sum"] += float(np.sum(abs_err / np.maximum(np.abs(y_true), EPS) * 100.0))


def finalize_accumulator(acc: Dict[str, float]) -> Dict[str, float]:
    mae = acc["abs_sum"] / max(acc["n_pixels"], 1)
    mse = acc["sq_sum"] / max(acc["n_pixels"], 1)
    rmse = math.sqrt(mse)
    mape = acc["mape_sum"] / max(acc["n_pixels"], 1)

    return {
        "n_images": int(acc["n_images"]),
        "mae_mps": float(mae),
        "mse_mps2": float(mse),
        "rmse_mps": float(rmse),
        "mape_percent": float(mape),
    }


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    x_all: np.ndarray,
    y_all: np.ndarray,
    *,
    device: torch.device,
    batch_size: int,
    permutation: Optional[Dict[str, object]] = None,
) -> Dict[str, float]:
    model.eval()
    acc = init_accumulator()

    n = int(x_all.shape[0])

    if permutation is not None:
        perm_indices = np.asarray(permutation["perm_indices"], dtype=np.int64)
        if perm_indices.shape[0] != n:
            raise ValueError(f"perm_indices length {perm_indices.shape[0]} != n {n}")
    else:
        perm_indices = None

    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        batch_indices = np.arange(start, stop, dtype=np.int64)

        if permutation is None:
            xb_np = x_all[start:stop]
        else:
            xb_np = x_all[start:stop].copy()
            source_idx = perm_indices[batch_indices]
            kind = permutation["kind"]

            # This model uses channel 0 only.
            ch = 0

            if kind == "receiver":
                r = int(permutation["receiver_index"])
                xb_np[:, ch, r, :] = x_all[source_idx, ch, r, :]

            elif kind == "time_window":
                t0 = int(permutation["start_sample"])
                t1 = int(permutation["stop_sample"])
                xb_np[:, ch, :, t0:t1] = x_all[source_idx, ch, :, t0:t1]

            else:
                raise ValueError(f"Unknown permutation kind: {kind}")

        xb = torch.from_numpy(xb_np).float().to(device, non_blocking=True)
        pred = model(xb).detach().cpu().numpy().astype(np.float32)
        yb = y_all[start:stop]

        update_accumulator(acc, yb, pred)

    return finalize_accumulator(acc)


# ============================================================
# Permutation tests
# ============================================================

def make_not_identity_permutation(rng: np.random.Generator, n: int) -> np.ndarray:
    perm = rng.permutation(n)
    if n > 1 and np.all(perm == np.arange(n)):
        perm = np.roll(perm, 1)
    return perm.astype(np.int64)


def receiver_side(receiver_index: int) -> str:
    if receiver_index <= 11:
        return "left"
    return "right"


def run_receiver_permutation(
    model: nn.Module,
    x_all: np.ndarray,
    y_all: np.ndarray,
    baseline: Dict[str, float],
    *,
    device: torch.device,
    batch_size: int,
    repeats: int,
    seed: int,
    output_dir: Path,
) -> Tuple[np.ndarray, np.ndarray]:
    rows = []
    n = int(x_all.shape[0])

    print("\nRunning receiver permutation test...")

    for r in range(EXPECTED_RECEIVERS):
        for rep in range(repeats):
            rng = np.random.default_rng(seed + 100003 * (r + 1) + 1009 * rep)
            perm_indices = make_not_identity_permutation(rng, n)

            metrics = evaluate_model(
                model,
                x_all,
                y_all,
                device=device,
                batch_size=batch_size,
                permutation={
                    "kind": "receiver",
                    "receiver_index": r,
                    "perm_indices": perm_indices,
                },
            )

            row = {
                "feature_kind": "receiver",
                "receiver_index_0based": r,
                "receiver_number_1based": r + 1,
                "receiver_side": receiver_side(r),
                "receiver_distance_m": float(DEFAULT_RECEIVER_DISTANCES_M[r]),
                "repeat": rep + 1,
                **metrics,
                "delta_mae_mps": metrics["mae_mps"] - baseline["mae_mps"],
                "delta_rmse_mps": metrics["rmse_mps"] - baseline["rmse_mps"],
                "delta_mape_percent": metrics["mape_percent"] - baseline["mape_percent"],
            }
            rows.append(row)

            print(
                f"  receiver {r + 1:02d}/24 | repeat {rep + 1}/{repeats} | "
                f"MAPE={metrics['mape_percent']:.3f}% | "
                f"delta={row['delta_mape_percent']:.3f}%",
                flush=True,
            )

    import pandas as pd
    df = pd.DataFrame(rows)
    df_path = output_dir / "receiver_permutation_importance_long.csv"
    df.to_csv(df_path, index=False)

    summary = (
        df.groupby(
            ["receiver_index_0based", "receiver_number_1based", "receiver_side", "receiver_distance_m"],
            as_index=False,
        )
        .agg(
            mae_mps_mean=("mae_mps", "mean"),
            mae_mps_std=("mae_mps", "std"),
            rmse_mps_mean=("rmse_mps", "mean"),
            rmse_mps_std=("rmse_mps", "std"),
            mape_percent_mean=("mape_percent", "mean"),
            mape_percent_std=("mape_percent", "std"),
            delta_mae_mps_mean=("delta_mae_mps", "mean"),
            delta_mae_mps_std=("delta_mae_mps", "std"),
            delta_mape_percent_mean=("delta_mape_percent", "mean"),
            delta_mape_percent_std=("delta_mape_percent", "std"),
        )
        .sort_values("delta_mape_percent_mean", ascending=False)
    )

    summary_path = output_dir / "receiver_permutation_importance_summary.csv"
    summary.to_csv(summary_path, index=False)

    plot_receiver_importance(summary, output_dir)

    return df, summary


def run_time_window_permutation(
    model: nn.Module,
    x_all: np.ndarray,
    y_all: np.ndarray,
    baseline: Dict[str, float],
    *,
    device: torch.device,
    batch_size: int,
    repeats: int,
    seed: int,
    output_dir: Path,
    time_window_ms: float,
) -> Tuple[np.ndarray, np.ndarray]:
    rows = []
    n = int(x_all.shape[0])

    samples_per_window = max(1, int(round(time_window_ms * FS_HZ / 1000.0)))
    windows = []
    for start in range(0, EXPECTED_TIME, samples_per_window):
        stop = min(start + samples_per_window, EXPECTED_TIME)
        windows.append((start, stop))

    print("\nRunning time-window permutation test...")
    print(f"Time window: {time_window_ms} ms -> {samples_per_window} samples")
    print(f"Number of windows: {len(windows)}")

    for w_i, (t0, t1) in enumerate(windows):
        for rep in range(repeats):
            rng = np.random.default_rng(seed + 200003 * (w_i + 1) + 1009 * rep)
            perm_indices = make_not_identity_permutation(rng, n)

            metrics = evaluate_model(
                model,
                x_all,
                y_all,
                device=device,
                batch_size=batch_size,
                permutation={
                    "kind": "time_window",
                    "start_sample": t0,
                    "stop_sample": t1,
                    "perm_indices": perm_indices,
                },
            )

            row = {
                "feature_kind": "time_window",
                "window_index": w_i,
                "start_sample": t0,
                "stop_sample": t1,
                "start_ms": float(t0 / FS_HZ * 1000.0),
                "stop_ms": float(t1 / FS_HZ * 1000.0),
                "repeat": rep + 1,
                **metrics,
                "delta_mae_mps": metrics["mae_mps"] - baseline["mae_mps"],
                "delta_rmse_mps": metrics["rmse_mps"] - baseline["rmse_mps"],
                "delta_mape_percent": metrics["mape_percent"] - baseline["mape_percent"],
            }
            rows.append(row)

            print(
                f"  window {w_i + 1:02d}/{len(windows):02d} "
                f"({row['start_ms']:.0f}-{row['stop_ms']:.0f} ms) | "
                f"repeat {rep + 1}/{repeats} | "
                f"MAPE={metrics['mape_percent']:.3f}% | "
                f"delta={row['delta_mape_percent']:.3f}%",
                flush=True,
            )

    import pandas as pd
    df = pd.DataFrame(rows)
    df_path = output_dir / "time_window_permutation_importance_long.csv"
    df.to_csv(df_path, index=False)

    summary = (
        df.groupby(["window_index", "start_sample", "stop_sample", "start_ms", "stop_ms"], as_index=False)
        .agg(
            mae_mps_mean=("mae_mps", "mean"),
            mae_mps_std=("mae_mps", "std"),
            rmse_mps_mean=("rmse_mps", "mean"),
            rmse_mps_std=("rmse_mps", "std"),
            mape_percent_mean=("mape_percent", "mean"),
            mape_percent_std=("mape_percent", "std"),
            delta_mae_mps_mean=("delta_mae_mps", "mean"),
            delta_mae_mps_std=("delta_mae_mps", "std"),
            delta_mape_percent_mean=("delta_mape_percent", "mean"),
            delta_mape_percent_std=("delta_mape_percent", "std"),
        )
        .sort_values("delta_mape_percent_mean", ascending=False)
    )

    summary_path = output_dir / "time_window_permutation_importance_summary.csv"
    summary.to_csv(summary_path, index=False)

    plot_time_window_importance(summary, output_dir)

    return df, summary


# ============================================================
# Plotting
# ============================================================

def plot_receiver_importance(summary, output_dir: Path) -> None:
    # Plot in physical receiver order, not sorted by importance.
    s = summary.sort_values("receiver_number_1based")

    x = s["receiver_number_1based"].to_numpy()
    y = s["delta_mape_percent_mean"].to_numpy()
    yerr = s["delta_mape_percent_std"].fillna(0.0).to_numpy()

    plt.figure(figsize=(9, 4.8))
    plt.bar(x, y, yerr=yerr, capsize=3)
    plt.axhline(0.0, linewidth=1)
    plt.xlabel("Receiver number")
    plt.ylabel("Increase in MAPE after permutation (%)")
    plt.title("Receiver permutation importance")
    plt.xticks(x)
    plt.tight_layout()
    plt.savefig(output_dir / "receiver_permutation_importance_delta_mape.png", dpi=300)
    plt.close()

    # Importance vs offset from source.
    plt.figure(figsize=(7, 4.8))
    plt.scatter(s["receiver_distance_m"], y)
    for _, row in s.iterrows():
        plt.text(
            row["receiver_distance_m"],
            row["delta_mape_percent_mean"],
            str(int(row["receiver_number_1based"])),
            fontsize=8,
            ha="center",
            va="bottom",
        )
    plt.axhline(0.0, linewidth=1)
    plt.xlabel("Receiver offset from source (m)")
    plt.ylabel("Increase in MAPE after permutation (%)")
    plt.title("Receiver importance vs source offset")
    plt.tight_layout()
    plt.savefig(output_dir / "receiver_importance_vs_offset_delta_mape.png", dpi=300)
    plt.close()


def plot_time_window_importance(summary, output_dir: Path) -> None:
    s = summary.sort_values("start_ms")

    x = 0.5 * (s["start_ms"].to_numpy() + s["stop_ms"].to_numpy())
    width = s["stop_ms"].to_numpy() - s["start_ms"].to_numpy()
    y = s["delta_mape_percent_mean"].to_numpy()
    yerr = s["delta_mape_percent_std"].fillna(0.0).to_numpy()

    plt.figure(figsize=(9, 4.8))
    plt.bar(x, y, width=0.9 * width, yerr=yerr, capsize=3, align="center")
    plt.axhline(0.0, linewidth=1)
    plt.xlabel("Time after shot (ms)")
    plt.ylabel("Increase in MAPE after permutation (%)")
    plt.title("Time-window permutation importance")
    plt.tight_layout()
    plt.savefig(output_dir / "time_window_permutation_importance_delta_mape.png", dpi=300)
    plt.close()


# ============================================================
# Main
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best_model.pt")
    parser.add_argument("--test_dir", type=str, default="/projects/genfwiml/models_with_waveforms/testing")
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--preprocess_batch_size", type=int, default=256)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--repeats", type=int, default=5)

    parser.add_argument("--expected_time", type=int, default=500)
    parser.add_argument("--dc_correction", action="store_true", default=True)
    parser.add_argument("--no_dc_correction", action="store_true")
    parser.add_argument("--cosine_taper_ms", type=float, default=20.0)
    parser.add_argument("--filter_low", type=float, default=20.0)
    parser.add_argument("--filter_high", type=float, default=50.0)
    parser.add_argument("--norm_x_excl_receivers", type=int, nargs="*", default=[11, 12])
    parser.add_argument("--fft_size_eq_time", action="store_true")

    parser.add_argument("--run_receiver_permutation", action="store_true")
    parser.add_argument("--run_time_window_permutation", action="store_true")
    parser.add_argument("--time_window_ms", type=float, default=50.0)

    return parser.parse_args()


def main():
    args = parse_args()

    if args.expected_time != EXPECTED_TIME:
        raise ValueError("This trained architecture expects --expected_time 500.")

    if not args.run_receiver_permutation and not args.run_time_window_permutation:
        # Default to both when neither is explicitly selected.
        args.run_receiver_permutation = True
        args.run_time_window_permutation = True

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 90)
    print("VB2022 PREAUG PSD/SNR MODEL - PERMUTATION IMPORTANCE")
    print("=" * 90)
    print(f"Device      : {device}")
    print(f"Checkpoint  : {args.checkpoint}")
    print(f"Test dir    : {args.test_dir}")
    print(f"Output dir  : {output_dir}")
    print(f"Repeats     : {args.repeats}")
    print("=" * 90, flush=True)

    config = vars(args).copy()
    config["device"] = str(device)
    config["note"] = (
        "Permutation is applied to channel 0, the robust-preprocessed time-wavefield input, "
        "because the Vantassel 2022 architecture ignores the FFT channel."
    )
    with open(output_dir / "permutation_test_config.json", "w") as f:
        json.dump(config, f, indent=2)

    model = load_checkpoint_into_model(args.checkpoint, device)

    dc_correction = False if args.no_dc_correction else True

    t0 = time.time()
    x_all, y_all, files = load_preprocessed_test_arrays(
        args.test_dir,
        batch_size_for_preprocess=args.preprocess_batch_size,
        max_samples=args.max_samples,
        dc_correction=dc_correction,
        cosine_taper_ms=args.cosine_taper_ms,
        filter_low=args.filter_low,
        filter_high=args.filter_high,
        norm_x_excl_receivers=args.norm_x_excl_receivers,
        fft_size_eq_time=args.fft_size_eq_time,
    )
    print(f"Data loading/preprocessing time: {time.time() - t0:.1f} s")

    with open(output_dir / "test_files.json", "w") as f:
        json.dump(files, f, indent=2)

    print("\nEvaluating baseline...")
    baseline = evaluate_model(
        model,
        x_all,
        y_all,
        device=device,
        batch_size=args.batch_size,
        permutation=None,
    )
    print("Baseline metrics:")
    print(json.dumps(baseline, indent=2))

    with open(output_dir / "baseline_metrics.json", "w") as f:
        json.dump(baseline, f, indent=2)

    if args.run_receiver_permutation:
        run_receiver_permutation(
            model,
            x_all,
            y_all,
            baseline,
            device=device,
            batch_size=args.batch_size,
            repeats=args.repeats,
            seed=args.seed,
            output_dir=output_dir,
        )

    if args.run_time_window_permutation:
        run_time_window_permutation(
            model,
            x_all,
            y_all,
            baseline,
            device=device,
            batch_size=args.batch_size,
            repeats=args.repeats,
            seed=args.seed,
            output_dir=output_dir,
            time_window_ms=args.time_window_ms,
        )

    print("\n" + "=" * 90)
    print("Permutation test completed.")
    print(f"Outputs saved in: {output_dir}")
    print("=" * 90)


if __name__ == "__main__":
    main()
