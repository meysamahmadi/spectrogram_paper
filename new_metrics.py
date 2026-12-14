#!/usr/bin/env python3
"""
new_metrics.py

Evaluate multiple trained FWI Vs-prediction models on synthetic test data using:
  - MAE, MSE, RMSE, MAPE, sMAPE
  - SSIM
  - Pearson image correlation
  - Gradient/interface MAE
  - Depth-wise MAPE
  - Recommended central-window MAPE
  - Prediction-consistency / robustness MAPD

Important correction for proposed spectrogram models:
  ai_16 and ai_19 must use the same spectrogram settings used during training:
      nperseg=128, noverlap=96, nfft=128, freq_min=5 Hz, freq_max=150 Hz, log_scale=50

  ai_16 spectrogram source:
      raw_norm

  ai_19 spectrogram source:
      preband = DC correction + repo-style taper + max-abs normalization, no 20-50 Hz bandpass

This script is designed to run both as a normal Python script and under SLURM.
"""

from __future__ import annotations

import argparse
import inspect
import importlib.util
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd
import scipy.signal as signal
from scipy.ndimage import uniform_filter

import torch
import torch.nn as nn


# ============================================================
# Global constants
# ============================================================
EXPECTED_RECEIVERS = 24
EXPECTED_TIME = 500
FS_HZ = 1000.0

PRED_DEPTH = 20
PRED_WIDTH = 50

EPS_VS = 1e-6

# For SSIM. Your Vs values are in m/s and commonly plotted over about 0-2000 m/s.
SSIM_DATA_RANGE = 2000.0
SSIM_WINDOW_SIZE = 7

# Correct spectrogram settings from ai_16 / ai_19 training SLURM scripts.
DEFAULT_SPEC_CONFIG = {
    "fs": 1000.0,
    "nperseg": 128,
    "noverlap": 96,
    "nfft": 128,
    "freq_min": 5.0,
    "freq_max": 150.0,
    "log_scale": 50.0,
    "normalize": True,
}


# ============================================================
# Model configuration
# ============================================================
def default_model_specs() -> List[Dict[str, object]]:
    return [
        {
            "id": "ai_14",
            "name": "Vantassel 2022",
            "condition": "w/o preprocessing and augmentation",
            "dirs": [
                Path("/projects/genfwiml/meysam/final_runs/ai_14"),
                Path("/projects/genfwiml/meysam/ai_14"),
            ],
            "script_hints": [
                "train_vantassel_2022_arch_same_data.py",
            ],
            "checkpoint_hints": ["best_model.pt", "best_model.pth"],
            "preprocess": "noaug",
            "uses_spec": False,
            "spec_source": None,
            "spec_config": DEFAULT_SPEC_CONFIG,
        },
        {
            "id": "ai_1",
            "name": "Vantassel 2025",
            "condition": "w/o preprocessing and augmentation",
            "dirs": [
                Path("/projects/genfwiml/meysam/final_runs/ai_1"),
                Path("/projects/genfwiml/meysam/ai_1"),
            ],
            "script_hints": [
                "train_vantassel_fwi_original_match.py",
            ],
            "checkpoint_hints": ["best_model.pt", "best_model.pth"],
            "preprocess": "noaug",
            "uses_spec": False,
            "spec_source": None,
            "spec_config": DEFAULT_SPEC_CONFIG,
        },
        {
            "id": "ai_16",
            "name": "Proposed model",
            "condition": "w/o preprocessing and augmentation",
            "dirs": [
                Path("/projects/genfwiml/meysam/final_runs/ai_16"),
                Path("/projects/genfwiml/meysam/ai_16"),
            ],
            "script_hints": [
                "train_vantassel_spectrogram_2dcnn_no_preproc_noaug.py",
            ],
            "checkpoint_hints": ["best_model.pt", "best_model.pth"],
            "preprocess": "noaug",
            "uses_spec": True,
            "spec_source": "raw_norm",
            "spec_config": DEFAULT_SPEC_CONFIG,
        },
        {
            "id": "ai_21",
            "name": "Vantassel 2022",
            "condition": "w/ preprocessing and augmentation",
            "dirs": [
                Path("/projects/genfwiml/meysam/final_runs/ai_21"),
                Path("/projects/genfwiml/meysam/ai_21"),
            ],
            "script_hints": [
                "train_vantassel_2022_arch_preaug_same_data_psd_snr_noise.py",
            ],
            "checkpoint_hints": ["best_model.pt", "best_model.pth"],
            "preprocess": "robust",
            "uses_spec": False,
            "spec_source": None,
            "spec_config": DEFAULT_SPEC_CONFIG,
        },
        {
            "id": "ai_20",
            "name": "Vantassel 2025",
            "condition": "w/ preprocessing and augmentation",
            "dirs": [
                Path("/projects/genfwiml/meysam/final_runs/ai_20"),
                Path("/projects/genfwiml/meysam/ai_20"),
            ],
            "script_hints": [
                "train_vantassel_paper24_preaug_psd_snr_noise.py",
            ],
            "checkpoint_hints": ["best_model.pt", "best_model.pth"],
            "preprocess": "robust",
            "uses_spec": False,
            "spec_source": None,
            "spec_config": DEFAULT_SPEC_CONFIG,
        },
        {
            "id": "ai_19",
            "name": "Proposed model",
            "condition": "w/ preprocessing and augmentation",
            "dirs": [
                Path("/projects/genfwiml/meysam/final_runs/ai_19"),
                Path("/projects/genfwiml/meysam/ai_19"),
            ],
            "script_hints": [
                "train_vantassel_spectrogram_2dcnn_noaux_psd_snr_noise.py",
            ],
            "checkpoint_hints": ["best_model.pt", "best_model.pth"],
            "preprocess": "robust",
            "uses_spec": True,
            "spec_source": "preband",
            "spec_config": DEFAULT_SPEC_CONFIG,
        },
    ]


# ============================================================
# CLI
# ============================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--test_dir",
        type=str,
        default="/projects/genfwiml/models_with_waveforms/testing",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/projects/genfwiml/meysam/test_data_image_similarity_metrics_corrected",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
    )
    parser.add_argument(
        "--max_test_samples",
        type=int,
        default=-1,
        help="Use -1 for the full test set. Use a small number for debugging.",
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=["ai_14", "ai_1", "ai_16", "ai_21", "ai_20", "ai_19"],
        help="Model IDs to evaluate.",
    )
    parser.add_argument(
        "--no_robustness",
        action="store_true",
        help="Skip prediction-consistency MAPD tests.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
    )
    parser.add_argument(
        "--print_every_batches",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--save_predictions",
        action="store_true",
        help="Save all predictions to NPZ files. This can use extra disk space.",
    )

    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is not available.")
    return torch.device(device_arg)


# ============================================================
# Reproducibility
# ============================================================
def set_seed(seed: int = 7) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


# ============================================================
# Spectrogram helpers
# ============================================================
def spectrogram_shape(
    expected_time: int = EXPECTED_TIME,
    *,
    fs: float,
    nperseg: int,
    noverlap: int,
    nfft: int,
    freq_min: Optional[float],
    freq_max: Optional[float],
) -> Tuple[int, int]:
    dummy = np.zeros((1, expected_time), dtype=np.float32)

    freqs, times, _ = signal.stft(
        dummy,
        fs=fs,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        axis=-1,
        boundary=None,
        padded=False,
    )

    mask = np.ones_like(freqs, dtype=bool)

    if freq_min is not None:
        mask &= freqs >= float(freq_min)

    if freq_max is not None:
        mask &= freqs <= float(freq_max)

    return int(np.sum(mask)), int(len(times))


def make_spectrogram_input(
    waveform_batch: np.ndarray,
    spec_config: Dict[str, object],
) -> np.ndarray:
    """
    waveform_batch: (N, 24, 500)
    returns       : (N, 24, F, T_stft)
    """
    freqs, times, zxx = signal.stft(
        waveform_batch,
        fs=float(spec_config["fs"]),
        nperseg=int(spec_config["nperseg"]),
        noverlap=int(spec_config["noverlap"]),
        nfft=int(spec_config["nfft"]),
        axis=-1,
        boundary=None,
        padded=False,
    )

    spec = np.abs(zxx).astype(np.float32)

    mask = np.ones_like(freqs, dtype=bool)

    freq_min = spec_config.get("freq_min", None)
    freq_max = spec_config.get("freq_max", None)

    if freq_min is not None:
        mask &= freqs >= float(freq_min)

    if freq_max is not None:
        mask &= freqs <= float(freq_max)

    spec = spec[:, :, mask, :]

    log_scale = float(spec_config.get("log_scale", 0.0))
    if log_scale > 0:
        spec = np.log1p(log_scale * spec).astype(np.float32)

    if bool(spec_config.get("normalize", True)):
        denom = np.max(np.abs(spec), axis=(1, 2, 3), keepdims=True)
        spec = spec / (denom + 1e-12)

    return spec.astype(np.float32)


# ============================================================
# HDF5 test-data loading
# ============================================================
def find_h5_files(test_dir: Path) -> List[Path]:
    files = []
    files.extend(sorted(test_dir.glob("*.h5")))
    files.extend(sorted(test_dir.glob("*.hdf5")))

    if len(files) == 0:
        files.extend(sorted(test_dir.glob("**/*.h5")))
        files.extend(sorted(test_dir.glob("**/*.hdf5")))

    if len(files) == 0:
        raise FileNotFoundError(f"No HDF5 files found under {test_dir}")

    return files


def list_h5_datasets(h5: h5py.File) -> List[str]:
    names = []

    def visitor(name, obj):
        if isinstance(obj, h5py.Dataset):
            names.append(name)

    h5.visititems(visitor)
    return names


def read_first_existing_dataset(
    h5: h5py.File,
    candidate_names: Sequence[str],
) -> Tuple[np.ndarray, str]:
    for name in candidate_names:
        if name in h5:
            return np.asarray(h5[name]), name

    all_names = list_h5_datasets(h5)

    for candidate in candidate_names:
        candidate_low = candidate.lower().split("/")[-1]
        for name in all_names:
            if candidate_low == name.lower().split("/")[-1]:
                return np.asarray(h5[name]), name

    for candidate in candidate_names:
        candidate_low = candidate.lower().split("/")[-1]
        for name in all_names:
            if candidate_low in name.lower():
                return np.asarray(h5[name]), name

    raise KeyError(
        "Could not find a matching dataset.\n"
        f"Candidate names: {candidate_names}\n"
        f"Available datasets: {all_names[:50]}"
    )


def standardize_waveform_batch(waveforms: np.ndarray) -> np.ndarray:
    """
    Output shape: (N, 24, 500)
    """
    x = np.asarray(waveforms)

    if np.iscomplexobj(x):
        x = np.real(x)

    x = np.squeeze(x)

    if x.ndim == 2:
        x = x[None, :, :]

    if x.ndim != 3:
        raise ValueError(f"Expected waveform array with 3 dimensions, got {x.shape}")

    if x.shape[1] == EXPECTED_RECEIVERS:
        pass
    elif x.shape[2] == EXPECTED_RECEIVERS:
        x = np.transpose(x, (0, 2, 1))
    else:
        raise ValueError(f"Cannot identify receiver dimension in waveform shape {x.shape}")

    if x.shape[2] > EXPECTED_TIME:
        x = x[:, :, :EXPECTED_TIME]
    elif x.shape[2] < EXPECTED_TIME:
        pad = EXPECTED_TIME - x.shape[2]
        x = np.pad(x, ((0, 0), (0, 0), (0, pad)), mode="constant")

    return x.astype(np.float32)


def target_to_20x50(vs: np.ndarray) -> np.ndarray:
    """
    Convert a single target Vs image to (20, 50).

    Common case:
      raw Vs shape = (100, 240)
      crop z=0-20 m, x=5-55 m -> (80, 200)
      average pool 4x4 -> (20, 50)
    """
    y = np.asarray(vs)
    y = np.squeeze(y)

    if y.shape == (20, 50):
        return y.astype(np.float32)

    if y.ndim != 2:
        raise ValueError(f"Expected 2D target image after squeeze, got {y.shape}")

    h, w = y.shape

    if (h, w) == (100, 240):
        crop = y[:80, 20:220]
        out = crop.reshape(20, 4, 50, 4).mean(axis=(1, 3))
        return out.astype(np.float32)

    if (h, w) == (80, 200):
        out = y.reshape(20, 4, 50, 4).mean(axis=(1, 3))
        return out.astype(np.float32)

    if (h, w) == (25, 60):
        out = y[:20, 5:55]
        return out.astype(np.float32)

    if h % 20 == 0 and w % 50 == 0:
        fz = h // 20
        fx = w // 50
        out = y.reshape(20, fz, 50, fx).mean(axis=(1, 3))
        return out.astype(np.float32)

    raise ValueError(f"Do not know how to convert target shape {y.shape} to (20,50)")


def standardize_target_batch(targets: np.ndarray) -> np.ndarray:
    y = np.asarray(targets)
    y = np.squeeze(y)

    if y.ndim == 2:
        y = y[None, :, :]

    if y.ndim == 4 and y.shape[1] == 1:
        y = y[:, 0, :, :]

    if y.ndim != 3:
        raise ValueError(f"Expected target batch with shape (N,H,W), got {y.shape}")

    out = [target_to_20x50(y[i]) for i in range(y.shape[0])]
    return np.stack(out, axis=0).astype(np.float32)


def iter_test_batches(
    test_dir: Path,
    batch_size: int,
    max_samples: Optional[int],
) -> Iterable[Tuple[np.ndarray, np.ndarray, Path]]:
    h5_files = find_h5_files(test_dir)

    waveform_names = [
        "data_after_utils/waveforms_r30",
        "waveforms_r30",
        "waveforms",
        "x",
        "X",
    ]

    target_names = [
        "data_after_utils/vs",
        "vs",
        "y",
        "Y",
        "target",
        "targets",
    ]

    yielded = 0

    for h5_path in h5_files:
        with h5py.File(h5_path, "r") as h5:
            waveforms_raw, waveform_dataset_name = read_first_existing_dataset(h5, waveform_names)
            targets_raw, target_dataset_name = read_first_existing_dataset(h5, target_names)

        waveforms = standardize_waveform_batch(waveforms_raw)
        targets = standardize_target_batch(targets_raw)

        if waveforms.shape[0] != targets.shape[0]:
            raise ValueError(
                f"Waveform/target count mismatch in {h5_path}: "
                f"{waveforms.shape[0]} vs {targets.shape[0]}"
            )

        print(
            f"Loaded {h5_path} | "
            f"waveform dataset={waveform_dataset_name}, shape={waveforms.shape} | "
            f"target dataset={target_dataset_name}, shape={targets.shape}"
        )

        n = waveforms.shape[0]

        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)

            x_batch = waveforms[start:stop]
            y_batch = targets[start:stop]

            if max_samples is not None:
                remaining = max_samples - yielded
                if remaining <= 0:
                    return
                if x_batch.shape[0] > remaining:
                    x_batch = x_batch[:remaining]
                    y_batch = y_batch[:remaining]

            yielded += x_batch.shape[0]
            yield x_batch, y_batch, h5_path


# ============================================================
# Waveform preprocessing
# ============================================================
def max_abs_normalize_waveform(
    waveform_batch: np.ndarray,
    exclude_receivers: Sequence[int] = (11, 12),
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Normalize each sample by max absolute value.
    Excluded receivers are ignored when computing the scale but are still scaled.
    waveform_batch shape: (N, 24, T)
    """
    wf = np.asarray(waveform_batch, dtype=np.float32)

    if exclude_receivers is None:
        exclude_receivers = []

    if len(exclude_receivers) > 0:
        include = [i for i in range(wf.shape[1]) if i not in set(exclude_receivers)]
        ref = wf[:, include, :]
    else:
        ref = wf

    scale = np.max(np.abs(ref), axis=(1, 2), keepdims=True)
    return (wf / (scale + eps)).astype(np.float32)


def cosine_taper_repo_style(n: int, p: float) -> np.ndarray:
    """
    Matches the cosine_taper implementation used in the training scripts.
    """
    if p <= 0:
        return np.ones(n, dtype=np.float32)

    if p >= 0.5:
        raise ValueError("Proportion p must be less than 0.5 for this repo-style taper.")

    taper_length = int(p * n)

    if taper_length <= 0:
        return np.ones(n, dtype=np.float32)

    taper = 0.5 * (1 - np.cos(np.linspace(0, np.pi, taper_length)))

    window = np.ones(n, dtype=np.float32)
    window[:taper_length] = taper
    window[-taper_length:] = taper[::-1]

    return window.astype(np.float32)


def apply_taper_repo_style_batch(
    waveforms: np.ndarray,
    cosine_taper_ms: float = 20.0,
) -> np.ndarray:
    """
    Matches the training scripts:
        window = cosine_taper(T, cosine_taper_ms * 2 / T)
    """
    wf = np.asarray(waveforms, dtype=np.float32)

    if cosine_taper_ms <= 0:
        return wf

    t = wf.shape[-1]
    p = float(cosine_taper_ms) * 2.0 / float(t)
    window = cosine_taper_repo_style(t, p)

    return (wf * window[None, None, :]).astype(np.float32)


def robust_preprocess_waveform_batch(waveform_batch: np.ndarray) -> np.ndarray:
    """
    Robust preprocessing for time/FFT branches:
      DC correction
      repo-style cosine taper
      20-50 Hz 5th-order Butterworth bandpass
      max-abs normalization happens later
    """
    wf = np.asarray(waveform_batch, dtype=np.float32).copy()

    wf = wf - np.mean(wf, axis=2, keepdims=True)

    wf = apply_taper_repo_style_batch(
        wf,
        cosine_taper_ms=20.0,
    )

    sos = signal.butter(
        5,
        [20.0, 50.0],
        btype="bandpass",
        fs=FS_HZ,
        output="sos",
    )

    wf = signal.sosfiltfilt(sos, wf, axis=2).astype(np.float32)
    return wf.astype(np.float32)


def preprocess_waveform_for_spectrogram(
    waveform_batch: np.ndarray,
    spec_source: str,
    preprocess_mode: str,
) -> np.ndarray:
    """
    Return the waveform used only by the spectrogram branch.

    ai_16:
      spec_source = raw_norm

    ai_19:
      spec_source = preband
    """
    wf = standardize_waveform_batch(waveform_batch)
    spec_source = str(spec_source).lower()

    if spec_source == "raw_norm":
        return max_abs_normalize_waveform(wf, exclude_receivers=(11, 12))

    if spec_source == "preband":
        # DC correction + taper + normalization, but NO 20-50 Hz bandpass.
        wf = wf - np.mean(wf, axis=2, keepdims=True)
        wf = apply_taper_repo_style_batch(wf, cosine_taper_ms=20.0)
        wf = max_abs_normalize_waveform(wf, exclude_receivers=(11, 12))
        return wf.astype(np.float32)

    if spec_source == "processed":
        if preprocess_mode == "robust":
            wf = robust_preprocess_waveform_batch(wf)
        wf = max_abs_normalize_waveform(wf, exclude_receivers=(11, 12))
        return wf.astype(np.float32)

    if spec_source == "wideband":
        wf = wf - np.mean(wf, axis=2, keepdims=True)
        wf = apply_taper_repo_style_batch(wf, cosine_taper_ms=20.0)
        sos = signal.butter(
            5,
            [5.0, 120.0],
            btype="bandpass",
            fs=FS_HZ,
            output="sos",
        )
        wf = signal.sosfiltfilt(sos, wf, axis=2).astype(np.float32)
        wf = max_abs_normalize_waveform(wf, exclude_receivers=(11, 12))
        return wf.astype(np.float32)

    raise ValueError(f"Unknown spec_source: {spec_source}")


def rfft_scaled(amplitude: np.ndarray, n: Optional[int] = None) -> np.ndarray:
    """Same rFFT scaling used in the training scripts: rfft * 2 / min(T, n)."""
    if n is None:
        n = amplitude.shape[-1]
    fft = np.fft.rfft(amplitude, n=n, axis=-1)
    fft *= 2.0 / min(amplitude.shape[-1], n)
    return fft


def make_time_fft_inputs(
    waveform_batch: np.ndarray,
    preprocess_mode: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return:
      x2_np  : (N, 2, 24, 500)
      x1_np  : (N, 1, 24, 500)
      wf_time: processed and normalized time waveform, (N,24,500)
    """
    wf = standardize_waveform_batch(waveform_batch)

    if preprocess_mode == "robust":
        wf_time = robust_preprocess_waveform_batch(wf)
    elif preprocess_mode == "noaug":
        wf_time = wf.astype(np.float32)
    else:
        raise ValueError(f"Unknown preprocess mode: {preprocess_mode}")

    wf_time = max_abs_normalize_waveform(wf_time, exclude_receivers=(11, 12))

    t = wf_time.shape[-1]
    fft_abs = np.abs(rfft_scaled(wf_time, n=t)).astype(np.float32)

    x = np.zeros(wf_time.shape + (2,), dtype=np.float32)
    x[..., 0] = wf_time
    x[..., : fft_abs.shape[-1], 1] = fft_abs

    x2_np = np.transpose(x, (0, 3, 1, 2)).astype(np.float32)
    x1_np = x2_np[:, :1, :, :].astype(np.float32)

    return x2_np, x1_np, wf_time


def make_spectrogram_branch_input(
    waveform_batch: np.ndarray,
    model_entry: Dict[str, object],
    wf_time: Optional[np.ndarray] = None,
) -> np.ndarray:
    spec_source = model_entry.get("spec_source", None)
    preprocess_mode = str(model_entry["preprocess"])
    spec_config = model_entry["spec_config"]

    if spec_source is None:
        if wf_time is None:
            _, _, wf_time = make_time_fft_inputs(waveform_batch, preprocess_mode)
        wf_spec = wf_time
    else:
        wf_spec = preprocess_waveform_for_spectrogram(
            waveform_batch,
            spec_source=str(spec_source),
            preprocess_mode=preprocess_mode,
        )

    return make_spectrogram_input(wf_spec, spec_config).astype(np.float32)


# ============================================================
# Robustness transforms
# ============================================================
def shift_waveform_time_batch(waveform_batch: np.ndarray, shift_samples: int) -> np.ndarray:
    wf = np.asarray(waveform_batch, dtype=np.float32)

    if shift_samples == 0:
        return wf.copy()

    out = np.zeros_like(wf, dtype=np.float32)

    if shift_samples > 0:
        if shift_samples < wf.shape[2]:
            out[:, :, shift_samples:] = wf[:, :, :-shift_samples]
    else:
        s = abs(shift_samples)
        if s < wf.shape[2]:
            out[:, :, :-s] = wf[:, :, s:]

    return out.astype(np.float32)


def apply_transform_batch(waveform_batch: np.ndarray, transform_name: str) -> np.ndarray:
    if transform_name == "horizontal_flip":
        return waveform_batch[:, ::-1, :].copy()

    if transform_name == "negate":
        return (-waveform_batch).copy()

    if transform_name.startswith("padding_"):
        ms = int(transform_name.replace("padding_", "").replace("ms", ""))
        shift_samples = int(round(ms * FS_HZ / 1000.0))
        return shift_waveform_time_batch(waveform_batch, shift_samples)

    raise ValueError(f"Unknown transform_name: {transform_name}")


def postprocess_prediction_batch(pred_batch: np.ndarray, transform_name: str) -> np.ndarray:
    if transform_name == "horizontal_flip":
        return pred_batch[:, :, ::-1].copy()
    return pred_batch


# ============================================================
# Dynamic model loading
# ============================================================
def strip_module_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if not any(key.startswith("module.") for key in state_dict.keys()):
        return state_dict
    return {key.replace("module.", "", 1): value for key, value in state_dict.items()}


def get_checkpoint_state_dict(checkpoint) -> Dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"]

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        return checkpoint["state_dict"]

    if isinstance(checkpoint, dict):
        tensor_values = [value for value in checkpoint.values() if torch.is_tensor(value)]
        if len(tensor_values) > 0:
            return checkpoint

    raise ValueError(f"Unsupported checkpoint format: {type(checkpoint)}")


def find_existing_dirs(model_spec: Dict[str, object]) -> List[Path]:
    dirs = [Path(p) for p in model_spec["dirs"] if Path(p).is_dir()]

    if len(dirs) == 0:
        raise FileNotFoundError(
            f"No existing directory found for {model_spec['id']}.\n"
            + "\n".join(str(p) for p in model_spec["dirs"])
        )

    return dirs


def find_checkpoint(model_spec: Dict[str, object]) -> Path:
    dirs = find_existing_dirs(model_spec)
    candidates = []

    for d in dirs:
        for hint in model_spec.get("checkpoint_hints", []):
            p = d / str(hint)
            if p.is_file():
                candidates.append(p)

        candidates.extend(d.glob("**/*.pt"))
        candidates.extend(d.glob("**/*.pth"))

    unique = []
    seen = set()

    for p in candidates:
        rp = p.resolve()
        if rp in seen:
            continue
        seen.add(rp)

        s = str(p).lower()
        name = p.name.lower()

        if "optimizer" in name or "scheduler" in name:
            continue
        if "pred" in s:
            continue

        unique.append(p)

    if len(unique) == 0:
        raise FileNotFoundError(
            f"No checkpoint found for {model_spec['id']} in:\n"
            + "\n".join(str(d) for d in dirs)
        )

    def score(path: Path) -> float:
        name = path.name.lower()
        s = str(path).lower()
        val = 0.0

        if "best_model" in name:
            val += 120
        if "best" in name:
            val += 100
        if "checkpoint" in name:
            val += 30
        if "/final_runs/" in s:
            val += 20

        val += path.stat().st_mtime / 1e12
        return val

    unique = sorted(unique, key=score, reverse=True)
    return unique[0]


def find_python_files(model_spec: Dict[str, object]) -> List[Path]:
    dirs = find_existing_dirs(model_spec)
    candidates = []

    for d in dirs:
        for hint in model_spec.get("script_hints", []):
            p = d / str(hint)
            if p.is_file():
                candidates.append(p)

        candidates.extend(d.glob("*.py"))
        candidates.extend(d.glob("**/*.py"))

    filtered = []

    for p in candidates:
        name = p.name.lower()
        s = str(p).lower()

        if "__pycache__" in s:
            continue
        if name.startswith("run_") or name.startswith("plot_") or name.startswith("make_"):
            continue
        if "slurm" in name:
            continue

        filtered.append(p)

    unique = []
    seen = set()

    for p in filtered:
        rp = p.resolve()
        if rp not in seen:
            unique.append(p)
            seen.add(rp)

    def score(path: Path) -> float:
        name = path.name.lower()
        s = str(path).lower()
        val = 0.0

        for i, hint in enumerate(model_spec.get("script_hints", [])):
            if name == str(hint).lower():
                val += 500 - i

        if "train" in name:
            val += 70
        if "evaluate" in name:
            val += 50
        if "predict" in name:
            val += 35
        if "model" in name:
            val += 25
        if str(model_spec["id"]).lower() in s:
            val += 10
        if "/final_runs/" in s:
            val += 5

        return val

    unique = sorted(unique, key=score, reverse=True)

    if len(unique) == 0:
        raise FileNotFoundError(
            f"No Python scripts found for {model_spec['id']}. "
            "Need the script defining the nn.Module class."
        )

    return unique


def import_module_from_path(py_path: Path):
    py_path = Path(py_path)
    module_name = f"imported_{py_path.stem}_{abs(hash(str(py_path))) % 10**10}"

    spec = importlib.util.spec_from_file_location(module_name, str(py_path))
    module = importlib.util.module_from_spec(spec)

    old_sys_path = list(sys.path)
    sys.path.insert(0, str(py_path.parent))

    try:
        assert spec.loader is not None
        spec.loader.exec_module(module)
    finally:
        sys.path = old_sys_path

    return module


def candidate_model_classes(module, model_spec: Dict[str, object]) -> List[Tuple[float, str, type]]:
    uses_spec = bool(model_spec.get("uses_spec", False))
    classes = []

    for name, obj in inspect.getmembers(module, inspect.isclass):
        if not issubclass(obj, nn.Module):
            continue
        if obj is nn.Module:
            continue
        if obj.__module__ != module.__name__:
            continue

        lname = name.lower()
        score = 0.0

        if uses_spec:
            if "spectrogram" in lname or "spec" in lname:
                score += 300
            else:
                score -= 300
        else:
            if "spectrogram" in lname or "spec" in lname:
                score -= 300

        if "vantassel" in lname:
            score += 50
        if "model" in lname:
            score += 40
        if "architecture" in lname:
            score += 25
        if "cnn" in lname:
            score += 20
        if "torch" in lname:
            score += 10
        if "loss" in lname:
            score -= 500

        classes.append((score, name, obj))

    classes.sort(reverse=True, key=lambda item: item[0])
    return classes


def build_supported_kwargs(cls, base_kwargs: Dict[str, object]) -> Tuple[Dict[str, object], List[str]]:
    sig = inspect.signature(cls)
    params = sig.parameters

    kwargs = {}
    for key, value in base_kwargs.items():
        if key in params:
            kwargs[key] = value

    missing_required = []
    for name, param in params.items():
        if name == "self":
            continue
        if param.default is inspect._empty:
            if param.kind in [
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            ]:
                if name not in kwargs:
                    missing_required.append(name)

    return kwargs, missing_required


def try_instantiate_model_class(
    cls,
    model_spec: Dict[str, object],
    spec_n_freq: int,
    spec_n_frames: int,
) -> Tuple[nn.Module, str]:
    base_kwargs = {
        "spec_n_freq": spec_n_freq,
        "spec_n_frames": spec_n_frames,
        "n_spec_freq": spec_n_freq,
        "n_spec_frames": spec_n_frames,
        "spec_freq_bins": spec_n_freq,
        "spec_time_frames": spec_n_frames,
        "n_freq": spec_n_freq,
        "n_frames": spec_n_frames,
        "spec_shape": (EXPECTED_RECEIVERS, spec_n_freq, spec_n_frames),
        "spec_input_shape": (EXPECTED_RECEIVERS, spec_n_freq, spec_n_frames),
        "use_branch_gates": True,
        "use_aux_heads": False,
        "branch_dropout_p": 0.0,
        "use_branch_dropout": False,
    }

    uses_spec = bool(model_spec.get("uses_spec", False))
    attempts = []

    if uses_spec:
        attempts.append(
            (
                "keyword_spec_args_with_flags",
                lambda: cls(
                    spec_n_freq=spec_n_freq,
                    spec_n_frames=spec_n_frames,
                    use_branch_gates=True,
                    use_aux_heads=False,
                ),
            )
        )
        attempts.append(
            (
                "keyword_spec_args",
                lambda: cls(spec_n_freq=spec_n_freq, spec_n_frames=spec_n_frames),
            )
        )
        attempts.append(
            (
                "positional_spec_args",
                lambda: cls(spec_n_freq, spec_n_frames),
            )
        )
    else:
        attempts.append(("no_args", lambda: cls()))

    try:
        supported_kwargs, missing_required = build_supported_kwargs(cls, base_kwargs)
        if len(missing_required) == 0:
            attempts.append(("signature_supported_kwargs", lambda: cls(**supported_kwargs)))
    except Exception:
        pass

    attempts.append(("no_args_last", lambda: cls()))

    errors = []
    for attempt_name, maker in attempts:
        try:
            model = maker()
            return model, attempt_name
        except Exception as exc:
            errors.append(f"{attempt_name}: {exc}")

    raise RuntimeError("; ".join(errors))


def normalize_model_output(y):
    if isinstance(y, (tuple, list)):
        y = y[0]

    if not torch.is_tensor(y):
        y = torch.as_tensor(y)

    if y.ndim == 4 and y.shape[1] == 1:
        y = y[:, 0, :, :]

    return y


def try_forward_modes(
    model: nn.Module,
    model_spec: Dict[str, object],
    device: torch.device,
    spec_n_freq: int,
    spec_n_frames: int,
) -> Tuple[str, Tuple[int, ...]]:
    dummy_x2 = torch.zeros(
        1,
        2,
        EXPECTED_RECEIVERS,
        EXPECTED_TIME,
        dtype=torch.float32,
        device=device,
    )

    dummy_x1 = torch.zeros(
        1,
        1,
        EXPECTED_RECEIVERS,
        EXPECTED_TIME,
        dtype=torch.float32,
        device=device,
    )

    dummy_spec = torch.zeros(
        1,
        EXPECTED_RECEIVERS,
        spec_n_freq,
        spec_n_frames,
        dtype=torch.float32,
        device=device,
    )

    if bool(model_spec.get("uses_spec", False)):
        attempts = [
            ("x2_and_x_spec", lambda: model(dummy_x2, dummy_spec)),
            ("x1_and_x_spec", lambda: model(dummy_x1, dummy_spec)),
            ("x2_only", lambda: model(dummy_x2)),
            ("x1_only", lambda: model(dummy_x1)),
        ]
    else:
        attempts = [
            ("x2_only", lambda: model(dummy_x2)),
            ("x1_only", lambda: model(dummy_x1)),
            ("x2_and_x_spec", lambda: model(dummy_x2, dummy_spec)),
            ("x1_and_x_spec", lambda: model(dummy_x1, dummy_spec)),
        ]

    errors = []

    for mode_name, call in attempts:
        try:
            with torch.no_grad():
                y = call()
            y = normalize_model_output(y)

            if y.ndim == 3:
                return mode_name, tuple(y.shape)

            errors.append(f"{mode_name}: output shape {tuple(y.shape)}")
        except Exception as exc:
            errors.append(f"{mode_name}: {exc}")

    raise RuntimeError("; ".join(errors))


def load_model_from_folder(
    model_spec: Dict[str, object],
    device: torch.device,
) -> Dict[str, object]:
    model_id = str(model_spec["id"])
    spec_config = model_spec["spec_config"]
    spec_n_freq, spec_n_frames = spectrogram_shape(
        EXPECTED_TIME,
        fs=float(spec_config["fs"]),
        nperseg=int(spec_config["nperseg"]),
        noverlap=int(spec_config["noverlap"]),
        nfft=int(spec_config["nfft"]),
        freq_min=spec_config.get("freq_min", None),
        freq_max=spec_config.get("freq_max", None),
    )

    checkpoint_path = find_checkpoint(model_spec)

    print("\n" + "=" * 100)
    print(f"Loading {model_id} | {model_spec['name']} | {model_spec['condition']}")
    print(f"Uses spectrogram : {model_spec.get('uses_spec', False)}")
    print(f"Spec source      : {model_spec.get('spec_source', None)}")
    print(f"Spec shape       : F={spec_n_freq}, T={spec_n_frames}")
    print(f"Checkpoint       : {checkpoint_path}")

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)

    state_dict = strip_module_prefix(get_checkpoint_state_dict(checkpoint))
    py_files = find_python_files(model_spec)

    errors = []

    for py_path in py_files:
        try:
            module = import_module_from_path(py_path)
        except Exception as exc:
            errors.append(f"{py_path}: import failed: {exc}")
            continue

        classes = candidate_model_classes(module, model_spec)

        for score, class_name, cls in classes:
            try:
                model, instantiate_mode = try_instantiate_model_class(
                    cls,
                    model_spec,
                    spec_n_freq,
                    spec_n_frames,
                )
                model = model.to(device)

                # Use strict loading only. This prevents accidentally evaluating the wrong class.
                model.load_state_dict(state_dict, strict=True)
                model.eval()

                forward_mode, dummy_shape = try_forward_modes(
                    model,
                    model_spec,
                    device,
                    spec_n_freq,
                    spec_n_frames,
                )

                print(f"Loaded class      : {class_name}")
                print(f"From script       : {py_path}")
                print(f"Class score       : {score:.1f}")
                print(f"Instantiate mode  : {instantiate_mode}")
                print(f"Forward mode      : {forward_mode}")
                print(f"Strict load       : True")
                print(f"Dummy output shape: {dummy_shape}")

                return {
                    "id": model_id,
                    "name": model_spec["name"],
                    "condition": model_spec["condition"],
                    "preprocess": model_spec["preprocess"],
                    "uses_spec": bool(model_spec.get("uses_spec", False)),
                    "spec_source": model_spec.get("spec_source", None),
                    "spec_config": spec_config,
                    "spec_n_freq": spec_n_freq,
                    "spec_n_frames": spec_n_frames,
                    "model": model,
                    "checkpoint": checkpoint_path,
                    "script": py_path,
                    "class_name": class_name,
                    "instantiate_mode": instantiate_mode,
                    "forward_mode": forward_mode,
                    "strict_load": True,
                }

            except Exception as exc:
                errors.append(f"{py_path}::{class_name}: {exc}")

    print("\nCould not auto-load model.")
    print("Most useful errors:")
    for err in errors[:80]:
        print("  ", err)

    raise RuntimeError(f"Could not find a matching nn.Module class for {model_id}.")


@torch.no_grad()
def predict_batch(
    model_entry: Dict[str, object],
    waveform_batch: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    x2_np, x1_np, wf_time = make_time_fft_inputs(
        waveform_batch,
        preprocess_mode=str(model_entry["preprocess"]),
    )

    x2 = torch.from_numpy(x2_np).float().to(device)
    x1 = torch.from_numpy(x1_np).float().to(device)

    model = model_entry["model"]
    mode = str(model_entry["forward_mode"])

    if mode == "x2_only":
        y = model(x2)
    elif mode == "x1_only":
        y = model(x1)
    elif mode in {"x2_and_x_spec", "x1_and_x_spec"}:
        x_spec_np = make_spectrogram_branch_input(waveform_batch, model_entry, wf_time=wf_time)
        x_spec = torch.from_numpy(x_spec_np).float().to(device)

        if mode == "x2_and_x_spec":
            y = model(x2, x_spec)
        else:
            y = model(x1, x_spec)
    else:
        raise ValueError(f"Unknown forward mode: {mode}")

    y = normalize_model_output(y)
    y = y.detach().cpu().numpy()

    if y.ndim != 3:
        raise ValueError(f"Expected prediction shape (N,H,W), got {y.shape}")

    return y.astype(np.float32)


# ============================================================
# Metrics
# ============================================================
def ssim_one_image(
    pred: np.ndarray,
    true: np.ndarray,
    data_range: float = SSIM_DATA_RANGE,
    window_size: int = SSIM_WINDOW_SIZE,
) -> float:
    pred = pred.astype(np.float64)
    true = true.astype(np.float64)

    k1 = 0.01
    k2 = 0.03
    c1 = (k1 * data_range) ** 2
    c2 = (k2 * data_range) ** 2

    mu_x = uniform_filter(pred, size=window_size, mode="reflect")
    mu_y = uniform_filter(true, size=window_size, mode="reflect")

    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = uniform_filter(pred * pred, size=window_size, mode="reflect") - mu_x2
    sigma_y2 = uniform_filter(true * true, size=window_size, mode="reflect") - mu_y2
    sigma_xy = uniform_filter(pred * true, size=window_size, mode="reflect") - mu_xy

    numerator = (2 * mu_xy + c1) * (2 * sigma_xy + c2)
    denominator = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)

    ssim_map = numerator / (denominator + 1e-12)
    return float(np.nanmean(ssim_map))


def ssim_batch(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    vals = [ssim_one_image(pred[i], true[i]) for i in range(pred.shape[0])]
    return np.asarray(vals, dtype=np.float64)


def pearson_batch(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    vals = []

    for i in range(pred.shape[0]):
        a = pred[i].reshape(-1).astype(np.float64)
        b = true[i].reshape(-1).astype(np.float64)

        a = a - np.mean(a)
        b = b - np.mean(b)

        denom = np.sqrt(np.sum(a * a) * np.sum(b * b))

        if denom <= 0:
            vals.append(np.nan)
        else:
            vals.append(float(np.sum(a * b) / denom))

    return np.asarray(vals, dtype=np.float64)


def gradient_mae_batch(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    vals = []

    for i in range(pred.shape[0]):
        pz, px = np.gradient(pred[i].astype(np.float64))
        tz, tx = np.gradient(true[i].astype(np.float64))

        val = 0.5 * (
            np.mean(np.abs(px - tx))
            + np.mean(np.abs(pz - tz))
        )
        vals.append(float(val))

    return np.asarray(vals, dtype=np.float64)


def init_metric_accumulator() -> Dict[str, float]:
    return {
        "n_images": 0,
        "n_pixels": 0,
        "mae_sum": 0.0,
        "mse_sum": 0.0,
        "mape_sum": 0.0,
        "smape_sum": 0.0,
        "ssim_sum": 0.0,
        "pearson_sum": 0.0,
        "grad_mae_sum": 0.0,
        "mape_0_5_sum": 0.0,
        "mape_5_10_sum": 0.0,
        "mape_10_15_sum": 0.0,
        "mape_15_20_sum": 0.0,
        "mape_reliable_40x15_sum": 0.0,
        "mapd_horizontal_flip_sum": 0.0,
        "mapd_negate_sum": 0.0,
        "mapd_padding_15ms_sum": 0.0,
        "mapd_padding_30ms_sum": 0.0,
    }


def update_accuracy_metrics(
    acc: Dict[str, float],
    pred: np.ndarray,
    true: np.ndarray,
) -> None:
    pred = pred.astype(np.float64)
    true = true.astype(np.float64)

    abs_err = np.abs(pred - true)
    sq_err = (pred - true) ** 2

    denom_mape = np.maximum(np.abs(true), EPS_VS)
    mape = abs_err / denom_mape * 100.0

    denom_smape = np.maximum((np.abs(pred) + np.abs(true)) / 2.0, EPS_VS)
    smape = abs_err / denom_smape * 100.0

    n_images = pred.shape[0]
    n_pixels = pred.size

    acc["n_images"] += n_images
    acc["n_pixels"] += n_pixels

    acc["mae_sum"] += float(np.sum(abs_err))
    acc["mse_sum"] += float(np.sum(sq_err))
    acc["mape_sum"] += float(np.sum(mape))
    acc["smape_sum"] += float(np.sum(smape))

    acc["ssim_sum"] += float(np.nansum(ssim_batch(pred, true)))
    acc["pearson_sum"] += float(np.nansum(pearson_batch(pred, true)))
    acc["grad_mae_sum"] += float(np.nansum(gradient_mae_batch(pred, true)))

    depth_slices = {
        "mape_0_5_sum": slice(0, 5),
        "mape_5_10_sum": slice(5, 10),
        "mape_10_15_sum": slice(10, 15),
        "mape_15_20_sum": slice(15, 20),
    }

    for key, sl in depth_slices.items():
        vals = np.mean(mape[:, sl, :], axis=(1, 2))
        acc[key] += float(np.nansum(vals))

    # 40 m x 15 m center window: full width=50 m, rows=0:15 m, cols=5:45 m.
    reliable_vals = np.mean(mape[:, 0:15, 5:45], axis=(1, 2))
    acc["mape_reliable_40x15_sum"] += float(np.nansum(reliable_vals))


def update_mapd_metric(
    acc: Dict[str, float],
    key: str,
    aug_pred: np.ndarray,
    base_pred: np.ndarray,
) -> None:
    aug_pred = aug_pred.astype(np.float64)
    base_pred = base_pred.astype(np.float64)

    mapd = (
        np.abs(aug_pred - base_pred)
        / np.maximum(np.abs(base_pred), EPS_VS)
        * 100.0
    )

    vals = np.mean(mapd, axis=(1, 2))
    acc[key] += float(np.nansum(vals))


def finalize_metrics(
    model_entry: Dict[str, object],
    acc: Dict[str, float],
    run_robustness: bool,
) -> Dict[str, object]:
    n_images = int(acc["n_images"])
    n_pixels = int(acc["n_pixels"])

    mae = acc["mae_sum"] / n_pixels
    mse = acc["mse_sum"] / n_pixels
    rmse = float(np.sqrt(mse))

    row = {
        "model_id": model_entry["id"],
        "model": model_entry["name"],
        "condition": model_entry["condition"],
        "n_test_images": n_images,
        "MAE_mps": mae,
        "MSE_mps2": mse,
        "RMSE_mps": rmse,
        "MAPE_percent": acc["mape_sum"] / n_pixels,
        "sMAPE_percent": acc["smape_sum"] / n_pixels,
        "SSIM_mean": acc["ssim_sum"] / n_images,
        "Pearson_r_mean": acc["pearson_sum"] / n_images,
        "Gradient_MAE_mps_per_m": acc["grad_mae_sum"] / n_images,
        "MAPE_0_5m_percent": acc["mape_0_5_sum"] / n_images,
        "MAPE_5_10m_percent": acc["mape_5_10_sum"] / n_images,
        "MAPE_10_15m_percent": acc["mape_10_15_sum"] / n_images,
        "MAPE_15_20m_percent": acc["mape_15_20_sum"] / n_images,
        "MAPE_recommended_40m_by_15m_percent": acc["mape_reliable_40x15_sum"] / n_images,
    }

    if run_robustness:
        row["MAPD_horizontal_flip_percent"] = acc["mapd_horizontal_flip_sum"] / n_images
        row["MAPD_negate_percent"] = acc["mapd_negate_sum"] / n_images
        row["MAPD_padding_15ms_percent"] = acc["mapd_padding_15ms_sum"] / n_images
        row["MAPD_padding_30ms_percent"] = acc["mapd_padding_30ms_sum"] / n_images
        row["MAPD_avg_all_percent"] = float(np.mean([
            row["MAPD_horizontal_flip_percent"],
            row["MAPD_negate_percent"],
            row["MAPD_padding_15ms_percent"],
            row["MAPD_padding_30ms_percent"],
        ]))
        row["MAPD_avg_excluding_flip_percent"] = float(np.mean([
            row["MAPD_negate_percent"],
            row["MAPD_padding_15ms_percent"],
            row["MAPD_padding_30ms_percent"],
        ]))

    row["uses_spec"] = bool(model_entry.get("uses_spec", False))
    row["spec_source"] = model_entry.get("spec_source", None)
    row["spec_n_freq"] = model_entry.get("spec_n_freq", None)
    row["spec_n_frames"] = model_entry.get("spec_n_frames", None)
    row["checkpoint"] = str(model_entry["checkpoint"])
    row["script"] = str(model_entry["script"])
    row["class_name"] = model_entry["class_name"]
    row["forward_mode"] = model_entry["forward_mode"]
    row["strict_load"] = model_entry["strict_load"]

    return row


# ============================================================
# Evaluation
# ============================================================
def evaluate_one_model(
    model_entry: Dict[str, object],
    test_dir: Path,
    batch_size: int,
    max_samples: Optional[int],
    run_robustness: bool,
    device: torch.device,
    print_every_batches: int,
    save_predictions: bool,
    output_dir: Path,
) -> Dict[str, object]:
    model_id = str(model_entry["id"])

    print("\n" + "#" * 100)
    print(f"Evaluating {model_id} | {model_entry['name']} | {model_entry['condition']}")
    print(f"preprocess={model_entry['preprocess']} | uses_spec={model_entry['uses_spec']} | spec_source={model_entry['spec_source']}")
    print("#" * 100)

    acc = init_metric_accumulator()

    saved_pred_chunks = []
    saved_true_chunks = []

    t0 = time.time()

    for batch_i, (waveforms, targets, h5_path) in enumerate(
        iter_test_batches(test_dir, batch_size=batch_size, max_samples=max_samples)
    ):
        pred = predict_batch(model_entry, waveforms, device)

        if pred.shape != targets.shape:
            raise ValueError(
                f"Prediction/target shape mismatch for {model_id}: "
                f"pred={pred.shape}, target={targets.shape}"
            )

        update_accuracy_metrics(acc, pred, targets)

        if save_predictions:
            saved_pred_chunks.append(pred.astype(np.float32))
            saved_true_chunks.append(targets.astype(np.float32))

        if run_robustness:
            transforms = [
                ("horizontal_flip", "mapd_horizontal_flip_sum"),
                ("negate", "mapd_negate_sum"),
                ("padding_15ms", "mapd_padding_15ms_sum"),
                ("padding_30ms", "mapd_padding_30ms_sum"),
            ]

            for transform_name, acc_key in transforms:
                wf_aug = apply_transform_batch(waveforms, transform_name)
                pred_aug = predict_batch(model_entry, wf_aug, device)
                pred_aug = postprocess_prediction_batch(pred_aug, transform_name)
                update_mapd_metric(acc, acc_key, pred_aug, pred)

        if batch_i % max(print_every_batches, 1) == 0:
            elapsed_min = (time.time() - t0) / 60.0
            print(
                f"{model_id}: batch={batch_i:04d}, "
                f"images={int(acc['n_images'])}, elapsed={elapsed_min:.1f} min"
            )

    row = finalize_metrics(model_entry, acc, run_robustness=run_robustness)

    print(f"Finished {model_id}")
    print(f"  MAE  = {row['MAE_mps']:.3f} m/s")
    print(f"  MAPE = {row['MAPE_percent']:.3f} %")
    print(f"  SSIM = {row['SSIM_mean']:.4f}")

    if save_predictions:
        pred_all = np.concatenate(saved_pred_chunks, axis=0)
        true_all = np.concatenate(saved_true_chunks, axis=0)
        pred_path = output_dir / f"{model_id}_test_predictions_and_targets.npz"
        np.savez_compressed(pred_path, pred=pred_all, true=true_all)
        print(f"Saved predictions: {pred_path}")

    return row


# ============================================================
# Output tables
# ============================================================
def make_output_tables(
    results_df: pd.DataFrame,
    run_robustness: bool,
    model_order: Sequence[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame]]:
    order_map = {model_id: i for i, model_id in enumerate(model_order)}
    results_df = results_df.copy()
    results_df["_order"] = results_df["model_id"].map(order_map)
    results_df = results_df.sort_values("_order").drop(columns="_order")

    main_cols = [
        "model_id",
        "model",
        "condition",
        "n_test_images",
        "MAE_mps",
        "MSE_mps2",
        "RMSE_mps",
        "MAPE_percent",
        "sMAPE_percent",
        "SSIM_mean",
        "Pearson_r_mean",
        "Gradient_MAE_mps_per_m",
        "MAPE_recommended_40m_by_15m_percent",
        "uses_spec",
        "spec_source",
        "spec_n_freq",
        "spec_n_frames",
    ]

    depth_cols = [
        "model_id",
        "model",
        "condition",
        "MAPE_0_5m_percent",
        "MAPE_5_10m_percent",
        "MAPE_10_15m_percent",
        "MAPE_15_20m_percent",
    ]

    main_table = results_df[main_cols].copy()
    depth_table = results_df[depth_cols].copy()

    robust_table = None
    if run_robustness:
        robust_cols = [
            "model_id",
            "model",
            "condition",
            "MAPD_horizontal_flip_percent",
            "MAPD_negate_percent",
            "MAPD_padding_15ms_percent",
            "MAPD_padding_30ms_percent",
            "MAPD_avg_all_percent",
            "MAPD_avg_excluding_flip_percent",
        ]
        robust_table = results_df[robust_cols].copy()

    return main_table, depth_table, robust_table


def print_table(title: str, df: pd.DataFrame) -> None:
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)

    with pd.option_context(
        "display.max_columns",
        None,
        "display.width",
        220,
        "display.max_colwidth",
        120,
    ):
        print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


def save_json_safe(obj, path: Path) -> None:
    def convert(x):
        if isinstance(x, Path):
            return str(x)
        if isinstance(x, np.integer):
            return int(x)
        if isinstance(x, np.floating):
            return float(x)
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, torch.device):
            return str(x)
        raise TypeError(f"Object of type {type(x)} is not JSON serializable")

    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=convert)


# ============================================================
# Main
# ============================================================
def main() -> None:
    args = parse_args()
    set_seed(7)

    device = resolve_device(args.device)
    test_dir = Path(args.test_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    run_robustness = not bool(args.no_robustness)
    max_samples = None if args.max_test_samples is None or args.max_test_samples < 0 else int(args.max_test_samples)

    print("=" * 100)
    print("new_metrics.py")
    print("=" * 100)
    print(f"Start time     : {time.ctime()}")
    print(f"Python         : {sys.executable}")
    print(f"PyTorch        : {torch.__version__}")
    print(f"CUDA available : {torch.cuda.is_available()}")
    print(f"Device         : {device}")
    if device.type == "cuda":
        print(f"GPU            : {torch.cuda.get_device_name(0)}")
    print(f"Test dir       : {test_dir}")
    print(f"Output dir     : {output_dir}")
    print(f"Batch size     : {args.batch_size}")
    print(f"Max samples    : {max_samples}")
    print(f"Robustness MAPD: {run_robustness}")
    print(f"Models         : {args.models}")

    spec_n_freq, spec_n_frames = spectrogram_shape(
        EXPECTED_TIME,
        fs=DEFAULT_SPEC_CONFIG["fs"],
        nperseg=DEFAULT_SPEC_CONFIG["nperseg"],
        noverlap=DEFAULT_SPEC_CONFIG["noverlap"],
        nfft=DEFAULT_SPEC_CONFIG["nfft"],
        freq_min=DEFAULT_SPEC_CONFIG["freq_min"],
        freq_max=DEFAULT_SPEC_CONFIG["freq_max"],
    )
    print(
        "Correct spectrogram config: "
        f"nperseg={DEFAULT_SPEC_CONFIG['nperseg']}, "
        f"noverlap={DEFAULT_SPEC_CONFIG['noverlap']}, "
        f"nfft={DEFAULT_SPEC_CONFIG['nfft']}, "
        f"freq={DEFAULT_SPEC_CONFIG['freq_min']}-{DEFAULT_SPEC_CONFIG['freq_max']} Hz, "
        f"log_scale={DEFAULT_SPEC_CONFIG['log_scale']}, "
        f"shape=(24,{spec_n_freq},{spec_n_frames})"
    )

    specs_all = default_model_specs()
    spec_by_id = {str(spec["id"]): spec for spec in specs_all}

    missing = [model_id for model_id in args.models if model_id not in spec_by_id]
    if missing:
        raise ValueError(f"Unknown model IDs requested: {missing}")

    specs = [spec_by_id[model_id] for model_id in args.models]

    loaded_models = {}
    load_info = []

    for spec in specs:
        entry = load_model_from_folder(spec, device=device)
        loaded_models[entry["id"]] = entry
        load_info.append({k: v for k, v in entry.items() if k != "model"})

    save_json_safe(load_info, output_dir / "model_load_info.json")

    rows = []

    for spec in specs:
        model_id = str(spec["id"])
        row = evaluate_one_model(
            loaded_models[model_id],
            test_dir=test_dir,
            batch_size=int(args.batch_size),
            max_samples=max_samples,
            run_robustness=run_robustness,
            device=device,
            print_every_batches=int(args.print_every_batches),
            save_predictions=bool(args.save_predictions),
            output_dir=output_dir,
        )
        rows.append(row)

        if device.type == "cuda":
            torch.cuda.empty_cache()

    results_df = pd.DataFrame(rows)

    model_order = [str(spec["id"]) for spec in specs]
    main_table, depth_table, robust_table = make_output_tables(
        results_df,
        run_robustness=run_robustness,
        model_order=model_order,
    )

    out_full = output_dir / "test_data_all_metrics_full.csv"
    out_main = output_dir / "test_data_main_metrics_table.csv"
    out_depth = output_dir / "test_data_depthwise_mape_table.csv"
    out_robust = output_dir / "test_data_robustness_mapd_table.csv"

    results_df.to_csv(out_full, index=False)
    main_table.to_csv(out_main, index=False)
    depth_table.to_csv(out_depth, index=False)

    if robust_table is not None:
        robust_table.to_csv(out_robust, index=False)

    print_table("MAIN TEST-DATA COMPARISON", main_table)
    print_table("DEPTH-WISE MAPE COMPARISON", depth_table)

    if robust_table is not None:
        print_table("PREDICTION ROBUSTNESS / MAPD COMPARISON", robust_table)

    print("\nSaved files:")
    print(out_full)
    print(out_main)
    print(out_depth)
    if robust_table is not None:
        print(out_robust)
    print(output_dir / "model_load_info.json")

    print(f"\nEnd time: {time.ctime()}")


if __name__ == "__main__":
    main()
