#!/usr/bin/env python3
"""
Run common prediction exports for all six AI models on OCT real-field data.

This script creates one common output tree:

common_out_dir/
  robustness/oct_array4_all_models/
  seven_arrays/all_models/
  five_shots_vs_stacked/all_models/

Key point for this version:
  The robustness test uses OCT Array 4, not the older drillfield_June28 raw/lisousi
  files. By default it uses sample index 3 from real_prediction_waveforms_model_independent.npz
  because Array 4 is zero-based index 3.

Models included:
  ai_14 : Vantassel 2022, no preprocessing/augmentation, time branch only
  ai_1  : Vantassel 2025, no preprocessing/augmentation, time+FFT
  ai_16 : proposed spectrogram model, no preprocessing/augmentation, time+FFT+spec
  ai_21 : Vantassel 2022, robust preprocessing/augmentation-trained, time branch only
  ai_20 : Vantassel 2025, robust preprocessing/augmentation-trained, time+FFT
  ai_19 : proposed spectrogram model, robust preprocessing/augmentation-trained, time+FFT+spec

Training-time augmentation is NOT applied during inference. Only the matching inference
preprocessing/input construction is applied for each model.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import scipy.signal

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

import torch
import torch.nn as nn


# ============================================================
# Constants
# ============================================================
EXPECTED_RECEIVERS = 24
EXPECTED_TIME = 500
FS_HZ = 1000.0

DISTANCE_MIN = 5.0
DISTANCE_MAX = 55.0
DEPTH_MIN = 0.0
DEPTH_MAX = 20.0
IMAGE_EXTENT = [DISTANCE_MIN, DISTANCE_MAX, DEPTH_MAX, DEPTH_MIN]

# Spectrogram settings for ai_16 and ai_19.
SPEC_FS = 1000.0
SPEC_NPERSEG = 128
SPEC_NOVERLAP = 96
SPEC_NFFT = 128
SPEC_FREQ_MIN = 5.0
SPEC_FREQ_MAX = 150.0
SPEC_LOG_SCALE = 50.0
SPEC_NORMALIZE = True

# Common robust preprocessing settings for ai_21, ai_20, ai_19 time/FFT branch.
DC_CORRECTION = True
COSINE_TAPER_MS = 20.0
FILTER_LOW_HZ = 20.0
FILTER_HIGH_HZ = 50.0
NORM_EXCL_RECEIVERS = (11, 12)
FFT_SIZE_EQ_TIME = False

# ai_19 spectrogram branch uses preband by default.
SPEC_SOURCE_AI19 = "preband"
SPEC_FILTER_LOW = 5.0
SPEC_FILTER_HIGH = 120.0

DEFAULT_COMMON_OUT_DIR = Path("/projects/genfwiml/meysam/common_ai_prediction_outputs")
DEFAULT_OCT_ARRAYS_NPZ = Path("/projects/genfwiml/meysam/real_field_data_numpy/real_prediction_waveforms_model_independent.npz")
DEFAULT_UNSTACKED_NPZ = Path("/projects/genfwiml/meysam/real_field_data_numpy/OCT18_A4_16_to_20_unstacked_prediction_waveforms.npz")
DEFAULT_HVSR_CSV = Path("/projects/genfwiml/meysam/array_4_depth_profile.csv")

DEFAULT_CHECKPOINTS = {
    "ai_14": Path("/projects/genfwiml/meysam/final_runs/ai_14/best_model.pt"),
    "ai_1":  Path("/projects/genfwiml/meysam/final_runs/ai_1/best_model.pt"),
    "ai_16": Path("/projects/genfwiml/meysam/final_runs/ai_16/best_model.pt"),
    "ai_21": Path("/projects/genfwiml/meysam/final_runs/ai_21/best_model.pt"),
    "ai_20": Path("/projects/genfwiml/meysam/final_runs/ai_20/best_model.pt"),
    "ai_19": Path("/projects/genfwiml/meysam/final_runs/ai_19/best_model.pt"),
}

MODEL_ORDER = ["ai_14", "ai_1", "ai_16", "ai_21", "ai_20", "ai_19"]
MODEL_TITLES = {
    "ai_14": "Vantassel 2022\nw/o preproc. and aug.",
    "ai_1":  "Vantassel 2025\nw/o preproc. and aug.",
    "ai_16": "Proposed\nw/o preproc. and aug.",
    "ai_21": "Vantassel 2022\nw/ preproc. and aug.",
    "ai_20": "Vantassel 2025\nw/ preproc. and aug.",
    "ai_19": "Proposed\nw/ preproc. and aug.",
}

vs_cmap = LinearSegmentedColormap.from_list(
    "vs_reference_like",
    [
        (0.00, "#fff1e8"),
        (0.25, "#d6bd68"),
        (0.50, "#4e9a43"),
        (0.75, "#1f6f7a"),
        (1.00, "#05004d"),
    ],
    N=256,
)


# ============================================================
# Reproducibility/setup
# ============================================================
def set_seed(seed: int = 7) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def mkdir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


# ============================================================
# Model definitions
# ============================================================
def init_keras_he_uniform(module: nn.Module) -> None:
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.kaiming_uniform_(module.weight, a=0.0, mode="fan_in", nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class ScalingTorch(nn.Module):
    def __init__(self, fft_scale: float):
        super().__init__()
        self.fft_scale = float(fft_scale)

    def forward(self, x):
        return self.fft_scale * x


class Vantassel2022TimeCNN(nn.Module):
    """Vantassel et al. 2022-style single time-wavefield CNN.

    Used for ai_14 and ai_21. The input tensor still has shape (N,2,24,500),
    but only channel 0 is used inside the model.
    """
    def __init__(self):
        super().__init__()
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
            flat_dim = int(self.encoder(dummy).numel())
        self.flatten = nn.Flatten()
        self.decoder = nn.Linear(flat_dim, self.output_shape[0] * self.output_shape[1])
        self.apply(init_keras_he_uniform)

    def forward(self, x):
        assert x.ndim == 4, f"Expected 4D input, got {x.shape}"
        assert x.shape[1:] == self.input_shape, f"Expected input shape (batch,{self.input_shape}), got {x.shape}"
        x_time = x[:, 0:1, :, :]
        z = self.encoder(x_time)
        z = self.flatten(z)
        out = self.decoder(z)
        return out.view(-1, self.output_shape[0], self.output_shape[1])


class VantasselAndBhochhibhoya2025Torch(nn.Module):
    """VB2025 time+FFT model. Used for ai_1 and ai_20."""
    def __init__(self):
        super().__init__()
        self.input_shape = (2, 24, 500)
        self.output_shape = (20, 50)
        self.coeff = 2
        self.coeff_2 = 2
        self.rfft_n = [1, 251]
        self.fft_scale = 1000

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
        assert x.shape[1:] == self.input_shape, f"Expected input shape (batch,{self.input_shape}), got {x.shape}"
        x_keep = torch.cat([x[:, :, :11, :], x[:, :, 13:, :]], dim=2)
        input_1 = x_keep[:, 0:1, :, ::2]
        input_2 = x_keep[:, 1:2, :, self.rfft_n[0]: self.rfft_n[1]]
        input_2 = self.scale_fft(input_2)
        x1 = self.branch1(input_1)
        x2 = self.branch2(input_2)
        merged = torch.cat([x1, x2], dim=1)
        out = self.after_merge(merged)
        return out.view(-1, self.output_shape[0], self.output_shape[1])


class VantasselAndBhochhibhoya2025SpectrogramTorch(nn.Module):
    """VB2025 time+FFT model with true 2D spectrogram branch. Used for ai_16 and ai_19."""
    def __init__(self, spec_n_freq: int, spec_n_frames: int, *, use_branch_gates: bool = True, use_aux_heads: bool = False):
        super().__init__()
        self.input_shape = (2, 24, 500)
        self.spec_input_shape = (24, int(spec_n_freq), int(spec_n_frames))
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

        # Keep these modules so checkpoints with aux-head weights load cleanly.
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
        assert x.shape[1:] == self.input_shape, f"Expected input shape (batch,{self.input_shape}), got {x.shape}"
        assert x_spec.ndim == 4, f"Expected 4D spectrogram input, got {x_spec.shape}"
        assert x_spec.shape[1:] == self.spec_input_shape, f"Expected spectrogram shape (batch,{self.spec_input_shape}), got {x_spec.shape}"

        x_keep = torch.cat([x[:, :, :11, :], x[:, :, 13:, :]], dim=2)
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

        if branch_masks is not None:
            if "time" in branch_masks:
                x1 = x1 * branch_masks["time"]
            if "fft" in branch_masks:
                x2 = x2 * branch_masks["fft"]
            if "spectrogram" in branch_masks:
                x3 = x3 * branch_masks["spectrogram"]

        merged = torch.cat([x1, x2, x3], dim=1)
        out = self.after_merge(merged)
        out = out.view(-1, self.output_shape[0], self.output_shape[1])

        if not return_aux:
            return out
        aux = {
            "time": self.time_aux_head(x1).view(-1, self.output_shape[0], self.output_shape[1]),
            "fft": self.fft_aux_head(x2).view(-1, self.output_shape[0], self.output_shape[1]),
            "spectrogram": self.spec_aux_head(x3).view(-1, self.output_shape[0], self.output_shape[1]),
        }
        return out, aux


# ============================================================
# Waveform standardization and preprocessing
# ============================================================
def sanitize_waveform_shape(waveform: np.ndarray, expected_receivers: int = EXPECTED_RECEIVERS, expected_time: int = EXPECTED_TIME) -> np.ndarray:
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
        waveform = np.pad(waveform, ((0, 0), (0, expected_time - waveform.shape[1])), mode="constant")
    return waveform.astype(np.float32)


def standardize_waveform_batch(arr: np.ndarray, expected_receivers: int = EXPECTED_RECEIVERS, expected_time: int = EXPECTED_TIME) -> np.ndarray:
    arr = np.asarray(arr)
    if np.iscomplexobj(arr):
        print("WARNING: complex waveform input detected. Using real part only.")
        arr = np.real(arr)
    arr = np.squeeze(arr)
    if arr.ndim == 2:
        return sanitize_waveform_shape(arr, expected_receivers, expected_time)[None, :, :]
    if arr.ndim < 2:
        raise ValueError(f"Expected at least 2D waveform data, got {arr.shape}")
    if arr.ndim == 3:
        if arr.shape[1] == expected_receivers or arr.shape[2] == expected_receivers:
            return np.stack([sanitize_waveform_shape(arr[i], expected_receivers, expected_time) for i in range(arr.shape[0])], axis=0).astype(np.float32)
        if arr.shape[0] == expected_receivers:
            # Possible (24,T,N)
            return np.stack([sanitize_waveform_shape(arr[:, :, i], expected_receivers, expected_time) for i in range(arr.shape[2])], axis=0).astype(np.float32)

    receiver_axes = [i for i, size in enumerate(arr.shape) if size == expected_receivers]
    if not receiver_axes:
        raise ValueError(f"No receiver axis of length {expected_receivers} in shape {arr.shape}")
    if arr.ndim >= 3 and arr.shape[1] == expected_receivers:
        receiver_axis = 1
    elif arr.ndim >= 3 and arr.shape[2] == expected_receivers:
        receiver_axis = 2
    elif arr.shape[0] == expected_receivers:
        receiver_axis = 0
    else:
        receiver_axis = receiver_axes[0]
    non_receiver_axes = [i for i in range(arr.ndim) if i != receiver_axis]
    time_candidates = [i for i in non_receiver_axes if arr.shape[i] >= expected_time]
    time_axis = max(time_candidates, key=lambda i: arr.shape[i]) if time_candidates else max(non_receiver_axes, key=lambda i: arr.shape[i])
    sample_axes = [i for i in range(arr.ndim) if i not in (receiver_axis, time_axis)]
    moved = np.transpose(arr, axes=sample_axes + [receiver_axis, time_axis])
    n_samples = int(np.prod(moved.shape[:-2])) if moved.shape[:-2] else 1
    moved = moved.reshape(n_samples, moved.shape[-2], moved.shape[-1])
    return np.stack([sanitize_waveform_shape(moved[i], expected_receivers, expected_time) for i in range(n_samples)], axis=0).astype(np.float32)


def max_abs_normalize_waveform(waveform_batch: np.ndarray, exclude_receivers: Sequence[int] = NORM_EXCL_RECEIVERS, eps: float = 1e-12) -> np.ndarray:
    if exclude_receivers is None:
        exclude_receivers = []
    if len(exclude_receivers) > 0:
        include = [i for i in range(waveform_batch.shape[1]) if i not in exclude_receivers]
        ref = waveform_batch[:, include, :]
    else:
        ref = waveform_batch
    scale = np.max(np.abs(ref), axis=(1, 2), keepdims=True)
    return (waveform_batch / (scale + eps)).astype(np.float32)


def get_dc_corrected(data_np: np.ndarray) -> np.ndarray:
    return (data_np - np.mean(data_np, axis=2, keepdims=True)).astype(np.float32)


def cosine_taper(n: int, p: float) -> np.ndarray:
    if p <= 0:
        return np.ones(n, dtype=np.float32)
    if p >= 0.5:
        raise ValueError("Proportion p must be less than 0.5.")
    taper_length = int(p * n)
    taper = 0.5 * (1 - np.cos(np.linspace(0, np.pi, taper_length)))
    window = np.ones(n, dtype=np.float32)
    window[:taper_length] = taper
    window[-taper_length:] = taper[::-1]
    return window


def apply_taper_repo_style(waveforms: np.ndarray, cosine_taper_ms: float = COSINE_TAPER_MS) -> np.ndarray:
    if cosine_taper_ms <= 0:
        return waveforms.astype(np.float32)
    t = waveforms.shape[-1]
    window = cosine_taper(t, cosine_taper_ms * 2.0 / t)
    return (waveforms * window[None, None, :]).astype(np.float32)


def butter_bandpass_sos(waveforms: np.ndarray, low_hz: float, high_hz: float, fs: float = FS_HZ, order: int = 5) -> np.ndarray:
    sos = scipy.signal.butter(N=order, Wn=[low_hz, high_hz], btype="bandpass", fs=fs, output="sos")
    return scipy.signal.sosfiltfilt(sos, waveforms, axis=-1).astype(np.float32)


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


def noaug_preprocess_waveform_only(waveform_24xt: np.ndarray) -> np.ndarray:
    waveform = sanitize_waveform_shape(waveform_24xt)[None, :, :].astype(np.float32)
    waveform = max_abs_normalize_waveform(waveform, exclude_receivers=NORM_EXCL_RECEIVERS)
    return waveform[0].astype(np.float32)


def robust_preprocess_waveform_only(
    waveform_24xt: np.ndarray,
    *,
    dc_correction: bool = DC_CORRECTION,
    cosine_taper_ms: float = COSINE_TAPER_MS,
    filter_low: float = FILTER_LOW_HZ,
    filter_high: float = FILTER_HIGH_HZ,
    norm_x_excl_receivers: Sequence[int] = NORM_EXCL_RECEIVERS,
) -> np.ndarray:
    waveform = sanitize_waveform_shape(waveform_24xt)[None, :, :].astype(np.float32)
    if dc_correction:
        waveform = get_dc_corrected(waveform)
    waveform = apply_taper_repo_style(waveform, cosine_taper_ms)
    waveform = butter_bandpass_sos(waveform, low_hz=filter_low, high_hz=filter_high, fs=FS_HZ, order=5)
    waveform = max_abs_normalize_waveform(waveform, exclude_receivers=norm_x_excl_receivers)
    return waveform[0].astype(np.float32)


def preband_spectrogram_waveform(
    waveform_24xt: np.ndarray,
    *,
    dc_correction: bool = DC_CORRECTION,
    cosine_taper_ms: float = COSINE_TAPER_MS,
    norm_x_excl_receivers: Sequence[int] = NORM_EXCL_RECEIVERS,
) -> np.ndarray:
    waveform = sanitize_waveform_shape(waveform_24xt)[None, :, :].astype(np.float32)
    if dc_correction:
        waveform = get_dc_corrected(waveform)
    waveform = apply_taper_repo_style(waveform, cosine_taper_ms)
    waveform = max_abs_normalize_waveform(waveform, exclude_receivers=norm_x_excl_receivers)
    return waveform[0].astype(np.float32)


def make_spectrogram_input_from_processed(
    waveform_batch: np.ndarray,
    *,
    fs: float = SPEC_FS,
    nperseg: int = SPEC_NPERSEG,
    noverlap: int = SPEC_NOVERLAP,
    nfft: int = SPEC_NFFT,
    freq_min: Optional[float] = SPEC_FREQ_MIN,
    freq_max: Optional[float] = SPEC_FREQ_MAX,
    log_scale: float = SPEC_LOG_SCALE,
    normalize: bool = SPEC_NORMALIZE,
) -> np.ndarray:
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
    spec = np.abs(zxx).astype(np.float32)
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
    return spec.astype(np.float32)


def spectrogram_shape(expected_time: int = EXPECTED_TIME) -> Tuple[int, int]:
    dummy = np.zeros((1, expected_time), dtype=np.float32)
    freqs, times, _ = scipy.signal.stft(
        dummy,
        fs=SPEC_FS,
        nperseg=SPEC_NPERSEG,
        noverlap=SPEC_NOVERLAP,
        nfft=SPEC_NFFT,
        axis=-1,
        boundary=None,
        padded=False,
    )
    mask = np.ones_like(freqs, dtype=bool)
    mask &= freqs >= SPEC_FREQ_MIN
    mask &= freqs <= SPEC_FREQ_MAX
    return int(np.sum(mask)), int(len(times))


# ============================================================
# Data loading
# ============================================================
def candidate_waveform_keys() -> List[str]:
    return [
        "prediction_waveforms",
        "prediction_waveforms_raw_full",
        "prediction_waveforms_raw_first500",
        "lisousi_waveforms_stacked_full",
        "lisousi_waveforms_stacked_first500",
        "lisousi_waveforms_unstacked_full",
        "lisousi_waveforms_unstacked_first500",
        "raw_waveforms_unstacked_full",
        "raw_waveforms_unstacked_first500",
        "waveforms",
        "waveform",
        "data",
        "x",
        "raw",
        "records",
        "traces",
    ]


def load_waveforms_from_file(path: Path, key: str = "") -> Tuple[np.ndarray, str, Dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing waveform file: {path}")

    meta: Dict[str, Any] = {"path": str(path), "requested_key": key}

    if path.suffix.lower() == ".npz":
        data = np.load(path, allow_pickle=True)
        keys = list(data.files)
        meta["available_keys"] = keys

        if key:
            if key not in data.files:
                raise KeyError(f"Key {key!r} not found in {path}. Available keys: {data.files}")
            arr = data[key]
            waveforms = standardize_waveform_batch(arr)
            meta["source_key"] = key
            meta["source_shape"] = list(np.asarray(arr).shape)
            meta["standardized_shape"] = list(waveforms.shape)
            return waveforms, key, meta

        # Preferred keys first.
        for k in candidate_waveform_keys():
            if k not in data.files:
                continue
            try:
                arr = data[k]
                waveforms = standardize_waveform_batch(arr)
                meta["source_key"] = k
                meta["source_shape"] = list(np.asarray(arr).shape)
                meta["standardized_shape"] = list(waveforms.shape)
                return waveforms, k, meta
            except Exception as exc:
                meta[f"failed_key_{k}"] = str(exc)

        # Fallback: try any numeric array.
        for k in data.files:
            arr = data[k]
            if not isinstance(arr, np.ndarray):
                continue
            if not np.issubdtype(arr.dtype, np.number):
                continue
            try:
                waveforms = standardize_waveform_batch(arr)
                meta["source_key"] = k
                meta["source_shape"] = list(np.asarray(arr).shape)
                meta["standardized_shape"] = list(waveforms.shape)
                return waveforms, k, meta
            except Exception as exc:
                meta[f"failed_key_{k}"] = str(exc)

        raise ValueError(f"Could not find a waveform-like numeric array in {path}. Keys: {data.files}")

    arr = np.load(path, allow_pickle=True)
    waveforms = standardize_waveform_batch(arr)
    meta["source_key"] = "npy_array"
    meta["source_shape"] = list(np.asarray(arr).shape)
    meta["standardized_shape"] = list(waveforms.shape)
    return waveforms, "npy_array", meta


def select_unstacked_five(waveforms: np.ndarray, indices: Sequence[int]) -> np.ndarray:
    indices = list(indices)
    if waveforms.shape[0] <= max(indices):
        raise IndexError(f"Unstacked file has {waveforms.shape[0]} samples; requested indices {indices}")
    return waveforms[indices]


def load_hvsr_interface(csv_path: Path) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Dict[str, Any]]:
    csv_path = Path(csv_path)
    meta: Dict[str, Any] = {"path": str(csv_path), "loaded": False}
    if not csv_path.is_file():
        return None, None, meta

    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        columns = reader.fieldnames or []

    x_candidates = ["Distance_Along_Array_m", "distance_along_array_m", "distance_m", "x_m", "x"]
    z_candidates = ["mHVSR_Depth_m", "mhvsr_depth_m", "HVSR_Depth_m", "hvsr_depth_m", "depth_m", "z_m", "z"]
    x_col = next((c for c in x_candidates if c in columns), None)
    z_col = next((c for c in z_candidates if c in columns), None)
    if x_col is None or z_col is None:
        meta["columns"] = columns
        meta["error"] = "Could not identify distance/depth columns"
        return None, None, meta

    x_vals, z_vals = [], []
    for row in rows:
        try:
            x_vals.append(float(row[x_col]))
            z_vals.append(float(row[z_col]))
        except Exception:
            pass
    x = np.asarray(x_vals, dtype=float)
    z = np.asarray(z_vals, dtype=float)
    valid = np.isfinite(x) & np.isfinite(z)
    x, z = x[valid], z[valid]
    if x.size == 0:
        meta["error"] = "No finite HVSR values"
        return None, None, meta

    order = np.argsort(x)
    x, z = x[order], z[order]

    physical_width = DISTANCE_MAX - DISTANCE_MIN
    if np.nanmin(x) < DISTANCE_MIN and np.nanmax(x) <= physical_width + 1.0:
        x = x + DISTANCE_MIN
        meta["x_shift_applied_m"] = DISTANCE_MIN
    else:
        meta["x_shift_applied_m"] = 0.0

    inside = (x >= DISTANCE_MIN) & (x <= DISTANCE_MAX) & (z >= DEPTH_MIN) & (z <= DEPTH_MAX)
    x, z = x[inside], z[inside]
    meta.update({"loaded": bool(x.size > 0), "x_col": x_col, "depth_col": z_col, "n_points": int(x.size)})
    if x.size == 0:
        return None, None, meta
    return x, z, meta


# ============================================================
# Model loading and prediction
# ============================================================
def strip_module_prefix(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    if not any(k.startswith("module.") for k in state_dict.keys()):
        return state_dict
    return {k.replace("module.", "", 1): v for k, v in state_dict.items()}


def get_checkpoint_state_dict(checkpoint: Any) -> Dict[str, Any]:
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"]
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    if isinstance(checkpoint, dict) and any(torch.is_tensor(v) for v in checkpoint.values()):
        return checkpoint
    raise ValueError(f"Unsupported checkpoint format: {type(checkpoint)}")


def build_model(model_id: str) -> nn.Module:
    if model_id in {"ai_14", "ai_21"}:
        return Vantassel2022TimeCNN()
    if model_id in {"ai_1", "ai_20"}:
        return VantasselAndBhochhibhoya2025Torch()
    if model_id in {"ai_16", "ai_19"}:
        n_freq, n_frames = spectrogram_shape()
        return VantasselAndBhochhibhoya2025SpectrogramTorch(n_freq, n_frames, use_branch_gates=True, use_aux_heads=False)
    raise ValueError(f"Unknown model_id: {model_id}")


def load_model(model_id: str, checkpoint_path: Path, device: torch.device) -> nn.Module:
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint for {model_id}: {checkpoint_path}")
    model = build_model(model_id).to(device)
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = strip_module_prefix(get_checkpoint_state_dict(checkpoint))
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def make_inputs_for_model(model_id: str, waveform_24xt: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    wf = sanitize_waveform_shape(waveform_24xt)

    if model_id in {"ai_14", "ai_1"}:
        model_wf = noaug_preprocess_waveform_only(wf)
        x = make_time_abs_input_from_processed(model_wf[None, :, :], fft_size_eq_time=False)[0]
        return x, None

    if model_id == "ai_16":
        model_wf = noaug_preprocess_waveform_only(wf)
        x = make_time_abs_input_from_processed(model_wf[None, :, :], fft_size_eq_time=False)[0]
        x_spec = make_spectrogram_input_from_processed(model_wf[None, :, :])[0]
        return x, x_spec

    if model_id in {"ai_21", "ai_20"}:
        model_wf = robust_preprocess_waveform_only(wf)
        x = make_time_abs_input_from_processed(model_wf[None, :, :], fft_size_eq_time=False)[0]
        return x, None

    if model_id == "ai_19":
        time_wf = robust_preprocess_waveform_only(wf)
        x = make_time_abs_input_from_processed(time_wf[None, :, :], fft_size_eq_time=False)[0]
        spec_wf = preband_spectrogram_waveform(wf)
        x_spec = make_spectrogram_input_from_processed(spec_wf[None, :, :])[0]
        return x, x_spec

    raise ValueError(f"Unknown model_id: {model_id}")


@torch.no_grad()
def predict_waveforms(model_id: str, model: nn.Module, waveforms: np.ndarray, device: torch.device, batch_size: int = 32) -> np.ndarray:
    xs: List[np.ndarray] = []
    xspecs: List[np.ndarray] = []
    uses_spec = model_id in {"ai_16", "ai_19"}

    for i in range(waveforms.shape[0]):
        x, x_spec = make_inputs_for_model(model_id, waveforms[i])
        xs.append(x)
        if uses_spec:
            assert x_spec is not None
            xspecs.append(x_spec)

    x_np = np.stack(xs, axis=0).astype(np.float32)
    x_spec_np = np.stack(xspecs, axis=0).astype(np.float32) if uses_spec else None

    preds: List[np.ndarray] = []
    for start in range(0, x_np.shape[0], batch_size):
        xb = torch.from_numpy(x_np[start:start + batch_size]).float().to(device)
        if uses_spec:
            xsb = torch.from_numpy(x_spec_np[start:start + batch_size]).float().to(device)  # type: ignore[index]
            y = model(xb, xsb)
        else:
            y = model(xb)
        if isinstance(y, (tuple, list)):
            y = y[0]
        if y.ndim == 4 and y.shape[1] == 1:
            y = y[:, 0]
        preds.append(y.detach().cpu().numpy())
    return np.concatenate(preds, axis=0).astype(np.float32)




# ============================================================
# Predictions for every saved DAT sample from processed NPZ files
# ============================================================

PROCESSED_ROOT_DEFAULT = Path("/projects/genfwiml/meysam/university_of_arkansas/processed_npz_from_dat")
OUTPUT_ROOT_DEFAULT = Path("/projects/genfwiml/meysam/university_of_arkansas/all6_predictions_each_dat_from_processed_npz")

SITE_NAMES = ["cerec", "gregg", "osceola"]
SITE_DISPLAY_NAMES = {
    "cerec": "CEREC",
    "gregg": "Gregg",
    "osceola": "Osceola",
}

# 3 rows x 2 columns: same model family paired across processing conditions.
PLOT_LAYOUT = [
    ["ai_14", "ai_21"],
    ["ai_1",  "ai_20"],
    ["ai_16", "ai_19"],
]

COL_TITLES = [
    "w/o preprocessing\nand augmentation",
    "w/ preprocessing\nand augmentation",
]

ROW_MODEL_NAMES = {
    "ai_14": "Vantassel 2022",
    "ai_1":  "Vantassel 2025",
    "ai_16": "Proposed model",
    "ai_21": "Vantassel 2022",
    "ai_20": "Vantassel 2025",
    "ai_19": "Proposed model",
}


def write_json(path: Path, data: Dict[str, Any]) -> None:
    def convert(obj: Any) -> Any:
        if isinstance(obj, Path):
            return str(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, dict):
            return {str(k): convert(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [convert(v) for v in obj]
        return obj

    with open(path, "w") as f:
        json.dump(convert(data), f, indent=2)


def safe_name(text: Any) -> str:
    s = str(text).strip()
    s = s.replace("\\", "/").split("/")[-1]
    s = s.replace(".dat", "_dat")
    out = []
    for ch in s:
        if ch.isalnum() or ch in {"_", "-"}:
            out.append(ch)
        elif ch in {".", " ", ":"}:
            out.append("_")
        else:
            out.append("_")
    cleaned = "".join(out).strip("_")
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned or "sample"


def get_str_array(npz: Dict[str, Any], key: str, n: int, default_prefix: str) -> List[str]:
    if key not in npz:
        return [f"{default_prefix}_{i:04d}" for i in range(n)]
    arr = np.asarray(npz[key])
    arr = np.ravel(arr)
    vals = [str(x) for x in arr.tolist()]
    if len(vals) < n:
        vals += [f"{default_prefix}_{i:04d}" for i in range(len(vals), n)]
    return vals[:n]


def load_processed_site_npz(site_npz: Path, waveform_key: str) -> Tuple[np.ndarray, str, Dict[str, Any], Dict[str, Any]]:
    site_npz = Path(site_npz)
    if not site_npz.is_file():
        raise FileNotFoundError(f"Missing processed NPZ: {site_npz}")

    data_raw = np.load(site_npz, allow_pickle=True)
    data = {k: data_raw[k] for k in data_raw.files}

    key = waveform_key
    if not key:
        key = "prediction_waveforms" if "prediction_waveforms" in data else ""

    waveforms, used_key, meta = load_waveforms_from_file(site_npz, key=key)
    meta["available_keys"] = list(data.keys())
    return waveforms.astype(np.float32), used_key, meta, data


def compute_mean_std_vs_profile(pred_vs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute a 1D Vs-depth profile from one 2D predicted Vs image.

    Input prediction shape:
        (20, 50) = depth cells x distance cells

    Output:
        depth_centers : (20,)
        mean_vs       : mean Vs across distance for each depth
        std_vs        : std Vs across distance for each depth
    """
    pred_vs = np.asarray(pred_vs, dtype=float)

    if pred_vs.ndim != 2:
        raise ValueError(f"Prediction must be 2D (depth, distance). Got shape {pred_vs.shape}")

    n_depth = pred_vs.shape[0]
    depth_edges = np.linspace(DEPTH_MIN, DEPTH_MAX, n_depth + 1)
    depth_centers = 0.5 * (depth_edges[:-1] + depth_edges[1:])

    mean_vs = np.nanmean(pred_vs, axis=1)
    std_vs = np.nanstd(pred_vs, axis=1)

    return depth_centers, mean_vs, std_vs


def plot_one_sample_six_predictions(
    *,
    preds_by_model: Dict[str, np.ndarray],
    site_title: str,
    sample_title: str,
    out_png: Path,
    vmin: float,
    vmax: float,
) -> None:
    """
    Plot each model prediction as:
        left  = 2D Vs image
        right = Vs-depth profile from that same image

    The profile is:
        red line      = mean Vs across distance
        red shading   = plus/minus one standard deviation across distance
    """

    fig = plt.figure(figsize=(16.0, 9.2), constrained_layout=False)

    gs = fig.add_gridspec(
        nrows=3,
        ncols=4,
        width_ratios=[4.8, 1.55, 4.8, 1.55],
        left=0.06,
        right=0.885,
        top=0.90,
        bottom=0.09,
        wspace=0.12,
        hspace=0.22,
    )

    im = None
    legend_handles = None
    legend_labels = None

    for r in range(3):
        for c in range(2):
            model_id = PLOT_LAYOUT[r][c]
            pred = np.asarray(preds_by_model[model_id], dtype=float)

            map_ax = fig.add_subplot(gs[r, 2 * c])
            prof_ax = fig.add_subplot(gs[r, 2 * c + 1], sharey=map_ax)

            # ------------------------------------------------
            # 2D Vs image
            # ------------------------------------------------
            im = map_ax.imshow(
                pred,
                extent=[0, 50, DEPTH_MAX, DEPTH_MIN],
                origin="upper",
                aspect="auto",
                cmap=vs_cmap,
                vmin=vmin,
                vmax=vmax,
                interpolation="nearest",
            )

            map_ax.set_xlim(0, 50)
            map_ax.set_ylim(DEPTH_MAX, DEPTH_MIN)
            map_ax.set_xticks([0, 25, 50])
            map_ax.set_yticks([0, 10, 20])
            map_ax.tick_params(labelsize=10, length=4, width=1.0)

            title = f"{ROW_MODEL_NAMES[model_id]} ({model_id})"
            if r == 0:
                title = f"{COL_TITLES[c]}\n{title}"

            map_ax.set_title(title, fontsize=12, pad=8, linespacing=0.95)

            if c == 0:
                map_ax.set_ylabel("Depth (m)", fontsize=12)
            else:
                map_ax.tick_params(labelleft=False)

            if r == 2:
                map_ax.set_xlabel("Distance (m)", fontsize=12)
            else:
                map_ax.tick_params(labelbottom=False)

            for spine in map_ax.spines.values():
                spine.set_linewidth(1.0)

            # ------------------------------------------------
            # Vs-depth profile on the right side
            # ------------------------------------------------
            depth_centers, mean_vs, std_vs = compute_mean_std_vs_profile(pred)

            lower = np.clip(mean_vs - std_vs, vmin, vmax)
            upper = np.clip(mean_vs + std_vs, vmin, vmax)

            prof_ax.fill_betweenx(
                depth_centers,
                lower,
                upper,
                color="red",
                alpha=0.18,
                linewidth=0.0,
            )

            mean_line = prof_ax.step(
                mean_vs,
                depth_centers,
                where="mid",
                color="red",
                linewidth=1.8,
            )[0]

            if legend_handles is None:
                legend_handles = [
                    mean_line,
                    plt.Rectangle((0, 0), 1, 1, color="red", alpha=0.18),
                ]
                legend_labels = [
                    "ML mean profile",
                    "±1 std across distance",
                ]

            prof_ax.set_xlim(vmin, vmax)
            prof_ax.set_xticks([vmin, (vmin + vmax) / 2.0, vmax])
            prof_ax.set_ylim(DEPTH_MAX, DEPTH_MIN)
            prof_ax.tick_params(labelsize=9, length=4, width=1.0)
            prof_ax.tick_params(labelleft=False)
            prof_ax.grid(True, axis="both", alpha=0.28, linewidth=0.6)
            prof_ax.set_title("Vs-depth", fontsize=10, pad=6)

            if r == 2:
                prof_ax.set_xlabel("Vs (m/s)", fontsize=11)
            else:
                prof_ax.tick_params(labelbottom=False)

            for spine in prof_ax.spines.values():
                spine.set_linewidth(1.0)

    fig.suptitle(f"{site_title} — {sample_title}", fontsize=17, y=0.975)

    if legend_handles is not None and legend_labels is not None:
        fig.legend(
            handles=legend_handles,
            labels=legend_labels,
            loc="upper right",
            bbox_to_anchor=(0.885, 0.965),
            frameon=True,
            fontsize=10,
        )

    cax = fig.add_axes([0.905, 0.20, 0.018, 0.58])
    cbar = fig.colorbar(im, cax=cax, ticks=[vmin, (vmin + vmax) / 2.0, vmax])
    cbar.set_label("Shear Wave Velocity\n(m/s)", fontsize=12)
    cbar.ax.invert_yaxis()
    cbar.ax.tick_params(labelsize=10)

    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_png.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    plt.close(fig)

def predict_processed_site(
    *,
    site_name: str,
    site_npz: Path,
    models: Dict[str, nn.Module],
    device: torch.device,
    output_root: Path,
    waveform_key: str,
    batch_size: int,
    vmin: float,
    vmax: float,
    max_samples: int,
) -> Dict[str, Any]:
    site_out = mkdir(output_root / site_name)
    fig_dir = mkdir(site_out / "figures")
    per_sample_dir = mkdir(site_out / "per_sample_npz")

    waveforms, used_key, load_meta, npz_data = load_processed_site_npz(site_npz, waveform_key)

    n_total = int(waveforms.shape[0])
    n_use = n_total if max_samples <= 0 else min(n_total, int(max_samples))
    waveforms = waveforms[:n_use].astype(np.float32)

    file_ids = get_str_array(npz_data, "file_ids", n_total, "sample")[:n_use]
    trace_group_labels = get_str_array(npz_data, "trace_group_labels", n_total, "trace_group")[:n_use]
    source_dat_files = get_str_array(npz_data, "source_dat_files", n_total, "source_dat")[:n_use]

    print(f"{site_name}: loaded {n_total} samples, using {n_use}", flush=True)
    print(f"{site_name}: source NPZ = {site_npz}", flush=True)
    print(f"{site_name}: waveform key = {used_key}", flush=True)
    print(f"{site_name}: waveform shape = {waveforms.shape}", flush=True)

    all_preds: List[np.ndarray] = []
    for model_id in MODEL_ORDER:
        print(f"{site_name}: predicting all samples with {model_id}", flush=True)
        preds = predict_waveforms(
            model_id,
            models[model_id],
            waveforms,
            device,
            batch_size=batch_size,
        ).astype(np.float32)
        all_preds.append(preds)
        print(f"{site_name}: {model_id} predictions -> {preds.shape}", flush=True)

    predictions = np.stack(all_preds, axis=0).astype(np.float32)  # (model, sample, 20, 50)

    site_npz_out = site_out / f"{site_name}_all6_predictions_all_dat_files.npz"
    save_dict: Dict[str, Any] = {
        "site_name": np.asarray([site_name]),
        "source_npz": np.asarray([str(site_npz)]),
        "source_key": np.asarray([used_key]),
        "model_ids": np.asarray(MODEL_ORDER),
        "model_titles": np.asarray([MODEL_TITLES[m] for m in MODEL_ORDER]),
        "predictions": predictions,
        "source_waveforms": waveforms.astype(np.float32),
        "file_ids": np.asarray(file_ids),
        "trace_group_labels": np.asarray(trace_group_labels),
        "source_dat_files": np.asarray(source_dat_files),
    }
    for mi, model_id in enumerate(MODEL_ORDER):
        save_dict[f"predictions_{model_id}"] = predictions[mi]
    np.savez_compressed(site_npz_out, **save_dict)

    metadata_rows: List[Dict[str, Any]] = []

    for si in range(n_use):
        file_id = file_ids[si]
        group_label = trace_group_labels[si]
        source_dat = source_dat_files[si]

        sample_name = safe_name(f"{si:04d}_{file_id}_{group_label}")
        sample_title = f"{file_id} | {group_label}"

        preds_by_model = {
            model_id: predictions[mi, si]
            for mi, model_id in enumerate(MODEL_ORDER)
        }

        fig_path = fig_dir / f"{site_name}_{sample_name}_all6_predictions.png"
        plot_one_sample_six_predictions(
            preds_by_model=preds_by_model,
            site_title=SITE_DISPLAY_NAMES.get(site_name, site_name),
            sample_title=sample_title,
            out_png=fig_path,
            vmin=vmin,
            vmax=vmax,
        )

        sample_npz_path = per_sample_dir / f"{site_name}_{sample_name}_all6_predictions.npz"
        np.savez_compressed(
            sample_npz_path,
            site_name=np.asarray([site_name]),
            source_npz=np.asarray([str(site_npz)]),
            source_key=np.asarray([used_key]),
            sample_index=np.asarray([si], dtype=np.int64),
            file_id=np.asarray([file_id]),
            trace_group_label=np.asarray([group_label]),
            source_dat_file=np.asarray([source_dat]),
            model_ids=np.asarray(MODEL_ORDER),
            model_titles=np.asarray([MODEL_TITLES[m] for m in MODEL_ORDER]),
            predictions=predictions[:, si].astype(np.float32),
            source_waveform=waveforms[si].astype(np.float32),
        )

        metadata_rows.append({
            "site": site_name,
            "sample_index": si,
            "file_id": file_id,
            "trace_group_label": group_label,
            "source_dat_file": source_dat,
            "figure_png": str(fig_path),
            "figure_pdf": str(fig_path.with_suffix(".pdf")),
            "per_sample_npz": str(sample_npz_path),
        })

        print(f"{site_name}: saved figure {si + 1}/{n_use}: {fig_path.name}", flush=True)

    site_csv = site_out / f"{site_name}_prediction_figure_index.csv"
    with open(site_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "site",
                "sample_index",
                "file_id",
                "trace_group_label",
                "source_dat_file",
                "figure_png",
                "figure_pdf",
                "per_sample_npz",
            ],
        )
        writer.writeheader()
        for row in metadata_rows:
            writer.writerow(row)

    site_meta = {
        "site": site_name,
        "source_npz": str(site_npz),
        "source_key_used": used_key,
        "load_meta": load_meta,
        "n_total_samples_in_npz": n_total,
        "n_samples_predicted": n_use,
        "waveform_shape_used": list(waveforms.shape),
        "prediction_shape": list(predictions.shape),
        "combined_prediction_npz": str(site_npz_out),
        "figure_index_csv": str(site_csv),
        "figure_directory": str(fig_dir),
        "per_sample_npz_directory": str(per_sample_dir),
        "note": "One figure and one per-sample NPZ were saved for each DAT-derived waveform sample. No robustness tests and no HVSR overlay.",
    }
    write_json(site_out / f"{site_name}_all6_predictions_metadata.json", site_meta)

    return site_meta


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Run all six AI models on processed University of Arkansas NPZ files. "
            "Creates one 3x2 six-model prediction figure per DAT-derived sample."
        )
    )

    p.add_argument("--processed_root", type=Path, default=PROCESSED_ROOT_DEFAULT)
    p.add_argument("--output_dir", type=Path, default=OUTPUT_ROOT_DEFAULT)

    p.add_argument("--cerec_npz", type=Path, default=None)
    p.add_argument("--gregg_npz", type=Path, default=None)
    p.add_argument("--osceola_npz", type=Path, default=None)

    p.add_argument(
        "--waveform_key",
        type=str,
        default="prediction_waveforms",
        help="Waveform key inside each processed NPZ. Default: prediction_waveforms.",
    )
    p.add_argument(
        "--max_samples_per_site",
        type=int,
        default=0,
        help="0 means all samples. Use a small number for debugging.",
    )

    p.add_argument("--checkpoint_ai14", type=Path, default=DEFAULT_CHECKPOINTS["ai_14"])
    p.add_argument("--checkpoint_ai1", type=Path, default=DEFAULT_CHECKPOINTS["ai_1"])
    p.add_argument("--checkpoint_ai16", type=Path, default=DEFAULT_CHECKPOINTS["ai_16"])
    p.add_argument("--checkpoint_ai21", type=Path, default=DEFAULT_CHECKPOINTS["ai_21"])
    p.add_argument("--checkpoint_ai20", type=Path, default=DEFAULT_CHECKPOINTS["ai_20"])
    p.add_argument("--checkpoint_ai19", type=Path, default=DEFAULT_CHECKPOINTS["ai_19"])

    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--vmin", type=float, default=0.0)
    p.add_argument("--vmax", type=float, default=1000.0)

    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("============================================================")
    print("All six AI models — predictions for each processed DAT sample")
    print("No robustness tests. No HVSR. One figure per DAT-derived sample.")
    print("============================================================")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    print("Processed root:", args.processed_root)
    print("Output dir:", args.output_dir)
    print("Waveform key:", args.waveform_key)
    print("Max samples per site:", args.max_samples_per_site)

    checkpoint_map = {
        "ai_14": args.checkpoint_ai14,
        "ai_1": args.checkpoint_ai1,
        "ai_16": args.checkpoint_ai16,
        "ai_21": args.checkpoint_ai21,
        "ai_20": args.checkpoint_ai20,
        "ai_19": args.checkpoint_ai19,
    }

    print("Spectrogram shape:", spectrogram_shape())
    print("Loading models...")
    models: Dict[str, nn.Module] = {}
    for model_id in MODEL_ORDER:
        print(f"  Loading {model_id}: {checkpoint_map[model_id]}", flush=True)
        models[model_id] = load_model(model_id, checkpoint_map[model_id], device)
    print("All models loaded.")

    root = mkdir(args.output_dir)

    site_npz_map = {
        "cerec": args.cerec_npz if args.cerec_npz is not None else args.processed_root / "cerec" / "real_prediction_waveforms_model_independent.npz",
        "gregg": args.gregg_npz if args.gregg_npz is not None else args.processed_root / "gregg" / "real_prediction_waveforms_model_independent.npz",
        "osceola": args.osceola_npz if args.osceola_npz is not None else args.processed_root / "osceola" / "real_prediction_waveforms_model_independent.npz",
    }

    all_meta: Dict[str, Any] = {
        "script": Path(__file__).name,
        "task": "all6_predictions_each_dat_from_processed_npz",
        "device": str(device),
        "processed_root": str(args.processed_root),
        "output_dir": str(root),
        "waveform_key_requested": args.waveform_key,
        "max_samples_per_site": int(args.max_samples_per_site),
        "model_order": MODEL_ORDER,
        "model_titles": MODEL_TITLES,
        "checkpoints": {k: str(v) for k, v in checkpoint_map.items()},
        "sites": {},
    }

    for site_name in SITE_NAMES:
        site_npz = site_npz_map[site_name]
        print("\n============================================================")
        print(f"Running site: {site_name}")
        print(f"NPZ         : {site_npz}")
        print("============================================================", flush=True)

        all_meta["sites"][site_name] = predict_processed_site(
            site_name=site_name,
            site_npz=site_npz,
            models=models,
            device=device,
            output_root=root,
            waveform_key=args.waveform_key,
            batch_size=args.batch_size,
            vmin=args.vmin,
            vmax=args.vmax,
            max_samples=args.max_samples_per_site,
        )

    write_json(root / "all6_predictions_each_dat_from_processed_npz_metadata.json", all_meta)

    print("\nDone.")
    print("Outputs saved in:", root)


if __name__ == "__main__":
    main()
