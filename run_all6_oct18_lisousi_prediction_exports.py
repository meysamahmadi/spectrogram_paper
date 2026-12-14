"""Run all six AI models on drillfield noisy Li/Sousi-corrected grouped data.

Input:
  drillfield_noisy_before_after_stacking_model_independent.npz

Expected Li/Sousi waveform keys:
  lisousi_waveforms_full
  lisousi_waveforms_first500

The script uses only Li/Sousi-corrected waveforms. It makes one figure per
noise group. In each figure, columns are ordered as:
  not-stacked individual records first, then the stacked record last.

Models included:
  ai_14 : Vantassel 2022, no preprocessing/augmentation, time branch only
  ai_1  : Vantassel 2025, no preprocessing/augmentation, time+FFT
  ai_16 : proposed spectrogram model, no preprocessing/augmentation, time+FFT+spec
  ai_21 : Vantassel 2022, robust preprocessing/augmentation-trained, time branch only
  ai_20 : Vantassel 2025, robust preprocessing/augmentation-trained, time+FFT
  ai_19 : proposed spectrogram model, robust preprocessing/augmentation-trained, time+FFT+spec

Training-time augmentation is NOT applied during inference. Only the matching
inference preprocessing/input construction is applied for each model.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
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

DISTANCE_MIN = 0.0
DISTANCE_MAX = 50.0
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
# Drillfield noisy group prediction export
# ============================================================

def _npz_str_array(data: np.lib.npyio.NpzFile, key: str, n_expected: int, default_prefix: str = "sample") -> np.ndarray:
    if key in data.files:
        arr = np.asarray(data[key])
        arr = np.asarray([str(x) for x in arr.reshape(-1)])
        if len(arr) == n_expected:
            return arr
        print(f"WARNING: key {key!r} length {len(arr)} does not match n={n_expected}. Using fallback labels.")
    return np.asarray([f"{default_prefix}_{i:03d}" for i in range(n_expected)])


def load_grouped_lisousi_dataset(path: Path, key: str = "lisousi_waveforms_full") -> Tuple[np.ndarray, str, Dict[str, np.ndarray], Dict[str, Any]]:
    """Load the combined drillfield noisy test NPZ.

    Expected keys from the generation notebook:
      lisousi_waveforms_full or lisousi_waveforms_first500
      group_names
      stacking_status
      source_file_ids
      prediction_headings
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing input NPZ: {path}")

    data = np.load(path, allow_pickle=True)
    keys = list(data.files)
    if key not in data.files:
        raise KeyError(f"Requested lisousi key {key!r} not found in {path}. Available keys: {keys}")

    raw_arr = data[key]
    waveforms = standardize_waveform_batch(raw_arr, expected_receivers=EXPECTED_RECEIVERS, expected_time=EXPECTED_TIME)

    n = waveforms.shape[0]
    arrays = {
        "group_names": _npz_str_array(data, "group_names", n, "group"),
        "stacking_status": _npz_str_array(data, "stacking_status", n, "status"),
        "source_file_ids": _npz_str_array(data, "source_file_ids", n, "source"),
        "prediction_headings": _npz_str_array(data, "prediction_headings", n, "heading"),
    }

    meta = {
        "path": str(path),
        "available_keys": keys,
        "source_key": key,
        "source_shape": list(np.asarray(raw_arr).shape),
        "standardized_shape": list(waveforms.shape),
        "note": "Only Li/Sousi-corrected waveform key is loaded for prediction.",
    }
    return waveforms, key, arrays, meta


def short_source_label(source: str, status: str, max_len: int = 26) -> str:
    source = str(source)
    status = str(status)
    if status == "before_stacking":
        base = source
        suffix = "not stacked"
    elif status == "after_stacking":
        parts = [p for p in source.split(";") if p]
        if len(parts) > 3:
            base = f"{parts[0]}–{parts[-1]}"
        else:
            base = source.replace(";", "+")
        suffix = "stacked"
    else:
        base = source
        suffix = status

    if len(base) > max_len:
        base = base[:max_len - 1] + "…"
    return f"{base}\n{suffix}"


def plot_group_prediction_grid(
    preds_group: np.ndarray,
    col_labels: Sequence[str],
    out_png: Path,
    *,
    title: str,
    vmin: float,
    vmax: float,
) -> None:
    """Plot one figure per noise group.

    preds_group shape: (n_models, n_group_samples, 20, 50)
    Rows = models.
    Columns = not-stacked samples followed by stacked sample.
    """
    preds_group = np.asarray(preds_group, dtype=np.float32)
    if preds_group.ndim != 4:
        raise ValueError(f"Expected preds_group shape (model,sample,20,50), got {preds_group.shape}")

    n_models, n_cols = preds_group.shape[:2]
    if n_models != len(MODEL_ORDER):
        raise ValueError(f"Expected {len(MODEL_ORDER)} model rows, got {n_models}")
    if n_cols != len(col_labels):
        raise ValueError(f"n_cols={n_cols}, but len(col_labels)={len(col_labels)}")

    # Keep one figure per group. Wide groups such as dragging_box_parallel will be wide.
    fig_w = max(12.0, 1.70 * n_cols + 4.0)
    fig_h = max(7.2, 1.18 * n_models + 1.2)

    fig, axes = plt.subplots(
        n_models,
        n_cols,
        figsize=(fig_w, fig_h),
        sharex=True,
        sharey=True,
        constrained_layout=False,
    )
    if n_models == 1:
        axes = axes[None, :]
    if n_cols == 1:
        axes = axes[:, None]

    im = None
    for r, model_id in enumerate(MODEL_ORDER):
        for c in range(n_cols):
            ax = axes[r, c]
            im = ax.imshow(
                preds_group[r, c],
                extent=IMAGE_EXTENT,
                origin="upper",
                aspect="equal",
                cmap=vs_cmap,
                vmin=vmin,
                vmax=vmax,
                interpolation="nearest",
            )

            if r == 0:
                ax.set_title(col_labels[c], fontsize=7.2, pad=4)
            if c == 0:
                ax.set_ylabel(MODEL_TITLES[model_id] + "\nDepth (m)", fontsize=7.6)
            else:
                ax.set_ylabel("")

            if r == n_models - 1:
                ax.set_xlabel("Distance (m)", fontsize=7.6)

            ax.set_xlim(DISTANCE_MIN, DISTANCE_MAX)
            ax.set_ylim(DEPTH_MAX, DEPTH_MIN)
            ax.set_xticks([5, 30, 55])
            ax.set_yticks([0, 10, 20])
            ax.tick_params(labelsize=6.8, length=2.0, width=0.6)

            for spine in ax.spines.values():
                spine.set_linewidth(0.6)

    # Draw a subtle separator before the final stacked column if there is more than one column.
    # This is done in figure coordinates to keep "not stacked -> stacked" visually clear.
    if n_cols > 1:
        last_ax = axes[0, -1]
        x0 = last_ax.get_position().x0
        fig.add_artist(
            Line2D([x0 - 0.004, x0 - 0.004], [0.10, 0.91],
                   transform=fig.transFigure, color="black", linewidth=0.8, alpha=0.55)
        )

    right = 0.905
    fig.subplots_adjust(left=0.125, right=right, top=0.885, bottom=0.085, wspace=0.035, hspace=0.055)

    cax = fig.add_axes([0.920, 0.17, 0.012, 0.64])
    cbar = fig.colorbar(im, cax=cax, ticks=[vmin, (vmin + vmax) / 2.0, vmax])
    cbar.set_label("Shear Wave Velocity\n(m/s)", fontsize=7.6)
    cbar.ax.invert_yaxis()
    cbar.ax.tick_params(labelsize=6.8, length=2.0, width=0.6)

    fig.suptitle(title, fontsize=11.0, y=0.985)

    mkdir(out_png.parent)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_png.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def safe_name(text: str) -> str:
    out = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in str(text))
    while "__" in out:
        out = out.replace("__", "_")
    return out.strip("_")



# ============================================================
# OCT18 seven-array grouped exports
# ============================================================

def write_json(path: Path, data: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


# Override the old HVSR loader so the output distance axis stays 0--50 m,
# matching the requested figure style.
def load_hvsr_interface(csv_path: Path) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Dict[str, Any]]:
    csv_path = Path(csv_path)
    meta: Dict[str, Any] = {"path": str(csv_path), "loaded": False}
    if not csv_path.is_file():
        meta["error"] = "HVSR CSV not found"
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

    # Keep only the visible 0--50 m and 0--20 m plotting domain.
    inside = (x >= DISTANCE_MIN) & (x <= DISTANCE_MAX) & (z >= DEPTH_MIN) & (z <= DEPTH_MAX)
    x, z = x[inside], z[inside]
    meta.update({"loaded": bool(x.size > 0), "x_col": x_col, "depth_col": z_col, "n_points": int(x.size), "x_shift_applied_m": 0.0})
    if x.size == 0:
        return None, None, meta
    return x, z, meta


def natural_array_groups(group_names: Sequence[str]) -> List[str]:
    unique = sorted(set(str(g) for g in group_names))
    preferred = [f"array_{i}" for i in range(1, 8)]
    ordered = [g for g in preferred if g in unique]
    ordered += [g for g in unique if g not in ordered]
    return ordered


def require_indices(arrays: Dict[str, np.ndarray], group: str, status: str) -> List[int]:
    idx = [
        i for i, (g, s) in enumerate(zip(arrays["group_names"], arrays["stacking_status"]))
        if str(g) == group and str(s) == status
    ]
    if not idx:
        raise ValueError(f"No samples found for group={group!r}, stacking_status={status!r}")
    return idx


def source_to_dat_label(source: str) -> str:
    source = str(source)
    if ";" in source:
        parts = [p for p in source.split(";") if p]
        if parts:
            return f"{parts[0]}–{parts[-1]}\nstacked"
    return f"{source}\nnot stacked"


def plot_prediction_grid(
    preds_grid: np.ndarray,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    out_png: Path,
    *,
    title: str,
    vmin: float,
    vmax: float,
    hvsr_x: Optional[np.ndarray] = None,
    hvsr_z: Optional[np.ndarray] = None,
    figsize: Optional[Tuple[float, float]] = None,
) -> None:
    """Generic grid: preds_grid shape (n_rows,n_cols,20,50)."""
    preds_grid = np.asarray(preds_grid, dtype=np.float32)
    if preds_grid.ndim != 4:
        raise ValueError(f"Expected grid shape (rows,cols,20,50), got {preds_grid.shape}")
    n_rows, n_cols = preds_grid.shape[:2]
    if figsize is None:
        figsize = (max(8.0, 2.25 * n_cols + 1.6), max(4.8, 1.18 * n_rows + 1.0))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, sharex=True, sharey=True, constrained_layout=False)
    if n_rows == 1:
        axes = axes[None, :]
    if n_cols == 1:
        axes = axes[:, None]

    im = None
    for r in range(n_rows):
        for c in range(n_cols):
            ax = axes[r, c]
            im = ax.imshow(
                preds_grid[r, c],
                extent=IMAGE_EXTENT,
                origin="upper",
                aspect="equal",
                cmap=vs_cmap,
                vmin=vmin,
                vmax=vmax,
                interpolation="nearest",
            )
            if hvsr_x is not None and hvsr_z is not None:
                ax.plot(hvsr_x, hvsr_z, color="red", linewidth=1.6, zorder=10)
            if r == 0:
                ax.set_title(col_labels[c], fontsize=8.0, pad=5)
            if c == 0:
                ax.set_ylabel(str(row_labels[r]) + "\nDepth (m)", fontsize=8.0)
            if r == n_rows - 1:
                ax.set_xlabel("Distance (m)", fontsize=8.0)
            ax.set_xlim(DISTANCE_MIN, DISTANCE_MAX)
            ax.set_ylim(DEPTH_MAX, DEPTH_MIN)
            ax.set_xticks([DISTANCE_MIN, (DISTANCE_MIN + DISTANCE_MAX) / 2.0, DISTANCE_MAX])
            ax.set_yticks([0, 10, 20])
            ax.tick_params(labelsize=7.2, length=2.4, width=0.7)
            for spine in ax.spines.values():
                spine.set_linewidth(0.7)

    fig.subplots_adjust(left=0.135, right=0.905, top=0.90, bottom=0.09, wspace=0.035, hspace=0.055)
    cax = fig.add_axes([0.920, 0.18, 0.012, 0.62])
    cbar = fig.colorbar(im, cax=cax, ticks=[vmin, (vmin + vmax) / 2, vmax])
    cbar.set_label("Shear Wave Velocity\n(m/s)", fontsize=8.0)
    cbar.ax.invert_yaxis()
    cbar.ax.tick_params(labelsize=7.2, length=2.4, width=0.7)

    if hvsr_x is not None and hvsr_z is not None:
        fig.legend(
            handles=[Line2D([0], [0], color="red", lw=1.6, label="HVSR pseudo-depth")],
            loc="upper right",
            bbox_to_anchor=(0.99, 0.99),
            frameon=False,
            fontsize=8,
        )
    fig.suptitle(title, fontsize=11.5, y=0.985)
    mkdir(out_png.parent)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_png.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_simple_array4_figure(
    preds_by_model: Dict[str, np.ndarray],
    out_png: Path,
    *,
    title: str,
    vmin: float,
    vmax: float,
    hvsr_x: Optional[np.ndarray] = None,
    hvsr_z: Optional[np.ndarray] = None,
) -> None:
    left_models = ["ai_14", "ai_1", "ai_16"]
    right_models = ["ai_21", "ai_20", "ai_19"]
    row_titles_left = ["Vantassel 2022 (ai_14)", "Vantassel 2025 (ai_1)", "Proposed model (ai_16)"]
    row_titles_right = ["Vantassel 2022 (ai_21)", "Vantassel 2025 (ai_20)", "Proposed model (ai_19)"]

    fig, axes = plt.subplots(3, 2, figsize=(12.6, 7.4), sharex=True, sharey=True, constrained_layout=False)
    im = None
    for r in range(3):
        for c, mids, titles in [(0, left_models, row_titles_left), (1, right_models, row_titles_right)]:
            model_id = mids[r]
            ax = axes[r, c]
            im = ax.imshow(
                preds_by_model[model_id],
                extent=IMAGE_EXTENT,
                origin="upper",
                aspect="equal",
                cmap=vs_cmap,
                vmin=vmin,
                vmax=vmax,
                interpolation="nearest",
            )
            if hvsr_x is not None and hvsr_z is not None:
                ax.plot(hvsr_x, hvsr_z, color="red", linewidth=1.8, zorder=10)
            ax.set_title(titles[r], fontsize=12, pad=5)
            ax.set_xlim(DISTANCE_MIN, DISTANCE_MAX)
            ax.set_ylim(DEPTH_MAX, DEPTH_MIN)
            ax.set_xticks([0, 25, 50])
            ax.set_yticks([0, 10, 20])
            ax.tick_params(labelsize=10, length=3)
            if c == 0:
                ax.set_ylabel("Depth (m)", fontsize=12)
            if r == 2:
                ax.set_xlabel("Distance (m)", fontsize=12)

    fig.text(0.29, 0.895, "w/o preprocessing\nand augmentation", ha="center", va="center", fontsize=15)
    fig.text(0.69, 0.895, "w/ preprocessing\nand augmentation", ha="center", va="center", fontsize=15)

    fig.subplots_adjust(left=0.075, right=0.835, top=0.815, bottom=0.085, wspace=0.09, hspace=0.22)
    cax = fig.add_axes([0.875, 0.205, 0.020, 0.56])
    cbar = fig.colorbar(im, cax=cax, ticks=[vmin, (vmin + vmax) / 2, vmax])
    cbar.set_label("Shear Wave Velocity\n(m/s)", fontsize=12)
    cbar.ax.invert_yaxis()
    cbar.ax.tick_params(labelsize=10)

    if hvsr_x is not None and hvsr_z is not None:
        fig.legend(
            handles=[Line2D([0], [0], color="red", lw=2.0, label="HVSR\npseudo-depth")],
            loc="upper right",
            bbox_to_anchor=(0.985, 0.835),
            frameon=False,
            fontsize=13,
        )
    fig.suptitle(title, fontsize=17, y=0.965)
    mkdir(out_png.parent)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_png.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="All-six AI predictions for OCT18 seven arrays using Li/Sousi-corrected grouped NPZ.")
    p.add_argument("--input_npz", type=Path, default=Path("/projects/genfwiml/meysam/OCT_18_data/real_field_data_numpy/OCT18_7arrays_before_after_stacking_model_independent.npz"))
    p.add_argument("--lisousi_key", type=str, default="lisousi_waveforms_full")
    p.add_argument("--out_dir", type=Path, default=Path("/projects/genfwiml/meysam/OCT_18_data/all6_lisousi_oct18_predictions"))
    p.add_argument("--hvsr_csv", type=Path, default=DEFAULT_HVSR_CSV)
    p.add_argument("--array4_group", type=str, default="array_4")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--vmin", type=float, default=0.0)
    p.add_argument("--vmax", type=float, default=1000.0)
    p.add_argument("--checkpoint_ai14", type=Path, default=DEFAULT_CHECKPOINTS["ai_14"])
    p.add_argument("--checkpoint_ai1", type=Path, default=DEFAULT_CHECKPOINTS["ai_1"])
    p.add_argument("--checkpoint_ai16", type=Path, default=DEFAULT_CHECKPOINTS["ai_16"])
    p.add_argument("--checkpoint_ai21", type=Path, default=DEFAULT_CHECKPOINTS["ai_21"])
    p.add_argument("--checkpoint_ai20", type=Path, default=DEFAULT_CHECKPOINTS["ai_20"])
    p.add_argument("--checkpoint_ai19", type=Path, default=DEFAULT_CHECKPOINTS["ai_19"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(7)
    out_root = mkdir(args.out_dir)
    fig_dir = mkdir(out_root / "figures")
    npz_dir = mkdir(out_root / "npz")

    checkpoints = {
        "ai_14": args.checkpoint_ai14,
        "ai_1": args.checkpoint_ai1,
        "ai_16": args.checkpoint_ai16,
        "ai_21": args.checkpoint_ai21,
        "ai_20": args.checkpoint_ai20,
        "ai_19": args.checkpoint_ai19,
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("============================================================")
    print("All six AI models — OCT18 seven arrays Li/Sousi predictions")
    print("Input NPZ:", args.input_npz)
    print("Li/Sousi key:", args.lisousi_key)
    print("Output dir:", out_root)
    print("Device:", device)
    print("Distance extent:", IMAGE_EXTENT)
    print("============================================================")

    waveforms, used_key, arrays, data_meta = load_grouped_lisousi_dataset(args.input_npz, key=args.lisousi_key)
    print("Loaded waveforms:", waveforms.shape)
    print("Used key:", used_key)

    hvsr_x, hvsr_z, hvsr_meta = load_hvsr_interface(args.hvsr_csv)
    print("HVSR meta:", hvsr_meta)

    print("\nLoading models...")
    models: Dict[str, nn.Module] = {}
    for model_id in MODEL_ORDER:
        print(model_id, checkpoints[model_id])
        models[model_id] = load_model(model_id, checkpoints[model_id], device)

    print("\nPredicting all samples...")
    preds_all = []
    for model_id in MODEL_ORDER:
        preds = predict_waveforms(model_id, models[model_id], waveforms, device, batch_size=args.batch_size)
        preds_all.append(preds)
        print(f"{model_id}: {preds.shape}")
    predictions = np.stack(preds_all, axis=0).astype(np.float32)  # (model,sample,20,50)

    sample_csv = out_root / "all6_oct18_lisousi_sample_table.csv"
    pd.DataFrame({
        "sample_index": np.arange(waveforms.shape[0]),
        "group": arrays["group_names"],
        "stacking_status": arrays["stacking_status"],
        "source_file_ids": arrays["source_file_ids"],
        "prediction_heading": arrays["prediction_headings"],
    }).to_csv(sample_csv, index=False)

    combined_npz = out_root / "all6_oct18_lisousi_before_after_stacking_predictions.npz"
    np.savez_compressed(
        combined_npz,
        predictions=predictions,
        model_ids=np.asarray(MODEL_ORDER),
        model_titles=np.asarray([MODEL_TITLES[m] for m in MODEL_ORDER]),
        source_waveforms=waveforms.astype(np.float32),
        group_names=arrays["group_names"],
        stacking_status=arrays["stacking_status"],
        source_file_ids=arrays["source_file_ids"],
        prediction_headings=arrays["prediction_headings"],
        lisousi_key=np.asarray([used_key]),
    )
    print("Saved combined prediction NPZ:", combined_npz)
    print("Saved sample table:", sample_csv)

    # --------------------------------------------------------
    # 1) Seven stacked arrays
    # --------------------------------------------------------
    array_groups = natural_array_groups(arrays["group_names"])
    stacked_indices = []
    stacked_labels = []
    for group in array_groups:
        idx = require_indices(arrays, group, "after_stacking")
        if len(idx) != 1:
            raise ValueError(f"Expected one stacked sample for {group}, got {idx}")
        stacked_indices.append(idx[0])
        try:
            n = int(group.split("_")[-1])
            stacked_labels.append(f"Array {n}")
        except Exception:
            stacked_labels.append(group)

    seven_preds = predictions[:, stacked_indices, :, :]
    seven_npz = npz_dir / "all6_oct18_seven_arrays_stacked_predictions.npz"
    np.savez_compressed(
        seven_npz,
        predictions=seven_preds,
        model_ids=np.asarray(MODEL_ORDER),
        model_titles=np.asarray([MODEL_TITLES[m] for m in MODEL_ORDER]),
        array_groups=np.asarray(array_groups),
        array_labels=np.asarray(stacked_labels),
        sample_indices=np.asarray(stacked_indices, dtype=int),
        source_waveforms=waveforms[stacked_indices].astype(np.float32),
    )
    plot_prediction_grid(
        seven_preds,
        row_labels=[MODEL_TITLES[m] for m in MODEL_ORDER],
        col_labels=stacked_labels,
        out_png=fig_dir / "all6_oct18_seven_arrays_stacked.png",
        title="OCT18 real-field predictions — seven stacked arrays — all six models",
        vmin=args.vmin,
        vmax=args.vmax,
        figsize=(16.8, 7.2),
    )
    print("Saved seven-array stacked figure and NPZ.")

    # --------------------------------------------------------
    # 2) Array 4 five shots + stacked
    # --------------------------------------------------------
    array4_group = args.array4_group
    idx_before = require_indices(arrays, array4_group, "before_stacking")
    idx_after = require_indices(arrays, array4_group, "after_stacking")
    if len(idx_after) != 1:
        raise ValueError(f"Expected one stacked sample for {array4_group}, got {idx_after}")
    array4_indices = idx_before + idx_after
    array4_col_labels = [source_to_dat_label(arrays["source_file_ids"][i]) for i in array4_indices]
    array4_preds = predictions[:, array4_indices, :, :]
    array4_npz = npz_dir / "all6_oct18_array4_five_shots_plus_stacked_predictions.npz"
    np.savez_compressed(
        array4_npz,
        predictions=array4_preds,
        model_ids=np.asarray(MODEL_ORDER),
        model_titles=np.asarray([MODEL_TITLES[m] for m in MODEL_ORDER]),
        sample_indices=np.asarray(array4_indices, dtype=int),
        column_labels=np.asarray(array4_col_labels),
        source_waveforms=waveforms[array4_indices].astype(np.float32),
        stacking_status=arrays["stacking_status"][array4_indices],
        source_file_ids=arrays["source_file_ids"][array4_indices],
    )
    plot_prediction_grid(
        array4_preds,
        row_labels=[MODEL_TITLES[m] for m in MODEL_ORDER],
        col_labels=array4_col_labels,
        out_png=fig_dir / "all6_oct18_array4_five_shots_plus_stacked.png",
        title="OCT18 Array 4 — five not-stacked shots plus stacked — all six models",
        vmin=args.vmin,
        vmax=args.vmax,
        hvsr_x=hvsr_x,
        hvsr_z=hvsr_z,
        figsize=(15.2, 7.2),
    )
    print("Saved Array 4 five-shots-plus-stacked figure and NPZ.")

    # --------------------------------------------------------
    # 3) Robustness test for stacked Array 4
    # --------------------------------------------------------
    array4_stacked_idx = idx_after[0]
    base_wf = waveforms[array4_stacked_idx]
    transformed = []
    for test in ROBUSTNESS_TESTS:
        transformed.append(apply_robustness_transform(base_wf, test["kind"], test["padding_ms"]))
    transformed_np = np.stack(transformed, axis=0).astype(np.float32)

    robust_preds_all = []
    robust_per_model: Dict[str, np.ndarray] = {}
    for model_id in MODEL_ORDER:
        raw_preds = predict_waveforms(model_id, models[model_id], transformed_np, device, batch_size=args.batch_size)
        post = []
        for i, test in enumerate(ROBUSTNESS_TESTS):
            post.append(postprocess_prediction(raw_preds[i], test["kind"]))
        post_np = np.stack(post, axis=0).astype(np.float32)
        robust_per_model[model_id] = post_np
        robust_preds_all.append(post_np)
        print(f"Robustness Array 4 complete: {model_id} -> {post_np.shape}")
    robust_preds = np.stack(robust_preds_all, axis=0).astype(np.float32)  # (model,test,20,50)
    baseline = robust_preds[:, 2, :, :]  # padding 0 ms
    mapd = np.mean(np.abs(robust_preds - baseline[:, None, :, :]) / np.maximum(np.abs(baseline[:, None, :, :]), 1e-12), axis=(2, 3)) * 100.0

    robust_npz = npz_dir / "all6_oct18_array4_robustness_predictions.npz"
    np.savez_compressed(
        robust_npz,
        predictions=robust_preds,
        model_ids=np.asarray(MODEL_ORDER),
        model_titles=np.asarray([MODEL_TITLES[m] for m in MODEL_ORDER]),
        test_labels=np.asarray([t["label"] for t in ROBUSTNESS_TESTS]),
        test_safe_names=np.asarray([t["safe"] for t in ROBUSTNESS_TESTS]),
        baseline_padding_0ms=baseline.astype(np.float32),
        mapd_vs_padding_0ms_percent=mapd.astype(np.float32),
        array4_stacked_waveform=base_wf.astype(np.float32),
        transformed_waveforms=transformed_np.astype(np.float32),
        source_sample_index=np.asarray([array4_stacked_idx]),
    )
    mapd_csv = out_root / "all6_oct18_array4_robustness_mapd.csv"
    with open(mapd_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model_id", "model_title", "test", "mapd_vs_padding_0ms_percent"])
        for mi, model_id in enumerate(MODEL_ORDER):
            for ti, test in enumerate(ROBUSTNESS_TESTS):
                writer.writerow([model_id, MODEL_TITLES[model_id].replace("\n", " "), test["label"], float(mapd[mi, ti])])
    plot_prediction_grid(
        np.transpose(robust_preds, (1, 0, 2, 3)),
        row_labels=[t["label"] for t in ROBUSTNESS_TESTS],
        col_labels=[MODEL_TITLES[m] for m in MODEL_ORDER],
        out_png=fig_dir / "all6_oct18_array4_robustness.png",
        title="Prediction robustness test — OCT18 Array 4 stacked waveform",
        vmin=args.vmin,
        vmax=args.vmax,
        hvsr_x=hvsr_x,
        hvsr_z=hvsr_z,
        figsize=(15.2, 6.6),
    )
    print("Saved Array 4 robustness figure, NPZ, and MAPD CSV.")

    # --------------------------------------------------------
    # 4) Simple Array 4 figure like the uploaded example
    # --------------------------------------------------------
    simple_preds_by_model = {model_id: predictions[mi, array4_stacked_idx] for mi, model_id in enumerate(MODEL_ORDER)}
    plot_simple_array4_figure(
        simple_preds_by_model,
        fig_dir / "all6_oct18_array4_simple_prediction_padding_0ms.png",
        title="OCT Array 4 real-field data — time-domain padding 0 ms",
        vmin=args.vmin,
        vmax=args.vmax,
        hvsr_x=hvsr_x,
        hvsr_z=hvsr_z,
    )
    print("Saved simple Array 4 figure.")

    meta = {
        "task": "oct18_seven_arrays_lisousi_predictions",
        "input_npz": str(args.input_npz),
        "lisousi_key_used": used_key,
        "data_meta": data_meta,
        "hvsr_meta": hvsr_meta,
        "output_combined_npz": str(combined_npz),
        "output_sample_table": str(sample_csv),
        "seven_arrays_npz": str(seven_npz),
        "array4_five_shots_plus_stacked_npz": str(array4_npz),
        "array4_robustness_npz": str(robust_npz),
        "array4_robustness_mapd_csv": str(mapd_csv),
        "model_order": MODEL_ORDER,
        "model_titles": MODEL_TITLES,
        "checkpoint_paths": {k: str(v) for k, v in checkpoints.items()},
        "prediction_shape": list(predictions.shape),
        "array_groups": array_groups,
        "stacked_indices": stacked_indices,
        "array4_group": array4_group,
        "array4_indices": array4_indices,
        "array4_stacked_index": int(array4_stacked_idx),
        "note": "Only Li/Sousi-corrected waveforms were used. Figures include seven stacked arrays, Array 4 five not-stacked shots plus stacked, Array 4 robustness, and a simple Array 4 3x2 figure.",
    }
    write_json(out_root / "all6_oct18_lisousi_metadata.json", meta)

    print("\n============================================================")
    print("Done.")
    print("Outputs saved in:", out_root)
    print("============================================================")


if __name__ == "__main__":
    main()
