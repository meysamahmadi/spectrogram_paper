#!/usr/bin/env python3
"""
Run common real-field prediction exports for ai_19.

Outputs are written into one common folder tree so results from all six models
can later be combined into one figure/report:

common_out_dir/
  robustness/ai_19/
  seven_arrays/ai_19/
  five_shots_vs_stacked/ai_19/

This script is intentionally standalone for ai_19. It reproduces the ai_19
training-time model input preparation:
  - time/FFT branch: DC correction, 20 ms taper, 20-50 Hz bandpass, max-abs normalization excluding receivers 11 and 12
  - spectrogram branch: spec_source=preband, meaning DC correction + 20 ms taper + max-abs normalization, no 20-50 Hz bandpass
  - time + absolute rFFT tensor of shape (2, 24, 500)
  - true 2D STFT spectrogram tensor of shape (24, F, T_stft)
  - spectrogram settings: fs=1000, nperseg=128, noverlap=96, nfft=128,
    frequency range 5-150 Hz, log_scale=50, normalized per sample
  - branch gates ON, auxiliary heads OFF, branch dropout OFF
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.signal

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import torch
import torch.nn as nn


# ============================================================
# Constants
# ============================================================

MODEL_ID = "ai_19"
EXPECTED_RECEIVERS = 24
EXPECTED_TIME = 500
FS_HZ = 1000.0

DISTANCE_MIN = 5.0
DISTANCE_MAX = 55.0
DEPTH_MIN = 0.0
DEPTH_MAX = 20.0
IMAGE_EXTENT = [DISTANCE_MIN, DISTANCE_MAX, DEPTH_MAX, DEPTH_MIN]

# ai_19 spectrogram settings from the training SLURM/script.
SPEC_FS = 1000.0
SPEC_NPERSEG = 128
SPEC_NOVERLAP = 96
SPEC_NFFT = 128
SPEC_FREQ_MIN = 5.0
SPEC_FREQ_MAX = 150.0
SPEC_LOG_SCALE = 50.0
SPEC_NORMALIZE = True

# ai_19 robust preprocessing settings from the training SLURM/script.
DC_CORRECTION = True
COSINE_TAPER_MS = 20.0
FILTER_LOW_HZ = 20.0
FILTER_HIGH_HZ = 50.0
NORM_EXCL_RECEIVERS = (11, 12)
FFT_SIZE_EQ_TIME = False

# Spectrogram branch uses spec_source='preband': DC + taper + normalization, no 20-50 Hz bandpass.
SPEC_SOURCE = "preband"
SPEC_FILTER_LOW = 5.0
SPEC_FILTER_HIGH = 120.0

DEFAULT_COMMON_OUT_DIR = Path("/projects/genfwiml/meysam/common_ai_prediction_outputs")
DEFAULT_MODEL_CKPT = Path("/projects/genfwiml/meysam/final_runs/ai_19/best_model.pt")
DEFAULT_ROBUST_RAW = Path("/projects/genfwiml/meysam/real_field_data_numpy/drillfield_June28_raw.npy")
DEFAULT_ROBUST_LISOUSI = Path("/projects/genfwiml/meysam/real_field_data_numpy/drillfield_June28_lisousi.npy")
DEFAULT_SEVEN_ARRAYS_NPZ = Path("/projects/genfwiml/meysam/real_field_data_numpy/real_prediction_waveforms_model_independent.npz")
DEFAULT_UNSTACKED_NPZ = Path("/projects/genfwiml/meysam/real_field_data_numpy/OCT18_A4_16_to_20_unstacked_prediction_waveforms.npz")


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
# Reproducibility and setup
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
# ai_19 model input functions from training logic
# ============================================================

def sanitize_waveform_shape(
    waveform: np.ndarray,
    expected_receivers: int = EXPECTED_RECEIVERS,
    expected_time: int = EXPECTED_TIME,
) -> np.ndarray:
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


def standardize_waveform_batch(
    arr: np.ndarray,
    expected_receivers: int = EXPECTED_RECEIVERS,
    expected_time: int = EXPECTED_TIME,
) -> np.ndarray:
    """Return an array of shape (N, 24, expected_time)."""
    arr = np.asarray(arr)

    if np.iscomplexobj(arr):
        print("WARNING: complex waveform input detected. Using real part only.")
        arr = np.real(arr)

    arr = np.squeeze(arr)

    if arr.ndim == 2:
        return sanitize_waveform_shape(arr, expected_receivers, expected_time)[None, :, :]

    if arr.ndim < 2:
        raise ValueError(f"Expected at least 2D waveform data, got {arr.shape}")

    # Prefer common layouts: (N,24,T) or (N,T,24)
    if arr.ndim == 3:
        if arr.shape[1] == expected_receivers:
            items = [sanitize_waveform_shape(arr[i], expected_receivers, expected_time) for i in range(arr.shape[0])]
            return np.stack(items, axis=0).astype(np.float32)
        if arr.shape[2] == expected_receivers:
            items = [sanitize_waveform_shape(arr[i], expected_receivers, expected_time) for i in range(arr.shape[0])]
            return np.stack(items, axis=0).astype(np.float32)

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
    sample_shape = moved.shape[:-2]
    n_samples = int(np.prod(sample_shape)) if sample_shape else 1
    moved = moved.reshape(n_samples, moved.shape[-2], moved.shape[-1])

    items = [sanitize_waveform_shape(moved[i], expected_receivers, expected_time) for i in range(moved.shape[0])]
    return np.stack(items, axis=0).astype(np.float32)



def get_dc_corrected(data_np: np.ndarray) -> np.ndarray:
    """Trace-wise mean removal for (N,24,T)."""
    if data_np.ndim != 3:
        raise ValueError(f"Expected (N,24,T), got {data_np.shape}")
    mean = np.mean(data_np, axis=2, keepdims=True)
    return (data_np - mean).astype(np.float32)


def cosine_taper(n: int, p: float) -> np.ndarray:
    """Repo-style cosine taper window. p is the taper proportion at each side."""
    if p <= 0:
        return np.ones(n, dtype=np.float32)
    if p >= 0.5:
        raise ValueError("Proportion p must be between 0 and 0.5.")
    taper_length = int(p * n)
    taper = 0.5 * (1 - np.cos(np.linspace(0, np.pi, taper_length)))
    window = np.ones(n, dtype=np.float32)
    window[:taper_length] = taper
    window[-taper_length:] = taper[::-1]
    return window


def apply_taper_repo_style(waveforms: np.ndarray, cosine_taper_ms: float) -> np.ndarray:
    """Follows training code: window = cosine_taper(T, cosine_taper_ms*2/T)."""
    if cosine_taper_ms <= 0:
        return waveforms.astype(np.float32)
    t = waveforms.shape[-1]
    window = cosine_taper(t, cosine_taper_ms * 2 / t)
    return (waveforms * window[np.newaxis, np.newaxis, :]).astype(np.float32)


def butter_bandpass_sos(
    waveforms: np.ndarray,
    low_hz: float = FILTER_LOW_HZ,
    high_hz: float = FILTER_HIGH_HZ,
    fs: float = FS_HZ,
    order: int = 5,
) -> np.ndarray:
    sos = scipy.signal.butter(
        N=order,
        Wn=[low_hz, high_hz],
        btype="bandpass",
        fs=fs,
        output="sos",
    )
    return scipy.signal.sosfiltfilt(sos, waveforms, axis=-1).astype(np.float32)


def max_abs_normalize_waveform(
    waveform_batch: np.ndarray,
    exclude_receivers: Optional[Sequence[int]] = (11, 12),
    eps: float = 1e-12,
) -> np.ndarray:
    """Normalize each sample by max abs value, preserving relative trace amplitude."""
    if exclude_receivers is None:
        exclude_receivers = []

    if len(exclude_receivers) > 0:
        include = [i for i in range(waveform_batch.shape[1]) if i not in set(exclude_receivers)]
        ref = waveform_batch[:, include, :]
    else:
        ref = waveform_batch

    scale = np.max(np.abs(ref), axis=(1, 2), keepdims=True)
    return (waveform_batch / (scale + eps)).astype(np.float32)


def rfft_scaled(amplitude: np.ndarray, n: Optional[int] = None) -> np.ndarray:
    """rFFT scaling used by the training utility: rfft * 2/min(T,n)."""
    if n is None:
        n = amplitude.shape[-1]
    fft = np.fft.rfft(amplitude, n=n, axis=-1)
    fft *= 2.0 / min(amplitude.shape[-1], n)
    return fft


def make_time_abs_input_from_processed(waveform_batch: np.ndarray, fft_size_eq_time: bool = False) -> np.ndarray:
    """
    Create model input as (N,2,24,500):
      channel 0 = processed/scaled time waveform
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

    if out.shape[1:] != (EXPECTED_RECEIVERS, EXPECTED_TIME, 2):
        raise ValueError(f"Expected input shape (N,24,500,2), got {out.shape}")

    return np.transpose(out, (0, 3, 1, 2)).astype(np.float32)  # (N,2,24,500)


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
    """Create true 2D spectrogram input as (N,24,F,STFT_time)."""
    if waveform_batch.ndim != 3:
        raise ValueError(f"Expected waveform batch shape (N,24,T), got {waveform_batch.shape}")

    freqs, _, zxx = scipy.signal.stft(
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

    if log_scale is not None and log_scale > 0:
        spec = np.log1p(float(log_scale) * spec).astype(np.float32)

    if normalize:
        denom = np.max(np.abs(spec), axis=(1, 2, 3), keepdims=True)
        spec = spec / (denom + 1e-12)

    return spec.astype(np.float32)


def spectrogram_shape() -> Tuple[int, int]:
    dummy = np.zeros((1, EXPECTED_TIME), dtype=np.float32)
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


SPEC_N_FREQ, SPEC_N_FRAMES = spectrogram_shape()


def robust_preprocess_waveform_only(
    waveform_24xt: np.ndarray,
    *,
    dc_correction: bool = DC_CORRECTION,
    cosine_taper_ms: float = COSINE_TAPER_MS,
    filter_low: float = FILTER_LOW_HZ,
    filter_high: float = FILTER_HIGH_HZ,
    norm_x_excl_receivers: Sequence[int] = NORM_EXCL_RECEIVERS,
) -> np.ndarray:
    """Return the 20-50 Hz robust-preprocessed waveform used by ai_19 time/FFT branches."""
    waveform = sanitize_waveform_shape(waveform_24xt)[None, :, :].astype(np.float32)

    if dc_correction:
        waveform = get_dc_corrected(waveform)

    waveform = apply_taper_repo_style(waveform, cosine_taper_ms)
    waveform = butter_bandpass_sos(waveform, low_hz=filter_low, high_hz=filter_high, fs=FS_HZ, order=5)
    waveform = max_abs_normalize_waveform(waveform, exclude_receivers=list(norm_x_excl_receivers))
    return waveform[0].astype(np.float32)


def preprocess_waveform_for_spectrogram(
    waveform_24xt: np.ndarray,
    *,
    spec_source: str = SPEC_SOURCE,
    dc_correction: bool = DC_CORRECTION,
    cosine_taper_ms: float = COSINE_TAPER_MS,
    filter_low: float = FILTER_LOW_HZ,
    filter_high: float = FILTER_HIGH_HZ,
    norm_x_excl_receivers: Sequence[int] = NORM_EXCL_RECEIVERS,
    spec_filter_low: float = SPEC_FILTER_LOW,
    spec_filter_high: float = SPEC_FILTER_HIGH,
) -> np.ndarray:
    """
    Return the waveform used by ai_19 spectrogram branch.

    ai_19 was trained with spec_source='preband': DC correction + 20 ms taper +
    max-abs normalization, but no 20-50 Hz bandpass for the spectrogram branch.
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

    waveform = sanitize_waveform_shape(waveform_24xt)[None, :, :].astype(np.float32)

    if spec_source in {"preband", "wideband"}:
        if dc_correction:
            waveform = get_dc_corrected(waveform)
        waveform = apply_taper_repo_style(waveform, cosine_taper_ms)

        if spec_source == "wideband":
            waveform = butter_bandpass_sos(
                waveform,
                low_hz=spec_filter_low,
                high_hz=spec_filter_high,
                fs=FS_HZ,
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


def make_ai19_inputs(waveform_24xt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return:
      x_np       : (2,24,500), robust 20-50 Hz time + FFT input
      x_spec_np  : (24,SPEC_N_FREQ,SPEC_N_FRAMES), preband spectrogram input
    """
    waveform = sanitize_waveform_shape(waveform_24xt)

    processed_waveform = robust_preprocess_waveform_only(
        waveform,
        dc_correction=DC_CORRECTION,
        cosine_taper_ms=COSINE_TAPER_MS,
        filter_low=FILTER_LOW_HZ,
        filter_high=FILTER_HIGH_HZ,
        norm_x_excl_receivers=NORM_EXCL_RECEIVERS,
    )
    x_np = make_time_abs_input_from_processed(
        processed_waveform[None, :, :],
        fft_size_eq_time=FFT_SIZE_EQ_TIME,
    )[0]

    spec_waveform = preprocess_waveform_for_spectrogram(
        waveform,
        spec_source=SPEC_SOURCE,
        dc_correction=DC_CORRECTION,
        cosine_taper_ms=COSINE_TAPER_MS,
        filter_low=FILTER_LOW_HZ,
        filter_high=FILTER_HIGH_HZ,
        norm_x_excl_receivers=NORM_EXCL_RECEIVERS,
        spec_filter_low=SPEC_FILTER_LOW,
        spec_filter_high=SPEC_FILTER_HIGH,
    )
    x_spec_np = make_spectrogram_input_from_processed(spec_waveform[None, :, :])[0]

    if x_np.shape != (2, EXPECTED_RECEIVERS, EXPECTED_TIME):
        raise ValueError(f"Bad x shape: {x_np.shape}")
    if x_spec_np.shape != (EXPECTED_RECEIVERS, SPEC_N_FREQ, SPEC_N_FRAMES):
        raise ValueError(f"Bad x_spec shape: {x_spec_np.shape}; expected {(EXPECTED_RECEIVERS, SPEC_N_FREQ, SPEC_N_FRAMES)}")

    return x_np.astype(np.float32), x_spec_np.astype(np.float32)


# ============================================================
# ai_19 model architecture from training code
# ============================================================

class ScalingTorch(nn.Module):
    def __init__(self, fft_scale: float):
        super().__init__()
        self.fft_scale = float(fft_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fft_scale * x


class VantasselAndBhochhibhoya2025SpectrogramTorch(nn.Module):
    """VB2025 time+FFT model with a true 2D-CNN spectrogram branch."""

    def __init__(
        self,
        spec_n_freq: int,
        spec_n_frames: int,
        *,
        use_branch_gates: bool = True,
        use_aux_heads: bool = False,
    ):
        super().__init__()

        self.name = "VantasselAndBhochhibhoya2025_plus_spectrogram_2dcnn_noaux"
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

        # Spectrogram input after receiver removal: (N,22,F,T_stft).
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

        def make_aux_head() -> nn.Sequential:
            return nn.Sequential(
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(c128, 256),
                nn.ReLU(),
                nn.Linear(256, self.output_shape[0] * self.output_shape[1]),
            )

        # Present in the training class/state dict even when use_aux_heads=False.
        self.time_aux_head = make_aux_head()
        self.fft_aux_head = make_aux_head()
        self.spec_aux_head = make_aux_head()

    def get_branch_gates(self) -> torch.Tensor:
        if not self.use_branch_gates:
            return torch.ones(3, device=self.branch_gate_raw.device)
        return torch.nn.functional.softplus(self.branch_gate_raw)

    def forward(self, x: torch.Tensor, x_spec: torch.Tensor, branch_masks=None, return_aux: bool = False):
        if x.ndim != 4:
            raise ValueError(f"Expected 4D time/FFT input, got {x.shape}")
        if tuple(x.shape[1:]) != self.input_shape:
            raise ValueError(f"Expected input shape (batch,{self.input_shape}), got {x.shape}")
        if x_spec.ndim != 4:
            raise ValueError(f"Expected 4D spectrogram input, got {x_spec.shape}")
        if tuple(x_spec.shape[1:]) != self.spec_input_shape:
            raise ValueError(f"Expected spectrogram shape (batch,{self.spec_input_shape}), got {x_spec.shape}")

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


def strip_module_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if not any(k.startswith("module.") for k in state_dict.keys()):
        return state_dict
    return {k.replace("module.", "", 1): v for k, v in state_dict.items()}


def get_checkpoint_state_dict(checkpoint: Any) -> Dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"]
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    if isinstance(checkpoint, dict) and any(torch.is_tensor(v) for v in checkpoint.values()):
        return checkpoint
    raise ValueError(f"Unsupported checkpoint format: {type(checkpoint)}")


def load_ai19_model(checkpoint_path: Path, device: torch.device) -> nn.Module:
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)

    state_dict = strip_module_prefix(get_checkpoint_state_dict(checkpoint))
    model = VantasselAndBhochhibhoya2025SpectrogramTorch(
        spec_n_freq=SPEC_N_FREQ,
        spec_n_frames=SPEC_N_FRAMES,
        use_branch_gates=True,
        use_aux_heads=False,
    ).to(device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


@torch.no_grad()
def predict_one(model: nn.Module, waveform_24xt: np.ndarray, device: torch.device) -> np.ndarray:
    x_np, x_spec_np = make_ai19_inputs(waveform_24xt)
    x = torch.from_numpy(x_np[None, ...]).float().to(device)
    x_spec = torch.from_numpy(x_spec_np[None, ...]).float().to(device)
    pred = model(x, x_spec)
    if isinstance(pred, (tuple, list)):
        pred = pred[0]
    if pred.ndim == 4 and pred.shape[1] == 1:
        pred = pred[:, 0]
    pred_np = pred.detach().cpu().numpy()
    if pred_np.shape != (1, 20, 50):
        raise ValueError(f"Expected output shape (1,20,50), got {pred_np.shape}")
    return pred_np[0].astype(np.float32)


@torch.no_grad()
def predict_batch(model: nn.Module, waveforms_n24t: np.ndarray, device: torch.device, batch_size: int = 32) -> np.ndarray:
    waveforms_n24t = standardize_waveform_batch(waveforms_n24t)
    preds: List[np.ndarray] = []
    for start in range(0, waveforms_n24t.shape[0], batch_size):
        batch = waveforms_n24t[start:start + batch_size]
        xs = []
        xspecs = []
        for w in batch:
            x_np, x_spec_np = make_ai19_inputs(w)
            xs.append(x_np)
            xspecs.append(x_spec_np)
        x = torch.from_numpy(np.stack(xs, axis=0).astype(np.float32)).float().to(device)
        x_spec = torch.from_numpy(np.stack(xspecs, axis=0).astype(np.float32)).float().to(device)
        y = model(x, x_spec)
        if isinstance(y, (tuple, list)):
            y = y[0]
        if y.ndim == 4 and y.shape[1] == 1:
            y = y[:, 0]
        preds.append(y.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(preds, axis=0).astype(np.float32)


# ============================================================
# Data loading helpers
# ============================================================

def load_numpy_payload(path: Path, key: Optional[str] = None) -> Tuple[np.ndarray, str]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing file: {path}")

    if path.suffix.lower() == ".npz":
        data = np.load(path, allow_pickle=True)
        if key is not None:
            if key not in data.files:
                raise KeyError(f"Key '{key}' not found in {path}. Available keys: {data.files}")
            return data[key], key

        preferred = [
            "prediction_waveforms",
            "lisousi_waveforms_unstacked_full",
            "lisousi_waveforms_unstacked_first500",
            "waveforms",
            "waveform",
            "data",
            "x",
            "raw",
            "records",
            "traces",
        ]
        for k in preferred:
            if k in data.files:
                arr = data[k]
                if isinstance(arr, np.ndarray) and arr.ndim >= 2 and np.issubdtype(arr.dtype, np.number):
                    return arr, k

        for k in data.files:
            arr = data[k]
            if isinstance(arr, np.ndarray) and arr.ndim >= 2 and np.issubdtype(arr.dtype, np.number):
                return arr, k

        raise ValueError(f"No numeric waveform-like array found in {path}. Keys: {data.files}")

    arr = np.load(path, allow_pickle=True)
    return arr, "npy_array"


def load_optional_labels_from_npz(path: Path, preferred_keys: Sequence[str]) -> Optional[List[str]]:
    path = Path(path)
    if path.suffix.lower() != ".npz" or not path.is_file():
        return None
    data = np.load(path, allow_pickle=True)
    for k in preferred_keys:
        if k in data.files:
            try:
                return [str(x) for x in data[k]]
            except Exception:
                pass
    return None


# ============================================================
# Robustness transforms
# ============================================================

def shift_waveform_time(waveform_24xt: np.ndarray, shift_samples: int) -> np.ndarray:
    waveform = np.asarray(waveform_24xt, dtype=np.float32)
    if shift_samples == 0:
        return waveform.copy()
    out = np.zeros_like(waveform)
    if shift_samples > 0:
        if shift_samples < waveform.shape[1]:
            out[:, shift_samples:] = waveform[:, :-shift_samples]
    else:
        s = abs(shift_samples)
        if s < waveform.shape[1]:
            out[:, :-s] = waveform[:, s:]
    return out.astype(np.float32)


def apply_robustness_transform(waveform_24xt: np.ndarray, kind: str, padding_ms: int = 0) -> np.ndarray:
    if kind == "horizontal_flip":
        return waveform_24xt[::-1, :].copy()
    if kind == "negate":
        return (-waveform_24xt).copy()
    if kind == "padding":
        shift_samples = int(round(float(padding_ms) * FS_HZ / 1000.0))
        return shift_waveform_time(waveform_24xt, shift_samples)
    raise ValueError(f"Unknown robustness kind: {kind}")


def postprocess_prediction(pred_20x50: np.ndarray, kind: str) -> np.ndarray:
    if kind == "horizontal_flip":
        return pred_20x50[:, ::-1].copy()
    return pred_20x50


ROBUSTNESS_TESTS = [
    {"name": "horizontal_flip", "label": "Horizontal Flip", "kind": "horizontal_flip", "padding_ms": 0},
    {"name": "negate", "label": "Negate Waveforms", "kind": "negate", "padding_ms": 0},
    {"name": "padding_0ms", "label": "Time Padding 0 ms", "kind": "padding", "padding_ms": 0},
    {"name": "padding_15ms", "label": "Time Padding 15 ms", "kind": "padding", "padding_ms": 15},
    {"name": "padding_30ms", "label": "Time Padding 30 ms", "kind": "padding", "padding_ms": 30},
]


# ============================================================
# Plotting helpers
# ============================================================

def plot_prediction_grid(
    predictions: np.ndarray,
    labels: Sequence[str],
    title: str,
    out_png: Path,
    vmin: float,
    vmax: float,
    ncols: Optional[int] = None,
) -> None:
    predictions = np.asarray(predictions, dtype=np.float32)
    if predictions.ndim != 3:
        raise ValueError(f"Expected predictions (N,20,50), got {predictions.shape}")

    n = predictions.shape[0]
    if ncols is None:
        ncols = n
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(2.55 * ncols + 0.45, 1.25 * nrows + 1.05),
        sharex=True,
        sharey=True,
        squeeze=False,
    )

    im = None
    for i in range(nrows * ncols):
        ax = axes.flat[i]
        if i < n:
            im = ax.imshow(
                predictions[i],
                extent=IMAGE_EXTENT,
                aspect="equal",
                origin="upper",
                interpolation="nearest",
                cmap=vs_cmap,
                vmin=vmin,
                vmax=vmax,
            )
            ax.set_title(str(labels[i]), fontsize=8.5, pad=4)
            ax.set_xlim(DISTANCE_MIN, DISTANCE_MAX)
            ax.set_ylim(DEPTH_MAX, DEPTH_MIN)
            ax.set_xticks([5, 30, 55])
            ax.set_yticks([0, 10, 20])
            ax.tick_params(labelsize=8, length=2)
        else:
            ax.axis("off")

    for ax in axes[-1, :]:
        ax.set_xlabel("Distance (m)", fontsize=8.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("Depth (m)", fontsize=8.5)

    if im is not None:
        cbar = fig.colorbar(im, ax=axes, shrink=0.72, pad=0.012, ticks=[vmin, (vmin + vmax) / 2, vmax])
        cbar.set_label("Shear Wave Velocity\n(m/s)", fontsize=8.5)
        cbar.ax.tick_params(labelsize=8)
        cbar.ax.invert_yaxis()

    fig.suptitle(title, fontsize=11.5, y=0.995)
    fig.subplots_adjust(left=0.055, right=0.925, top=0.81, bottom=0.14, wspace=0.045, hspace=0.08)
    out_png = Path(out_png)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def mapd_vs_baseline(pred: np.ndarray, baseline: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - baseline) / np.maximum(np.abs(baseline), 1e-12)) * 100.0)


# ============================================================
# Tasks
# ============================================================

def run_robustness_tests(
    model: nn.Module,
    device: torch.device,
    output_root: Path,
    robust_inputs: Sequence[Tuple[str, Path]],
    sample_index: int,
    vmin: float,
    vmax: float,
) -> None:
    out_dir = mkdir(output_root / "robustness" / MODEL_ID)

    for case_name, path in robust_inputs:
        if not path.is_file():
            print(f"WARNING: skipping missing robustness input: {path}")
            continue

        payload, used_key = load_numpy_payload(path)
        waveforms = standardize_waveform_batch(payload)
        idx = min(sample_index, waveforms.shape[0] - 1)
        waveform = waveforms[idx]

        print(f"\nRobustness input: {case_name}")
        print(f"  path      : {path}")
        print(f"  used_key  : {used_key}")
        print(f"  all shape : {waveforms.shape}")
        print(f"  sample idx: {idx}")

        preds = []
        labels = []
        save_dict: Dict[str, Any] = {}

        for test in ROBUSTNESS_TESTS:
            wf_aug = apply_robustness_transform(waveform, test["kind"], int(test["padding_ms"]))
            pred = predict_one(model, wf_aug, device)
            pred = postprocess_prediction(pred, test["kind"])

            preds.append(pred)
            labels.append(test["label"])
            save_dict[test["name"]] = pred.astype(np.float32)

        preds_arr = np.stack(preds, axis=0).astype(np.float32)
        baseline = save_dict["padding_0ms"]

        rows = []
        for test in ROBUSTNESS_TESTS:
            rows.append(
                {
                    "model_id": MODEL_ID,
                    "real_case": case_name,
                    "input_path": str(path),
                    "input_key": used_key,
                    "sample_index": idx,
                    "test_name": test["name"],
                    "test_label": test["label"],
                    "mapd_vs_padding_0ms_percent": mapd_vs_baseline(save_dict[test["name"]], baseline),
                }
            )

        npz_path = out_dir / f"{MODEL_ID}_robustness_{case_name}_predictions.npz"
        csv_path = out_dir / f"{MODEL_ID}_robustness_{case_name}_mapd.csv"
        fig_path = out_dir / f"{MODEL_ID}_robustness_{case_name}.png"
        meta_path = out_dir / f"{MODEL_ID}_robustness_{case_name}_metadata.json"

        np.savez_compressed(
            npz_path,
            model_id=np.asarray(MODEL_ID),
            real_case=np.asarray(case_name),
            source_path=np.asarray(str(path)),
            source_key=np.asarray(used_key),
            sample_index=np.asarray(idx),
            test_names=np.asarray([t["name"] for t in ROBUSTNESS_TESTS]),
            test_labels=np.asarray(labels),
            predictions=preds_arr,
            **save_dict,
        )
        write_csv(rows, csv_path)
        write_json(
            {
                "model_id": MODEL_ID,
                "task": "robustness",
                "real_case": case_name,
                "source_path": str(path),
                "source_key": used_key,
                "sample_index": idx,
                "prediction_npz": str(npz_path),
                "mapd_csv": str(csv_path),
                "figure": str(fig_path),
                "color_scale": {"vmin": vmin, "vmax": vmax},
                "input_preprocessing": "ai_19 inference: time/FFT branch uses DC correction, 20 ms repo-style taper, 20-50 Hz Butterworth bandpass, max-abs normalization excluding receivers 11 and 12; spectrogram branch uses spec_source=preband (DC + taper + max-abs normalization, no 20-50 Hz bandpass)",
                "spectrogram_settings": {
                    "fs": SPEC_FS,
                    "nperseg": SPEC_NPERSEG,
                    "noverlap": SPEC_NOVERLAP,
                    "nfft": SPEC_NFFT,
                    "freq_min": SPEC_FREQ_MIN,
                    "freq_max": SPEC_FREQ_MAX,
                    "log_scale": SPEC_LOG_SCALE,
                    "normalize": SPEC_NORMALIZE,
                    "n_freq": SPEC_N_FREQ,
                    "n_frames": SPEC_N_FRAMES,
                },
            },
            meta_path,
        )
        plot_prediction_grid(
            preds_arr,
            labels,
            title=f"{MODEL_ID}: robustness test — {case_name}",
            out_png=fig_path,
            vmin=vmin,
            vmax=vmax,
            ncols=len(labels),
        )

        print(f"  saved: {npz_path}")
        print(f"  saved: {csv_path}")
        print(f"  saved: {fig_path}")


def run_seven_arrays(
    model: nn.Module,
    device: torch.device,
    output_root: Path,
    seven_arrays_path: Path,
    waveform_key: Optional[str],
    vmin: float,
    vmax: float,
    batch_size: int,
) -> None:
    out_dir = mkdir(output_root / "seven_arrays" / MODEL_ID)

    if not seven_arrays_path.is_file():
        print(f"WARNING: skipping missing seven-array input: {seven_arrays_path}")
        return

    payload, used_key = load_numpy_payload(seven_arrays_path, waveform_key)
    waveforms = standardize_waveform_batch(payload)

    if waveforms.shape[0] < 7:
        print(f"WARNING: seven-array input has only {waveforms.shape[0]} samples; plotting all available.")

    waveforms_to_use = waveforms[:7] if waveforms.shape[0] >= 7 else waveforms

    labels = load_optional_labels_from_npz(seven_arrays_path, ["prediction_headings", "headings", "array_ids", "array_id"])
    if labels is None or len(labels) < waveforms_to_use.shape[0]:
        labels = [f"Array {i}" for i in range(1, waveforms_to_use.shape[0] + 1)]
    else:
        labels = labels[:waveforms_to_use.shape[0]]

    preds = predict_batch(model, waveforms_to_use, device, batch_size=batch_size)

    npz_path = out_dir / f"{MODEL_ID}_seven_arrays_predictions.npz"
    fig_path = out_dir / f"{MODEL_ID}_seven_arrays.png"
    meta_path = out_dir / f"{MODEL_ID}_seven_arrays_metadata.json"

    np.savez_compressed(
        npz_path,
        model_id=np.asarray(MODEL_ID),
        source_path=np.asarray(str(seven_arrays_path)),
        source_key=np.asarray(used_key),
        labels=np.asarray(labels),
        input_waveforms=waveforms_to_use.astype(np.float32),
        predictions=preds.astype(np.float32),
    )
    write_json(
        {
            "model_id": MODEL_ID,
            "task": "seven_arrays",
            "source_path": str(seven_arrays_path),
            "source_key": used_key,
            "n_arrays": int(waveforms_to_use.shape[0]),
            "prediction_npz": str(npz_path),
            "figure": str(fig_path),
            "color_scale": {"vmin": vmin, "vmax": vmax},
        },
        meta_path,
    )
    plot_prediction_grid(
        preds,
        labels,
        title=f"{MODEL_ID}: 7-array real-field predictions",
        out_png=fig_path,
        vmin=vmin,
        vmax=vmax,
        ncols=preds.shape[0],
    )

    print(f"\nSeven-array predictions saved: {npz_path}")
    print(f"Seven-array figure saved     : {fig_path}")


def run_five_shots_vs_stacked(
    model: nn.Module,
    device: torch.device,
    output_root: Path,
    unstacked_path: Path,
    stacked_path: Path,
    unstacked_key: Optional[str],
    stacked_key: Optional[str],
    stacked_index: int,
    vmin: float,
    vmax: float,
    batch_size: int,
) -> None:
    out_dir = mkdir(output_root / "five_shots_vs_stacked" / MODEL_ID)

    if not unstacked_path.is_file():
        print(f"WARNING: skipping missing unstacked input: {unstacked_path}")
        return
    if not stacked_path.is_file():
        print(f"WARNING: skipping missing stacked input: {stacked_path}")
        return

    un_payload, un_used_key = load_numpy_payload(unstacked_path, unstacked_key)
    un_waveforms = standardize_waveform_batch(un_payload)

    if un_waveforms.shape[0] < 5:
        raise ValueError(f"Expected at least 5 unstacked shots, got {un_waveforms.shape}")
    un_waveforms = un_waveforms[:5]

    stacked_payload, st_used_key = load_numpy_payload(stacked_path, stacked_key)
    stacked_waveforms = standardize_waveform_batch(stacked_payload)
    st_idx = min(int(stacked_index), stacked_waveforms.shape[0] - 1)
    stacked_waveform = stacked_waveforms[st_idx:st_idx + 1]

    all_waveforms = np.concatenate([un_waveforms, stacked_waveform], axis=0).astype(np.float32)

    labels = load_optional_labels_from_npz(unstacked_path, ["prediction_headings", "headings", "file_ids"])
    if labels is not None and len(labels) >= 5:
        shot_labels = [f"Shot {i+1}\n{labels[i]}" for i in range(5)]
    else:
        shot_labels = [f"Shot {i}" for i in range(1, 6)]
    labels = shot_labels + ["Stacked"]

    preds = predict_batch(model, all_waveforms, device, batch_size=batch_size)

    npz_path = out_dir / f"{MODEL_ID}_five_shots_plus_stacked_predictions.npz"
    fig_path = out_dir / f"{MODEL_ID}_five_shots_plus_stacked.png"
    meta_path = out_dir / f"{MODEL_ID}_five_shots_plus_stacked_metadata.json"

    np.savez_compressed(
        npz_path,
        model_id=np.asarray(MODEL_ID),
        unstacked_source_path=np.asarray(str(unstacked_path)),
        unstacked_source_key=np.asarray(un_used_key),
        stacked_source_path=np.asarray(str(stacked_path)),
        stacked_source_key=np.asarray(st_used_key),
        stacked_index=np.asarray(st_idx),
        labels=np.asarray(labels),
        input_waveforms=all_waveforms.astype(np.float32),
        predictions=preds.astype(np.float32),
    )
    write_json(
        {
            "model_id": MODEL_ID,
            "task": "five_shots_vs_stacked",
            "unstacked_source_path": str(unstacked_path),
            "unstacked_source_key": un_used_key,
            "stacked_source_path": str(stacked_path),
            "stacked_source_key": st_used_key,
            "stacked_index": int(st_idx),
            "prediction_npz": str(npz_path),
            "figure": str(fig_path),
            "color_scale": {"vmin": vmin, "vmax": vmax},
        },
        meta_path,
    )
    plot_prediction_grid(
        preds,
        labels,
        title=f"{MODEL_ID}: five unstacked shots vs stacked prediction",
        out_png=fig_path,
        vmin=vmin,
        vmax=vmax,
        ncols=6,
    )

    print(f"\nFive shots vs stacked predictions saved: {npz_path}")
    print(f"Five shots vs stacked figure saved     : {fig_path}")


# ============================================================
# Simple file writers without pandas dependency
# ============================================================

def write_json(obj: Dict[str, Any], path: Path) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    if not rows:
        path.write_text("")
        return
    columns = list(rows[0].keys())
    with open(path, "w") as f:
        f.write(",".join(columns) + "\n")
        for row in rows:
            vals = []
            for col in columns:
                val = row.get(col, "")
                text = str(val).replace('"', '""')
                if any(ch in text for ch in [",", "\n", '"']):
                    text = f'"{text}"'
                vals.append(text)
            f.write(",".join(vals) + "\n")


# ============================================================
# CLI
# ============================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run ai_19 common real-field prediction exports.")

    p.add_argument("--checkpoint", type=Path, default=DEFAULT_MODEL_CKPT)
    p.add_argument("--common_out_dir", type=Path, default=DEFAULT_COMMON_OUT_DIR)

    p.add_argument("--robust_raw_path", type=Path, default=DEFAULT_ROBUST_RAW)
    p.add_argument("--robust_lisousi_path", type=Path, default=DEFAULT_ROBUST_LISOUSI)
    p.add_argument("--robust_sample_index", type=int, default=0)

    p.add_argument("--seven_arrays_npz", type=Path, default=DEFAULT_SEVEN_ARRAYS_NPZ)
    p.add_argument("--seven_arrays_key", type=str, default=None)

    p.add_argument("--unstacked_npz", type=Path, default=DEFAULT_UNSTACKED_NPZ)
    p.add_argument("--unstacked_key", type=str, default=None)

    p.add_argument("--stacked_npz", type=Path, default=DEFAULT_SEVEN_ARRAYS_NPZ)
    p.add_argument("--stacked_key", type=str, default=None)
    p.add_argument("--stacked_index", type=int, default=3, help="Array 4 is index 3 in a 7-array stacked file.")

    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--vmin", type=float, default=0.0)
    p.add_argument("--vmax", type=float, default=1000.0)

    p.add_argument("--skip_robustness", action="store_true")
    p.add_argument("--skip_seven_arrays", action="store_true")
    p.add_argument("--skip_five_shots", action="store_true")

    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 80)
    print("ai_19 common prediction exports")
    print(f"Device        : {device}")
    if device.type == "cuda":
        print(f"GPU           : {torch.cuda.get_device_name(0)}")
    print(f"Checkpoint    : {args.checkpoint}")
    print(f"Common out dir: {args.common_out_dir}")
    print(f"Spectrogram   : F={SPEC_N_FREQ}, frames={SPEC_N_FRAMES}, nperseg={SPEC_NPERSEG}, noverlap={SPEC_NOVERLAP}, nfft={SPEC_NFFT}, range={SPEC_FREQ_MIN}-{SPEC_FREQ_MAX} Hz")
    print("=" * 80)

    mkdir(args.common_out_dir)
    model = load_ai19_model(args.checkpoint, device)

    run_metadata = {
        "model_id": MODEL_ID,
        "checkpoint": str(args.checkpoint),
        "common_out_dir": str(args.common_out_dir),
        "device": str(device),
        "vmin": args.vmin,
        "vmax": args.vmax,
        "tasks": {
            "robustness": not args.skip_robustness,
            "seven_arrays": not args.skip_seven_arrays,
            "five_shots_vs_stacked": not args.skip_five_shots,
        },
        "preprocessing": {
            "dc_correction": True,
            "taper": "repo-style 20 ms cosine taper",
            "bandpass_filter": "20-50 Hz, 5th-order Butterworth for time/FFT branches",
            "normalize_x": True,
            "norm_x_excl_receivers": [11, 12],
            "fft_option": "time_abs",
            "model_uses_fft_channel": True,
            "model_uses_spectrogram_branch": True,
            "spectrogram_source": SPEC_SOURCE,
            "spectrogram_branch_preprocessing": "DC correction + 20 ms taper + max-abs normalization; no 20-50 Hz bandpass",
            "expected_model_input_shape": [2, 24, 500],
            "expected_spectrogram_input_shape": [24, SPEC_N_FREQ, SPEC_N_FRAMES],
            "target_units": "m/s",
        },
        "spectrogram_settings": {
            "fs": SPEC_FS,
            "nperseg": SPEC_NPERSEG,
            "noverlap": SPEC_NOVERLAP,
            "nfft": SPEC_NFFT,
            "freq_min": SPEC_FREQ_MIN,
            "freq_max": SPEC_FREQ_MAX,
            "log_scale": SPEC_LOG_SCALE,
            "normalize": SPEC_NORMALIZE,
        },
    }
    write_json(run_metadata, args.common_out_dir / f"{MODEL_ID}_run_metadata.json")

    if not args.skip_robustness:
        robust_inputs = [
            ("raw", args.robust_raw_path),
            ("lisousi", args.robust_lisousi_path),
        ]
        run_robustness_tests(
            model=model,
            device=device,
            output_root=args.common_out_dir,
            robust_inputs=robust_inputs,
            sample_index=args.robust_sample_index,
            vmin=args.vmin,
            vmax=args.vmax,
        )

    if not args.skip_seven_arrays:
        run_seven_arrays(
            model=model,
            device=device,
            output_root=args.common_out_dir,
            seven_arrays_path=args.seven_arrays_npz,
            waveform_key=args.seven_arrays_key,
            vmin=args.vmin,
            vmax=args.vmax,
            batch_size=args.batch_size,
        )

    if not args.skip_five_shots:
        run_five_shots_vs_stacked(
            model=model,
            device=device,
            output_root=args.common_out_dir,
            unstacked_path=args.unstacked_npz,
            stacked_path=args.stacked_npz,
            unstacked_key=args.unstacked_key,
            stacked_key=args.stacked_key,
            stacked_index=args.stacked_index,
            vmin=args.vmin,
            vmax=args.vmax,
            batch_size=args.batch_size,
        )

    print("\nDone.")
    print(f"All ai_19 outputs are under: {args.common_out_dir}")


if __name__ == "__main__":
    main()
