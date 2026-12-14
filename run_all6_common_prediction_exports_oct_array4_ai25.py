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
  ai_25 : proposed Section-3 learnable-STFT model, robust preprocessing/augmentation-trained, time+FFT+spec

Training-time augmentation is NOT applied during inference. Only the matching inference
preprocessing/input construction is applied for each model.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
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

# Fixed SciPy spectrogram settings for ai_16 only. AI25 reads settings from its checkpoint.
SPEC_FS = 1000.0
SPEC_NPERSEG = 128
SPEC_NOVERLAP = 96
SPEC_NFFT = 128
SPEC_FREQ_MIN = 5.0
SPEC_FREQ_MAX = 150.0
SPEC_LOG_SCALE = 50.0
SPEC_NORMALIZE = True

# Common robust preprocessing settings for ai_21, ai_20, ai_25 time/FFT branch.
DC_CORRECTION = True
COSINE_TAPER_MS = 20.0
FILTER_LOW_HZ = 20.0
FILTER_HIGH_HZ = 50.0
NORM_EXCL_RECEIVERS = (11, 12)
FFT_SIZE_EQ_TIME = False

# AI25 spectrogram branch uses the preband source waveform (STFT is inside model).
SPEC_SOURCE_AI25 = "preband"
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
    "ai_25": Path("/projects/genfwiml/meysam/final_runs/ai_25/best_model.pt"),
}

MODEL_ORDER = ["ai_14", "ai_1", "ai_16", "ai_21", "ai_20", "ai_25"]
MODEL_TITLES = {
    "ai_14": "Vantassel 2022\nw/o preproc. and aug.",
    "ai_1":  "Vantassel 2025\nw/o preproc. and aug.",
    "ai_16": "Proposed\nw/o preproc. and aug.",
    "ai_21": "Vantassel 2022\nw/ preproc. and aug.",
    "ai_20": "Vantassel 2025\nw/ preproc. and aug.",
    "ai_25": "Proposed learnable STFT\nw/ preproc. and aug.",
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


# Exact Section-3 training architecture (including the learned Hann window,
# zero-padded/nonpadded variants, and the complete original auxiliary-head keys).
# Only the optional padding selector and class name differ from the training file.
class DifferentiableFixedSizeSTFT(nn.Module):
    """Leiber et al. (EUSIPCO 2022), Section 3: learn *only* theta.

    Equation (3): S[i,f] = sum_{k=0}^{N-1} h_{N,theta}[k] x[b_i+k]
                                   exp(-2 pi j k f / N).
    Equation (4): centered continuous Hann taper with effective support theta
    inside the constant numerical support N. Frame positions b_i=i*hop
    stay fixed as theta changes.

    Preserves the previous SciPy spectrogram pipeline:
      - boundary=None, padded=False; same constant hop, N, selected FFT bins
      - abs(complex STFT), log1p(log_scale * magnitude)
      - max-abs normalization per example across receivers, frequencies, frames.

    The original scipy.signal.stft uses a DFT-even (periodic) Hann. The paper's
    centered continuous Hann differs slightly, even near theta=N. That minor
    difference is intrinsic to adopting the cited window definition.
    """

    def __init__(
        self,
        n_support: int = 128,
        hop_length: int = 32,
        fs: float = 1000.0,
        freq_min: Optional[float] = 5.0,
        freq_max: Optional[float] = 150.0,
        log_scale: float = 50.0,
        normalize: bool = True,
        centered_zero_padding: bool = True,
    ):
        super().__init__()
        if n_support < 4 or hop_length < 1 or hop_length > n_support:
            raise ValueError('Invalid fixed numerical support N or hop length')
        self.n_support = int(n_support)
        self.hop_length = int(hop_length)
        self.log_scale = float(log_scale)
        self.normalize = bool(normalize)
        self.centered_zero_padding = bool(centered_zero_padding)
        self.theta_min = 2.0  # numerical lower bound; not a tuned hyperparameter

        # One learnable continuous theta (in samples) shared by all receiver traces.
        # Start nearly equal to the old 128-sample fixed window without placing
        # theta at a hard boundary. Sigmoid keeps 2 < theta < N.
        theta_init = 96.0
        theta_init = max(self.theta_min + 1e-3, theta_init)
        q = (theta_init - self.theta_min) / (self.n_support - self.theta_min)
        self.theta_raw = nn.Parameter(torch.tensor(math.log(q / (1.0 - q)), dtype=torch.float32))

        k = torch.arange(self.n_support, dtype=torch.float32)
        self.register_buffer('sample_indices', k)
        freqs = torch.fft.rfftfreq(self.n_support, d=1.0 / float(fs))
        mask = torch.ones_like(freqs, dtype=torch.bool)
        if freq_min is not None:
            mask = mask & (freqs >= float(freq_min))
        if freq_max is not None:
            mask = mask & (freqs <= float(freq_max))
        selected = torch.nonzero(mask, as_tuple=True)[0]
        if selected.numel() == 0:
            raise ValueError('No spectrogram frequencies selected')
        self.register_buffer('frequency_bin_indices', selected)
        self.register_buffer('frequency_hz', freqs[selected])

    def theta_samples(self):
        return self.theta_min + (self.n_support - self.theta_min) * torch.sigmoid(self.theta_raw)

    def forward(self, waveform):
        # waveform: (B,24,500), spectrogram: (B,24,F,T_frames).
        if waveform.ndim != 3 or waveform.shape[1] != 24:
            raise ValueError(f'Expected (batch,24,time) spectrogram waveform, got {waveform.shape}')
        if waveform.shape[-1] < self.n_support:
            raise ValueError('Waveform shorter than fixed STFT support')

        # Keep FFT operations in fp32 (also safe if AMP is enabled elsewhere).
        waveform = waveform.float()
        theta = self.theta_samples()
        k = self.sample_indices
        # Eq (4) centered effective window: [ (N-1-theta)/2, (N-1+theta)/2 ].
        u = k - (self.n_support - 1.0 - theta) / 2.0
        # Smooth Hann on 0<=u<=theta, zero outside. The outside mask does not
        # obstruct d/dtheta at the boundary: Hann and its first derivative vanish.
        inside = (u >= 0.0) & (u <= theta)
        window = torch.where(
            inside,
            0.5 - 0.5 * torch.cos(2.0 * math.pi * u / theta),
            torch.zeros_like(u),
        )
        # SciPy stft uses spectrum scaling 1 / sum(window), not raw DFT magnitude.
        window = window / window.sum().clamp_min(1e-12)
        # Match the Section-3 training checkpoint: centered zero-padded
        # analysis frames if used in training, otherwise no boundary padding.
        if self.centered_zero_padding:
            pad = self.n_support // 2
            waveform = torch.nn.functional.pad(
                waveform, (pad, pad), mode="constant", value=0.0
            )
        frames = waveform.unfold(
            dimension=-1,
            size=self.n_support,
            step=self.hop_length,
        )
        z = torch.fft.rfft(frames * window, n=self.n_support, dim=-1)
        z = z.index_select(dim=-1, index=self.frequency_bin_indices)
        # B,R,frames,freq -> B,R,freq,frames
        spec = z.abs().transpose(-2, -1)
        if self.log_scale > 0:
            spec = torch.log1p(self.log_scale * spec)
        if self.normalize:
            denom = spec.abs().amax(dim=(1, 2, 3), keepdim=True)
            spec = spec / (denom + 1e-12)
        return spec


class VantasselAndBhochhibhoya2025Section3STFTTorch(nn.Module):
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
        centered_zero_padding: bool = True,
        use_branch_gates: bool = True,
        use_aux_heads: bool = True,
    ):
        super().__init__()

        self.name = "VantasselAndBhochhibhoya2025_plus_learnable_STFT_2dcnn_noaux"
        self.input_shape = (2, 24, 500)
        self.spec_input_shape = (24, int(spec_n_freq), int(spec_n_frames))
        if spec_nfft != spec_nperseg:
            raise ValueError('Section 3 numerical support N requires spec_nfft == spec_nperseg')
        self.learnable_stft = DifferentiableFixedSizeSTFT(
            n_support=spec_nfft,
            hop_length=spec_nperseg - spec_noverlap,
            fs=spec_fs,
            freq_min=spec_freq_min,
            freq_max=spec_freq_max,
            log_scale=spec_log_scale,
            normalize=spec_normalize,
            centered_zero_padding=centered_zero_padding,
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
        assert x_spec.shape[1:] == self.spec_input_shape, (
            f"Expected computed spectrogram (batch,{self.spec_input_shape}), got {x_spec.shape}"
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


class VantasselAndBhochhibhoya2025SpectrogramTorch(nn.Module):
    """VB2025 time+FFT model with fixed SciPy spectrogram branch. Used for ai_16."""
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


def _ai25_architecture_from_checkpoint(checkpoint: Any, state_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Reconstruct the Section-3 STFT configuration recorded during training.

    Loading the exact learned theta_raw and STFT buffers with strict=True is
    mandatory. The padding choice affects inference but is not itself a saved
    tensor, so recover it from the recorded spectrogram frame count.
    """
    config = checkpoint.get("config", {}) if isinstance(checkpoint, dict) else {}
    config = config if isinstance(config, dict) else {}
    spec = config.get("spectrogram_config", {})
    spec = spec if isinstance(spec, dict) else {}

    samples_key = "learnable_stft.sample_indices"
    bins_key = "learnable_stft.frequency_bin_indices"
    theta_key = "learnable_stft.theta_raw"
    for key in (samples_key, bins_key, theta_key):
        if key not in state_dict:
            raise ValueError(
                f"AI25 checkpoint missing {key!r}. This is not a compatible "
                "Section-3 learnable-STFT checkpoint."
            )

    n_support = int(state_dict[samples_key].numel())
    nperseg = int(spec.get("nperseg", config.get("spec_nperseg", n_support)))
    nfft = int(spec.get("nfft", config.get("spec_nfft", n_support)))
    noverlap = int(spec.get("noverlap", config.get("spec_noverlap", n_support - 32)))
    fs = float(spec.get("fs", config.get("spec_fs", FS_HZ)))
    freq_min = spec.get("freq_min", config.get("spec_freq_min", SPEC_FREQ_MIN))
    freq_max = spec.get("freq_max", config.get("spec_freq_max", SPEC_FREQ_MAX))
    log_scale = float(spec.get("log_scale", config.get("spec_log_scale", SPEC_LOG_SCALE)))
    normalize = bool(spec.get("normalize_per_sample", not config.get("no_spec_normalize", False)))
    source = str(spec.get("spec_source", config.get("spec_source", "preband"))).lower()
    if source != "preband":
        raise ValueError(
            f"AI25 checkpoint expects spec_source={source!r}, but this export "
            "script supports the matching preband waveform only. Refusing to "
            "silently use incorrect preprocessing."
        )
    if not (nperseg == nfft == n_support):
        raise ValueError("AI25 STFT numerical support does not agree with its checkpoint")
    if not (0 <= noverlap < n_support):
        raise ValueError(f"AI25 checkpoint has invalid overlap {noverlap}")
    if abs(fs - FS_HZ) > 1e-6:
        raise ValueError(f"Expected training fs={FS_HZ} Hz, got {fs}")
    if int(config.get("expected_time", EXPECTED_TIME)) != EXPECTED_TIME:
        raise ValueError("AI25 checkpoint waveform length differs from 500")

    hop = nperseg - noverlap
    n_frames_unpadded = (EXPECTED_TIME - n_support) // hop + 1
    n_frames_padded = (EXPECTED_TIME + 2 * (n_support // 2) - n_support) // hop + 1
    recorded_frames = spec.get("n_stft_frames", None)
    if recorded_frames is None:
        shape = spec.get("model_spectrogram_input_shape", None)
        if isinstance(shape, (list, tuple)) and len(shape) == 3:
            recorded_frames = shape[2]
    if recorded_frames is None:
        raise ValueError(
            "The AI25 checkpoint has no recorded STFT frame count. "
            "Cannot determine whether the Section-3 run used centered zero "
            "padding. Check checkpoint['config']['spectrogram_config']."
        )
    recorded_frames = int(recorded_frames)
    if recorded_frames == n_frames_padded and recorded_frames != n_frames_unpadded:
        centered_zero_padding = True
    elif recorded_frames == n_frames_unpadded and recorded_frames != n_frames_padded:
        centered_zero_padding = False
    else:
        raise ValueError(
            f"AI25 stored {recorded_frames} time frames, but expected "
            f"{n_frames_unpadded} (unpadded) or {n_frames_padded} "
            f"(centered zero padding) for N={n_support}, hop={hop}."
        )

    n_freq = int(state_dict[bins_key].numel())
    args = dict(
        spec_n_freq=n_freq,
        spec_n_frames=recorded_frames,
        spec_fs=fs,
        spec_nperseg=nperseg,
        spec_noverlap=noverlap,
        spec_nfft=nfft,
        spec_freq_min=None if freq_min is None else float(freq_min),
        spec_freq_max=None if freq_max is None else float(freq_max),
        spec_log_scale=log_scale,
        spec_normalize=normalize,
        centered_zero_padding=centered_zero_padding,
        use_branch_gates=bool(config.get("use_branch_gates", True)) and not bool(config.get("no_branch_gates", False)),
        use_aux_heads=bool(config.get("use_aux_heads", False)) and not bool(config.get("no_aux_heads", False)),
    )
    # Verify the FFT frequency mask matches the saved training STFT buffers.
    freqs = torch.fft.rfftfreq(n_support, d=1.0 / fs)
    mask = torch.ones_like(freqs, dtype=torch.bool)
    if freq_min is not None:
        mask &= freqs >= float(freq_min)
    if freq_max is not None:
        mask &= freqs <= float(freq_max)
    reconstructed_bins = torch.nonzero(mask, as_tuple=True)[0]
    if not torch.equal(reconstructed_bins.cpu(), state_dict[bins_key].cpu()):
        raise ValueError("AI25 STFT frequency bins do not match checkpoint; check freq_min/max")

    # Guard against accidental preprocessing mismatch in the five-model baseline.
    expected_preproc = {
        "dc_correction": DC_CORRECTION,
        "cosine_taper_ms": COSINE_TAPER_MS,
        "filter_low": FILTER_LOW_HZ,
        "filter_high": FILTER_HIGH_HZ,
    }
    for key, expected in expected_preproc.items():
        if key in config and config[key] != expected:
            raise ValueError(
                f"AI25 training {key}={config[key]!r}, expected {expected!r}. "
                "Adjust inference preprocessing to match training."
            )
    return args


def build_model(model_id: str, checkpoint: Any = None, state_dict: Optional[Dict[str, Any]] = None) -> nn.Module:
    if model_id in {"ai_14", "ai_21"}:
        return Vantassel2022TimeCNN()
    if model_id in {"ai_1", "ai_20"}:
        return VantasselAndBhochhibhoya2025Torch()
    if model_id == "ai_16":
        n_freq, n_frames = spectrogram_shape()
        return VantasselAndBhochhibhoya2025SpectrogramTorch(n_freq, n_frames, use_branch_gates=True, use_aux_heads=False)
    if model_id == "ai_25":
        if checkpoint is None or state_dict is None:
            raise ValueError("AI25 needs a checkpoint to reconstruct the learnable STFT settings")
        ai25_args = _ai25_architecture_from_checkpoint(checkpoint, state_dict)
        return VantasselAndBhochhibhoya2025Section3STFTTorch(**ai25_args)
    raise ValueError(f"Unknown model_id: {model_id}")


def load_model(model_id: str, checkpoint_path: Path, device: torch.device) -> nn.Module:
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint for {model_id}: {checkpoint_path}")
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = strip_module_prefix(get_checkpoint_state_dict(checkpoint))
    model = build_model(model_id, checkpoint=checkpoint, state_dict=state_dict)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    if model_id == "ai_25":
        print(
            "    AI25 Section 3 | N={N} | hop={hop} | zero_padding={pad} | "
            "theta={theta:.6f} samples | spec_shape={shape}".format(
                N=model.learnable_stft.n_support,
                hop=model.learnable_stft.hop_length,
                pad=model.learnable_stft.centered_zero_padding,
                theta=model.learnable_stft.theta_samples().item(),
                shape=model.spec_input_shape,
            ), flush=True
        )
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

    if model_id == "ai_25":
        time_wf = robust_preprocess_waveform_only(wf)
        x = make_time_abs_input_from_processed(time_wf[None, :, :], fft_size_eq_time=False)[0]
        # Critical: AI25 accepts preprocessed time traces (24,500), NOT a
        # fixed SciPy spectrogram. Learned theta is applied inside the CNN.
        x_spec = preband_spectrogram_waveform(wf)
        return x, x_spec

    raise ValueError(f"Unknown model_id: {model_id}")


@torch.no_grad()
def predict_waveforms(model_id: str, model: nn.Module, waveforms: np.ndarray, device: torch.device, batch_size: int = 32) -> np.ndarray:
    xs: List[np.ndarray] = []
    xspecs: List[np.ndarray] = []
    uses_spec = model_id in {"ai_16", "ai_25"}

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
# Robustness transforms
# ============================================================
def shift_waveform_time(waveform_24xt: np.ndarray, shift_samples: int) -> np.ndarray:
    wf = np.asarray(waveform_24xt, dtype=np.float32)
    if shift_samples == 0:
        return wf.copy()
    out = np.zeros_like(wf)
    if shift_samples > 0:
        if shift_samples < wf.shape[1]:
            out[:, shift_samples:] = wf[:, :-shift_samples]
    else:
        s = abs(shift_samples)
        if s < wf.shape[1]:
            out[:, :-s] = wf[:, s:]
    return out.astype(np.float32)


def apply_robustness_transform(waveform_24xt: np.ndarray, kind: str, padding_ms: int = 0) -> np.ndarray:
    if kind == "horizontal_flip":
        return waveform_24xt[::-1, :].copy()
    if kind == "negate":
        return (-waveform_24xt).copy()
    if kind == "padding":
        shift_samples = int(round(padding_ms * FS_HZ / 1000.0))
        return shift_waveform_time(waveform_24xt, shift_samples)
    raise ValueError(f"Unknown robustness kind: {kind}")


def postprocess_prediction(pred_20x50: np.ndarray, kind: str) -> np.ndarray:
    if kind == "horizontal_flip":
        return pred_20x50[:, ::-1].copy()
    return pred_20x50


ROBUSTNESS_TESTS = [
    {"label": "Horizontal Flip", "safe": "horizontal_flip", "kind": "horizontal_flip", "padding_ms": 0},
    {"label": "Negate Waveforms", "safe": "negate", "kind": "negate", "padding_ms": 0},
    {"label": "Time-Domain Padding 0 ms", "safe": "padding_0ms", "kind": "padding", "padding_ms": 0},
    {"label": "Time-Domain Padding 15 ms", "safe": "padding_15ms", "kind": "padding", "padding_ms": 15},
    {"label": "Time-Domain Padding 30 ms", "safe": "padding_30ms", "kind": "padding", "padding_ms": 30},
]


# ============================================================
# Plotting
# ============================================================
def plot_grid(
    preds: np.ndarray,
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
    n_rows, n_cols = preds.shape[0], preds.shape[1]
    if figsize is None:
        figsize = (2.25 * n_cols + 1.0, 1.18 * n_rows + 1.0)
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
                preds[r, c],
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
                ax.set_title(col_labels[c], fontsize=8.2, pad=5)
            if c == 0:
                ax.set_ylabel(row_labels[r] + "\nDepth (m)", fontsize=8.2)
            else:
                ax.set_ylabel("")
            if r == n_rows - 1:
                ax.set_xlabel("Distance (m)", fontsize=8.2)
            ax.set_xlim(DISTANCE_MIN, DISTANCE_MAX)
            ax.set_ylim(DEPTH_MAX, DEPTH_MIN)
            ax.set_xticks([5, 30, 55])
            ax.set_yticks([0, 10, 20])
            ax.tick_params(labelsize=7.6, length=2.5, width=0.7)
            for spine in ax.spines.values():
                spine.set_linewidth(0.7)

    fig.subplots_adjust(left=0.135, right=0.905, top=0.90, bottom=0.09, wspace=0.035, hspace=0.055)
    cax = fig.add_axes([0.92, 0.18, 0.012, 0.62])
    cbar = fig.colorbar(im, cax=cax, ticks=[vmin, (vmin + vmax) / 2, vmax])
    cbar.set_label("Shear Wave Velocity\n(m/s)", fontsize=8.2)
    cbar.ax.invert_yaxis()
    cbar.ax.tick_params(labelsize=7.6, length=2.5, width=0.7)

    if hvsr_x is not None and hvsr_z is not None:
        fig.legend(
            handles=[Line2D([0], [0], color="red", lw=1.6, label="HVSR pseudo-depth")],
            loc="upper right",
            bbox_to_anchor=(0.99, 0.99),
            frameon=False,
            fontsize=8,
        )
    fig.suptitle(title, fontsize=11.5, y=0.985)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_png.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_json(path: Path, data: Dict[str, Any]) -> None:
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


# ============================================================
# Export tasks
# ============================================================
def run_robustness_oct_array4(
    models: Dict[str, nn.Module],
    device: torch.device,
    out_dir: Path,
    *,
    oct_npz: Path,
    oct_key: str,
    sample_index: int,
    batch_size: int,
    vmin: float,
    vmax: float,
    hvsr_csv: Path,
) -> Dict[str, Any]:
    out_dir = mkdir(out_dir)
    waveforms, used_key, data_meta = load_waveforms_from_file(oct_npz, key=oct_key)
    if sample_index >= waveforms.shape[0]:
        raise IndexError(f"Requested Array 4 index {sample_index}, but only {waveforms.shape[0]} samples are available")
    base_wf = waveforms[sample_index]

    transformed = []
    for test in ROBUSTNESS_TESTS:
        transformed.append(apply_robustness_transform(base_wf, test["kind"], test["padding_ms"]))
    transformed_np = np.stack(transformed, axis=0).astype(np.float32)

    preds_all = []
    per_model: Dict[str, np.ndarray] = {}
    for model_id in MODEL_ORDER:
        raw_preds = predict_waveforms(model_id, models[model_id], transformed_np, device, batch_size=batch_size)
        post = []
        for i, test in enumerate(ROBUSTNESS_TESTS):
            post.append(postprocess_prediction(raw_preds[i], test["kind"]))
        post_np = np.stack(post, axis=0).astype(np.float32)
        per_model[model_id] = post_np
        preds_all.append(post_np)
        print(f"Robustness OCT Array 4 complete: {model_id} -> {post_np.shape}")

    preds = np.stack(preds_all, axis=0).astype(np.float32)  # (model,test,20,50)
    baseline = preds[:, 2, :, :]  # padding 0 ms
    mapd = np.mean(np.abs(preds - baseline[:, None, :, :]) / np.maximum(np.abs(baseline[:, None, :, :]), 1e-12), axis=(2, 3)) * 100.0

    save_dict: Dict[str, Any] = {
        "model_ids": np.asarray(MODEL_ORDER),
        "model_titles": np.asarray([MODEL_TITLES[m] for m in MODEL_ORDER]),
        "test_labels": np.asarray([t["label"] for t in ROBUSTNESS_TESTS]),
        "test_safe_names": np.asarray([t["safe"] for t in ROBUSTNESS_TESTS]),
        "predictions": preds,
        "baseline_padding_0ms": baseline,
        "mapd_vs_padding_0ms_percent": mapd.astype(np.float32),
        "oct_array4_waveform": base_wf.astype(np.float32),
        "transformed_waveforms": transformed_np.astype(np.float32),
    }
    for mi, model_id in enumerate(MODEL_ORDER):
        save_dict[f"predictions_{model_id}"] = preds[mi]
        for ti, test in enumerate(ROBUSTNESS_TESTS):
            save_dict[f"{model_id}_{test['safe']}"] = preds[mi, ti]

    out_npz = out_dir / "all6_robustness_oct_array4_predictions.npz"
    np.savez_compressed(out_npz, **save_dict)

    # CSV summary.
    out_csv = out_dir / "all6_robustness_oct_array4_mapd.csv"
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model_id", "model_title", "test", "mapd_vs_padding_0ms_percent"])
        for mi, model_id in enumerate(MODEL_ORDER):
            for ti, test in enumerate(ROBUSTNESS_TESTS):
                writer.writerow([model_id, MODEL_TITLES[model_id].replace("\n", " "), test["label"], float(mapd[mi, ti])])

    hvsr_x, hvsr_z, hvsr_meta = load_hvsr_interface(hvsr_csv)
    plot_grid(
        np.transpose(preds, (1, 0, 2, 3)),
        row_labels=[t["label"] for t in ROBUSTNESS_TESTS],
        col_labels=[MODEL_TITLES[m] for m in MODEL_ORDER],
        out_png=out_dir / "all6_robustness_oct_array4.png",
        title=f"Prediction Robustness Test — OCT Array 4 — sample index {sample_index}",
        vmin=vmin,
        vmax=vmax,
        hvsr_x=hvsr_x,
        hvsr_z=hvsr_z,
        figsize=(15.2, 6.6),
    )

    meta = {
        "task": "robustness_oct_array4",
        "output_npz": str(out_npz),
        "output_csv": str(out_csv),
        "oct_npz": str(oct_npz),
        "oct_key_used": used_key,
        "oct_sample_index_used_for_array4": int(sample_index),
        "data_meta": data_meta,
        "hvsr_meta": hvsr_meta,
        "model_order": MODEL_ORDER,
        "model_titles": MODEL_TITLES,
        "tests": ROBUSTNESS_TESTS,
        "prediction_shape": list(preds.shape),
        "note": "Robustness input is OCT Array 4, not drillfield_June28 raw/lisousi.",
    }
    write_json(out_dir / "all6_robustness_oct_array4_metadata.json", meta)
    return meta


def run_seven_arrays(
    models: Dict[str, nn.Module],
    device: torch.device,
    out_dir: Path,
    *,
    oct_npz: Path,
    oct_key: str,
    batch_size: int,
    vmin: float,
    vmax: float,
) -> Dict[str, Any]:
    out_dir = mkdir(out_dir)
    waveforms, used_key, data_meta = load_waveforms_from_file(oct_npz, key=oct_key)
    if waveforms.shape[0] < 7:
        raise ValueError(f"Seven-array file has only {waveforms.shape[0]} samples. Expected at least 7.")
    waveforms = waveforms[:7]
    preds_all = []
    for model_id in MODEL_ORDER:
        preds = predict_waveforms(model_id, models[model_id], waveforms, device, batch_size=batch_size)
        preds_all.append(preds)
        print(f"Seven arrays complete: {model_id} -> {preds.shape}")
    preds = np.stack(preds_all, axis=0).astype(np.float32)  # (model,array,20,50)

    out_npz = out_dir / "all6_seven_arrays_predictions.npz"
    np.savez_compressed(
        out_npz,
        predictions=preds,
        model_ids=np.asarray(MODEL_ORDER),
        model_titles=np.asarray([MODEL_TITLES[m] for m in MODEL_ORDER]),
        array_labels=np.asarray([f"Array {i}" for i in range(1, 8)]),
        source_waveforms=waveforms.astype(np.float32),
        source_key=np.asarray([used_key]),
    )
    for mi, model_id in enumerate(MODEL_ORDER):
        np.save(out_dir / f"predictions_{model_id}_seven_arrays.npy", preds[mi])

    plot_grid(
        preds,
        row_labels=[MODEL_TITLES[m] for m in MODEL_ORDER],
        col_labels=[f"Array {i}" for i in range(1, 8)],
        out_png=out_dir / "all6_seven_arrays.png",
        title="OCT real-field predictions — seven stacked arrays — all six models",
        vmin=vmin,
        vmax=vmax,
        figsize=(16.8, 7.2),
    )
    meta = {
        "task": "seven_arrays",
        "output_npz": str(out_npz),
        "oct_npz": str(oct_npz),
        "oct_key_used": used_key,
        "data_meta": data_meta,
        "prediction_shape": list(preds.shape),
        "model_order": MODEL_ORDER,
    }
    write_json(out_dir / "all6_seven_arrays_metadata.json", meta)
    return meta


def run_five_shots_vs_stacked(
    models: Dict[str, nn.Module],
    device: torch.device,
    out_dir: Path,
    *,
    unstacked_npz: Path,
    unstacked_key: str,
    unstacked_indices: Sequence[int],
    stacked_npz: Path,
    stacked_key: str,
    stacked_index: int,
    batch_size: int,
    vmin: float,
    vmax: float,
    hvsr_csv: Path,
) -> Dict[str, Any]:
    out_dir = mkdir(out_dir)
    unstacked, used_unstacked_key, unstacked_meta = load_waveforms_from_file(unstacked_npz, key=unstacked_key)
    stacked_all, used_stacked_key, stacked_meta = load_waveforms_from_file(stacked_npz, key=stacked_key)

    five = select_unstacked_five(unstacked, unstacked_indices)
    if stacked_index >= stacked_all.shape[0]:
        raise IndexError(f"Requested stacked index {stacked_index}, but stacked file has {stacked_all.shape[0]} samples")
    stacked_one = stacked_all[stacked_index][None, :, :]
    waveforms = np.concatenate([five, stacked_one], axis=0).astype(np.float32)
    col_labels = ["16.dat", "17.dat", "18.dat", "19.dat", "20.dat", "Stacked"]

    preds_all = []
    for model_id in MODEL_ORDER:
        preds = predict_waveforms(model_id, models[model_id], waveforms, device, batch_size=batch_size)
        preds_all.append(preds)
        print(f"Five shots + stacked complete: {model_id} -> {preds.shape}")
    preds = np.stack(preds_all, axis=0).astype(np.float32)  # (model,6,20,50)

    out_npz = out_dir / "all6_five_shots_plus_stacked_predictions.npz"
    np.savez_compressed(
        out_npz,
        predictions=preds,
        model_ids=np.asarray(MODEL_ORDER),
        model_titles=np.asarray([MODEL_TITLES[m] for m in MODEL_ORDER]),
        column_labels=np.asarray(col_labels),
        source_waveforms=waveforms.astype(np.float32),
        unstacked_key=np.asarray([used_unstacked_key]),
        stacked_key=np.asarray([used_stacked_key]),
        stacked_index=np.asarray([stacked_index]),
    )
    for mi, model_id in enumerate(MODEL_ORDER):
        np.save(out_dir / f"predictions_{model_id}_five_shots_plus_stacked.npy", preds[mi])

    hvsr_x, hvsr_z, hvsr_meta = load_hvsr_interface(hvsr_csv)
    plot_grid(
        preds,
        row_labels=[MODEL_TITLES[m] for m in MODEL_ORDER],
        col_labels=col_labels,
        out_png=out_dir / "all6_five_shots_plus_stacked.png",
        title="OCT Array 4 — five unstacked shots vs stacked prediction — all six models",
        vmin=vmin,
        vmax=vmax,
        hvsr_x=hvsr_x,
        hvsr_z=hvsr_z,
        figsize=(15.2, 7.2),
    )
    meta = {
        "task": "five_shots_vs_stacked",
        "output_npz": str(out_npz),
        "unstacked_npz": str(unstacked_npz),
        "unstacked_key_used": used_unstacked_key,
        "unstacked_indices": list(map(int, unstacked_indices)),
        "stacked_npz": str(stacked_npz),
        "stacked_key_used": used_stacked_key,
        "stacked_index": int(stacked_index),
        "unstacked_meta": unstacked_meta,
        "stacked_meta": stacked_meta,
        "hvsr_meta": hvsr_meta,
        "prediction_shape": list(preds.shape),
        "model_order": MODEL_ORDER,
    }
    write_json(out_dir / "all6_five_shots_plus_stacked_metadata.json", meta)
    return meta


# ============================================================
# Main
# ============================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run all six AI models for OCT common prediction exports.")

    p.add_argument("--common_out_dir", type=Path, default=DEFAULT_COMMON_OUT_DIR)
    p.add_argument("--oct_arrays_npz", type=Path, default=DEFAULT_OCT_ARRAYS_NPZ)
    p.add_argument("--oct_arrays_key", type=str, default="", help="Exact key in OCT seven-array NPZ. Empty means auto-detect.")
    p.add_argument("--robustness_npz", type=Path, default=DEFAULT_OCT_ARRAYS_NPZ)
    p.add_argument("--robustness_key", type=str, default="", help="Exact key for OCT Array 4 robustness waveform. Empty means auto-detect.")
    p.add_argument("--robustness_array4_index", type=int, default=3, help="Zero-based OCT Array 4 index. Default 3.")
    p.add_argument("--unstacked_npz", type=Path, default=DEFAULT_UNSTACKED_NPZ)
    p.add_argument("--unstacked_key", type=str, default="", help="Exact key in unstacked NPZ. Empty means auto-detect.")
    p.add_argument("--unstacked_indices", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--stacked_npz", type=Path, default=DEFAULT_OCT_ARRAYS_NPZ)
    p.add_argument("--stacked_key", type=str, default="", help="Exact key in stacked NPZ. Empty means auto-detect.")
    p.add_argument("--stacked_index", type=int, default=3, help="Zero-based Array 4 stacked index. Default 3.")
    p.add_argument("--hvsr_csv", type=Path, default=DEFAULT_HVSR_CSV)

    p.add_argument("--checkpoint_ai14", type=Path, default=DEFAULT_CHECKPOINTS["ai_14"])
    p.add_argument("--checkpoint_ai1", type=Path, default=DEFAULT_CHECKPOINTS["ai_1"])
    p.add_argument("--checkpoint_ai16", type=Path, default=DEFAULT_CHECKPOINTS["ai_16"])
    p.add_argument("--checkpoint_ai21", type=Path, default=DEFAULT_CHECKPOINTS["ai_21"])
    p.add_argument("--checkpoint_ai20", type=Path, default=DEFAULT_CHECKPOINTS["ai_20"])
    p.add_argument("--checkpoint_ai25", type=Path, default=DEFAULT_CHECKPOINTS["ai_25"])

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
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    checkpoint_map = {
        "ai_14": args.checkpoint_ai14,
        "ai_1": args.checkpoint_ai1,
        "ai_16": args.checkpoint_ai16,
        "ai_21": args.checkpoint_ai21,
        "ai_20": args.checkpoint_ai20,
        "ai_25": args.checkpoint_ai25,
    }

    print("Fixed SciPy spectrogram shape (AI16 only):", spectrogram_shape())
    print("Loading models...")
    models: Dict[str, nn.Module] = {}
    for model_id in MODEL_ORDER:
        print(f"  Loading {model_id}: {checkpoint_map[model_id]}")
        models[model_id] = load_model(model_id, checkpoint_map[model_id], device)
    print("All models loaded.")

    root = mkdir(args.common_out_dir)
    all_meta: Dict[str, Any] = {
        "script": Path(__file__).name,
        "device": str(device),
        "common_out_dir": str(root),
        "model_order": MODEL_ORDER,
        "model_titles": MODEL_TITLES,
        "checkpoints": {k: str(v) for k, v in checkpoint_map.items()},
        "tasks": {},
    }

    if not args.skip_robustness:
        print("\nRunning robustness test on OCT Array 4...")
        all_meta["tasks"]["robustness_oct_array4"] = run_robustness_oct_array4(
            models,
            device,
            root / "robustness" / "oct_array4_all_models",
            oct_npz=args.robustness_npz,
            oct_key=args.robustness_key,
            sample_index=args.robustness_array4_index,
            batch_size=args.batch_size,
            vmin=args.vmin,
            vmax=args.vmax,
            hvsr_csv=args.hvsr_csv,
        )

    if not args.skip_seven_arrays:
        print("\nRunning seven-array comparison...")
        all_meta["tasks"]["seven_arrays"] = run_seven_arrays(
            models,
            device,
            root / "seven_arrays" / "all_models",
            oct_npz=args.oct_arrays_npz,
            oct_key=args.oct_arrays_key,
            batch_size=args.batch_size,
            vmin=args.vmin,
            vmax=args.vmax,
        )

    if not args.skip_five_shots:
        print("\nRunning five shots vs stacked comparison...")
        all_meta["tasks"]["five_shots_vs_stacked"] = run_five_shots_vs_stacked(
            models,
            device,
            root / "five_shots_vs_stacked" / "all_models",
            unstacked_npz=args.unstacked_npz,
            unstacked_key=args.unstacked_key,
            unstacked_indices=args.unstacked_indices,
            stacked_npz=args.stacked_npz,
            stacked_key=args.stacked_key,
            stacked_index=args.stacked_index,
            batch_size=args.batch_size,
            vmin=args.vmin,
            vmax=args.vmax,
            hvsr_csv=args.hvsr_csv,
        )

    write_json(root / "all6_common_prediction_exports_oct_array4_metadata.json", all_meta)
    print("\nDone.")
    print("Outputs saved in:", root)


if __name__ == "__main__":
    main()
