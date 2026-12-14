#!/usr/bin/env python3
"""
Run common prediction exports on OCT real-field data for the four ai_30 runs.

ai_30 VERSION, runnable directly (no Slurm, no command-line arguments):
    python run_all6_common_prediction_exports_oct_array4_ai30.py
or run it in a notebook cell. All settings are in the "SETTINGS" block below.

The four proposed models (PROPOSED_RUNS) all use a spectrogram of 20-100 Hz from the
unfiltered waveform:
  ai_30_A20 : time/FFT 20-50 Hz
  ai_30_B20 : time/FFT 20-50 Hz,  trained with the spectral tilt augmentation
  ai_30_D20 : time/FFT 20-100 Hz (same band in all three branches)
  ai_30_E20 : time/FFT 20-100 Hz, trained with the spectral tilt augmentation
The tilt is a training-only augmentation, so nothing about it is applied here.
Each model's inputs are built with its own band; the bands are checked against the training
settings stored in each checkpoint, and the script stops if they differ.

Each run is compared with the same five other models and gets its own output tree,
so every run can be plotted separately:

COMMON_OUT_BASE/<A20 | B20 | D20 | E20>/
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
  ai_30_A20 / B20 / D20 / E20 : proposed spectrogram models, robust preprocessing/
            augmentation-trained (one per output tree, see above)

Training-time augmentation is NOT applied during inference. Only the matching inference
preprocessing/input construction is applied for each model.

3D -> 2D (point-source -> line-source) correction:
  The models were trained on 2D simulations (line source); the field records come from a
  sledgehammer (point source). With APPLY_LINE_SOURCE_CORRECTION = True every field record
  is corrected first (Forbriger, Groos & Schaefer 2014: convolve with 1/sqrt(t), taper with
  sqrt(1/t), scale with offset * sqrt(2)), before any model preprocessing, the same way for
  all six models. The correction is applied to the full-length record (1000 samples), then
  the first 500 samples are kept. Uncorrected keys are used as input (never "lisousi" keys,
  which are already corrected), and the script stops if the data look corrected already.
  Results go to a separate folder (..._lisousi), so the uncorrected results are kept.
  The OCT files are ALREADY corrected, so keep it False for them.
  With APPLY_LINE_SOURCE_CORRECTION = False the script does exactly what it did before.
"""

from __future__ import annotations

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

# Spectrogram settings shared by all spectrogram models.
# The per-model window settings are in SPEC_SETTINGS (SETTINGS block below).
SPEC_FS = 1000.0
SPEC_NORMALIZE = True

# Common robust preprocessing settings for the ai_21, ai_20 and proposed-model time/FFT branch.
DC_CORRECTION = True
COSINE_TAPER_MS = 20.0
NORM_EXCL_RECEIVERS = (11, 12)
FFT_SIZE_EQ_TIME = False

# The proposed models' spectrogram branch uses preband (no bandpass), as in training; rows limited by SPEC_SETTINGS.
SPEC_SOURCE_PROPOSED = "preband"   # "preband" (no bandpass, as the ai_30 runs were trained) or "processed" (same
                                   # bandpassed waveform as the time/FFT branches); must match --spec_source
SPEC_FILTER_LOW = 5.0
SPEC_FILTER_HIGH = 120.0


# ============================================================
# >>> SETTINGS (from the Slurm script) - change these <<<
# ============================================================

# ---- 3D -> 2D (point-source -> line-source) correction of the field data ----
# Keep this False for the OCT files: their "prediction_waveforms_raw_full" records are ALREADY
# LiSouSi-corrected despite the name (checked 2026-11-22: the mean of the five
# lisousi_waveforms_unstacked shots equals prediction_waveforms_raw_full[3], r = 1.00, while the
# raw shots give r = 0.75). Setting True would correct them a second time.
APPLY_LINE_SOURCE_CORRECTION = False
LINE_SOURCE_METHOD = "direct_wave"       # "direct_wave" (Forbriger et al. 2014), "single_velocity" or "hybrid";
                                         # use the one that matches the group's lisousi files best (notebook check cell)
LINE_SOURCE_SOURCE_TIME_S = "auto"       # time of the hammer hit in the record (s); "auto" = end of any zero
                                         # padding at the start of the record (0 when there is none)
LINE_SOURCE_PHASE_VELOCITY = 250.0       # m/s; only used by "single_velocity" and "hybrid"
LINE_SOURCE_HYBRID_OFFSETS_M = (4.0, 12.0)   # "hybrid": single_velocity below 4 m, direct_wave above 12 m
RECEIVER_OFFSETS_M = np.r_[np.arange(-23, 0, 2), np.arange(1, 24, 2)].astype(float)   # 24 geophones, source in the middle

# Output folder. Each run gets its own subfolder: COMMON_OUT_BASE / "A20", "B20", ...
COMMON_OUT_BASE = Path("/projects/genfwiml/meysam/common_ai_prediction_outputs_ai30"
                       + ("_lisousi" if APPLY_LINE_SOURCE_CORRECTION else ""))

# OCT stacked seven-array file. Array 4 is zero-based index 3.
OCT_ARRAYS_NPZ = Path("/projects/genfwiml/meysam/real_field_data_numpy/real_prediction_waveforms_model_independent.npz")
OCT_ARRAYS_KEY = ""                  # "" = auto-detect
ROBUSTNESS_NPZ = OCT_ARRAYS_NPZ
ROBUSTNESS_KEY = ""                  # "" = auto-detect
ROBUSTNESS_ARRAY4_INDEX = 3

# OCT Array 4 individual shots 16.dat to 20.dat.
UNSTACKED_NPZ = Path("/projects/genfwiml/meysam/real_field_data_numpy/OCT18_A4_16_to_20_unstacked_prediction_waveforms.npz")
UNSTACKED_KEY = ""                   # "" = auto-detect (usually prediction_waveforms)
UNSTACKED_INDICES = [0, 1, 2, 3, 4]

# Stacked Array 4 comes from the seven-array file.
STACKED_NPZ = OCT_ARRAYS_NPZ
STACKED_KEY = ""                     # "" = auto-detect
STACKED_INDEX = 3

HVSR_CSV = Path("/projects/genfwiml/meysam/array_4_depth_profile.csv")

# The four ai_30 runs (from their training logs). "folder" is the output subfolder.
TRAINING_RUNS_DIR = Path("/projects/genfwiml/fwi_training_runs")
PROPOSED_RUNS = {
    "ai_30_A20": {"folder": "A20", "run_dir": "vb2025_spec2d_A20_spec20_100_20261123_121150",
                  "time_bandpass_hz": (20.0, 50.0), "spec_freq_hz": (20.0, 100.0), "tilt": False},
    "ai_30_B20": {"folder": "B20", "run_dir": "vb2025_spec2d_B20_spec20_100_tilt_20261123_121251",
                  "time_bandpass_hz": (20.0, 50.0), "spec_freq_hz": (20.0, 100.0), "tilt": True},
    "ai_30_D20": {"folder": "D20", "run_dir": "vb2025_spec2d_D20_all20_100hz_20261123_121922",
                  "time_bandpass_hz": (20.0, 100.0), "spec_freq_hz": (20.0, 100.0), "tilt": False},
    "ai_30_E20": {"folder": "E20", "run_dir": "vb2025_spec2d_E20_all20_100hz_tilt_20261123_122153",
                  "time_bandpass_hz": (20.0, 100.0), "spec_freq_hz": (20.0, 100.0), "tilt": True},
}
RUNS_TO_DO = ["ai_30_A20", "ai_30_B20", "ai_30_D20", "ai_30_E20"]   # remove names to skip runs

# Model checkpoints. The proposed models load best_model.pt from their training folder.
CHECKPOINTS = {
    "ai_14": Path("/projects/genfwiml/meysam/final_runs/ai_14/best_model.pt"),
    "ai_1":  Path("/projects/genfwiml/meysam/final_runs/ai_1/best_model.pt"),
    "ai_16": Path("/projects/genfwiml/meysam/final_runs/ai_16/best_model.pt"),
    "ai_21": Path("/projects/genfwiml/meysam/final_runs/ai_21/best_model.pt"),
    "ai_20": Path("/projects/genfwiml/meysam/final_runs/ai_20/best_model.pt"),
}
CHECKPOINTS.update({pid: TRAINING_RUNS_DIR / r["run_dir"] / "best_model.pt" for pid, r in PROPOSED_RUNS.items()})

# Bandpass (Hz) of the time/FFT branch for the models with robust preprocessing.
# Must match how each model was trained; the script checks this against the
# training settings saved in the checkpoint and stops if they differ.
TIME_BANDPASS_HZ = {
    "ai_21": (20.0, 50.0),
    "ai_20": (20.0, 50.0),
}
TIME_BANDPASS_HZ.update({pid: r["time_bandpass_hz"] for pid, r in PROPOSED_RUNS.items()})

# Spectrogram (STFT) settings of each spectrogram model, as used in training.
# Checked against the checkpoint; the script stops if they differ.
SPEC_SETTINGS = {
    "ai_16": {"nperseg": 128, "noverlap": 96, "nfft": 128,
              "freq_min": 5.0, "freq_max": 150.0, "log_scale": 50.0},
}
SPEC_SETTINGS.update({pid: {"nperseg": 128, "noverlap": 96, "nfft": 128,       # 7.8 Hz bins, 10 x 12
                            "freq_min": r["spec_freq_hz"][0], "freq_max": r["spec_freq_hz"][1], "log_scale": 50.0}
                      for pid, r in PROPOSED_RUNS.items()})

BATCH_SIZE = 32
SEED = 7
VMIN = 0.0
VMAX = 1000.0

RUN_ROBUSTNESS = True
RUN_SEVEN_ARRAYS = True
RUN_FIVE_SHOTS = True

# ============================================================

BASE_MODEL_ORDER = ["ai_14", "ai_1", "ai_16", "ai_21", "ai_20"]      # in every figure
MODEL_ORDER = BASE_MODEL_ORDER + list(PROPOSED_RUNS)                    # every model the script knows
MODEL_TITLES = {
    "ai_14": "Vantassel 2022\nw/o preproc. and aug.",
    "ai_1":  "Vantassel 2025\nw/o preproc. and aug.",
    "ai_16": "Proposed\nw/o preproc. and aug.",
    "ai_21": "Vantassel 2022\nw/ preproc. and aug.",
    "ai_20": "Vantassel 2025\nw/ preproc. and aug.",
}
# proposed titles follow the bands actually used
MODEL_TITLES.update({
    pid: "Proposed {} ({:g}-{:g} Hz{})\nw/ preproc. and aug.".format(
        r["folder"], *r["time_bandpass_hz"], ", tilt" if r["tilt"] else "")
    for pid, r in PROPOSED_RUNS.items()
})
SPECTROGRAM_MODELS = {"ai_16"} | set(PROPOSED_RUNS)
TITLE_SUFFIX = f" — 3D→2D corrected ({LINE_SOURCE_METHOD})" if APPLY_LINE_SOURCE_CORRECTION else " — no 3D→2D correction"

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
    """VB2025 time+FFT model with true 2D spectrogram branch. Used for ai_16 and the proposed models."""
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
    filter_low: float,
    filter_high: float,
    dc_correction: bool = DC_CORRECTION,
    cosine_taper_ms: float = COSINE_TAPER_MS,
    norm_x_excl_receivers: Sequence[int] = NORM_EXCL_RECEIVERS,
) -> np.ndarray:
    # filter_low / filter_high have no default on purpose: each model passes its own band.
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
    nperseg: int,
    noverlap: int,
    nfft: int,
    freq_min: Optional[float],
    freq_max: Optional[float],
    log_scale: float,
    fs: float = SPEC_FS,
    normalize: bool = SPEC_NORMALIZE,
) -> np.ndarray:
    # no defaults for the window settings on purpose: each model passes its own SPEC_SETTINGS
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


def spectrogram_shape(model_id: str, expected_time: int = EXPECTED_TIME) -> Tuple[int, int]:
    """(frequency bins, STFT frames) of the spectrogram input of one model."""
    s = SPEC_SETTINGS[model_id]
    dummy = np.zeros((1, expected_time), dtype=np.float32)
    freqs, times, _ = scipy.signal.stft(
        dummy,
        fs=SPEC_FS,
        nperseg=s["nperseg"],
        noverlap=s["noverlap"],
        nfft=s["nfft"],
        axis=-1,
        boundary=None,
        padded=False,
    )
    mask = np.ones_like(freqs, dtype=bool)
    mask &= freqs >= s["freq_min"]
    mask &= freqs <= s["freq_max"]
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


# ============================================================
# 3D -> 2D (point-source -> line-source) correction
# (the same two functions are in the notebook check cell)
# ============================================================
def line_source_correction(
    gather,
    offsets_m,
    fs,
    *,
    method="direct_wave",
    source_time_s=0.0,
    phase_velocity=250.0,
    hybrid_offsets_m=(4.0, 12.0),
):
    """Turn a point-source (3D) field record into the equivalent line-source (2D) record.

    The models were trained on 2D simulations, where the source is a line. The field source
    (sledgehammer) is a point. Forbriger, Groos & Schaefer (2014, GJI, Part 1) give the
    single-trace transformation:
      1) convolve every trace with 1/sqrt(t)   (boosts low frequencies, -3 dB/octave,
                                                and shifts the phase by pi/4),
      2) multiply by sqrt(1/t), t = time after the source,
      3) multiply by r * sqrt(2), r = source-receiver offset.

    method:
      "direct_wave"     : steps 1-3, as in Part 1.
      "single_velocity" : step 1, then multiply by sqrt(2 r v) with v = phase_velocity
                          (no time taper; v is only a constant factor, so it cancels when the
                          record is normalised).
      "hybrid"          : "single_velocity" below hybrid_offsets_m[0], "direct_wave" above
                          hybrid_offsets_m[1], gradual in between (the idea of Schaefer et al.
                          2014, Part 2; the two offsets are a choice, not values from the paper).

    gather: (receivers, time samples). Returns the corrected gather, same shape, float32.
    """
    g = np.asarray(gather, dtype=np.float64)
    r = np.abs(np.asarray(offsets_m, dtype=np.float64))[:, None]
    if g.ndim != 2 or g.shape[0] != r.shape[0]:
        raise ValueError(f"gather must be (receivers, time) with {r.shape[0]} receivers, got {g.shape}")
    if np.any(r <= 0):
        raise ValueError("offsets must be non-zero")
    n_t = g.shape[1]
    dt = 1.0 / float(fs)

    # 1) convolution with 1/sqrt(t). The kernel weights are the exact integrals of t^(-1/2)
    #    times a straight line between samples, so there is no division by zero at t = 0 and
    #    the phase stays at -45 degrees up to ~150 Hz. Linear (not circular) convolution, cut
    #    back to the record length, so nothing wraps around.
    g = g - g.mean(axis=1, keepdims=True)          # no DC offset (it would become a ramp)
    j = np.arange(1, n_t, dtype=np.float64)
    int_inv_sqrt = lambda a, b: 2.0 * (np.sqrt(b) - np.sqrt(a))          # integral of s^(-1/2)
    int_sqrt = lambda a, b: (2.0 / 3.0) * (b ** 1.5 - a ** 1.5)          # integral of s^(1/2)
    kernel = np.empty(n_t, dtype=np.float64)
    kernel[0] = 4.0 / 3.0
    kernel[1:] = (int_sqrt(j - 1, j) - (j - 1) * int_inv_sqrt(j - 1, j)
                  + (j + 1) * int_inv_sqrt(j, j + 1) - int_sqrt(j, j + 1))
    kernel *= np.sqrt(dt)
    g = scipy.signal.fftconvolve(g, kernel[None, :], axes=1)[:, :n_t]

    # 2) + 3) amplitude: depends on offset (and on time for "direct_wave")
    t = np.arange(n_t, dtype=np.float64) * dt - float(source_time_s)
    t = np.maximum(t, dt)[None, :]                  # samples at or before the source: use t = dt
    if method == "direct_wave":
        amplitude = np.sqrt(2.0) * r / np.sqrt(t)
    elif method == "single_velocity":
        amplitude = np.sqrt(2.0 * r * float(phase_velocity)) * np.ones_like(t)
    elif method == "hybrid":
        r1, r2 = map(float, hybrid_offsets_m)
        w = np.clip((r - r1) / max(r2 - r1, 1e-9), 0.0, 1.0)      # 0 = single_velocity, 1 = direct_wave
        t_eff = (1.0 - w) * (r / float(phase_velocity)) + w * t
        amplitude = np.sqrt(2.0) * r / np.sqrt(t_eff)
    else:
        raise ValueError(f"Unknown line-source method {method!r}; use direct_wave, single_velocity or hybrid")
    return (g * amplitude).astype(np.float32)


def compare_gathers(a, b, exclude_receivers=(11, 12)):
    """How close gather a is to gather b (both (receivers, time)), as the model would see them.
    Returns: mean and lowest correlation of the traces (1 = same shape and timing),
    error of the whole gather after max-abs normalisation (%), and how much the
    amplitude-vs-offset pattern differs (max/min of the RMS ratio over receivers; 1 = same)."""
    n = min(a.shape[1], b.shape[1])
    a = np.asarray(a[:, :n], dtype=np.float64)
    b = np.asarray(b[:, :n], dtype=np.float64)
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    keep = [i for i in range(a.shape[0]) if i not in exclude_receivers]
    corr = np.array([np.corrcoef(a[i], b[i])[0, 1] for i in keep])
    an = a / (np.max(np.abs(a[keep])) + 1e-30)
    bn = b / (np.max(np.abs(b[keep])) + 1e-30)
    gather_err = 100.0 * np.linalg.norm(an[keep] - bn[keep]) / (np.linalg.norm(bn[keep]) + 1e-30)
    ratio = np.sqrt(np.mean(a[keep] ** 2, axis=1)) / (np.sqrt(np.mean(b[keep] ** 2, axis=1)) + 1e-30)
    ratio = ratio / np.median(ratio)
    return {
        "mean_trace_corr": float(np.mean(corr)),
        "min_trace_corr": float(np.min(corr)),
        "gather_error_pct": float(gather_err),
        "amp_vs_offset_spread": float(np.max(ratio) / np.min(ratio)),
    }


# Keys that hold uncorrected (point-source) field records, in the order they are tried when
# the line-source correction is on. Keys with "lisousi" in the name are already corrected and
# are never picked (correcting them again would correct twice).
RAW_KEY_ORDER = [
    "prediction_waveforms_raw_full",
    "raw_waveforms_stacked_full",
    "raw_waveforms_unstacked_full",
    "prediction_waveforms_raw_first500",
    "raw_waveforms_stacked_first500",
    "raw_waveforms_unstacked_first500",
    # the names below do not say raw or corrected; they are used as raw, with a warning
    "prediction_waveforms",
    "waveforms",
    "waveform",
    "data",
    "x",
    "raw",
    "records",
    "traces",
]


def is_corrected_name(name: str) -> bool:
    return "lisousi" in str(name).lower()


def full_length(arr: np.ndarray) -> int:
    """Number of time samples in a field array (whatever is not the receiver axis or the record axis)."""
    sizes = [s for s in np.squeeze(np.asarray(arr)).shape if s != EXPECTED_RECEIVERS]
    return max([EXPECTED_TIME] + sizes)


def leading_zero_seconds(gather_24xt: np.ndarray, fs: float = FS_HZ) -> float:
    """Length of zero padding at the start of a record (samples where every trace is exactly 0)."""
    nonzero = np.any(gather_24xt != 0, axis=0)
    first = int(np.argmax(nonzero)) if nonzero.any() else 0
    return first / fs


def first_break_ms(gather_24xt: np.ndarray, receivers=(11, 12), fraction: float = 0.1, fs: float = FS_HZ) -> float:
    """Rough first-arrival time (ms) on the 1 m traces: first sample above 10% of the trace maximum."""
    times = []
    for r in receivers:
        x = gather_24xt[r] - np.mean(gather_24xt[r])
        x = np.abs(x[: int(0.3 * fs)])
        if x.max() > 0:
            times.append(1000.0 * int(np.argmax(x > fraction * x.max())) / fs)
    return float(np.median(times)) if times else float("nan")


def line_source_settings() -> Dict[str, Any]:
    return {
        "applied": bool(APPLY_LINE_SOURCE_CORRECTION),
        "method": LINE_SOURCE_METHOD,
        "source_time_s": LINE_SOURCE_SOURCE_TIME_S,
        "phase_velocity_mps": float(LINE_SOURCE_PHASE_VELOCITY),
        "hybrid_offsets_m": list(map(float, LINE_SOURCE_HYBRID_OFFSETS_M)),
        "receiver_offsets_m": [float(o) for o in RECEIVER_OFFSETS_M],
        "reference": "Forbriger, Groos & Schaefer (2014), GJI 198, doi:10.1093/gji/ggu199",
    }


def correct_records(full: np.ndarray, label: str) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Apply the line-source correction to every record (N, 24, T) at full length."""
    corrected, source_times, breaks = [], [], []
    for g in full:
        if LINE_SOURCE_SOURCE_TIME_S == "auto":
            t_src = leading_zero_seconds(g)      # 0 when the record starts at the hammer hit
        else:
            t_src = float(LINE_SOURCE_SOURCE_TIME_S)
        source_times.append(t_src)
        breaks.append(first_break_ms(g))
        corrected.append(line_source_correction(
            g, RECEIVER_OFFSETS_M, FS_HZ,
            method=LINE_SOURCE_METHOD,
            source_time_s=t_src,
            phase_velocity=LINE_SOURCE_PHASE_VELOCITY,
            hybrid_offsets_m=LINE_SOURCE_HYBRID_OFFSETS_M,
        ))
    corrected = np.stack(corrected, axis=0).astype(np.float32)
    t_med, fb_med = float(np.median(source_times)), float(np.nanmedian(breaks))
    print(f"  [{label}] 3D->2D correction ({LINE_SOURCE_METHOD}) on {full.shape[0]} record(s) of "
          f"{full.shape[2]} samples; source time {1000 * t_med:.0f} ms; first break on the 1 m traces "
          f"~{fb_med:.0f} ms")
    if fb_med - 1000.0 * t_med > 20.0:
        print(f"  [{label}] WARNING: the first arrival at 1 m offset comes {fb_med - 1000 * t_med:.0f} ms after the "
              "source time. If the records have a pre-trigger delay, set LINE_SOURCE_SOURCE_TIME_S to it.")
    info = {"source_time_s_per_record": source_times, "first_break_1m_ms_per_record": breaks}
    return corrected, info


def load_field_waveforms(path: Path, key: str = "", label: str = "") -> Tuple[np.ndarray, str, Dict[str, Any]]:
    """Load field records -> (N, 24, 500).

    APPLY_LINE_SOURCE_CORRECTION = False: exactly as before (load_waveforms_from_file).
    APPLY_LINE_SOURCE_CORRECTION = True : load an uncorrected key at full length, apply the
    3D->2D correction, then keep the first 500 samples."""
    if not APPLY_LINE_SOURCE_CORRECTION:
        return load_waveforms_from_file(path, key)

    path = Path(path)
    label = label or path.name
    if not path.is_file():
        raise FileNotFoundError(f"Missing waveform file: {path}")
    meta: Dict[str, Any] = {"path": str(path), "requested_key": key}
    data = None
    lisousi_keys: List[str] = []

    if path.suffix.lower() == ".npz":
        data = np.load(path, allow_pickle=True)
        files = list(data.files)
        meta["available_keys"] = files
        lisousi_keys = [k for k in files if is_corrected_name(k)]
        if key:
            if key not in files:
                raise KeyError(f"Key {key!r} not found in {path}. Available keys: {files}")
            used = key
        else:
            used = next((k for k in RAW_KEY_ORDER if k in files), "")
            if not used:
                raise ValueError(f"No uncorrected waveform key found in {path}. Keys: {files}. "
                                 "Set the key by hand in the SETTINGS block.")
        if is_corrected_name(used):
            raise ValueError(f"Key {used!r} in {path} is already 3D->2D corrected; correcting it again would "
                             "correct twice. Use the raw key, or set APPLY_LINE_SOURCE_CORRECTION = False.")
        arr = np.asarray(data[used])
        if "zero_pad_seconds" in files:
            meta["zero_pad_seconds_in_file"] = np.asarray(data["zero_pad_seconds"]).tolist()
    else:
        if is_corrected_name(path.name):
            raise ValueError(f"{path.name} looks already 3D->2D corrected (name contains 'lisousi').")
        arr = np.load(path, allow_pickle=True)
        used = "npy_array"

    if np.iscomplexobj(arr):
        print("WARNING: complex waveform input detected. Using real part only.")
        arr = np.real(arr)
    full = standardize_waveform_batch(arr, expected_time=full_length(arr))   # (N, 24, T), not cut yet
    print(f"  [{label}] key {used!r}, records {full.shape[0]}, samples {full.shape[2]}")

    # guard: the chosen key must not be the same data as a corrected key in the same file
    if "raw" not in used.lower():
        if not lisousi_keys:
            print(f"  [{label}] NOTE: the key name {used!r} does not say raw or corrected; it is used as raw. "
                  "Check the script that made this file.")
    ref_by_key: Dict[str, np.ndarray] = {}
    for lk in lisousi_keys:
        try:
            ref = standardize_waveform_batch(np.real(np.asarray(data[lk])), expected_time=full_length(data[lk]))
        except Exception:
            continue
        if ref.shape[0] != full.shape[0]:
            continue
        n = min(ref.shape[2], full.shape[2])
        a = full[:, :, :n] - full[:, :, :n].mean(axis=2, keepdims=True)
        b = ref[:, :, :n] - ref[:, :, :n].mean(axis=2, keepdims=True)
        same = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
        if same > 0.98:
            raise ValueError(f"Key {used!r} in {path} is the same data as the corrected key {lk!r} (r = {same:.3f}). "
                             "It is already 3D->2D corrected; correcting it again would correct twice.")
        ref_by_key[lk] = ref

    corrected, info = correct_records(full, label)
    meta.update(info)

    # if the file also has a corrected version (made by the group's tool), compare with it
    for lk, ref in ref_by_key.items():
        scores = [compare_gathers(corrected[i], ref[i]) for i in range(corrected.shape[0])]
        summary = {k: float(np.mean([s[k] for s in scores])) for k in scores[0]}
        meta[f"python_correction_vs_{lk}"] = summary
        print(f"  [{label}] Python correction vs file's {lk!r}: trace correlation {summary['mean_trace_corr']:.3f}, "
              f"gather error {summary['gather_error_pct']:.1f}%, amplitude-vs-offset spread "
              f"{summary['amp_vs_offset_spread']:.2f} (1.00 = same)")

    waveforms = standardize_waveform_batch(corrected, expected_time=EXPECTED_TIME)    # first 500 samples
    meta["source_key"] = used
    meta["source_shape"] = list(np.asarray(arr).shape)
    meta["standardized_shape"] = list(waveforms.shape)
    meta["line_source_correction"] = line_source_settings()
    return waveforms, used, meta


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
    if model_id in SPECTROGRAM_MODELS:
        n_freq, n_frames = spectrogram_shape(model_id)
        return VantasselAndBhochhibhoya2025SpectrogramTorch(n_freq, n_frames, use_branch_gates=True, use_aux_heads=False)
    raise ValueError(f"Unknown model_id: {model_id}")


def load_model(model_id: str, checkpoint_path: Path, device: torch.device) -> Tuple[nn.Module, Dict[str, Any]]:
    """Load the weights; also return the training settings saved in the checkpoint (may be empty)."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint for {model_id}: {checkpoint_path}")
    model = build_model(model_id).to(device)
    # torch.load is used only on your own checkpoints (they contain the training config)
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = strip_module_prefix(get_checkpoint_state_dict(checkpoint))
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    train_config = checkpoint.get("config", {}) if isinstance(checkpoint, dict) else {}
    return model, (train_config if isinstance(train_config, dict) else {})


def check_inference_matches_training(model_id: str, train_config: Dict[str, Any]) -> None:
    """Stop if the time/FFT bandpass or the spectrogram settings used here differ from
    the ones the model was trained with."""
    if not train_config:
        print(f"    note: no training settings stored in the {model_id} checkpoint; cannot check preprocessing")
        return

    if model_id in TIME_BANDPASS_HZ:
        used_low, used_high = TIME_BANDPASS_HZ[model_id]
        trained_low = train_config.get("filter_low")
        trained_high = train_config.get("filter_high")
        if trained_low is not None and trained_high is not None:
            if abs(float(trained_low) - used_low) > 1e-6 or abs(float(trained_high) - used_high) > 1e-6:
                raise ValueError(
                    f"{model_id} was trained with a {float(trained_low):g}-{float(trained_high):g} Hz bandpass, "
                    f"but TIME_BANDPASS_HZ uses {used_low:g}-{used_high:g} Hz. "
                    f"Fix TIME_BANDPASS_HZ or check that the checkpoint path is the right model."
                )
            print(f"    bandpass {used_low:g}-{used_high:g} Hz (matches training)")

    if model_id in SPECTROGRAM_MODELS:
        s = SPEC_SETTINGS[model_id]
        problems = []
        for key in ["nperseg", "noverlap", "nfft", "freq_min", "freq_max", "log_scale"]:
            trained = train_config.get(f"spec_{key}")
            if trained is not None and abs(float(trained) - float(s[key])) > 1e-6:
                problems.append(f"{key}: trained {trained}, SPEC_SETTINGS {s[key]}")
        if problems:
            raise ValueError(
                f"{model_id} spectrogram settings differ from training ({'; '.join(problems)}). "
                f"Fix SPEC_SETTINGS['{model_id}'] or check the checkpoint path."
            )
        n_freq, n_frames = spectrogram_shape(model_id)
        print(f"    spectrogram {s['nperseg']}-sample windows, {n_freq} x {n_frames} (matches training)")
        if model_id in PROPOSED_RUNS:
            trained_source = train_config.get("spec_source")
            if trained_source is not None and str(trained_source) != SPEC_SOURCE_PROPOSED:
                raise ValueError(f"{model_id} was trained with spec_source={trained_source}, but SPEC_SOURCE_PROPOSED = "
                                 f"{SPEC_SOURCE_PROPOSED!r}. Set SPEC_SOURCE_PROPOSED = {str(trained_source)!r}.")
            print(f"    spectrogram source {SPEC_SOURCE_PROPOSED} (matches training)")


def make_inputs_for_model(model_id: str, waveform_24xt: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    wf = sanitize_waveform_shape(waveform_24xt)

    if model_id in {"ai_14", "ai_1"}:
        model_wf = noaug_preprocess_waveform_only(wf)
        x = make_time_abs_input_from_processed(model_wf[None, :, :], fft_size_eq_time=False)[0]
        return x, None

    if model_id == "ai_16":
        model_wf = noaug_preprocess_waveform_only(wf)
        x = make_time_abs_input_from_processed(model_wf[None, :, :], fft_size_eq_time=False)[0]
        x_spec = make_spectrogram_input_from_processed(model_wf[None, :, :], **SPEC_SETTINGS[model_id])[0]
        return x, x_spec

    if model_id in {"ai_21", "ai_20"}:
        low, high = TIME_BANDPASS_HZ[model_id]
        model_wf = robust_preprocess_waveform_only(wf, filter_low=low, filter_high=high)
        x = make_time_abs_input_from_processed(model_wf[None, :, :], fft_size_eq_time=False)[0]
        return x, None

    if model_id in PROPOSED_RUNS:
        low, high = TIME_BANDPASS_HZ[model_id]
        time_wf = robust_preprocess_waveform_only(wf, filter_low=low, filter_high=high)
        x = make_time_abs_input_from_processed(time_wf[None, :, :], fft_size_eq_time=False)[0]
        if SPEC_SOURCE_PROPOSED == "processed":
            spec_wf = time_wf                       # same bandpassed waveform as the time/FFT branches
        elif SPEC_SOURCE_PROPOSED == "preband":
            spec_wf = preband_spectrogram_waveform(wf)
        else:
            raise ValueError(f"SPEC_SOURCE_PROPOSED must be 'preband' or 'processed', got {SPEC_SOURCE_PROPOSED!r}")
        x_spec = make_spectrogram_input_from_processed(spec_wf[None, :, :], **SPEC_SETTINGS[model_id])[0]
        return x, x_spec

    raise ValueError(f"Unknown model_id: {model_id}")


@torch.no_grad()
def predict_waveforms(model_id: str, model: nn.Module, waveforms: np.ndarray, device: torch.device, batch_size: int = 32) -> np.ndarray:
    xs: List[np.ndarray] = []
    xspecs: List[np.ndarray] = []
    uses_spec = model_id in SPECTROGRAM_MODELS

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
    model_order: Sequence[str],
    oct_npz: Path,
    oct_key: str,
    sample_index: int,
    batch_size: int,
    vmin: float,
    vmax: float,
    hvsr_csv: Path,
) -> Dict[str, Any]:
    out_dir = mkdir(out_dir)
    waveforms, used_key, data_meta = load_field_waveforms(oct_npz, key=oct_key, label="robustness")
    if sample_index >= waveforms.shape[0]:
        raise IndexError(f"Requested Array 4 index {sample_index}, but only {waveforms.shape[0]} samples are available")
    base_wf = waveforms[sample_index]

    transformed = []
    for test in ROBUSTNESS_TESTS:
        transformed.append(apply_robustness_transform(base_wf, test["kind"], test["padding_ms"]))
    transformed_np = np.stack(transformed, axis=0).astype(np.float32)

    preds_all = []
    per_model: Dict[str, np.ndarray] = {}
    for model_id in model_order:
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
        "model_ids": np.asarray(model_order),
        "model_titles": np.asarray([MODEL_TITLES[m] for m in model_order]),
        "test_labels": np.asarray([t["label"] for t in ROBUSTNESS_TESTS]),
        "test_safe_names": np.asarray([t["safe"] for t in ROBUSTNESS_TESTS]),
        "predictions": preds,
        "baseline_padding_0ms": baseline,
        "mapd_vs_padding_0ms_percent": mapd.astype(np.float32),
        "oct_array4_waveform": base_wf.astype(np.float32),
        "transformed_waveforms": transformed_np.astype(np.float32),
        "line_source_correction": np.asarray([json.dumps(line_source_settings())]),
    }
    for mi, model_id in enumerate(model_order):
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
        for mi, model_id in enumerate(model_order):
            for ti, test in enumerate(ROBUSTNESS_TESTS):
                writer.writerow([model_id, MODEL_TITLES[model_id].replace("\n", " "), test["label"], float(mapd[mi, ti])])

    hvsr_x, hvsr_z, hvsr_meta = load_hvsr_interface(hvsr_csv)
    plot_grid(
        np.transpose(preds, (1, 0, 2, 3)),
        row_labels=[t["label"] for t in ROBUSTNESS_TESTS],
        col_labels=[MODEL_TITLES[m] for m in model_order],
        out_png=out_dir / "all6_robustness_oct_array4.png",
        title=f"Prediction Robustness Test — OCT Array 4 — sample index {sample_index}{TITLE_SUFFIX}",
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
        "model_order": list(model_order),
        "model_titles": MODEL_TITLES,
        "tests": ROBUSTNESS_TESTS,
        "prediction_shape": list(preds.shape),
        "note": "Robustness input is OCT Array 4, not drillfield_June28 raw/lisousi.",
        "line_source_correction": line_source_settings(),
    }
    write_json(out_dir / "all6_robustness_oct_array4_metadata.json", meta)
    return meta


def run_seven_arrays(
    models: Dict[str, nn.Module],
    device: torch.device,
    out_dir: Path,
    *,
    model_order: Sequence[str],
    oct_npz: Path,
    oct_key: str,
    batch_size: int,
    vmin: float,
    vmax: float,
) -> Dict[str, Any]:
    out_dir = mkdir(out_dir)
    waveforms, used_key, data_meta = load_field_waveforms(oct_npz, key=oct_key, label="seven arrays")
    if waveforms.shape[0] < 7:
        raise ValueError(f"Seven-array file has only {waveforms.shape[0]} samples. Expected at least 7.")
    waveforms = waveforms[:7]
    preds_all = []
    for model_id in model_order:
        preds = predict_waveforms(model_id, models[model_id], waveforms, device, batch_size=batch_size)
        preds_all.append(preds)
        print(f"Seven arrays complete: {model_id} -> {preds.shape}")
    preds = np.stack(preds_all, axis=0).astype(np.float32)  # (model,array,20,50)

    out_npz = out_dir / "all6_seven_arrays_predictions.npz"
    np.savez_compressed(
        out_npz,
        predictions=preds,
        model_ids=np.asarray(model_order),
        model_titles=np.asarray([MODEL_TITLES[m] for m in model_order]),
        array_labels=np.asarray([f"Array {i}" for i in range(1, 8)]),
        source_waveforms=waveforms.astype(np.float32),
        source_key=np.asarray([used_key]),
        line_source_correction=np.asarray([json.dumps(line_source_settings())]),
    )
    for mi, model_id in enumerate(model_order):
        np.save(out_dir / f"predictions_{model_id}_seven_arrays.npy", preds[mi])

    plot_grid(
        preds,
        row_labels=[MODEL_TITLES[m] for m in model_order],
        col_labels=[f"Array {i}" for i in range(1, 8)],
        out_png=out_dir / "all6_seven_arrays.png",
        title=f"OCT real-field predictions — seven stacked arrays — all six models{TITLE_SUFFIX}",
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
        "model_order": list(model_order),
        "line_source_correction": line_source_settings(),
    }
    write_json(out_dir / "all6_seven_arrays_metadata.json", meta)
    return meta


def run_five_shots_vs_stacked(
    models: Dict[str, nn.Module],
    device: torch.device,
    out_dir: Path,
    *,
    model_order: Sequence[str],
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
    unstacked, used_unstacked_key, unstacked_meta = load_field_waveforms(unstacked_npz, key=unstacked_key, label="unstacked shots")
    stacked_all, used_stacked_key, stacked_meta = load_field_waveforms(stacked_npz, key=stacked_key, label="stacked")

    five = select_unstacked_five(unstacked, unstacked_indices)
    if stacked_index >= stacked_all.shape[0]:
        raise IndexError(f"Requested stacked index {stacked_index}, but stacked file has {stacked_all.shape[0]} samples")
    stacked_one = stacked_all[stacked_index][None, :, :]
    waveforms = np.concatenate([five, stacked_one], axis=0).astype(np.float32)
    col_labels = ["16.dat", "17.dat", "18.dat", "19.dat", "20.dat", "Stacked"]

    preds_all = []
    for model_id in model_order:
        preds = predict_waveforms(model_id, models[model_id], waveforms, device, batch_size=batch_size)
        preds_all.append(preds)
        print(f"Five shots + stacked complete: {model_id} -> {preds.shape}")
    preds = np.stack(preds_all, axis=0).astype(np.float32)  # (model,6,20,50)

    out_npz = out_dir / "all6_five_shots_plus_stacked_predictions.npz"
    np.savez_compressed(
        out_npz,
        predictions=preds,
        model_ids=np.asarray(model_order),
        model_titles=np.asarray([MODEL_TITLES[m] for m in model_order]),
        column_labels=np.asarray(col_labels),
        source_waveforms=waveforms.astype(np.float32),
        unstacked_key=np.asarray([used_unstacked_key]),
        stacked_key=np.asarray([used_stacked_key]),
        stacked_index=np.asarray([stacked_index]),
        line_source_correction=np.asarray([json.dumps(line_source_settings())]),
    )
    for mi, model_id in enumerate(model_order):
        np.save(out_dir / f"predictions_{model_id}_five_shots_plus_stacked.npy", preds[mi])

    hvsr_x, hvsr_z, hvsr_meta = load_hvsr_interface(hvsr_csv)
    plot_grid(
        preds,
        row_labels=[MODEL_TITLES[m] for m in model_order],
        col_labels=col_labels,
        out_png=out_dir / "all6_five_shots_plus_stacked.png",
        title=f"OCT Array 4 — five unstacked shots vs stacked prediction — all six models{TITLE_SUFFIX}",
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
        "model_order": list(model_order),
        "line_source_correction": line_source_settings(),
    }
    write_json(out_dir / "all6_five_shots_plus_stacked_metadata.json", meta)
    return meta


# ============================================================
# Main
# ============================================================
def main() -> None:
    set_seed(SEED)

    print("torch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    unknown = [r for r in RUNS_TO_DO if r not in PROPOSED_RUNS]
    if unknown:
        raise ValueError(f"RUNS_TO_DO has unknown runs {unknown}; choose from {list(PROPOSED_RUNS)}")
    needed = BASE_MODEL_ORDER + list(RUNS_TO_DO)

    # basic checks (same as the Slurm script)
    for label, path in [("OCT arrays NPZ", OCT_ARRAYS_NPZ), ("Unstacked NPZ", UNSTACKED_NPZ)]:
        if not Path(path).is_file():
            raise FileNotFoundError(f"{label} not found: {path}")
    for model_id in needed:
        if not Path(CHECKPOINTS[model_id]).is_file():
            raise FileNotFoundError(f"Checkpoint for {model_id} not found: {CHECKPOINTS[model_id]}")
    if not Path(HVSR_CSV).is_file():
        print("WARNING: HVSR CSV not found. Figures will be saved without HVSR overlay.")

    if APPLY_LINE_SOURCE_CORRECTION:
        print(f"3D->2D line-source correction: ON, method {LINE_SOURCE_METHOD!r}, source time "
              f"{LINE_SOURCE_SOURCE_TIME_S!r}, outputs in {COMMON_OUT_BASE}")
        if LINE_SOURCE_METHOD not in ("direct_wave", "single_velocity", "hybrid"):
            raise ValueError(f"Unknown LINE_SOURCE_METHOD {LINE_SOURCE_METHOD!r}")
        if len(RECEIVER_OFFSETS_M) != EXPECTED_RECEIVERS:
            raise ValueError(f"RECEIVER_OFFSETS_M has {len(RECEIVER_OFFSETS_M)} values, expected {EXPECTED_RECEIVERS}")
    else:
        print(f"3D->2D line-source correction: OFF (as before), outputs in {COMMON_OUT_BASE}")
    for model_id in sorted(SPECTROGRAM_MODELS & set(needed)):
        print(f"Spectrogram shape {model_id}:", spectrogram_shape(model_id))

    # load every model once; the five other models are reused for all runs
    print("Loading models...")
    models: Dict[str, nn.Module] = {}
    for model_id in needed:
        print(f"  Loading {model_id}: {CHECKPOINTS[model_id]}")
        models[model_id], train_config = load_model(model_id, CHECKPOINTS[model_id], device)
        check_inference_matches_training(model_id, train_config)
    print("All models loaded.")

    summary = []
    for run_id in RUNS_TO_DO:
        run = PROPOSED_RUNS[run_id]
        model_order = BASE_MODEL_ORDER + [run_id]
        root = mkdir(COMMON_OUT_BASE / run["folder"])
        print("\n" + "=" * 60)
        print(f"{run_id}: {MODEL_TITLES[run_id].replace(chr(10), ' ')}")
        print(f"Outputs: {root}")
        print("=" * 60)

        run_meta: Dict[str, Any] = {
            "script": "run_all6_common_prediction_exports_oct_array4_ai30.py",
            "device": str(device),
            "common_out_dir": str(root),
            "proposed_run": {"id": run_id, **{k: (list(v) if isinstance(v, tuple) else v) for k, v in run.items()}},
            "model_order": model_order,
            "model_titles": {m: MODEL_TITLES[m] for m in model_order},
            "checkpoints": {m: str(CHECKPOINTS[m]) for m in model_order},
            "time_bandpass_hz": {m: list(TIME_BANDPASS_HZ[m]) for m in model_order if m in TIME_BANDPASS_HZ},
            "line_source_correction": line_source_settings(),
            "tasks": {},
        }

        if RUN_ROBUSTNESS:
            print("\nRunning robustness test on OCT Array 4...")
            run_meta["tasks"]["robustness_oct_array4"] = run_robustness_oct_array4(
                models,
                device,
                root / "robustness" / "oct_array4_all_models",
                model_order=model_order,
                oct_npz=ROBUSTNESS_NPZ,
                oct_key=ROBUSTNESS_KEY,
                sample_index=ROBUSTNESS_ARRAY4_INDEX,
                batch_size=BATCH_SIZE,
                vmin=VMIN,
                vmax=VMAX,
                hvsr_csv=HVSR_CSV,
            )
            rob = np.load(root / "robustness" / "oct_array4_all_models" / "all6_robustness_oct_array4_predictions.npz")
            mapd = rob["mapd_vs_padding_0ms_percent"][model_order.index(run_id)]
            summary.append((run_id, {str(t): float(v) for t, v in zip(rob["test_safe_names"], mapd)
                                     if str(t) != "padding_0ms"}))

        if RUN_SEVEN_ARRAYS:
            print("\nRunning seven-array comparison...")
            run_meta["tasks"]["seven_arrays"] = run_seven_arrays(
                models,
                device,
                root / "seven_arrays" / "all_models",
                model_order=model_order,
                oct_npz=OCT_ARRAYS_NPZ,
                oct_key=OCT_ARRAYS_KEY,
                batch_size=BATCH_SIZE,
                vmin=VMIN,
                vmax=VMAX,
            )

        if RUN_FIVE_SHOTS:
            print("\nRunning five shots vs stacked comparison...")
            run_meta["tasks"]["five_shots_vs_stacked"] = run_five_shots_vs_stacked(
                models,
                device,
                root / "five_shots_vs_stacked" / "all_models",
                model_order=model_order,
                unstacked_npz=UNSTACKED_NPZ,
                unstacked_key=UNSTACKED_KEY,
                unstacked_indices=UNSTACKED_INDICES,
                stacked_npz=STACKED_NPZ,
                stacked_key=STACKED_KEY,
                stacked_index=STACKED_INDEX,
                batch_size=BATCH_SIZE,
                vmin=VMIN,
                vmax=VMAX,
                hvsr_csv=HVSR_CSV,
            )

        write_json(root / "all6_common_prediction_exports_oct_array4_metadata.json", run_meta)

    if summary:
        tests = list(summary[0][1])
        print("\nRobustness of the proposed models, OCT Array 4: mean % difference from the 0 ms baseline")
        print(f"{'Run':<12}" + "".join(f"{t:>17}" for t in tests) + f"{'average':>10}")
        for run_id, row in summary:
            print(f"{run_id:<12}" + "".join(f"{row[t]:>17.1f}" for t in tests) + f"{np.mean(list(row.values())):>10.1f}")
    print("\nDone.")
    print("Outputs saved in:", COMMON_OUT_BASE, "(one folder per run)")


if __name__ == "__main__":
    main()