#!/usr/bin/env python3
"""
Field tests AND all field-analysis figures for the three seed runs of the good proposed-model
configuration (ai_31), in one script. No notebook needed.

Run it directly (no Slurm, no command-line arguments):
    python run_all6_common_prediction_exports_oct_array4_ai31.py
All settings are in the "SETTINGS" block below.

For every run in RUNS_TO_DO the script
  1. predicts on the OCT field data (prediction robustness, seven arrays, five shots vs stacked)
     together with the same five other models (ai_14, ai_1, ai_16, ai_21, ai_20), as the ai_30 script;
  2. makes all the figures of the field-analysis notebook (same code as the notebook cells),
     saved in <run folder>/notebook_replots_oct_clean/;
and at the end it writes one summary table of all runs: COMMON_OUT_BASE/summary_all_runs.csv

Runs (PROPOSED_RUNS and SEED_AVERAGE below):
  ai_31_run1/2/3    : same settings as the good Jul 11 run, only the seed differs
                      (the seed is read from each checkpoint and shown in the titles and the table)
  ai_original_jul11 : the good Jul 11 run itself, for reference (skipped with a warning if not found)
  ai_31_mean        : average of the predictions of runs 1-3 (seed ensemble). Each of the three
                      models makes its own prediction, then the three Vs images are averaged.

Good configuration (all runs): time/FFT bandpass 20-50 Hz; spectrogram from the unfiltered
(preband) waveform, 5-150 Hz, 128-sample window, 96 overlap, nfft 128, log scale 50 (19 x 12).
These are checked against the training settings stored in each checkpoint; the script stops if
they differ.

Output tree:
COMMON_OUT_BASE/
  run1_175012/  run2_175713/  run3_181448/  original_20260711/  mean_of_3_runs/
      robustness/oct_array4_all_models/
      seven_arrays/all_models/
      five_shots_vs_stacked/all_models/
      notebook_replots_oct_clean/      <- the figures (PNG + PDF) and their metric CSVs
  summary_all_runs.csv

The OCT files are already 3D->2D (LiSouSi) corrected, so APPLY_LINE_SOURCE_CORRECTION stays False.
Training-time augmentation is NOT applied during inference.
"""

from __future__ import annotations

import csv
import json
import random
import traceback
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
# >>> SETTINGS - change these <<<
# ============================================================

# ---- 3D -> 2D (point-source -> line-source) correction of the field data ----
# Keep this False for the OCT files: they are ALREADY LiSouSi-corrected despite the key name
# "prediction_waveforms_raw_full" (checked 2026-11-22). True would correct them a second time.
APPLY_LINE_SOURCE_CORRECTION = False
LINE_SOURCE_METHOD = "direct_wave"
LINE_SOURCE_SOURCE_TIME_S = "auto"
LINE_SOURCE_PHASE_VELOCITY = 250.0
LINE_SOURCE_HYBRID_OFFSETS_M = (4.0, 12.0)
RECEIVER_OFFSETS_M = np.r_[np.arange(-23, 0, 2), np.arange(1, 24, 2)].astype(float)   # 24 geophones, source in the middle

# Output folder. Each run gets its own subfolder ("folder" below).
COMMON_OUT_BASE = Path("/projects/genfwiml/meysam/common_ai_prediction_outputs_ai31"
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
HVSR_DIR = HVSR_CSV.parent           # the figures read array_<n>_depth_profile.csv (n = 1..7) from here

# The runs (from their training logs). All have the same settings as the good Jul 11 run.
TRAINING_RUNS_DIR = Path("/projects/genfwiml/fwi_training_runs")
GOOD_CONFIG = {"time_bandpass_hz": (20.0, 50.0), "spec_freq_hz": (5.0, 150.0), "tilt": False}
PROPOSED_RUNS = {
    "ai_31_run1": {"label": "run 1", "folder": "run1_175012",
                   "run_dir": "vb2025_spec2d_noaux_psd_snr_noise_20261123_175012", **GOOD_CONFIG},
    "ai_31_run2": {"label": "run 2", "folder": "run2_175713",
                   "run_dir": "vb2025_spec2d_noaux_psd_snr_noise_20261123_175713", **GOOD_CONFIG},
    "ai_31_run3": {"label": "run 3", "folder": "run3_181448",
                   "run_dir": "vb2025_spec2d_noaux_psd_snr_noise_20261123_181448", **GOOD_CONFIG},
    "ai_original_jul11": {"label": "Jul 11 run", "folder": "original_20260711",
                          "run_dir": "vb2025_spec2d_noaux_psd_snr_noise_20260711_135244", **GOOD_CONFIG},
}
OPTIONAL_RUNS = {"ai_original_jul11"}     # skipped with a warning if the checkpoint is not found

# Seed average (ensemble): the mean of the predictions of these runs.
SEED_AVERAGE = {"id": "ai_31_mean", "label": "mean of runs 1-3", "folder": "mean_of_3_runs",
                "members": ["ai_31_run1", "ai_31_run2", "ai_31_run3"]}

RUNS_TO_DO = ["ai_31_run1", "ai_31_run2", "ai_31_run3", "ai_original_jul11", "ai_31_mean"]   # remove names to skip runs
MAKE_FIGURES = True                  # False = predictions only (no figures, no summary table)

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
# Checked against the training settings saved in each checkpoint.
TIME_BANDPASS_HZ = {
    "ai_21": (20.0, 50.0),
    "ai_20": (20.0, 50.0),
}
TIME_BANDPASS_HZ.update({pid: r["time_bandpass_hz"] for pid, r in PROPOSED_RUNS.items()})

# Spectrogram (STFT) settings of each spectrogram model, as used in training (checked against the checkpoint).
SPEC_SETTINGS = {
    "ai_16": {"nperseg": 128, "noverlap": 96, "nfft": 128,
              "freq_min": 5.0, "freq_max": 150.0, "log_scale": 50.0},
}
SPEC_SETTINGS.update({pid: {"nperseg": 128, "noverlap": 96, "nfft": 128,       # 7.8 Hz bins, 19 x 12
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
MODEL_ORDER = BASE_MODEL_ORDER + list(PROPOSED_RUNS) + [SEED_AVERAGE["id"]]   # every model the script knows
MODEL_TITLES = {
    "ai_14": "Vantassel 2022\nw/o preproc. and aug.",
    "ai_1":  "Vantassel 2025\nw/o preproc. and aug.",
    "ai_16": "Proposed\nw/o preproc. and aug.",
    "ai_21": "Vantassel 2022\nw/ preproc. and aug.",
    "ai_20": "Vantassel 2025\nw/ preproc. and aug.",
}
# proposed titles; the seeds are added after the checkpoints are loaded
MODEL_TITLES.update({pid: f"Proposed, {r['label']}\nw/ preproc. and aug." for pid, r in PROPOSED_RUNS.items()})
MODEL_TITLES[SEED_AVERAGE["id"]] = f"Proposed, {SEED_AVERAGE['label']}\nw/ preproc. and aug."
SPECTROGRAM_MODELS = {"ai_16"} | set(PROPOSED_RUNS)     # the seed average is not a single network
TRAIN_CONFIGS: Dict[str, Dict[str, Any]] = {}           # training settings of each loaded checkpoint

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


class SeedAverage:
    """Seed ensemble: holds the member models; predict_waveforms averages their Vs predictions.
    Each member builds its own inputs (same bands for all members)."""

    def __init__(self, members: Sequence[Tuple[str, nn.Module]]):
        self.members = list(members)


@torch.no_grad()
def predict_waveforms(model_id: str, model: nn.Module, waveforms: np.ndarray, device: torch.device, batch_size: int = 32) -> np.ndarray:
    if isinstance(model, SeedAverage):
        member_preds = [predict_waveforms(mid, m, waveforms, device, batch_size=batch_size) for mid, m in model.members]
        return np.mean(member_preds, axis=0).astype(np.float32)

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


# ============================================================
# FIGURES (the notebook cells, one function each)
# Every function reads the prediction files of one run folder and saves its figures in
# <run folder>/notebook_replots_oct_clean/, exactly as the notebook did.
# ============================================================

def figure_1_array4_padding0(common_root, proposed_id, hvsr_dir=None, run_dir=None):
    """Fig. 1: Array 4 (padding 0 ms) for all models + depth of the main velocity contrast vs the HVSR pseudo-depth.
    Same code as cell 2 of the field-analysis notebook; the run's output folder
    (common_root) and the proposed model id are passed in instead of being typed in the cell."""
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D


    # ============================================================
    # COMMON OCT OUTPUT FOLDERS
    # ============================================================

    COMMON_ROOT = Path(common_root)

    ROBUSTNESS_DIR = COMMON_ROOT / "robustness" / "oct_array4_all_models"
    ROBUSTNESS_NPZ = ROBUSTNESS_DIR / "all6_robustness_oct_array4_predictions.npz"

    OUT_DIR = COMMON_ROOT / "notebook_replots_oct_clean"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    OUT_FIG = OUT_DIR / "fig1_oct_array4_padding0_comparison_paper.png"   # a vector .pdf is saved next to it

    HVSR_DIR = Path(hvsr_dir)   # array_<n>_depth_profile.csv


    # ============================================================
    # FIGURE SETTINGS (same as the other paper figures)
    # ============================================================

    FIG_WIDTH = 7.0           # inches; journal double-column width (the height follows from the layout)
    PNG_DPI = 600

    # Font: Times New Roman. If it is not installed, the closest Times look-alike is used
    # (the script prints which one). To force the real font, set the path to times.ttf here.
    TIMES_NEW_ROMAN_TTF = ""
    FONT_SIZE = 10            # tick labels, panel titles, legend
    LABEL_FONT_SIZE = 11      # axis labels, column titles, colour-bar label

    # Layout in inches
    LEFT_MARGIN = 0.55        # room for "Depth (m)" and the depth tick labels
    RIGHT_MARGIN = 1.0        # room for the colour bar and the HVSR legend
    COLUMN_GAP = 0.22         # gap between the left and right column
    ROW_GAP = 0.28            # gap between rows (just enough for the panel titles)
    BOTTOM_MARGIN = 0.48      # room for distance tick labels and "Distance (m)"
    TOP_MARGIN = 0.66         # room for the first panel titles and the column titles
    PANEL_ASPECT = 2.5        # panel width / height = 50 m / 20 m, i.e. true scale

    # A title for the whole figure is usually written in the caption instead.
    FIGURE_TITLE = ""         # e.g. "OCT Array 4 real-field data, time-domain padding 0 ms"


    # ============================================================
    # DISTANCE / DEPTH DISPLAY
    # ============================================================

    # Prediction image has 50 horizontal cells, shown as 0 to 50 m (instead of 5 to 55 m).
    DIST_MIN = 0
    DIST_MAX = 50
    DEPTH_MIN = 0
    DEPTH_MAX = 20
    EXTENT = [DIST_MIN, DIST_MAX, DEPTH_MAX, DEPTH_MIN]

    VMIN = 0
    VMAX = 1000

    VS_CMAP = LinearSegmentedColormap.from_list(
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
    # MODELS (same names as the other paper figures)
    # ============================================================

    COLUMNS = [
        {
            "title": "Without preprocessing\nand data augmentation",
            "model_ids": ["ai_14", "ai_1", "ai_16"],
        },
        {
            "title": "With preprocessing\nand data augmentation",
            "model_ids": ["ai_21", "ai_20", proposed_id],
        },
    ]

    MODEL_LABELS = {
        "ai_14": "Vantassel et al. (2022)",
        "ai_1": "Vantassel and Bhochhibhoya (2025)",
        "ai_16": "Proposed Model",
        "ai_21": "Vantassel et al. (2022)",
        "ai_20": "Vantassel and Bhochhibhoya (2025)",
        proposed_id: "Proposed Model",
    }

    TARGET_TEST_NAME = "padding_0ms"


    # ============================================================
    # HELPERS
    # ============================================================

    def load_npz_dict(path):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Missing file:\n{path}")
        data = np.load(path, allow_pickle=True)
        return {k: data[k] for k in data.files}


    def get_str_list(arr):
        return [str(x) for x in np.asarray(arr).tolist()]


    def load_hvsr_profile(csv_path):
        csv_path = Path(csv_path)
        if not csv_path.is_file():
            raise FileNotFoundError(f"HVSR file not found:\n{csv_path}")

        df = pd.read_csv(csv_path)

        x_candidates = [
            "Distance_Along_Array_m",
            "Distance_m",
            "distance_m",
            "x_m",
            "x",
        ]
        z_candidates = [
            "mHVSR_Depth_m",
            "HVSR_Depth_m",
            "depth_m",
            "Depth_m",
            "depth",
        ]

        x_col = next((c for c in x_candidates if c in df.columns), None)
        z_col = next((c for c in z_candidates if c in df.columns), None)

        if x_col is None or z_col is None:
            raise ValueError(
                f"Could not find HVSR columns in {csv_path}\n"
                f"Columns are: {list(df.columns)}"
            )

        x = pd.to_numeric(df[x_col], errors="coerce").to_numpy()
        z = pd.to_numeric(df[z_col], errors="coerce").to_numpy()

        mask = np.isfinite(x) & np.isfinite(z)
        x = x[mask]
        z = z[mask]

        # Make HVSR distance compatible with the 0-50 m display.
        # If the file is still in 5-55 m coordinates, shift it to 0-50 m.
        if np.nanmin(x) >= 4.0 and np.nanmax(x) > 50.0:
            x = x - 5.0

        return x, z


    def load_array_hvsr(array_number):
        return load_hvsr_profile(HVSR_DIR / f"array_{array_number}_depth_profile.csv")


    def contrast_depth_per_column(vs_image):
        """Depth (m) of the main velocity contrast in each distance column.

        The main contrast is where Vs increases the most from one 1 m cell
        to the cell directly below it. The depth returned is the boundary
        between those two cells.
        """
        vs_image = np.asarray(vs_image, dtype=np.float64)          # (20 depth cells, 50 distance cells)
        cell_size = (DEPTH_MAX - DEPTH_MIN) / vs_image.shape[0]     # 1 m
        increase = vs_image[1:, :] - vs_image[:-1, :]               # Vs(cell below) - Vs(cell above)
        boundary_index = np.argmax(increase, axis=0)                # largest increase in each column
        return DEPTH_MIN + (boundary_index + 1) * cell_size


    def hvsr_depth_at_columns(hvsr_x, hvsr_z, n_columns):
        """HVSR pseudo-depth at the centre of each distance column (NaN outside the HVSR line)."""
        cell_width = (DIST_MAX - DIST_MIN) / n_columns              # 1 m
        column_x = DIST_MIN + (np.arange(n_columns) + 0.5) * cell_width
        order = np.argsort(hvsr_x)
        x_sorted = np.asarray(hvsr_x)[order]
        z_sorted = np.asarray(hvsr_z)[order]
        depth = np.interp(column_x, x_sorted, z_sorted)
        inside = (column_x >= x_sorted[0]) & (column_x <= x_sorted[-1])
        depth[~inside] = np.nan
        return depth


    # ============================================================
    # FONT: TIMES NEW ROMAN (same settings as the other figures)
    # ============================================================

    if TIMES_NEW_ROMAN_TTF and Path(TIMES_NEW_ROMAN_TTF).is_file():
        font_manager.fontManager.addfont(TIMES_NEW_ROMAN_TTF)

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [
                "Times New Roman",
                "Times",
                "Liberation Serif",      # same letter widths as Times New Roman
                "Nimbus Roman",
                "Nimbus Roman No9 L",
                "TeX Gyre Termes",
                "STIXGeneral",           # ships with matplotlib, Times-like
            ],
            "mathtext.fontset": "stix",
            "font.size": FONT_SIZE,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            # keep text as real text in the PDF (journals require embedded TrueType fonts)
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    used_font = font_manager.FontProperties(
        fname=font_manager.findfont(
            font_manager.FontProperties(family="serif")
        )
    ).get_name()

    print(f"Font used: {used_font}")
    if used_font != "Times New Roman":
        print(
            "Note: Times New Roman is not installed here; a Times look-alike is used. "
            "Set TIMES_NEW_ROMAN_TTF to a times.ttf file to use the real font."
        )


    # ============================================================
    # LOAD OCT ARRAY 4 PREDICTIONS (time-domain padding 0 ms)
    # ============================================================

    rob = load_npz_dict(ROBUSTNESS_NPZ)

    rob_model_ids = get_str_list(rob["model_ids"])
    rob_test_names = get_str_list(rob["test_safe_names"])
    rob_predictions = rob["predictions"]   # (model, test, 20, 50)

    if TARGET_TEST_NAME not in rob_test_names:
        raise ValueError(f"{TARGET_TEST_NAME} not found. Available tests: {rob_test_names}")

    padding0_idx = rob_test_names.index(TARGET_TEST_NAME)

    for column in COLUMNS:
        for model_id in column["model_ids"]:
            if model_id not in rob_model_ids:
                raise ValueError(f"{model_id} not found in {ROBUSTNESS_NPZ}. Available: {rob_model_ids}")

    hvsr_x4, hvsr_z4 = load_array_hvsr(4)


    # ============================================================
    # CREATE FIGURE: 3 rows x 2 columns + colour bar
    # (all sizes in inches, converted to figure fractions)
    # ============================================================

    n_rows = len(COLUMNS[0]["model_ids"])

    panel_width = (FIG_WIDTH - LEFT_MARGIN - RIGHT_MARGIN - COLUMN_GAP) / 2.0
    panel_height = panel_width / PANEL_ASPECT
    grid_height = n_rows * panel_height + (n_rows - 1) * ROW_GAP
    title_room = 0.35 if FIGURE_TITLE else 0.0
    fig_height = BOTTOM_MARGIN + grid_height + TOP_MARGIN + title_room

    fig, axes = plt.subplots(
        nrows=n_rows,
        ncols=2,
        figsize=(FIG_WIDTH, fig_height),
        sharex=True,
        sharey=True,
    )

    fig.subplots_adjust(
        left=LEFT_MARGIN / FIG_WIDTH,
        right=(LEFT_MARGIN + 2 * panel_width + COLUMN_GAP) / FIG_WIDTH,
        bottom=BOTTOM_MARGIN / fig_height,
        top=(BOTTOM_MARGIN + grid_height) / fig_height,
        wspace=COLUMN_GAP / panel_width,
        hspace=ROW_GAP / panel_height,
    )

    image = None

    for col_idx, column in enumerate(COLUMNS):
        for row_idx, model_id in enumerate(column["model_ids"]):
            ax = axes[row_idx, col_idx]
            model_idx = rob_model_ids.index(model_id)

            image = ax.imshow(
                rob_predictions[model_idx, padding0_idx],
                cmap=VS_CMAP,
                vmin=VMIN,
                vmax=VMAX,
                extent=EXTENT,
                origin="upper",
                aspect="auto",
                interpolation="nearest",
            )

            ax.plot(
                hvsr_x4,
                hvsr_z4,
                color="red",
                linewidth=1.6,
                solid_capstyle="round",
            )

            ax.set_title(
                MODEL_LABELS[model_id],
                fontsize=FONT_SIZE,
                pad=2.5,
            )

            ax.set_xlim(DIST_MIN, DIST_MAX)
            ax.set_ylim(DEPTH_MAX, DEPTH_MIN)
            ax.set_xticks([0, 25, 50])
            ax.set_yticks([0, 10, 20])

            ax.tick_params(
                axis="both",
                labelsize=FONT_SIZE,
                direction="out",
                length=3,
            )

            if col_idx == 0:
                ax.set_ylabel("Depth (m)", fontsize=LABEL_FONT_SIZE, labelpad=3)

            if row_idx == n_rows - 1:
                ax.set_xlabel("Distance (m)", fontsize=LABEL_FONT_SIZE, labelpad=3)


    # ============================================================
    # COLUMN TITLES (centred over each column, above the panel titles)
    # ============================================================

    grid_top = axes[0, 0].get_position().y1
    column_title_y = grid_top + 0.24 / fig_height      # 0.24 in above the panels

    for col_idx, column in enumerate(COLUMNS):
        box = axes[0, col_idx].get_position()
        fig.text(
            0.5 * (box.x0 + box.x1),
            column_title_y,
            column["title"],
            ha="center",
            va="bottom",
            fontsize=LABEL_FONT_SIZE,
            linespacing=1.0,
        )

    if FIGURE_TITLE:
        fig.suptitle(FIGURE_TITLE, fontsize=LABEL_FONT_SIZE + 1, y=1.0 - 0.08 / fig_height)


    # ============================================================
    # COLOUR BAR: full height of the three rows
    # ============================================================

    grid_right = axes[0, 1].get_position().x1
    grid_bottom = axes[-1, 1].get_position().y0

    cbar_x = grid_right + 0.14 / FIG_WIDTH
    cax = fig.add_axes(
        [
            cbar_x,
            grid_bottom,
            0.12 / FIG_WIDTH,
            grid_top - grid_bottom,
        ]
    )
    cbar = fig.colorbar(image, cax=cax)
    cbar.set_label("Shear Wave Velocity (m/s)", fontsize=LABEL_FONT_SIZE, labelpad=4)
    cbar.ax.tick_params(labelsize=FONT_SIZE, length=3)
    cbar.ax.invert_yaxis()
    cbar.outline.set_linewidth(0.8)


    # ============================================================
    # HVSR LEGEND: top right, level with the column titles
    # ============================================================

    hvsr_legend = fig.legend(
        handles=[
            Line2D([0], [0], color="red", linewidth=1.6, label="HVSR\npseudo-depth"),
        ],
        loc="lower left",
        bbox_to_anchor=(grid_right + 0.06 / FIG_WIDTH, column_title_y),
        fontsize=FONT_SIZE - 1,
        frameon=True,
        edgecolor="black",
        fancybox=False,
        framealpha=1.0,
        handlelength=1.3,
        handletextpad=0.5,
        borderpad=0.35,
        borderaxespad=0.0,
    )
    hvsr_legend.get_frame().set_linewidth(0.6)


    # ============================================================
    # SAVE (PNG for viewing, PDF vector for the paper)
    # ============================================================

    fig.savefig(
        OUT_FIG,
        dpi=PNG_DPI,
        bbox_inches="tight",
        pad_inches=0.03,
        bbox_extra_artists=[hvsr_legend, *fig.texts],   # keep legend and column titles in the crop
    )

    fig.savefig(
        OUT_FIG.with_suffix(".pdf"),
        bbox_inches="tight",
        pad_inches=0.03,
        bbox_extra_artists=[hvsr_legend, *fig.texts],   # keep legend and column titles in the crop
    )

    plt.close("all")

    print(f"Saved figure to: {OUT_FIG}")
    print(f"Saved vector figure to: {OUT_FIG.with_suffix('.pdf')}")


    # ============================================================
    # MEAN DEPTH DIFFERENCE FROM THE HVSR PSEUDO-DEPTH
    # (printed only, not drawn on the figure)
    #
    # For every distance column of each predicted Vs image, the depth of the
    # main velocity contrast (largest increase in Vs from one 1 m cell to the
    # next one below) is compared with the HVSR pseudo-depth at that distance.
    #
    #   mean absolute difference = average of |model depth - HVSR depth|
    #   mean difference          = average of (model depth - HVSR depth)
    #                              + means the model's contrast is deeper than HVSR
    #                              - means it is shallower
    # ============================================================

    print()
    print("Depth of the main velocity contrast vs HVSR pseudo-depth (Array 4, padding 0 ms)")

    depth_results = {}

    for column in COLUMNS:
        print()
        print(column["title"].replace("\n", " "))

        for model_id in column["model_ids"]:
            vs_image = rob_predictions[rob_model_ids.index(model_id), padding0_idx]

            model_depth = contrast_depth_per_column(vs_image)
            hvsr_depth = hvsr_depth_at_columns(hvsr_x4, hvsr_z4, vs_image.shape[1])

            valid = np.isfinite(hvsr_depth)
            difference = model_depth[valid] - hvsr_depth[valid]

            mean_abs_diff = np.mean(np.abs(difference))
            mean_diff = np.mean(difference)
            depth_results[model_id] = mean_abs_diff

            print(
                f"  {MODEL_LABELS[model_id]:<34s}"
                f"mean absolute difference = {mean_abs_diff:.2f} m | "
                f"mean difference = {mean_diff:+.2f} m | "
                f"columns used = {int(valid.sum())}"
            )

    # Ready-to-copy sentence for the caption (mean absolute differences)
    print()
    print("For the caption:")
    for column in COLUMNS:
        parts = [f"{MODEL_LABELS[m]} {depth_results[m]:.1f} m" for m in column["model_ids"]]
        print(f"  {column['title'].replace(chr(10), ' ')}: " + ", ".join(parts))

    return {"contrast_mad": depth_results}


def figure_2_robustness(common_root, proposed_id, hvsr_dir=None, run_dir=None):
    """Fig. 2: prediction robustness (flip, negate, padding; 0 ms reference).
    Same code as cell 3 of the field-analysis notebook; the run's output folder
    (common_root) and the proposed model id are passed in instead of being typed in the cell."""
    from pathlib import Path
    import string

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    from skimage.metrics import structural_similarity as ssim


    # ============================================================
    # Figure: OCT Array 4 robustness tests
    #
    # Columns = models trained with preprocessing and data augmentation
    # Rows    = robustness tests, with the reference (time-domain
    #           padding 0 ms, i.e. the original record) in the last row
    # Above each panel: MAPE and SSIM of that prediction relative to
    # the SAME model's prediction for the reference record.
    # ============================================================


    # ============================================================
    # COMMON OCT OUTPUT FOLDERS
    # ============================================================

    COMMON_ROOT = Path(common_root)

    ROBUSTNESS_DIR = COMMON_ROOT / "robustness" / "oct_array4_all_models"
    ROBUSTNESS_NPZ = ROBUSTNESS_DIR / "all6_robustness_oct_array4_predictions.npz"

    OUT_DIR = COMMON_ROOT / "notebook_replots_oct_clean"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    OUT_FIG = OUT_DIR / "fig2_oct_array4_robustness_paper.png"   # a vector .pdf is saved next to it
    OUT_CSV = OUT_DIR / "fig2_oct_array4_robustness_metrics.csv"

    HVSR_DIR = Path(hvsr_dir)   # array_<n>_depth_profile.csv


    # ============================================================
    # FIGURE SETTINGS (same as the other paper figures)
    # ============================================================

    FIG_WIDTH = 7.0           # inches; journal double-column width (the height follows from the layout)
    PNG_DPI = 600

    # Font: Times New Roman. If it is not installed, the closest Times look-alike is used
    # (the script prints which one). To force the real font, set the path to times.ttf here.
    TIMES_NEW_ROMAN_TTF = ""
    FONT_SIZE = 10            # tick labels, column titles, legend
    ROW_LABEL_FONT_SIZE = 9.5  # test names on the left ("Padding 15 ms / Depth (m)")
    TAG_FONT_SIZE = 8         # panel tags (a), (b), ...
    SHOW_PANEL_TAGS = True
    LABEL_FONT_SIZE = 11      # "Distance (m)" and colour-bar label
    METRIC_FONT_SIZE = 9      # MAPE / SSIM line above each panel

    # Layout in inches
    LEFT_MARGIN = 0.62        # row labels ("Padding 15 ms / Depth (m)") and depth tick labels
    RIGHT_MARGIN = 0.85       # colour bar and HVSR legend
    COLUMN_GAP = 0.22         # gap between the model columns
    METRIC_ROOM = 0.25        # one line of MAPE / SSIM above each panel (also the row gap)
    TOP_MARGIN = 0.38         # model names (two lines) above the first row
    BOTTOM_MARGIN = 0.48      # distance tick labels and "Distance (m)"
    PANEL_ASPECT = 2.5        # panel width / height = 50 m / 20 m, i.e. true scale


    # ============================================================
    # DISTANCE / DEPTH DISPLAY
    # ============================================================

    # Prediction image has 50 horizontal cells, shown as 0 to 50 m (instead of 5 to 55 m).
    DIST_MIN = 0
    DIST_MAX = 50
    DEPTH_MIN = 0
    DEPTH_MAX = 20
    EXTENT = [DIST_MIN, DIST_MAX, DEPTH_MAX, DEPTH_MIN]

    VMIN = 0
    VMAX = 1000

    VS_CMAP = LinearSegmentedColormap.from_list(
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
    # MODELS (columns) AND ROBUSTNESS TESTS (rows)
    # ============================================================

    MODEL_ORDER = ["ai_21", "ai_20", proposed_id]   # trained with preprocessing and data augmentation

    MODEL_LABELS = {
        "ai_21": "Vantassel et al. (2022)",
        "ai_20": "Vantassel and Bhochhibhoya (2025)",
        proposed_id: "Proposed Model",
    }

    # column titles, with line breaks so they fit over a panel
    MODEL_TITLES = {
        "ai_21": "Vantassel et al.\n(2022)",
        "ai_20": "Vantassel and\nBhochhibhoya (2025)",
        proposed_id: "Proposed\nModel",
    }

    # Row order (top to bottom). The reference is placed last, as in the shots-vs-stacked figure.
    TEST_ORDER = [
        "horizontal_flip",
        "negate",
        "padding_15ms",
        "padding_30ms",
        "padding_0ms",
    ]

    TEST_LABELS = {
        "horizontal_flip": "Horizontal flip",
        "negate": "Negated waveform",
        "padding_15ms": "Padding 15 ms",
        "padding_30ms": "Padding 30 ms",
        "padding_0ms": "Padding 0 ms",
    }

    REFERENCE_TEST = "padding_0ms"


    # ============================================================
    # HELPERS
    # ============================================================

    def load_npz_dict(path):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Missing file:\n{path}")
        data = np.load(path, allow_pickle=True)
        return {k: data[k] for k in data.files}


    def get_str_list(arr):
        return [str(x) for x in np.asarray(arr).tolist()]


    def load_hvsr_profile(csv_path):
        csv_path = Path(csv_path)
        if not csv_path.is_file():
            raise FileNotFoundError(f"HVSR file not found:\n{csv_path}")

        df = pd.read_csv(csv_path)

        x_candidates = [
            "Distance_Along_Array_m",
            "Distance_m",
            "distance_m",
            "x_m",
            "x",
        ]
        z_candidates = [
            "mHVSR_Depth_m",
            "HVSR_Depth_m",
            "depth_m",
            "Depth_m",
            "depth",
        ]

        x_col = next((c for c in x_candidates if c in df.columns), None)
        z_col = next((c for c in z_candidates if c in df.columns), None)

        if x_col is None or z_col is None:
            raise ValueError(
                f"Could not find HVSR columns in {csv_path}\n"
                f"Columns are: {list(df.columns)}"
            )

        x = pd.to_numeric(df[x_col], errors="coerce").to_numpy()
        z = pd.to_numeric(df[z_col], errors="coerce").to_numpy()

        mask = np.isfinite(x) & np.isfinite(z)
        x = x[mask]
        z = z[mask]

        # Make HVSR distance compatible with the 0-50 m display.
        # If the file is still in 5-55 m coordinates, shift it to 0-50 m.
        if np.nanmin(x) >= 4.0 and np.nanmax(x) > 50.0:
            x = x - 5.0

        return x, z


    def load_array_hvsr(array_number):
        return load_hvsr_profile(HVSR_DIR / f"array_{array_number}_depth_profile.csv")


    def calculate_mape(reference, prediction):
        """MAPE (%) of a test prediction relative to the reference (padding 0 ms) prediction
        of the same model. Reference cells that are zero or nearly zero are excluded."""
        reference = np.asarray(reference, dtype=np.float64)
        prediction = np.asarray(prediction, dtype=np.float64)
        valid = np.isfinite(reference) & np.isfinite(prediction) & (np.abs(reference) > 1e-8)
        if not np.any(valid):
            return np.nan
        return float(np.mean(np.abs((prediction[valid] - reference[valid]) / reference[valid])) * 100.0)


    def calculate_ssim(reference, prediction):
        """SSIM relative to the reference prediction; Vs range 0-1000 m/s, so data_range = 1000."""
        return float(
            ssim(
                np.asarray(reference, dtype=np.float64),
                np.asarray(prediction, dtype=np.float64),
                data_range=float(VMAX - VMIN),
            )
        )


    # ============================================================
    # FONT: TIMES NEW ROMAN (same settings as the other figures)
    # ============================================================

    if TIMES_NEW_ROMAN_TTF and Path(TIMES_NEW_ROMAN_TTF).is_file():
        font_manager.fontManager.addfont(TIMES_NEW_ROMAN_TTF)

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [
                "Times New Roman",
                "Times",
                "Liberation Serif",      # same letter widths as Times New Roman
                "Nimbus Roman",
                "Nimbus Roman No9 L",
                "TeX Gyre Termes",
                "STIXGeneral",           # ships with matplotlib, Times-like
            ],
            "mathtext.fontset": "stix",
            "font.size": FONT_SIZE,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            # keep text as real text in the PDF (journals require embedded TrueType fonts)
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    used_font = font_manager.FontProperties(
        fname=font_manager.findfont(
            font_manager.FontProperties(family="serif")
        )
    ).get_name()

    print(f"Font used: {used_font}")
    if used_font != "Times New Roman":
        print(
            "Note: Times New Roman is not installed here; a Times look-alike is used. "
            "Set TIMES_NEW_ROMAN_TTF to a times.ttf file to use the real font."
        )


    # ============================================================
    # LOAD ROBUSTNESS PREDICTIONS
    # ============================================================

    rob = load_npz_dict(ROBUSTNESS_NPZ)
    rob_model_ids = get_str_list(rob["model_ids"])
    rob_test_names = get_str_list(rob["test_safe_names"])
    rob_predictions = rob["predictions"]   # (model, test, 20, 50)

    for model_id in MODEL_ORDER:
        if model_id not in rob_model_ids:
            raise ValueError(f"{model_id} not found in {ROBUSTNESS_NPZ}. Available: {rob_model_ids}")

    for test_name in TEST_ORDER:
        if test_name not in rob_test_names:
            raise ValueError(f"{test_name} not found in {ROBUSTNESS_NPZ}. Available: {rob_test_names}")

    hvsr_x4, hvsr_z4 = load_array_hvsr(4)


    # ============================================================
    # METRICS RELATIVE TO THE REFERENCE PREDICTION OF THE SAME MODEL
    # ============================================================

    reference_ti = rob_test_names.index(REFERENCE_TEST)

    metric_rows = []
    metrics = {}

    for model_id in MODEL_ORDER:
        mi = rob_model_ids.index(model_id)
        reference = rob_predictions[mi, reference_ti]
        for test_name in TEST_ORDER:
            if test_name == REFERENCE_TEST:
                continue
            prediction = rob_predictions[mi, rob_test_names.index(test_name)]
            mape_value = calculate_mape(reference, prediction)
            ssim_value = calculate_ssim(reference, prediction)
            metrics[(model_id, test_name)] = (mape_value, ssim_value)
            metric_rows.append(
                {
                    "model_id": model_id,
                    "model_label": MODEL_LABELS[model_id],
                    "test": TEST_LABELS[test_name],
                    "mape_vs_padding_0ms_percent": mape_value,
                    "ssim_vs_padding_0ms": ssim_value,
                }
            )

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(OUT_CSV, index=False)


    # ============================================================
    # CREATE FIGURE: tests (rows) x models (columns)
    # (all sizes in inches, converted to figure fractions)
    # ============================================================

    n_rows = len(TEST_ORDER)
    n_cols = len(MODEL_ORDER)

    panel_width = (FIG_WIDTH - LEFT_MARGIN - RIGHT_MARGIN - (n_cols - 1) * COLUMN_GAP) / n_cols
    panel_height = panel_width / PANEL_ASPECT
    grid_height = n_rows * panel_height + n_rows * METRIC_ROOM
    fig_height = TOP_MARGIN + grid_height + BOTTOM_MARGIN

    fig, axes = plt.subplots(
        nrows=n_rows,
        ncols=n_cols,
        figsize=(FIG_WIDTH, fig_height),
        sharex=True,
        sharey=True,
    )

    fig.subplots_adjust(
        left=LEFT_MARGIN / FIG_WIDTH,
        right=(FIG_WIDTH - RIGHT_MARGIN) / FIG_WIDTH,
        bottom=BOTTOM_MARGIN / fig_height,
        top=(BOTTOM_MARGIN + grid_height - METRIC_ROOM) / fig_height,
        wspace=COLUMN_GAP / panel_width,
        hspace=METRIC_ROOM / panel_height,
    )

    image = None
    panel_counter = 0

    for r, test_name in enumerate(TEST_ORDER):
        ti = rob_test_names.index(test_name)

        for c, model_id in enumerate(MODEL_ORDER):
            ax = axes[r, c]
            mi = rob_model_ids.index(model_id)

            image = ax.imshow(
                rob_predictions[mi, ti],
                cmap=VS_CMAP,
                vmin=VMIN,
                vmax=VMAX,
                extent=EXTENT,
                origin="upper",
                aspect="auto",
                interpolation="nearest",
            )

            ax.plot(
                hvsr_x4,
                hvsr_z4,
                color="red",
                linewidth=1.4,
                solid_capstyle="round",
            )

            ax.set_xlim(DIST_MIN, DIST_MAX)
            ax.set_ylim(DEPTH_MAX, DEPTH_MIN)
            ax.set_xticks([0, 25, 50])
            ax.set_yticks([0, 10, 20])

            ax.tick_params(
                axis="both",
                labelsize=FONT_SIZE,
                direction="out",
                length=3,
                pad=2,
            )

            # one line of metrics above each panel; the reference row says "Reference"
            if test_name == REFERENCE_TEST:
                metric_text = "Reference"
            else:
                mape_value, ssim_value = metrics[(model_id, test_name)]
                metric_text = f"MAPE = {mape_value:.2f}%,  SSIM = {ssim_value:.2f}"

            ax.set_title(
                metric_text,
                fontsize=METRIC_FONT_SIZE,
                pad=2.5,
            )

            # panel tag (a), (b), ... in the top-left corner
            if SHOW_PANEL_TAGS:
                tag = (
                    f"({string.ascii_lowercase[panel_counter]})"
                    if panel_counter < 26
                    else f"({panel_counter + 1})"
                )
                ax.text(
                    0.015,
                    0.95,
                    tag,
                    transform=ax.transAxes,
                    ha="left",
                    va="top",
                    fontsize=TAG_FONT_SIZE,
                    bbox=dict(
                        boxstyle="square,pad=0.12",
                        facecolor="white",
                        edgecolor="none",
                        alpha=0.85,
                    ),
                    zorder=20,
                )
            panel_counter += 1

            if c == 0:
                ax.set_ylabel(
                    f"{TEST_LABELS[test_name]}\nDepth (m)",
                    fontsize=ROW_LABEL_FONT_SIZE,
                    labelpad=3,
                    linespacing=1.1,
                )

            if r == n_rows - 1:
                ax.set_xlabel("Distance (m)", fontsize=LABEL_FONT_SIZE, labelpad=3)


    # ============================================================
    # MODEL NAMES ABOVE THE COLUMNS
    # ============================================================

    grid_top = axes[0, 0].get_position().y1

    for c, model_id in enumerate(MODEL_ORDER):
        box = axes[0, c].get_position()
        fig.text(
            0.5 * (box.x0 + box.x1),
            grid_top + (METRIC_ROOM + 0.02) / fig_height,
            MODEL_TITLES[model_id],
            ha="center",
            va="bottom",
            fontsize=FONT_SIZE + 1,
            linespacing=1.05,
        )


    # ============================================================
    # COLOUR BAR: full height of all rows
    # ============================================================

    grid_right = axes[0, -1].get_position().x1
    grid_bottom = axes[-1, -1].get_position().y0

    cax = fig.add_axes(
        [
            grid_right + 0.12 / FIG_WIDTH,
            grid_bottom,
            0.12 / FIG_WIDTH,
            grid_top - grid_bottom,
        ]
    )
    cbar = fig.colorbar(image, cax=cax)
    cbar.set_label("Shear Wave Velocity (m/s)", fontsize=LABEL_FONT_SIZE, labelpad=4)
    cbar.ax.tick_params(labelsize=FONT_SIZE, length=3)
    cbar.ax.invert_yaxis()
    cbar.outline.set_linewidth(0.8)


    # ============================================================
    # HVSR LEGEND: top right, level with the model names
    # ============================================================

    hvsr_legend = fig.legend(
        handles=[
            Line2D([0], [0], color="red", linewidth=1.4, label="HVSR\npseudo-depth"),
        ],
        loc="lower left",
        bbox_to_anchor=(grid_right + 0.05 / FIG_WIDTH, grid_top + (METRIC_ROOM + 0.02) / fig_height),
        fontsize=FONT_SIZE - 1,
        frameon=True,
        edgecolor="black",
        fancybox=False,
        framealpha=1.0,
        handlelength=1.3,
        handletextpad=0.5,
        borderpad=0.35,
        borderaxespad=0.0,
    )
    hvsr_legend.get_frame().set_linewidth(0.6)


    # ============================================================
    # SAVE (PNG for viewing, PDF vector for the paper)
    # ============================================================

    fig.savefig(
        OUT_FIG,
        dpi=PNG_DPI,
        bbox_inches="tight",
        pad_inches=0.03,
        bbox_extra_artists=[hvsr_legend, *fig.texts],   # keep legend and model names in the crop
    )

    fig.savefig(
        OUT_FIG.with_suffix(".pdf"),
        bbox_inches="tight",
        pad_inches=0.03,
        bbox_extra_artists=[hvsr_legend, *fig.texts],
    )

    plt.close("all")


    # ============================================================
    # AVERAGE MAPE AND SSIM (reference excluded)
    # ============================================================

    print("\nAverage robustness metrics relative to time-domain padding 0 ms")
    print("(0 ms reference excluded from the averages)\n")

    for model_id in MODEL_ORDER:
        rows = metrics_df.loc[metrics_df["model_id"] == model_id]
        print(
            f"{MODEL_LABELS[model_id]} ({model_id}): "
            f"average MAPE = {rows['mape_vs_padding_0ms_percent'].mean():.2f}% | "
            f"average SSIM = {rows['ssim_vs_padding_0ms'].mean():.2f}"
        )

    print(f"\nSaved figure to: {OUT_FIG}")
    print(f"Saved vector figure to: {OUT_FIG.with_suffix('.pdf')}")
    print(f"Saved metrics to: {OUT_CSV}")

    return {"metrics": metrics_df}


def figure_3_seven_arrays(common_root, proposed_id, hvsr_dir=None, run_dir=None):
    """Fig. 3: spatial consistency, seven arrays (Array 4 reference).
    Same code as cell 4 of the field-analysis notebook; the run's output folder
    (common_root) and the proposed model id are passed in instead of being typed in the cell."""
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    from skimage.metrics import structural_similarity as ssim


    # ============================================================
    # Figure: seven OCT arrays
    #
    # Columns = models trained with preprocessing and data augmentation
    # Rows    = Arrays 1-7 (stacked record of each array)
    # Above each panel: MAPE and SSIM of that array's prediction
    # relative to the SAME model's prediction at Array 4 (reference).
    # Each row shows the HVSR pseudo-depth of its own array.
    # ============================================================


    # ============================================================
    # COMMON OCT OUTPUT FOLDERS
    # ============================================================

    COMMON_ROOT = Path(common_root)

    SEVEN_ARRAYS_DIR = COMMON_ROOT / "seven_arrays" / "all_models"
    SEVEN_ARRAYS_NPZ = SEVEN_ARRAYS_DIR / "all6_seven_arrays_predictions.npz"

    OUT_DIR = COMMON_ROOT / "notebook_replots_oct_clean"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    OUT_FIG = OUT_DIR / "fig3_oct_seven_arrays_paper.png"   # a vector .pdf is saved next to it
    OUT_CSV = OUT_DIR / "fig3_oct_seven_arrays_metrics.csv"

    HVSR_DIR = Path(hvsr_dir)   # array_<n>_depth_profile.csv


    # ============================================================
    # FIGURE SETTINGS (same as the other paper figures)
    # ============================================================

    FIG_WIDTH = 7.0           # inches; journal double-column width (the height follows from the layout)
    PNG_DPI = 600

    # Font: Times New Roman. If it is not installed, the closest Times look-alike is used
    # (the script prints which one). To force the real font, set the path to times.ttf here.
    TIMES_NEW_ROMAN_TTF = ""
    FONT_SIZE = 10            # tick labels, column titles, legend
    ROW_LABEL_FONT_SIZE = 10  # array names on the left ("Array 1 / Depth (m)")
    LABEL_FONT_SIZE = 11      # "Distance (m)" and colour-bar label
    METRIC_FONT_SIZE = 9      # MAPE / SSIM line above each panel

    # Layout in inches
    LEFT_MARGIN = 0.62        # row labels ("Array 1 / Depth (m)") and depth tick labels
    RIGHT_MARGIN = 0.85       # colour bar and HVSR legend
    COLUMN_GAP = 0.22         # gap between the model columns
    METRIC_ROOM = 0.25        # one line of MAPE / SSIM above each panel (also the row gap)
    TOP_MARGIN = 0.38         # model names (two lines) above the first row
    BOTTOM_MARGIN = 0.48      # distance tick labels and "Distance (m)"
    PANEL_ASPECT = 2.5        # panel width / height = 50 m / 20 m, i.e. true scale


    # ============================================================
    # DISTANCE / DEPTH DISPLAY
    # ============================================================

    # Prediction image has 50 horizontal cells, shown as 0 to 50 m (instead of 5 to 55 m).
    DIST_MIN = 0
    DIST_MAX = 50
    DEPTH_MIN = 0
    DEPTH_MAX = 20
    EXTENT = [DIST_MIN, DIST_MAX, DEPTH_MAX, DEPTH_MIN]

    VMIN = 0
    VMAX = 1000

    VS_CMAP = LinearSegmentedColormap.from_list(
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
    # MODELS (columns) AND ARRAYS (rows)
    # ============================================================

    MODEL_ORDER = ["ai_21", "ai_20", proposed_id]   # trained with preprocessing and data augmentation

    MODEL_LABELS = {
        "ai_21": "Vantassel et al. (2022)",
        "ai_20": "Vantassel and Bhochhibhoya (2025)",
        proposed_id: "Proposed Model",
    }

    # column titles, with line breaks so they fit over a panel
    MODEL_TITLES = {
        "ai_21": "Vantassel et al.\n(2022)",
        "ai_20": "Vantassel and\nBhochhibhoya (2025)",
        proposed_id: "Proposed\nModel",
    }

    ARRAY_NUMBERS = [1, 2, 3, 4, 5, 6, 7]   # rows, top to bottom (array n is index n-1 in the file)
    REFERENCE_ARRAY = 4

    # SSIM data range:
    #   "fixed"    = 0-1000 m/s, the same as the robustness and shots-vs-stacked figures
    #   "per_pair" = min-max of the two images being compared (the previous version of this figure)
    SSIM_DATA_RANGE_MODE = "fixed"


    # ============================================================
    # HELPERS
    # ============================================================

    def load_npz_dict(path):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Missing file:\n{path}")
        data = np.load(path, allow_pickle=True)
        return {k: data[k] for k in data.files}


    def get_str_list(arr):
        return [str(x) for x in np.asarray(arr).tolist()]


    def load_hvsr_profile(csv_path):
        csv_path = Path(csv_path)
        if not csv_path.is_file():
            raise FileNotFoundError(f"HVSR file not found:\n{csv_path}")

        df = pd.read_csv(csv_path)

        x_candidates = [
            "Distance_Along_Array_m",
            "Distance_m",
            "distance_m",
            "x_m",
            "x",
        ]
        z_candidates = [
            "mHVSR_Depth_m",
            "HVSR_Depth_m",
            "depth_m",
            "Depth_m",
            "depth",
        ]

        x_col = next((c for c in x_candidates if c in df.columns), None)
        z_col = next((c for c in z_candidates if c in df.columns), None)

        if x_col is None or z_col is None:
            raise ValueError(
                f"Could not find HVSR columns in {csv_path}\n"
                f"Columns are: {list(df.columns)}"
            )

        x = pd.to_numeric(df[x_col], errors="coerce").to_numpy()
        z = pd.to_numeric(df[z_col], errors="coerce").to_numpy()

        mask = np.isfinite(x) & np.isfinite(z)
        x = x[mask]
        z = z[mask]

        # Make HVSR distance compatible with the 0-50 m display.
        # If the file is still in 5-55 m coordinates, shift it to 0-50 m.
        if np.nanmin(x) >= 4.0 and np.nanmax(x) > 50.0:
            x = x - 5.0

        return x, z


    def load_array_hvsr(array_number):
        return load_hvsr_profile(HVSR_DIR / f"array_{array_number}_depth_profile.csv")


    def calculate_mape(reference, prediction):
        """MAPE (%) of an array's prediction relative to the Array 4 prediction of the same model.
        Reference cells that are zero or nearly zero are excluded."""
        reference = np.asarray(reference, dtype=np.float64)
        prediction = np.asarray(prediction, dtype=np.float64)
        valid = np.isfinite(reference) & np.isfinite(prediction) & (np.abs(reference) > 1e-8)
        if not np.any(valid):
            return np.nan
        return float(np.mean(np.abs((prediction[valid] - reference[valid]) / reference[valid])) * 100.0)


    def calculate_ssim(reference, prediction):
        """SSIM relative to the Array 4 prediction (see SSIM_DATA_RANGE_MODE)."""
        reference = np.asarray(reference, dtype=np.float64)
        prediction = np.asarray(prediction, dtype=np.float64)

        if SSIM_DATA_RANGE_MODE == "fixed":
            data_range = float(VMAX - VMIN)
        else:
            data_range = float(
                max(np.nanmax(reference), np.nanmax(prediction))
                - min(np.nanmin(reference), np.nanmin(prediction))
            )
            if data_range == 0:
                return 1.0 if np.allclose(reference, prediction, equal_nan=True) else 0.0

        return float(ssim(reference, prediction, data_range=data_range))


    # ============================================================
    # FONT: TIMES NEW ROMAN (same settings as the other figures)
    # ============================================================

    if TIMES_NEW_ROMAN_TTF and Path(TIMES_NEW_ROMAN_TTF).is_file():
        font_manager.fontManager.addfont(TIMES_NEW_ROMAN_TTF)

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [
                "Times New Roman",
                "Times",
                "Liberation Serif",      # same letter widths as Times New Roman
                "Nimbus Roman",
                "Nimbus Roman No9 L",
                "TeX Gyre Termes",
                "STIXGeneral",           # ships with matplotlib, Times-like
            ],
            "mathtext.fontset": "stix",
            "font.size": FONT_SIZE,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            # keep text as real text in the PDF (journals require embedded TrueType fonts)
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    used_font = font_manager.FontProperties(
        fname=font_manager.findfont(
            font_manager.FontProperties(family="serif")
        )
    ).get_name()

    print(f"Font used: {used_font}")
    if used_font != "Times New Roman":
        print(
            "Note: Times New Roman is not installed here; a Times look-alike is used. "
            "Set TIMES_NEW_ROMAN_TTF to a times.ttf file to use the real font."
        )


    # ============================================================
    # LOAD SEVEN-ARRAY PREDICTIONS
    # ============================================================

    seven = load_npz_dict(SEVEN_ARRAYS_NPZ)
    seven_model_ids = get_str_list(seven["model_ids"])
    seven_predictions = seven["predictions"]   # (model, array, 20, 50)

    if seven_predictions.shape[1] < max(ARRAY_NUMBERS):
        raise ValueError(
            f"File has {seven_predictions.shape[1]} arrays; need {max(ARRAY_NUMBERS)}."
        )

    for model_id in MODEL_ORDER:
        if model_id not in seven_model_ids:
            raise ValueError(f"{model_id} not found in {SEVEN_ARRAYS_NPZ}. Available: {seven_model_ids}")

    # HVSR pseudo-depth of each array (a missing file only skips the red line of that row)
    hvsr_by_array = {}
    for array_number in ARRAY_NUMBERS:
        try:
            hvsr_by_array[array_number] = load_array_hvsr(array_number)
        except FileNotFoundError as exc:
            print(f"Note: {exc}\n      -> no HVSR line for Array {array_number}.")
            hvsr_by_array[array_number] = (None, None)


    # ============================================================
    # METRICS RELATIVE TO ARRAY 4 OF THE SAME MODEL
    # ============================================================

    metric_rows = []
    metrics = {}

    for model_id in MODEL_ORDER:
        mi = seven_model_ids.index(model_id)
        reference = seven_predictions[mi, REFERENCE_ARRAY - 1]
        for array_number in ARRAY_NUMBERS:
            if array_number == REFERENCE_ARRAY:
                continue
            prediction = seven_predictions[mi, array_number - 1]
            mape_value = calculate_mape(reference, prediction)
            ssim_value = calculate_ssim(reference, prediction)
            metrics[(model_id, array_number)] = (mape_value, ssim_value)
            metric_rows.append(
                {
                    "model_id": model_id,
                    "model_label": MODEL_LABELS[model_id],
                    "array": f"Array {array_number}",
                    "mape_vs_array4_percent": mape_value,
                    "ssim_vs_array4": ssim_value,
                    "ssim_data_range_mode": SSIM_DATA_RANGE_MODE,
                }
            )

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(OUT_CSV, index=False)


    # ============================================================
    # CREATE FIGURE: arrays (rows) x models (columns)
    # (all sizes in inches, converted to figure fractions)
    # ============================================================

    n_rows = len(ARRAY_NUMBERS)
    n_cols = len(MODEL_ORDER)

    panel_width = (FIG_WIDTH - LEFT_MARGIN - RIGHT_MARGIN - (n_cols - 1) * COLUMN_GAP) / n_cols
    panel_height = panel_width / PANEL_ASPECT
    grid_height = n_rows * panel_height + n_rows * METRIC_ROOM
    fig_height = TOP_MARGIN + grid_height + BOTTOM_MARGIN

    fig, axes = plt.subplots(
        nrows=n_rows,
        ncols=n_cols,
        figsize=(FIG_WIDTH, fig_height),
        sharex=True,
        sharey=True,
    )

    fig.subplots_adjust(
        left=LEFT_MARGIN / FIG_WIDTH,
        right=(FIG_WIDTH - RIGHT_MARGIN) / FIG_WIDTH,
        bottom=BOTTOM_MARGIN / fig_height,
        top=(BOTTOM_MARGIN + grid_height - METRIC_ROOM) / fig_height,
        wspace=COLUMN_GAP / panel_width,
        hspace=METRIC_ROOM / panel_height,
    )

    image = None

    for r, array_number in enumerate(ARRAY_NUMBERS):
        hx, hz = hvsr_by_array[array_number]

        for c, model_id in enumerate(MODEL_ORDER):
            ax = axes[r, c]
            mi = seven_model_ids.index(model_id)

            image = ax.imshow(
                seven_predictions[mi, array_number - 1],
                cmap=VS_CMAP,
                vmin=VMIN,
                vmax=VMAX,
                extent=EXTENT,
                origin="upper",
                aspect="auto",
                interpolation="nearest",
            )

            if hx is not None:
                ax.plot(
                    hx,
                    hz,
                    color="red",
                    linewidth=1.4,
                    solid_capstyle="round",
                )

            ax.set_xlim(DIST_MIN, DIST_MAX)
            ax.set_ylim(DEPTH_MAX, DEPTH_MIN)
            ax.set_xticks([0, 25, 50])
            ax.set_yticks([0, 10, 20])

            ax.tick_params(
                axis="both",
                labelsize=FONT_SIZE,
                direction="out",
                length=3,
                pad=2,
            )

            # one line of metrics above each panel; Array 4 is the reference
            if array_number == REFERENCE_ARRAY:
                metric_text = "Reference"
            else:
                mape_value, ssim_value = metrics[(model_id, array_number)]
                metric_text = f"MAPE = {mape_value:.2f}%,  SSIM = {ssim_value:.2f}"

            ax.set_title(
                metric_text,
                fontsize=METRIC_FONT_SIZE,
                pad=2.5,
            )

            if c == 0:
                ax.set_ylabel(
                    f"Array {array_number}\nDepth (m)",
                    fontsize=ROW_LABEL_FONT_SIZE,
                    labelpad=3,
                    linespacing=1.1,
                )

            if r == n_rows - 1:
                ax.set_xlabel("Distance (m)", fontsize=LABEL_FONT_SIZE, labelpad=3)


    # ============================================================
    # MODEL NAMES ABOVE THE COLUMNS
    # ============================================================

    grid_top = axes[0, 0].get_position().y1

    for c, model_id in enumerate(MODEL_ORDER):
        box = axes[0, c].get_position()
        fig.text(
            0.5 * (box.x0 + box.x1),
            grid_top + (METRIC_ROOM + 0.02) / fig_height,
            MODEL_TITLES[model_id],
            ha="center",
            va="bottom",
            fontsize=FONT_SIZE + 1,
            linespacing=1.05,
        )


    # ============================================================
    # COLOUR BAR: full height of all rows
    # ============================================================

    grid_right = axes[0, -1].get_position().x1
    grid_bottom = axes[-1, -1].get_position().y0

    cax = fig.add_axes(
        [
            grid_right + 0.12 / FIG_WIDTH,
            grid_bottom,
            0.12 / FIG_WIDTH,
            grid_top - grid_bottom,
        ]
    )
    cbar = fig.colorbar(image, cax=cax)
    cbar.set_label("Shear Wave Velocity (m/s)", fontsize=LABEL_FONT_SIZE, labelpad=4)
    cbar.ax.tick_params(labelsize=FONT_SIZE, length=3)
    cbar.ax.invert_yaxis()
    cbar.outline.set_linewidth(0.8)


    # ============================================================
    # HVSR LEGEND: top right, level with the model names
    # ============================================================

    hvsr_legend = fig.legend(
        handles=[
            Line2D([0], [0], color="red", linewidth=1.4, label="HVSR\npseudo-depth"),
        ],
        loc="lower left",
        bbox_to_anchor=(grid_right + 0.05 / FIG_WIDTH, grid_top + (METRIC_ROOM + 0.02) / fig_height),
        fontsize=FONT_SIZE - 1,
        frameon=True,
        edgecolor="black",
        fancybox=False,
        framealpha=1.0,
        handlelength=1.3,
        handletextpad=0.5,
        borderpad=0.35,
        borderaxespad=0.0,
    )
    hvsr_legend.get_frame().set_linewidth(0.6)


    # ============================================================
    # SAVE (PNG for viewing, PDF vector for the paper)
    # ============================================================

    fig.savefig(
        OUT_FIG,
        dpi=PNG_DPI,
        bbox_inches="tight",
        pad_inches=0.03,
        bbox_extra_artists=[hvsr_legend, *fig.texts],   # keep legend and model names in the crop
    )

    fig.savefig(
        OUT_FIG.with_suffix(".pdf"),
        bbox_inches="tight",
        pad_inches=0.03,
        bbox_extra_artists=[hvsr_legend, *fig.texts],
    )

    plt.close("all")


    # ============================================================
    # AVERAGE MAPE AND SSIM (Array 4 excluded)
    # ============================================================

    print("\nAverage metrics relative to Array 4")
    print(f"(Array 4 excluded from the averages; SSIM data range: {SSIM_DATA_RANGE_MODE})\n")

    for model_id in MODEL_ORDER:
        rows = metrics_df.loc[metrics_df["model_id"] == model_id]
        print(
            f"{MODEL_LABELS[model_id]} ({model_id}): "
            f"average MAPE = {rows['mape_vs_array4_percent'].mean():.2f}% | "
            f"average SSIM = {rows['ssim_vs_array4'].mean():.2f}"
        )

    print(f"\nSaved figure to: {OUT_FIG}")
    print(f"Saved vector figure to: {OUT_FIG.with_suffix('.pdf')}")
    print(f"Saved metrics to: {OUT_CSV}")

    return {"metrics": metrics_df}


def figure_4_shots_vs_stacked(common_root, proposed_id, hvsr_dir=None, run_dir=None):
    """Fig. 4: shot-to-shot consistency (five shots vs stacked).
    Same code as cell 5 of the field-analysis notebook; the run's output folder
    (common_root) and the proposed model id are passed in instead of being typed in the cell."""
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    from skimage.metrics import structural_similarity as ssim


    # ============================================================
    # Figure: OCT Array 4, five individual shots vs stacked record
    #
    # Columns = models trained with preprocessing and data augmentation
    # Rows    = Shot 1-5, then the stacked record (reference)
    # Above each shot panel: MAPE and SSIM of that shot's prediction
    # relative to the SAME model's prediction from the stacked record.
    # ============================================================


    # ============================================================
    # COMMON OCT OUTPUT FOLDERS
    # ============================================================

    COMMON_ROOT = Path(common_root)

    SHOTS_DIR = COMMON_ROOT / "five_shots_vs_stacked" / "all_models"
    SHOTS_NPZ = SHOTS_DIR / "all6_five_shots_plus_stacked_predictions.npz"

    OUT_DIR = COMMON_ROOT / "notebook_replots_oct_clean"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    OUT_FIG = OUT_DIR / "fig4_oct_array4_shots_vs_stacked_paper.png"   # a vector .pdf is saved next to it
    OUT_CSV = OUT_DIR / "fig4_oct_array4_shots_vs_stacked_metrics.csv"

    HVSR_DIR = Path(hvsr_dir)   # array_<n>_depth_profile.csv


    # ============================================================
    # FIGURE SETTINGS (same as the other paper figures)
    # ============================================================

    FIG_WIDTH = 7.0           # inches; journal double-column width (the height follows from the layout)
    PNG_DPI = 600

    # Font: Times New Roman. If it is not installed, the closest Times look-alike is used
    # (the script prints which one). To force the real font, set the path to times.ttf here.
    TIMES_NEW_ROMAN_TTF = ""
    FONT_SIZE = 10            # tick labels, row labels, column titles, legend
    LABEL_FONT_SIZE = 11      # "Distance (m)" and colour-bar label
    METRIC_FONT_SIZE = 9      # MAPE / SSIM line above each panel

    # Layout in inches
    LEFT_MARGIN = 0.62        # row labels ("Shot 1 / Depth (m)") and depth tick labels
    RIGHT_MARGIN = 0.85       # colour bar and HVSR legend
    COLUMN_GAP = 0.22         # gap between the model columns
    METRIC_ROOM = 0.25        # one line of MAPE / SSIM above each panel (also the row gap)
    TOP_MARGIN = 0.38         # model names (two lines) above the first row
    BOTTOM_MARGIN = 0.48      # distance tick labels and "Distance (m)"
    PANEL_ASPECT = 2.5        # panel width / height = 50 m / 20 m, i.e. true scale


    # ============================================================
    # DISTANCE / DEPTH DISPLAY
    # ============================================================

    # Prediction image has 50 horizontal cells, shown as 0 to 50 m (instead of 5 to 55 m).
    DIST_MIN = 0
    DIST_MAX = 50
    DEPTH_MIN = 0
    DEPTH_MAX = 20
    EXTENT = [DIST_MIN, DIST_MAX, DEPTH_MAX, DEPTH_MIN]

    VMIN = 0
    VMAX = 1000

    VS_CMAP = LinearSegmentedColormap.from_list(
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
    # MODELS (columns) AND RECORDS (rows)
    # ============================================================

    MODEL_ORDER = ["ai_21", "ai_20", proposed_id]   # trained with preprocessing and data augmentation

    MODEL_LABELS = {
        "ai_21": "Vantassel et al. (2022)",
        "ai_20": "Vantassel and Bhochhibhoya (2025)",
        proposed_id: "Proposed Model",
    }

    # column titles, with line breaks so they fit over a panel
    MODEL_TITLES = {
        "ai_21": "Vantassel et al.\n(2022)",
        "ai_20": "Vantassel and\nBhochhibhoya (2025)",
        proposed_id: "Proposed\nModel",
    }

    RECORD_LABELS = ["Shot 1", "Shot 2", "Shot 3", "Shot 4", "Shot 5", "Stacked"]
    STACKED_INDEX = 5


    # ============================================================
    # HELPERS
    # ============================================================

    def load_npz_dict(path):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Missing file:\n{path}")
        data = np.load(path, allow_pickle=True)
        return {k: data[k] for k in data.files}


    def get_str_list(arr):
        return [str(x) for x in np.asarray(arr).tolist()]


    def load_hvsr_profile(csv_path):
        csv_path = Path(csv_path)
        if not csv_path.is_file():
            raise FileNotFoundError(f"HVSR file not found:\n{csv_path}")

        df = pd.read_csv(csv_path)

        x_candidates = [
            "Distance_Along_Array_m",
            "Distance_m",
            "distance_m",
            "x_m",
            "x",
        ]
        z_candidates = [
            "mHVSR_Depth_m",
            "HVSR_Depth_m",
            "depth_m",
            "Depth_m",
            "depth",
        ]

        x_col = next((c for c in x_candidates if c in df.columns), None)
        z_col = next((c for c in z_candidates if c in df.columns), None)

        if x_col is None or z_col is None:
            raise ValueError(
                f"Could not find HVSR columns in {csv_path}\n"
                f"Columns are: {list(df.columns)}"
            )

        x = pd.to_numeric(df[x_col], errors="coerce").to_numpy()
        z = pd.to_numeric(df[z_col], errors="coerce").to_numpy()

        mask = np.isfinite(x) & np.isfinite(z)
        x = x[mask]
        z = z[mask]

        # Make HVSR distance compatible with the 0-50 m display.
        # If the file is still in 5-55 m coordinates, shift it to 0-50 m.
        if np.nanmin(x) >= 4.0 and np.nanmax(x) > 50.0:
            x = x - 5.0

        return x, z


    def load_array_hvsr(array_number):
        return load_hvsr_profile(HVSR_DIR / f"array_{array_number}_depth_profile.csv")


    def calculate_mape(reference, prediction):
        """MAPE (%) of a shot prediction relative to the stacked prediction of the same model.
        Reference cells that are zero or nearly zero are excluded."""
        reference = np.asarray(reference, dtype=np.float64)
        prediction = np.asarray(prediction, dtype=np.float64)
        valid = np.isfinite(reference) & np.isfinite(prediction) & (np.abs(reference) > 1e-8)
        if not np.any(valid):
            return np.nan
        return float(np.mean(np.abs((prediction[valid] - reference[valid]) / reference[valid])) * 100.0)


    def calculate_ssim(reference, prediction):
        """SSIM relative to the stacked prediction; Vs range 0-1000 m/s, so data_range = 1000."""
        return float(
            ssim(
                np.asarray(reference, dtype=np.float64),
                np.asarray(prediction, dtype=np.float64),
                data_range=float(VMAX - VMIN),
            )
        )


    # ============================================================
    # FONT: TIMES NEW ROMAN (same settings as the other figures)
    # ============================================================

    if TIMES_NEW_ROMAN_TTF and Path(TIMES_NEW_ROMAN_TTF).is_file():
        font_manager.fontManager.addfont(TIMES_NEW_ROMAN_TTF)

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [
                "Times New Roman",
                "Times",
                "Liberation Serif",      # same letter widths as Times New Roman
                "Nimbus Roman",
                "Nimbus Roman No9 L",
                "TeX Gyre Termes",
                "STIXGeneral",           # ships with matplotlib, Times-like
            ],
            "mathtext.fontset": "stix",
            "font.size": FONT_SIZE,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            # keep text as real text in the PDF (journals require embedded TrueType fonts)
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    used_font = font_manager.FontProperties(
        fname=font_manager.findfont(
            font_manager.FontProperties(family="serif")
        )
    ).get_name()

    print(f"Font used: {used_font}")
    if used_font != "Times New Roman":
        print(
            "Note: Times New Roman is not installed here; a Times look-alike is used. "
            "Set TIMES_NEW_ROMAN_TTF to a times.ttf file to use the real font."
        )


    # ============================================================
    # LOAD FIVE SHOTS + STACKED PREDICTIONS
    # ============================================================

    shots = load_npz_dict(SHOTS_NPZ)
    shots_model_ids = get_str_list(shots["model_ids"])
    shots_predictions = shots["predictions"]   # (model, 6, 20, 50): Shot 1-5, Stacked

    if shots_predictions.shape[1] != len(RECORD_LABELS):
        raise ValueError(
            f"Expected {len(RECORD_LABELS)} records (5 shots + stacked), got {shots_predictions.shape[1]}"
        )

    for model_id in MODEL_ORDER:
        if model_id not in shots_model_ids:
            raise ValueError(f"{model_id} not found in {SHOTS_NPZ}. Available: {shots_model_ids}")

    hvsr_x4, hvsr_z4 = load_array_hvsr(4)


    # ============================================================
    # METRICS RELATIVE TO THE STACKED PREDICTION OF THE SAME MODEL
    # ============================================================

    metric_rows = []
    metrics = {}

    for model_id in MODEL_ORDER:
        mi = shots_model_ids.index(model_id)
        reference = shots_predictions[mi, STACKED_INDEX]
        for k in range(len(RECORD_LABELS)):
            if k == STACKED_INDEX:
                continue
            mape_value = calculate_mape(reference, shots_predictions[mi, k])
            ssim_value = calculate_ssim(reference, shots_predictions[mi, k])
            metrics[(model_id, k)] = (mape_value, ssim_value)
            metric_rows.append(
                {
                    "model_id": model_id,
                    "model_label": MODEL_LABELS[model_id],
                    "shot": RECORD_LABELS[k],
                    "mape_vs_stacked_percent": mape_value,
                    "ssim_vs_stacked": ssim_value,
                }
            )

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(OUT_CSV, index=False)


    # ============================================================
    # CREATE FIGURE: 6 rows (records) x 3 columns (models)
    # (all sizes in inches, converted to figure fractions)
    # ============================================================

    n_rows = len(RECORD_LABELS)
    n_cols = len(MODEL_ORDER)

    panel_width = (FIG_WIDTH - LEFT_MARGIN - RIGHT_MARGIN - (n_cols - 1) * COLUMN_GAP) / n_cols
    panel_height = panel_width / PANEL_ASPECT
    grid_height = n_rows * panel_height + n_rows * METRIC_ROOM
    fig_height = TOP_MARGIN + grid_height + BOTTOM_MARGIN

    fig, axes = plt.subplots(
        nrows=n_rows,
        ncols=n_cols,
        figsize=(FIG_WIDTH, fig_height),
        sharex=True,
        sharey=True,
    )

    fig.subplots_adjust(
        left=LEFT_MARGIN / FIG_WIDTH,
        right=(FIG_WIDTH - RIGHT_MARGIN) / FIG_WIDTH,
        bottom=BOTTOM_MARGIN / fig_height,
        top=(BOTTOM_MARGIN + grid_height - METRIC_ROOM) / fig_height,
        wspace=COLUMN_GAP / panel_width,
        hspace=METRIC_ROOM / panel_height,
    )

    image = None

    for k, record_label in enumerate(RECORD_LABELS):
        for c, model_id in enumerate(MODEL_ORDER):
            ax = axes[k, c]
            mi = shots_model_ids.index(model_id)

            image = ax.imshow(
                shots_predictions[mi, k],
                cmap=VS_CMAP,
                vmin=VMIN,
                vmax=VMAX,
                extent=EXTENT,
                origin="upper",
                aspect="auto",
                interpolation="nearest",
            )

            ax.plot(
                hvsr_x4,
                hvsr_z4,
                color="red",
                linewidth=1.4,
                solid_capstyle="round",
            )

            ax.set_xlim(DIST_MIN, DIST_MAX)
            ax.set_ylim(DEPTH_MAX, DEPTH_MIN)
            ax.set_xticks([0, 25, 50])
            ax.set_yticks([0, 10, 20])

            ax.tick_params(
                axis="both",
                labelsize=FONT_SIZE,
                direction="out",
                length=3,
                pad=2,
            )

            # one line of metrics above each shot panel; the stacked row is the reference
            if k == STACKED_INDEX:
                metric_text = "Reference"
            else:
                mape_value, ssim_value = metrics[(model_id, k)]
                metric_text = f"MAPE = {mape_value:.2f}%,  SSIM = {ssim_value:.2f}"

            ax.set_title(
                metric_text,
                fontsize=METRIC_FONT_SIZE,
                pad=2.5,
            )

            if c == 0:
                ax.set_ylabel(
                    f"{record_label}\nDepth (m)",
                    fontsize=FONT_SIZE,
                    labelpad=3,
                    linespacing=1.1,
                )

            if k == n_rows - 1:
                ax.set_xlabel("Distance (m)", fontsize=LABEL_FONT_SIZE, labelpad=3)


    # ============================================================
    # MODEL NAMES ABOVE THE COLUMNS
    # ============================================================

    grid_top = axes[0, 0].get_position().y1

    for c, model_id in enumerate(MODEL_ORDER):
        box = axes[0, c].get_position()
        fig.text(
            0.5 * (box.x0 + box.x1),
            grid_top + (METRIC_ROOM + 0.02) / fig_height,
            MODEL_TITLES[model_id],
            ha="center",
            va="bottom",
            fontsize=FONT_SIZE + 1,
            linespacing=1.05,
        )


    # ============================================================
    # COLOUR BAR: full height of all rows
    # ============================================================

    grid_right = axes[0, -1].get_position().x1
    grid_bottom = axes[-1, -1].get_position().y0

    cax = fig.add_axes(
        [
            grid_right + 0.12 / FIG_WIDTH,
            grid_bottom,
            0.12 / FIG_WIDTH,
            grid_top - grid_bottom,
        ]
    )
    cbar = fig.colorbar(image, cax=cax)
    cbar.set_label("Shear Wave Velocity (m/s)", fontsize=LABEL_FONT_SIZE, labelpad=4)
    cbar.ax.tick_params(labelsize=FONT_SIZE, length=3)
    cbar.ax.invert_yaxis()
    cbar.outline.set_linewidth(0.8)


    # ============================================================
    # HVSR LEGEND: top right, level with the model names
    # ============================================================

    hvsr_legend = fig.legend(
        handles=[
            Line2D([0], [0], color="red", linewidth=1.4, label="HVSR\npseudo-depth"),
        ],
        loc="lower left",
        bbox_to_anchor=(grid_right + 0.05 / FIG_WIDTH, grid_top + (METRIC_ROOM + 0.02) / fig_height),
        fontsize=FONT_SIZE - 1,
        frameon=True,
        edgecolor="black",
        fancybox=False,
        framealpha=1.0,
        handlelength=1.3,
        handletextpad=0.5,
        borderpad=0.35,
        borderaxespad=0.0,
    )
    hvsr_legend.get_frame().set_linewidth(0.6)


    # ============================================================
    # SAVE (PNG for viewing, PDF vector for the paper)
    # ============================================================

    fig.savefig(
        OUT_FIG,
        dpi=PNG_DPI,
        bbox_inches="tight",
        pad_inches=0.03,
        bbox_extra_artists=[hvsr_legend, *fig.texts],   # keep legend and model names in the crop
    )

    fig.savefig(
        OUT_FIG.with_suffix(".pdf"),
        bbox_inches="tight",
        pad_inches=0.03,
        bbox_extra_artists=[hvsr_legend, *fig.texts],
    )

    plt.close("all")


    # ============================================================
    # AVERAGE MAPE AND SSIM OF SHOTS 1-5 (stacked reference excluded)
    # ============================================================

    print("\nAverage individual-shot metrics relative to the stacked prediction")
    print("(stacked reference excluded from the averages)\n")

    for model_id in MODEL_ORDER:
        rows = metrics_df.loc[metrics_df["model_id"] == model_id]
        print(
            f"{MODEL_LABELS[model_id]} ({model_id}): "
            f"average MAPE = {rows['mape_vs_stacked_percent'].mean():.2f}% | "
            f"average SSIM = {rows['ssim_vs_stacked'].mean():.2f}"
        )

    print(f"\nSaved figure to: {OUT_FIG}")
    print(f"Saved vector figure to: {OUT_FIG.with_suffix('.pdf')}")
    print(f"Saved metrics to: {OUT_CSV}")

    return {"metrics": metrics_df}


def figure_p3d_mhvsr_depth_to_rock(common_root, proposed_id, hvsr_dir=None, run_dir=None):
    """P-3D depth to rock vs mHVSR (one figure per model).
    Same code as cell 6 of the field-analysis notebook; the run's output folder
    (common_root) and the proposed model id are passed in instead of being typed in the cell."""
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgba
    from matplotlib.patches import Patch
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection


    # ============================================================
    # Figure: pseudo-3D (P-3D) Vs models of the OCT site + mHVSR
    #
    # One 3D figure per model. Method follows Nakai et al. (2026):
    #   1. The seven 2D predictions are placed 5 m apart
    #      (Array 1 at 0 m, Array 7 at 30 m across the site).
    #   2. Vs is linearly interpolated between neighbouring arrays
    #      to a 1 m spacing -> P-3D volume (31 x 20 x 50 cells).
    #   3. Soil / rock threshold: Vs = 550 m/s. In every vertical column,
    #      depth to rock = top of the first cell (from the surface)
    #      with Vs >= 550 m/s.
    #   4. The mHVSR depth to rock (array_<n>_depth_profile.csv) is put on
    #      the same grid (linear interpolation between arrays), and the
    #      mean absolute difference (MAD) between the two is calculated.
    #
    # The figure shows the rock part of the P-3D model (soil removed),
    # coloured by Vs, with the mHVSR depth to rock as a red surface.
    # Where the red surface is visible, mHVSR rock is shallower than the
    # model's rock; where green/blue rock shows, mHVSR rock is deeper
    # (the surface is hidden inside the rock there).
    # ============================================================


    # ============================================================
    # COMMON OCT OUTPUT FOLDERS (same as the seven-array figure)
    # ============================================================

    COMMON_ROOT = Path(common_root)

    SEVEN_ARRAYS_DIR = COMMON_ROOT / "seven_arrays" / "all_models"
    SEVEN_ARRAYS_NPZ = SEVEN_ARRAYS_DIR / "all6_seven_arrays_predictions.npz"

    HVSR_DIR = Path(hvsr_dir)   # array_<n>_depth_profile.csv

    OUT_DIR = COMMON_ROOT / "notebook_replots_oct_clean"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    OUT_FIG_STEM = "fig_oct_p3d_mhvsr"   # -> fig_oct_p3d_mhvsr_<model>.png and .pdf
    OUT_CSV = OUT_DIR / "fig_oct_p3d_mhvsr_depth_to_rock_mad.csv"
    OUT_NPZ = OUT_DIR / "fig_oct_p3d_mhvsr_depth_to_rock_grids.npz"


    # ============================================================
    # FIGURE SETTINGS (same fonts as the other paper figures)
    # ============================================================

    FIG_WIDTH = 7.0           # inches; journal double-column width
    FIG_HEIGHT = 4.3
    PNG_DPI = 600

    TIMES_NEW_ROMAN_TTF = ""  # path to times.ttf to force the real font (optional)
    FONT_SIZE = 10            # tick labels, legend
    LABEL_FONT_SIZE = 11      # axis labels and colour-bar label
    TITLE_FONT_SIZE = 11      # model name and MAD line above the plot

    # 3D view (degrees). Same look as Nakai et al. (2026), Figs. 4-6.
    VIEW_ELEV = 24
    VIEW_AZIM = -32
    VERTICAL_EXAGGERATION = 1.0   # 1.0 = true scale (50 m x 30 m x 20 m)


    # ============================================================
    # GEOMETRY, THRESHOLD, COLOURS
    # ============================================================

    DIST_MIN, DIST_MAX = 0, 50      # distance along each array (m), same as the 2D figures
    DEPTH_MIN, DEPTH_MAX = 0, 20

    ARRAY_NUMBERS = [1, 2, 3, 4, 5, 6, 7]
    ARRAY_SPACING = 5.0             # m between neighbouring arrays
    GRID_STEP_ACROSS = 1.0          # interpolation step between arrays (m), as in Nakai et al.

    ROCK_VS = 350.0                 # soil / rock threshold (m/s), as in Nakai et al.

    # How the model's depth to rock is read from each column:
    #   "cell_top"     = top of the first cell with Vs >= ROCK_VS (matches the rock blocks in the figure)
    #   "interpolated" = depth where Vs crosses ROCK_VS, linear between cell centres (sub-metre)
    DEPTH_PICK = "cell_top"

    VMIN = 0
    VMAX = 1000

    VS_CMAP = LinearSegmentedColormap.from_list(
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

    HVSR_COLOR = "red"            # same colour as the HVSR line in the 2D figures
    HVSR_ALPHA = 0.65             # transparency of the mHVSR surface (0 = invisible, 1 = solid)

    # Transparency of the rock (0 = invisible, 1 = solid).
    # Below 1, you can see into the rock, and the whole mHVSR surface is drawn,
    # including the parts that lie deeper than the model's rock. Try 0.3 to 0.5.
    ROCK_ALPHA = 0.5


    # ============================================================
    # MODELS
    # ============================================================

    MODEL_ORDER = ["ai_21", "ai_20", proposed_id]   # trained with preprocessing and data augmentation

    MODEL_LABELS = {
        "ai_21": "Vantassel et al. (2022)",
        "ai_20": "Vantassel and Bhochhibhoya (2025)",
        proposed_id: "Proposed Model",
    }


    # ============================================================
    # HELPERS: LOADING
    # ============================================================

    def load_npz_dict(path):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Missing file:\n{path}")
        data = np.load(path, allow_pickle=True)
        return {k: data[k] for k in data.files}


    def get_str_list(arr):
        return [str(x) for x in np.asarray(arr).tolist()]


    def load_hvsr_profile(csv_path):
        csv_path = Path(csv_path)
        if not csv_path.is_file():
            raise FileNotFoundError(f"HVSR file not found:\n{csv_path}")

        df = pd.read_csv(csv_path)

        x_candidates = ["Distance_Along_Array_m", "Distance_m", "distance_m", "x_m", "x"]
        z_candidates = ["mHVSR_Depth_m", "HVSR_Depth_m", "depth_m", "Depth_m", "depth"]

        x_col = next((c for c in x_candidates if c in df.columns), None)
        z_col = next((c for c in z_candidates if c in df.columns), None)

        if x_col is None or z_col is None:
            raise ValueError(
                f"Could not find HVSR columns in {csv_path}\n"
                f"Columns are: {list(df.columns)}"
            )

        x = pd.to_numeric(df[x_col], errors="coerce").to_numpy()
        z = pd.to_numeric(df[z_col], errors="coerce").to_numpy()

        mask = np.isfinite(x) & np.isfinite(z)
        x = x[mask]
        z = z[mask]

        # Same rule as the 2D figure: shift 5-55 m coordinates to 0-50 m.
        if np.nanmin(x) >= 4.0 and np.nanmax(x) > 50.0:
            x = x - 5.0

        order = np.argsort(x)
        return x[order], z[order]


    # ============================================================
    # HELPERS: P-3D VOLUME AND DEPTH TO ROCK
    # ============================================================

    def interpolate_between_arrays(stack, array_y, y_nodes):
        """Linear interpolation along axis 0 (the 'across arrays' direction).
        stack[n] holds the values of the array at array_y[n]."""
        stack = np.asarray(stack, dtype=np.float64)
        idx = np.searchsorted(array_y, y_nodes, side="right") - 1
        idx = np.clip(idx, 0, len(array_y) - 2)
        w = (y_nodes - array_y[idx]) / (array_y[idx + 1] - array_y[idx])
        w = w.reshape(-1, *([1] * (stack.ndim - 1)))

        lower = stack[idx]
        upper = stack[idx + 1]
        out = (1.0 - w) * lower + w * upper
        # exactly on an array: take that array's value (so a NaN next door does not spread)
        out = np.where(np.isclose(w, 0.0), lower, out)
        out = np.where(np.isclose(w, 1.0), upper, out)
        return out


    def depth_to_rock(volume, dz):
        """Depth to rock (m) for every vertical column of the volume (n_y, n_z, n_x).
        NaN where no cell in the column reaches ROCK_VS."""
        rock = volume >= ROCK_VS
        has_rock = rock.any(axis=1)
        first = rock.argmax(axis=1)                      # index of the first rock cell

        if DEPTH_PICK == "cell_top":
            depth = DEPTH_MIN + first * dz
        elif DEPTH_PICK == "interpolated":
            above = np.clip(first - 1, 0, None)
            vs_above = np.take_along_axis(volume, above[:, None, :], axis=1)[:, 0, :]
            vs_rock = np.take_along_axis(volume, first[:, None, :], axis=1)[:, 0, :]
            with np.errstate(divide="ignore", invalid="ignore"):
                frac = (ROCK_VS - vs_above) / (vs_rock - vs_above)
            depth = DEPTH_MIN + (above + 0.5 + np.clip(frac, 0, 1)) * dz
            depth = np.where(first == 0, DEPTH_MIN, depth)  # rock already in the top cell
        else:
            raise ValueError('DEPTH_PICK must be "cell_top" or "interpolated"')

        return np.where(has_rock, depth, np.nan)


    def hvsr_on_grid(hvsr_by_array, x_points, array_y, y_nodes):
        """mHVSR depth to rock on the P-3D grid (n_y, n_x).
        Along each array: linear interpolation of the CSV profile (NaN outside its range).
        Between arrays: linear interpolation, the same as for Vs."""
        rows = []
        for array_number in ARRAY_NUMBERS:
            hx, hz = hvsr_by_array[array_number]
            if hx is None or len(hx) < 2:
                rows.append(np.full(len(x_points), np.nan))
            else:
                rows.append(np.interp(x_points, hx, hz, left=np.nan, right=np.nan))
        return interpolate_between_arrays(np.vstack(rows), array_y, y_nodes)


    def depth_stats(ai_depth, hvsr_depth):
        """MAD and mean signed difference (AI minus mHVSR) over cells where both exist."""
        valid = np.isfinite(ai_depth) & np.isfinite(hvsr_depth)
        if not np.any(valid):
            return np.nan, np.nan, 0
        diff = ai_depth[valid] - hvsr_depth[valid]
        return float(np.mean(np.abs(diff))), float(np.mean(diff)), int(valid.sum())


    # ============================================================
    # HELPERS: 3D DRAWING
    # ============================================================

    def view_vector(elev_deg, azim_deg):
        """Direction from the plot centre towards the viewer (matplotlib convention)."""
        e = np.deg2rad(elev_deg)
        a = np.deg2rad(azim_deg)
        return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


    def rock_faces(volume, x_edges, y_lo, y_hi, z_edges, norm):
        """Outer faces of the rock cells (Vs >= ROCK_VS).
        Solid rock: only the faces that face the viewer (the others are hidden anyway).
        See-through rock: all faces, so the far sides show through the near ones.
        Returns quads in plot coordinates (x, y, -depth) and their shaded colours."""
        rock = volume >= ROCK_VS                         # (n_y, n_z, n_x)
        padded = np.pad(rock, 1, constant_values=False)
        view = view_vector(VIEW_ELEV, VIEW_AZIM)
        see_through = ROCK_ALPHA < 1.0

        # neighbour of every cell in each direction, whether that side is drawn, and its shading
        sides = {
            "top":    (padded[1:-1, :-2, 1:-1], True,                       1.00),
            "bottom": (padded[1:-1, 2:, 1:-1],  see_through,                0.55),
            "x_neg":  (padded[1:-1, 1:-1, :-2], see_through or view[0] < 0, 0.80),
            "x_pos":  (padded[1:-1, 1:-1, 2:],  see_through or view[0] > 0, 0.80),
            "y_neg":  (padded[:-2, 1:-1, 1:-1], see_through or view[1] < 0, 0.66),
            "y_pos":  (padded[2:, 1:-1, 1:-1],  see_through or view[1] > 0, 0.66),
        }

        all_quads = []
        all_colors = []

        for side, (neighbour, faces_viewer, shade) in sides.items():
            if not faces_viewer:
                continue
            k, i, j = np.nonzero(rock & ~neighbour)
            if k.size == 0:
                continue

            x0, x1 = x_edges[j], x_edges[j + 1]
            y0, y1 = y_lo[k], y_hi[k]
            zt, zb = -z_edges[i], -z_edges[i + 1]       # plot z = -depth

            if side in ("top", "bottom"):
                zs = zt if side == "top" else zb
                quads = [[x0, y0, zs], [x1, y0, zs], [x1, y1, zs], [x0, y1, zs]]
            elif side in ("x_neg", "x_pos"):
                xs = x0 if side == "x_neg" else x1
                quads = [[xs, y0, zt], [xs, y1, zt], [xs, y1, zb], [xs, y0, zb]]
            else:
                ys = y0 if side == "y_neg" else y1
                quads = [[x0, ys, zt], [x1, ys, zt], [x1, ys, zb], [x0, ys, zb]]

            quads = np.stack([np.stack(corner, axis=-1) for corner in quads], axis=1)  # (n, 4, 3)

            colors = VS_CMAP(norm(volume[k, i, j]))
            colors[:, :3] *= shade
            colors[:, 3] = ROCK_ALPHA
            all_quads.append(quads)
            all_colors.append(colors)

        if not all_quads:
            return np.zeros((0, 4, 3)), np.zeros((0, 4))
        return np.concatenate(all_quads), np.concatenate(all_colors)


    def hvsr_visible_quads(hvsr_corners, hvsr_centres, rock_top, x_edges, y_faces):
        """mHVSR surface, one quad per grid column, drawn only where it lies above the
        model's rock (where it is deeper it would be hidden inside the rock anyway).
        matplotlib has no depth buffer, so leaving out the hidden part avoids the
        saw-tooth pattern that appears where the surface cuts through the 1 m rock steps.

        hvsr_corners: depth at cell corners (n_y+1, n_x+1); hvsr_centres: (n_y, n_x);
        rock_top: depth of the drawn rock top (n_y, n_x), NaN = no rock in the column."""
        no_rock = np.isnan(rock_top)
        visible = np.isfinite(hvsr_centres) & (no_rock | (hvsr_centres < rock_top))

        X, Y = np.meshgrid(x_edges, y_faces)
        corner_slices = [
            (slice(None, -1), slice(None, -1)),
            (slice(None, -1), slice(1, None)),
            (slice(1, None), slice(1, None)),
            (slice(1, None), slice(None, -1)),
        ]
        # keep each quad just above the rock top of its own column
        ceiling = np.where(no_rock, np.inf, rock_top - 0.02)
        quads = np.stack(
            [
                np.stack([X[r, c], Y[r, c], -np.minimum(hvsr_corners[r, c], ceiling)], axis=-1)
                for r, c in corner_slices
            ],
            axis=2,
        )                                                # (n_y, n_x, 4, 3)
        quads = quads[visible]
        keep = np.all(np.isfinite(quads[:, :, 2]), axis=1)
        return quads[keep]


    # ============================================================
    # FONT: TIMES NEW ROMAN (same settings as the other figures)
    # ============================================================

    if TIMES_NEW_ROMAN_TTF and Path(TIMES_NEW_ROMAN_TTF).is_file():
        font_manager.fontManager.addfont(TIMES_NEW_ROMAN_TTF)

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [
                "Times New Roman",
                "Times",
                "Liberation Serif",
                "Nimbus Roman",
                "Nimbus Roman No9 L",
                "TeX Gyre Termes",
                "STIXGeneral",
            ],
            "mathtext.fontset": "stix",
            "font.size": FONT_SIZE,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    used_font = font_manager.FontProperties(
        fname=font_manager.findfont(font_manager.FontProperties(family="serif"))
    ).get_name()
    print(f"Font used: {used_font}")


    # ============================================================
    # LOAD PREDICTIONS AND mHVSR PROFILES
    # ============================================================

    seven = load_npz_dict(SEVEN_ARRAYS_NPZ)
    seven_model_ids = get_str_list(seven["model_ids"])
    seven_predictions = seven["predictions"]   # (model, array, 20, 50)

    for model_id in MODEL_ORDER:
        if model_id not in seven_model_ids:
            raise ValueError(f"{model_id} not found in {SEVEN_ARRAYS_NPZ}. Available: {seven_model_ids}")

    n_z, n_x = seven_predictions.shape[2:]
    dx = (DIST_MAX - DIST_MIN) / n_x
    dz = (DEPTH_MAX - DEPTH_MIN) / n_z

    x_edges = DIST_MIN + dx * np.arange(n_x + 1)           # 0, 1, ..., 50
    x_centres = 0.5 * (x_edges[:-1] + x_edges[1:])         # 0.5, ..., 49.5
    z_edges = DEPTH_MIN + dz * np.arange(n_z + 1)          # 0, 1, ..., 20

    array_y = ARRAY_SPACING * (np.asarray(ARRAY_NUMBERS) - ARRAY_NUMBERS[0])   # 0, 5, ..., 30
    y_nodes = np.arange(array_y[0], array_y[-1] + 1e-9, GRID_STEP_ACROSS)       # 0, 1, ..., 30
    y_lo = np.clip(y_nodes - 0.5 * GRID_STEP_ACROSS, array_y[0], array_y[-1])   # cell faces for drawing
    y_hi = np.clip(y_nodes + 0.5 * GRID_STEP_ACROSS, array_y[0], array_y[-1])
    y_faces = np.concatenate([[y_lo[0]], y_hi])                                 # 0, 0.5, 1.5, ..., 29.5, 30
    on_array_line = np.isin(np.round(y_nodes, 6), np.round(array_y, 6))

    hvsr_by_array = {}
    for array_number in ARRAY_NUMBERS:
        try:
            hvsr_by_array[array_number] = load_hvsr_profile(HVSR_DIR / f"array_{array_number}_depth_profile.csv")
        except FileNotFoundError as exc:
            print(f"Note: {exc}\n      -> no mHVSR depth for Array {array_number}.")
            hvsr_by_array[array_number] = (None, None)

    # mHVSR depth to rock on the grid: at cell centres (for the MAD) and at cell corners (for drawing)
    hvsr_depth = hvsr_on_grid(hvsr_by_array, x_centres, array_y, y_nodes)
    hvsr_depth_corners = hvsr_on_grid(hvsr_by_array, x_edges, array_y, y_faces)


    # ============================================================
    # P-3D VOLUMES, DEPTH TO ROCK AND MAD
    # ============================================================

    volumes = {}
    ai_depths = {}
    metric_rows = []

    for model_id in MODEL_ORDER:
        mi = seven_model_ids.index(model_id)
        stack = seven_predictions[mi, [n - 1 for n in ARRAY_NUMBERS]]       # (7, 20, 50)
        volume = interpolate_between_arrays(stack, array_y, y_nodes)        # (31, 20, 50)
        ai_depth = depth_to_rock(volume, dz)                                # (31, 50)

        mad_site, bias_site, n_site = depth_stats(ai_depth, hvsr_depth)
        mad_lines, bias_lines, n_lines = depth_stats(ai_depth[on_array_line], hvsr_depth[on_array_line])

        volumes[model_id] = volume
        ai_depths[model_id] = ai_depth
        metric_rows.append(
            {
                "model_id": model_id,
                "model_label": MODEL_LABELS[model_id],
                "mad_site_m": mad_site,
                "mean_diff_ai_minus_mhvsr_site_m": bias_site,
                "n_columns_site": n_site,
                "mad_array_lines_only_m": mad_lines,
                "mean_diff_ai_minus_mhvsr_array_lines_m": bias_lines,
                "n_columns_array_lines": n_lines,
                "n_columns_no_rock_within_20m": int(np.isnan(ai_depth).sum()),
                "rock_vs_threshold_m_s": ROCK_VS,
                "depth_pick": DEPTH_PICK,
            }
        )

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(OUT_CSV, index=False)

    np.savez(
        OUT_NPZ,
        x_centres_m=x_centres,
        y_across_m=y_nodes,
        mhvsr_depth_m=hvsr_depth,
        model_ids=np.array(MODEL_ORDER),
        ai_depth_m=np.stack([ai_depths[m] for m in MODEL_ORDER]),
    )


    # ============================================================
    # 3D FIGURES: one per model
    # ============================================================

    norm = Normalize(vmin=VMIN, vmax=VMAX)
    hvsr_rgba = to_rgba(HVSR_COLOR, HVSR_ALPHA)

    for model_id, row in zip(MODEL_ORDER, metric_rows):
        volume = volumes[model_id]

        # top of the drawn rock blocks in every column (NaN = no rock within 20 m)
        rock = volume >= ROCK_VS
        rock_top = np.where(rock.any(axis=1), DEPTH_MIN + rock.argmax(axis=1) * dz, np.nan)

        fig = plt.figure(figsize=(FIG_WIDTH, FIG_HEIGHT))
        ax = fig.add_axes([0.0, 0.0, 0.82, 0.90], projection="3d")

        # rock blocks and the mHVSR surface go into ONE collection,
        # so matplotlib sorts all faces together by distance from the viewer
        rock_q, rock_c = rock_faces(volume, x_edges, y_lo, y_hi, z_edges, norm)

        # solid rock: draw only the part of the mHVSR surface above the rock;
        # see-through rock: draw all of it (NaN rock top = nothing to hide behind)
        top_for_hvsr = rock_top if ROCK_ALPHA >= 1.0 else np.full_like(rock_top, np.nan)
        hvsr_q = hvsr_visible_quads(hvsr_depth_corners, hvsr_depth, top_for_hvsr, x_edges, y_faces)

        polys = np.concatenate([rock_q, hvsr_q])
        face_colors = np.concatenate([rock_c, np.tile(hvsr_rgba, (len(hvsr_q), 1))])
        edge_colors = face_colors.copy()          # solid rock: same colour as the face (hides thin seams)
        if ROCK_ALPHA < 1.0:
            edge_colors[:len(rock_q), 3] = 0.0    # see-through rock: no edges (they would show as a grid)
        edge_colors[len(rock_q):, 3] = 0.0        # mHVSR: no edges

        ax.add_collection3d(
            Poly3DCollection(polys, facecolors=face_colors, edgecolors=edge_colors, linewidths=0.15)
        )

        # axes
        ax.set_xlim(DIST_MIN, DIST_MAX)
        ax.set_ylim(array_y[0], array_y[-1])
        ax.set_zlim(-DEPTH_MAX, -DEPTH_MIN)
        ax.set_box_aspect(
            (DIST_MAX - DIST_MIN, array_y[-1] - array_y[0], (DEPTH_MAX - DEPTH_MIN) * VERTICAL_EXAGGERATION),
            zoom=0.95,
        )
        ax.view_init(elev=VIEW_ELEV, azim=VIEW_AZIM)
        ax.set_proj_type("ortho")

        ax.set_xticks([0, 10, 20, 30, 40, 50])
        ax.set_yticks(array_y)
        depth_ticks = np.arange(DEPTH_MIN, DEPTH_MAX + 1e-9, 5)
        ax.set_zticks(-depth_ticks)
        ax.set_zticklabels([f"{d:g}" for d in depth_ticks])
        ax.tick_params(axis="both", labelsize=FONT_SIZE, pad=1)

        ax.set_xlabel("Distance Along Arrays (m)", fontsize=LABEL_FONT_SIZE, labelpad=6)
        ax.set_ylabel("Distance Across Arrays (m)", fontsize=LABEL_FONT_SIZE, labelpad=4)
        ax.set_zlabel("Depth (m)", fontsize=LABEL_FONT_SIZE, labelpad=1)

        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.set_facecolor((0.96, 0.96, 0.96, 1.0))
            axis.pane.set_edgecolor("0.6")
            axis._axinfo["grid"]["linewidth"] = 0.4
            axis._axinfo["grid"]["color"] = (0.75, 0.75, 0.75, 1.0)

        # model name, MAD and legend above the plot
        fig.text(0.45, 0.995, MODEL_LABELS[model_id], ha="center", va="top", fontsize=TITLE_FONT_SIZE + 1)
        fig.text(
            0.45,
            0.935,
            f"Mean absolute difference in depth to rock (P-3D vs. mHVSR) = {row['mad_site_m']:.2f} m",
            ha="center",
            va="top",
            fontsize=TITLE_FONT_SIZE,
        )
        fig.legend(
            handles=[
                Patch(facecolor=VS_CMAP(norm(750)), alpha=ROCK_ALPHA, edgecolor="none",
                      label=f"Rock in P-3D model ($V_s$ ≥ {ROCK_VS:.0f} m/s)"),
                Patch(facecolor=hvsr_rgba, edgecolor="none", label="Depth to rock from mHVSR"),
            ],
            loc="upper center",
            bbox_to_anchor=(0.45, 0.875),
            ncol=2,
            fontsize=FONT_SIZE - 1,
            frameon=True,
            edgecolor="black",
            fancybox=False,
            framealpha=1.0,
            borderpad=0.4,
            handlelength=1.4,
            columnspacing=1.5,
        ).get_frame().set_linewidth(0.6)

        # colour bar (same colours as the 2D figures) with the soil/rock threshold
        cax = fig.add_axes([0.77, 0.20, 0.018, 0.52])
        cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=VS_CMAP), cax=cax)
        cbar.set_label("Shear Wave Velocity (m/s)", fontsize=LABEL_FONT_SIZE, labelpad=4)
        cbar.ax.tick_params(labelsize=FONT_SIZE, length=3)
        cbar.ax.invert_yaxis()
        cbar.outline.set_linewidth(0.8)
        cbar.ax.axhline(ROCK_VS, color="black", linewidth=1.0, linestyle="--")

        out_png = OUT_DIR / f"{OUT_FIG_STEM}_{model_id}.png"
        fig.savefig(out_png, dpi=PNG_DPI, bbox_inches="tight", pad_inches=0.05)
        fig.savefig(out_png.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.05)
        plt.close("all")
        print(f"Saved: {out_png}  (+ .pdf)")


    # ============================================================
    # PRINT: MEAN ABSOLUTE DIFFERENCE IN DEPTH TO ROCK
    # ============================================================

    print("\nDepth to rock: P-3D model vs. mHVSR")
    print(f"(soil/rock threshold {ROCK_VS:.0f} m/s; depth pick: {DEPTH_PICK}; "
          f"mean difference > 0 means the model's rock is deeper than mHVSR)\n")

    print(f"{'Model':<36}{'MAD site (m)':>14}{'MAD lines (m)':>15}{'Mean diff (m)':>15}{'Columns':>9}{'No rock':>9}")
    for row in metric_rows:
        print(
            f"{row['model_label']:<36}"
            f"{row['mad_site_m']:>14.2f}"
            f"{row['mad_array_lines_only_m']:>15.2f}"
            f"{row['mean_diff_ai_minus_mhvsr_site_m']:>+15.2f}"
            f"{row['n_columns_site']:>9d}"
            f"{row['n_columns_no_rock_within_20m']:>9d}"
        )

    print("\nMAD site  = over the whole 50 m x 30 m P-3D grid (as in Nakai et al. 2026)")
    print("MAD lines = only on the 7 array lines (no interpolation between arrays)")
    print(f"\nSaved metrics to: {OUT_CSV}")
    print(f"Saved depth-to-rock grids to: {OUT_NPZ}")

    return {"metrics": metrics_df, "rock_vs": ROCK_VS}


def figure_rock_threshold_sweep(common_root, proposed_id, hvsr_dir=None, run_dir=None):
    """MAD of the depth to rock vs the soil/rock threshold.
    Same code as cell 7 of the field-analysis notebook; the run's output folder
    (common_root) and the proposed model id are passed in instead of being typed in the cell."""
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib import font_manager


    # ============================================================
    # Depth to rock: P-3D models vs. mHVSR for different rock thresholds
    #
    # For every Vs threshold in ROCK_VS_LIST and every model:
    #   - build the P-3D model (7 arrays, 5 m apart, linear interpolation to 1 m),
    #   - depth to rock = top of the first cell (from the surface) with Vs >= threshold,
    #   - mean absolute difference (MAD) to the mHVSR depth to rock.
    #
    # Same method as fig_oct_p3d_mhvsr.py, so at 550 m/s the numbers are identical.
    # The mHVSR depths are read from the CSV files and do NOT change with the
    # threshold; only the model's depth to rock changes.
    # ============================================================


    # ============================================================
    # >>> SETTINGS YOU CHANGE <<<
    # ============================================================

    # Rock thresholds to test (m/s). Put one value, e.g. [600], or a list.
    ROCK_VS_LIST = [200,250,300,350,400, 450, 500, 550, 600, 650, 700, 750, 800]

    # How the model's depth to rock is read from each column:
    #   "cell_top"     = top of the first cell with Vs >= threshold (same as the 3D figure)
    #   "interpolated" = depth where Vs crosses the threshold, linear between cell centres
    DEPTH_PICK = "cell_top"

    MAKE_PLOT = True        # also save a plot of MAD vs. threshold


    # ============================================================
    # FILES (same as the other OCT figures)
    # ============================================================

    COMMON_ROOT = Path(common_root)
    SEVEN_ARRAYS_NPZ = COMMON_ROOT / "seven_arrays" / "all_models" / "all6_seven_arrays_predictions.npz"
    HVSR_DIR = Path(hvsr_dir)   # array_<n>_depth_profile.csv

    OUT_DIR = COMMON_ROOT / "notebook_replots_oct_clean"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_CSV = OUT_DIR / "oct_rock_threshold_sweep_mad.csv"
    OUT_FIG = OUT_DIR / "fig_oct_rock_threshold_sweep_mad.png"   # a vector .pdf is saved next to it


    # ============================================================
    # GEOMETRY AND MODELS
    # ============================================================

    DIST_MIN, DIST_MAX = 0, 50
    DEPTH_MIN, DEPTH_MAX = 0, 20

    ARRAY_NUMBERS = [1, 2, 3, 4, 5, 6, 7]
    ARRAY_SPACING = 5.0
    GRID_STEP_ACROSS = 1.0

    NAKAI_ROCK_VS = 550.0   # marked on the plot for reference

    MODEL_ORDER = ["ai_21", "ai_20", proposed_id]

    MODEL_LABELS = {
        "ai_21": "Vantassel et al. (2022)",
        "ai_20": "Vantassel and Bhochhibhoya (2025)",
        proposed_id: "Proposed Model",
    }

    # line colours and markers for the plot (colour-blind safe; markers differ too)
    MODEL_STYLE = {
        "ai_21": {"color": "#2a78d6", "marker": "o"},
        "ai_20": {"color": "#eb6834", "marker": "s"},
        proposed_id: {"color": "#1baf7a", "marker": "^"},
    }


    # ============================================================
    # HELPERS (same as fig_oct_p3d_mhvsr.py)
    # ============================================================

    def load_npz_dict(path):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Missing file:\n{path}")
        data = np.load(path, allow_pickle=True)
        return {k: data[k] for k in data.files}


    def get_str_list(arr):
        return [str(x) for x in np.asarray(arr).tolist()]


    def load_hvsr_profile(csv_path):
        csv_path = Path(csv_path)
        if not csv_path.is_file():
            raise FileNotFoundError(f"HVSR file not found:\n{csv_path}")

        df = pd.read_csv(csv_path)
        x_candidates = ["Distance_Along_Array_m", "Distance_m", "distance_m", "x_m", "x"]
        z_candidates = ["mHVSR_Depth_m", "HVSR_Depth_m", "depth_m", "Depth_m", "depth"]
        x_col = next((c for c in x_candidates if c in df.columns), None)
        z_col = next((c for c in z_candidates if c in df.columns), None)
        if x_col is None or z_col is None:
            raise ValueError(f"Could not find HVSR columns in {csv_path}\nColumns are: {list(df.columns)}")

        x = pd.to_numeric(df[x_col], errors="coerce").to_numpy()
        z = pd.to_numeric(df[z_col], errors="coerce").to_numpy()
        mask = np.isfinite(x) & np.isfinite(z)
        x, z = x[mask], z[mask]

        if np.nanmin(x) >= 4.0 and np.nanmax(x) > 50.0:   # 5-55 m -> 0-50 m
            x = x - 5.0

        order = np.argsort(x)
        return x[order], z[order]


    def interpolate_between_arrays(stack, array_y, y_nodes):
        stack = np.asarray(stack, dtype=np.float64)
        idx = np.searchsorted(array_y, y_nodes, side="right") - 1
        idx = np.clip(idx, 0, len(array_y) - 2)
        w = (y_nodes - array_y[idx]) / (array_y[idx + 1] - array_y[idx])
        w = w.reshape(-1, *([1] * (stack.ndim - 1)))
        lower = stack[idx]
        upper = stack[idx + 1]
        out = (1.0 - w) * lower + w * upper
        out = np.where(np.isclose(w, 0.0), lower, out)
        out = np.where(np.isclose(w, 1.0), upper, out)
        return out


    def depth_to_rock(volume, dz, threshold):
        """Depth to rock (m) in every column of the volume (n_y, n_z, n_x); NaN = no rock within 20 m."""
        rock = volume >= threshold
        has_rock = rock.any(axis=1)
        first = rock.argmax(axis=1)

        if DEPTH_PICK == "cell_top":
            depth = DEPTH_MIN + first * dz
        elif DEPTH_PICK == "interpolated":
            above = np.clip(first - 1, 0, None)
            vs_above = np.take_along_axis(volume, above[:, None, :], axis=1)[:, 0, :]
            vs_rock = np.take_along_axis(volume, first[:, None, :], axis=1)[:, 0, :]
            with np.errstate(divide="ignore", invalid="ignore"):
                frac = (threshold - vs_above) / (vs_rock - vs_above)
            depth = DEPTH_MIN + (above + 0.5 + np.clip(frac, 0, 1)) * dz
            depth = np.where(first == 0, DEPTH_MIN, depth)
        else:
            raise ValueError('DEPTH_PICK must be "cell_top" or "interpolated"')

        return np.where(has_rock, depth, np.nan)


    def depth_stats(ai_depth, hvsr_depth):
        valid = np.isfinite(ai_depth) & np.isfinite(hvsr_depth)
        if not np.any(valid):
            return np.nan, np.nan, 0
        diff = ai_depth[valid] - hvsr_depth[valid]
        return float(np.mean(np.abs(diff))), float(np.mean(diff)), int(valid.sum())


    # ============================================================
    # LOAD DATA AND BUILD THE GRID
    # ============================================================

    seven = load_npz_dict(SEVEN_ARRAYS_NPZ)
    seven_model_ids = get_str_list(seven["model_ids"])
    seven_predictions = seven["predictions"]   # (model, array, 20, 50)

    for model_id in MODEL_ORDER:
        if model_id not in seven_model_ids:
            raise ValueError(f"{model_id} not found in {SEVEN_ARRAYS_NPZ}. Available: {seven_model_ids}")

    n_z, n_x = seven_predictions.shape[2:]
    dx = (DIST_MAX - DIST_MIN) / n_x
    dz = (DEPTH_MAX - DEPTH_MIN) / n_z
    x_centres = DIST_MIN + dx * (np.arange(n_x) + 0.5)

    array_y = ARRAY_SPACING * (np.asarray(ARRAY_NUMBERS) - ARRAY_NUMBERS[0])
    y_nodes = np.arange(array_y[0], array_y[-1] + 1e-9, GRID_STEP_ACROSS)
    on_array_line = np.isin(np.round(y_nodes, 6), np.round(array_y, 6))

    # mHVSR depth to rock on the P-3D grid
    hvsr_rows = []
    for array_number in ARRAY_NUMBERS:
        try:
            hx, hz = load_hvsr_profile(HVSR_DIR / f"array_{array_number}_depth_profile.csv")
            hvsr_rows.append(np.interp(x_centres, hx, hz, left=np.nan, right=np.nan))
        except FileNotFoundError as exc:
            print(f"Note: {exc}\n      -> no mHVSR depth for Array {array_number}.")
            hvsr_rows.append(np.full(n_x, np.nan))
    hvsr_depth = interpolate_between_arrays(np.vstack(hvsr_rows), array_y, y_nodes)   # (31, 50)

    # P-3D volume of each model
    volumes = {}
    for model_id in MODEL_ORDER:
        mi = seven_model_ids.index(model_id)
        stack = seven_predictions[mi, [n - 1 for n in ARRAY_NUMBERS]]
        volumes[model_id] = interpolate_between_arrays(stack, array_y, y_nodes)       # (31, 20, 50)


    # ============================================================
    # MAD FOR EVERY THRESHOLD AND MODEL
    # ============================================================

    rows = []
    for threshold in ROCK_VS_LIST:
        for model_id in MODEL_ORDER:
            volume = volumes[model_id]
            ai_depth = depth_to_rock(volume, dz, threshold)

            mad_site, bias_site, n_site = depth_stats(ai_depth, hvsr_depth)
            mad_lines, _, _ = depth_stats(ai_depth[on_array_line], hvsr_depth[on_array_line])
            soil = volume < threshold

            rows.append(
                {
                    "rock_vs_threshold_m_s": threshold,
                    "model_id": model_id,
                    "model_label": MODEL_LABELS[model_id],
                    "mad_site_m": mad_site,
                    "mad_array_lines_only_m": mad_lines,
                    "mean_diff_ai_minus_mhvsr_m": bias_site,
                    "n_columns_used": n_site,
                    "n_columns_no_rock_within_20m": int(np.isnan(ai_depth).sum()),
                    "mean_soil_vs_m_s": float(volume[soil].mean()) if soil.any() else np.nan,
                    "depth_pick": DEPTH_PICK,
                }
            )

    results = pd.DataFrame(rows)
    results.to_csv(OUT_CSV, index=False)


    # ============================================================
    # PRINT
    # ============================================================

    def print_table(column, title, fmt, mark_lowest):
        table = results.pivot(index="rock_vs_threshold_m_s", columns="model_id", values=column)[MODEL_ORDER]
        widths = [max(len(MODEL_LABELS[m]), 8) + 3 for m in MODEL_ORDER]

        print(f"\n{title}")
        print(f"{'Rock Vs (m/s)':<15}" + "".join(f"{MODEL_LABELS[m]:>{w}}" for m, w in zip(MODEL_ORDER, widths)))
        for threshold, values in table.iterrows():
            lowest = values.abs().idxmin() if (mark_lowest and values.notna().any()) else None
            cells = []
            for m, w in zip(MODEL_ORDER, widths):
                text = "n/a" if np.isnan(values[m]) else format(values[m], fmt)
                if m == lowest:
                    text += " *"
                else:
                    text += "  "
                cells.append(f"{text:>{w}}")
            print(f"{threshold:<15g}" + "".join(cells))


    n_total = len(y_nodes) * n_x
    print(f"\nDepth to rock: P-3D models vs. mHVSR   (depth pick: {DEPTH_PICK}; {n_total} grid columns)")

    print_table(
        "mad_site_m",
        "Mean absolute difference (m), whole P-3D grid   (* = lowest at that threshold)",
        ".2f",
        mark_lowest=True,
    )
    print_table(
        "mean_diff_ai_minus_mhvsr_m",
        "Mean difference, model minus mHVSR (m)   (> 0: the model's rock is deeper)",
        "+.2f",
        mark_lowest=False,
    )

    # columns with no rock within 20 m are left out of the MAD
    missing = results[results["n_columns_no_rock_within_20m"] > 0]
    for _, r in missing.iterrows():
        print(
            f"Note: at {r['rock_vs_threshold_m_s']:g} m/s, {r['model_label']} has no rock within "
            f"{DEPTH_MAX} m in {r['n_columns_no_rock_within_20m']} of {n_total} columns (left out of the MAD)."
        )

    print(f"\nSaved table to: {OUT_CSV}")


    # ============================================================
    # PLOT: MAD vs. THRESHOLD (optional)
    # ============================================================

    if MAKE_PLOT and len(ROCK_VS_LIST) > 1:
        plt.rcParams.update(
            {
                "font.family": "serif",
                "font.serif": ["Times New Roman", "Times", "Liberation Serif", "Nimbus Roman",
                               "TeX Gyre Termes", "STIXGeneral"],
                "mathtext.fontset": "stix",
                "font.size": 10,
                "axes.linewidth": 0.8,
                "pdf.fonttype": 42,
                "ps.fonttype": 42,
            }
        )

        fig, ax = plt.subplots(figsize=(3.5, 2.7))
        for model_id in MODEL_ORDER:
            r = results[results["model_id"] == model_id]
            ax.plot(
                r["rock_vs_threshold_m_s"], r["mad_site_m"],
                color=MODEL_STYLE[model_id]["color"], marker=MODEL_STYLE[model_id]["marker"],
                linewidth=1.5, markersize=4.5, label=MODEL_LABELS[model_id],
            )

        ax.axvline(NAKAI_ROCK_VS, color="0.4", linewidth=0.8, linestyle="--", zorder=0)
        ax.set_xlabel("Rock threshold, $V_s$ (m/s)", fontsize=11)
        ax.set_ylabel("MAD in depth to rock (m)", fontsize=11)
        ax.set_ylim(bottom=0)
        ax.grid(True, color="0.88", linewidth=0.5)
        ax.tick_params(labelsize=10, direction="out", length=3)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(fontsize=8.5, frameon=False, loc="best")

        fig.savefig(OUT_FIG, dpi=600, bbox_inches="tight", pad_inches=0.03)
        fig.savefig(OUT_FIG.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.03)
        plt.close("all")
        print(f"Saved plot to: {OUT_FIG}  (+ .pdf)")

    return {"results": results}


def figure_p3d_volume(common_root, proposed_id, hvsr_dir=None, run_dir=None):
    """P-3D Vs volume (one figure per model).
    Same code as cell 8 of the field-analysis notebook; the run's output folder
    (common_root) and the proposed model id are passed in instead of being typed in the cell."""
    from pathlib import Path

    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, Normalize


    # ============================================================
    # Pseudo-3D (P-3D) Vs models of the OCT site, one set of figures per model
    # (same style as Nakai et al. 2026):
    #
    #   Figure "volume"    (like their Fig. 4b): the whole P-3D model as
    #                      semi-transparent points, one point per 1 m cell,
    #                      coloured by Vs.
    #   Figure "soil_rock" (like their Fig. 5):  (a) soil part (Vs < ROCK_VS),
    #                      rock part faintly in the background;
    #                      (b) rock part (Vs >= ROCK_VS).
    #
    # P-3D model: the seven 2D predictions are placed 5 m apart (Array 1 at
    # 0 m, Array 7 at 30 m) and Vs is linearly interpolated between
    # neighbouring arrays to a 1 m spacing (31 x 20 x 50 cells).
    # ============================================================


    # ============================================================
    # COMMON OCT OUTPUT FOLDERS (same as the seven-array figure)
    # ============================================================

    COMMON_ROOT = Path(common_root)

    SEVEN_ARRAYS_DIR = COMMON_ROOT / "seven_arrays" / "all_models"
    SEVEN_ARRAYS_NPZ = SEVEN_ARRAYS_DIR / "all6_seven_arrays_predictions.npz"

    OUT_DIR = COMMON_ROOT / "notebook_replots_oct_clean"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    OUT_VOLUME_STEM = "fig_oct_p3d_volume"         # -> fig_oct_p3d_volume_<model>.png / .pdf
    OUT_SOIL_ROCK_STEM = "fig_oct_p3d_soil_rock"   # -> fig_oct_p3d_soil_rock_<model>.png / .pdf


    # ============================================================
    # FIGURE SETTINGS
    # ============================================================

    FIG_WIDTH = 7.0                 # inches; journal double-column width
    VOLUME_FIG_HEIGHT = 4.0
    SOIL_ROCK_FIG_HEIGHT = 3.5
    PNG_DPI = 600

    TIMES_NEW_ROMAN_TTF = ""        # path to times.ttf to force the real font (optional)
    FONT_SIZE = 10                  # tick labels
    LABEL_FONT_SIZE = 11            # axis labels, colour-bar label, model name
    PANEL_FONT_SIZE = 10            # "(a) Soil ..." / "(b) Rock ..."

    # 3D view (degrees)
    VIEW_ELEV = 24
    VIEW_AZIM = -32
    VERTICAL_EXAGGERATION = 1.0     # 1.0 = true scale (50 m x 30 m x 20 m)

    # Points (one per 1 m cell). Size is the marker area in points^2.
    VOLUME_POINT_SIZE = 14          # volume figure
    VOLUME_ALPHA = 0.35             # transparency of the points in the volume figure (0-1)

    SOIL_ROCK_POINT_SIZE = 5        # soil/rock figure (two smaller panels)
    SHOWN_ALPHA = 0.85              # the part being shown in each panel
    FAINT_ROCK_ALPHA = 0.15         # rock drawn faintly behind the soil in panel (a); 0 = hide it


    # ============================================================
    # GEOMETRY, THRESHOLD, COLOURS
    # ============================================================

    DIST_MIN, DIST_MAX = 0, 50
    DEPTH_MIN, DEPTH_MAX = 0, 20

    ARRAY_NUMBERS = [1, 2, 3, 4, 5, 6, 7]
    ARRAY_SPACING = 5.0             # m between neighbouring arrays
    GRID_STEP_ACROSS = 1.0          # interpolation step between arrays (m)

    ROCK_VS = 300.0                 # soil / rock threshold (m/s), as in Nakai et al.

    # Colour scale: same as your other OCT figures. Nakai et al. used 0-2000 m/s.
    VMIN = 0
    VMAX = 1000

    VS_CMAP = LinearSegmentedColormap.from_list(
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
    # MODELS
    # ============================================================

    MODEL_ORDER = ["ai_21", "ai_20", proposed_id]   # trained with preprocessing and data augmentation

    MODEL_LABELS = {
        "ai_21": "Vantassel et al. (2022)",
        "ai_20": "Vantassel and Bhochhibhoya (2025)",
        proposed_id: "Proposed Model",
    }


    # ============================================================
    # HELPERS
    # ============================================================

    def load_npz_dict(path):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Missing file:\n{path}")
        data = np.load(path, allow_pickle=True)
        return {k: data[k] for k in data.files}


    def get_str_list(arr):
        return [str(x) for x in np.asarray(arr).tolist()]


    def interpolate_between_arrays(stack, array_y, y_nodes):
        """Linear interpolation along axis 0 (the 'across arrays' direction)."""
        stack = np.asarray(stack, dtype=np.float64)
        idx = np.searchsorted(array_y, y_nodes, side="right") - 1
        idx = np.clip(idx, 0, len(array_y) - 2)
        w = (y_nodes - array_y[idx]) / (array_y[idx + 1] - array_y[idx])
        w = w.reshape(-1, *([1] * (stack.ndim - 1)))
        lower = stack[idx]
        upper = stack[idx + 1]
        out = (1.0 - w) * lower + w * upper
        out = np.where(np.isclose(w, 0.0), lower, out)
        out = np.where(np.isclose(w, 1.0), upper, out)
        return out


    def draw_points(ax, X, Y, Z, vs, mask, size, alpha):
        """One semi-transparent point per cell. Rasterized so the PDF stays small
        (text and axes in the PDF are still vector)."""
        if not np.any(mask):
            return
        ax.scatter(
            X[mask], Y[mask], Z[mask],
            c=vs[mask], cmap=VS_CMAP, norm=norm,
            s=size, alpha=alpha, linewidths=0,
            depthshade=True, rasterized=True,
        )


    def style_axes(ax, label_size):
        ax.set_xlim(DIST_MIN, DIST_MAX)
        ax.set_ylim(array_y[0], array_y[-1])
        ax.set_zlim(-DEPTH_MAX, -DEPTH_MIN)        # plot z = -depth
        ax.set_box_aspect(
            (DIST_MAX - DIST_MIN, array_y[-1] - array_y[0], (DEPTH_MAX - DEPTH_MIN) * VERTICAL_EXAGGERATION),
            zoom=0.95,
        )
        ax.view_init(elev=VIEW_ELEV, azim=VIEW_AZIM)
        ax.set_proj_type("ortho")

        ax.set_xticks([0, 10, 20, 30, 40, 50])
        ax.set_yticks(array_y)
        depth_ticks = np.arange(DEPTH_MIN, DEPTH_MAX + 1e-9, 5)
        ax.set_zticks(-depth_ticks)
        ax.set_zticklabels([f"{d:g}" for d in depth_ticks])
        ax.tick_params(axis="both", labelsize=FONT_SIZE if label_size >= LABEL_FONT_SIZE else FONT_SIZE - 1, pad=0)

        ax.set_xlabel("Distance Along Arrays (m)", fontsize=label_size, labelpad=4)
        ax.set_ylabel("Distance Across Arrays (m)", fontsize=label_size, labelpad=2)
        ax.set_zlabel("Depth (m)", fontsize=label_size, labelpad=0)

        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.set_facecolor((0.96, 0.96, 0.96, 1.0))
            axis.pane.set_edgecolor("0.6")
            axis._axinfo["grid"]["linewidth"] = 0.4
            axis._axinfo["grid"]["color"] = (0.75, 0.75, 0.75, 1.0)


    def add_colorbar(fig, rect, orientation):
        cax = fig.add_axes(rect)
        cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=VS_CMAP), cax=cax, orientation=orientation)
        cbar.set_label("Shear Wave Velocity (m/s)", fontsize=LABEL_FONT_SIZE, labelpad=4)
        cbar.ax.tick_params(labelsize=FONT_SIZE, length=3)
        cbar.outline.set_linewidth(0.8)
        # dashed line = soil / rock threshold
        if orientation == "vertical":
            cbar.ax.invert_yaxis()          # same as the 2D figures
            cbar.ax.axhline(ROCK_VS, color="black", linewidth=1.0, linestyle="--")
        else:
            cbar.ax.axvline(ROCK_VS, color="black", linewidth=1.0, linestyle="--")
        return cbar


    def save(fig, stem, model_id):
        out_png = OUT_DIR / f"{stem}_{model_id}.png"
        fig.savefig(out_png, dpi=PNG_DPI, bbox_inches="tight", pad_inches=0.05)
        fig.savefig(out_png.with_suffix(".pdf"), dpi=PNG_DPI, bbox_inches="tight", pad_inches=0.05)
        plt.close("all")
        print(f"Saved: {out_png}  (+ .pdf)")


    # ============================================================
    # FONT: TIMES NEW ROMAN (same settings as the other figures)
    # ============================================================

    if TIMES_NEW_ROMAN_TTF and Path(TIMES_NEW_ROMAN_TTF).is_file():
        font_manager.fontManager.addfont(TIMES_NEW_ROMAN_TTF)

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [
                "Times New Roman",
                "Times",
                "Liberation Serif",
                "Nimbus Roman",
                "Nimbus Roman No9 L",
                "TeX Gyre Termes",
                "STIXGeneral",
            ],
            "mathtext.fontset": "stix",
            "font.size": FONT_SIZE,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    used_font = font_manager.FontProperties(
        fname=font_manager.findfont(font_manager.FontProperties(family="serif"))
    ).get_name()
    print(f"Font used: {used_font}")


    # ============================================================
    # LOAD PREDICTIONS AND BUILD THE GRID
    # ============================================================

    seven = load_npz_dict(SEVEN_ARRAYS_NPZ)
    seven_model_ids = get_str_list(seven["model_ids"])
    seven_predictions = seven["predictions"]   # (model, array, 20, 50)

    for model_id in MODEL_ORDER:
        if model_id not in seven_model_ids:
            raise ValueError(f"{model_id} not found in {SEVEN_ARRAYS_NPZ}. Available: {seven_model_ids}")

    n_z, n_x = seven_predictions.shape[2:]
    dx = (DIST_MAX - DIST_MIN) / n_x
    dz = (DEPTH_MAX - DEPTH_MIN) / n_z

    x_centres = DIST_MIN + dx * (np.arange(n_x) + 0.5)                          # 0.5, ..., 49.5
    z_centres = DEPTH_MIN + dz * (np.arange(n_z) + 0.5)                         # 0.5, ..., 19.5
    array_y = ARRAY_SPACING * (np.asarray(ARRAY_NUMBERS) - ARRAY_NUMBERS[0])    # 0, 5, ..., 30
    y_nodes = np.arange(array_y[0], array_y[-1] + 1e-9, GRID_STEP_ACROSS)       # 0, 1, ..., 30

    # point coordinates, same order as the volume (y, depth, x); plot z = -depth
    Y, Zdepth, X = np.meshgrid(y_nodes, z_centres, x_centres, indexing="ij")
    Z = -Zdepth

    norm = Normalize(vmin=VMIN, vmax=VMAX)


    # ============================================================
    # FIGURES FOR EACH MODEL
    # ============================================================

    for model_id in MODEL_ORDER:
        mi = seven_model_ids.index(model_id)
        stack = seven_predictions[mi, [n - 1 for n in ARRAY_NUMBERS]]       # (7, 20, 50)
        volume = interpolate_between_arrays(stack, array_y, y_nodes)        # (31, 20, 50)

        soil = volume < ROCK_VS
        rock = ~soil
        mean_soil_vs = volume[soil].mean() if soil.any() else np.nan
        print(
            f"\n{MODEL_LABELS[model_id]}: {soil.sum()} soil cells, {rock.sum()} rock cells, "
            f"mean soil Vs = {mean_soil_vs:.0f} m/s"
        )

        # ---------- volume figure (like Nakai et al. Fig. 4b) ----------
        fig = plt.figure(figsize=(FIG_WIDTH, VOLUME_FIG_HEIGHT))
        ax = fig.add_axes([0.0, 0.0, 0.82, 0.95], projection="3d")
        draw_points(ax, X, Y, Z, volume, np.ones_like(soil), VOLUME_POINT_SIZE, VOLUME_ALPHA)
        style_axes(ax, LABEL_FONT_SIZE)
        fig.text(0.45, 0.97, MODEL_LABELS[model_id], ha="center", va="top", fontsize=LABEL_FONT_SIZE + 1)
        add_colorbar(fig, [0.77, 0.22, 0.018, 0.52], "vertical")
        save(fig, OUT_VOLUME_STEM, model_id)

        # ---------- soil / rock figure (like Nakai et al. Fig. 5) ----------
        fig = plt.figure(figsize=(FIG_WIDTH, SOIL_ROCK_FIG_HEIGHT))
        ax_soil = fig.add_axes([-0.02, 0.20, 0.53, 0.70], projection="3d")
        ax_rock = fig.add_axes([0.49, 0.20, 0.53, 0.70], projection="3d")

        draw_points(ax_soil, X, Y, Z, volume, rock, SOIL_ROCK_POINT_SIZE, FAINT_ROCK_ALPHA)
        draw_points(ax_soil, X, Y, Z, volume, soil, SOIL_ROCK_POINT_SIZE, SHOWN_ALPHA)
        draw_points(ax_rock, X, Y, Z, volume, rock, SOIL_ROCK_POINT_SIZE, SHOWN_ALPHA)

        for ax, text in [
            (ax_soil, f"(a) Soil ($V_s$ < {ROCK_VS:.0f} m/s)"),
            (ax_rock, f"(b) Rock ($V_s$ ≥ {ROCK_VS:.0f} m/s)"),
        ]:
            style_axes(ax, FONT_SIZE)
            ax.text2D(0.04, 0.97, text, transform=ax.transAxes, fontsize=PANEL_FONT_SIZE, va="top")

        fig.text(0.5, 0.995, MODEL_LABELS[model_id], ha="center", va="top", fontsize=LABEL_FONT_SIZE + 1)
        add_colorbar(fig, [0.30, 0.10, 0.40, 0.035], "horizontal")
        save(fig, OUT_SOIL_ROCK_STEM, model_id)

    return {}


def figure_depth_bias_check(common_root, proposed_id, hvsr_dir=None, run_dir=None):
    """Depth-bias diagnostic of one training run (needs the training folder).
    Same code as cell 9 of the field-analysis notebook; the run's output folder
    (common_root) and the proposed model id are passed in instead of being typed in the cell."""
    from pathlib import Path
    import json

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt


    # ============================================================
    # Why are the deep Vs values too low?  Diagnostic for one training run.
    #
    # Uses files your training script already saved in the run folder:
    #   test_depthwise_metrics.csv     bias per depth row, all test samples
    #   test_predictions_preview.npz   true / predicted Vs of the first 256 test samples
    #   history.csv                    train / val MAE per epoch
    #   config.json                    noise level used in training
    #   real_field_predictions/*_predictions_mps.npy   field predictions (raw and LiSouSi)
    #
    # How to read the result:
    #   1. Test set deep bias clearly negative       -> the model itself under-predicts at depth
    #   2. Deep slope (pred vs true) well below 1    -> "regression to the mean": when unsure,
    #                                                   the model predicts the typical value
    #   3. Test set fine, but field values low       -> field data differ from training data
    #                                                   (3D->2D correction, noise, delay)
    # ============================================================

    RUN_DIR = Path(run_dir)   # training folder of this run

    DEEP_FROM_M = 10.0          # rows deeper than this count as "deep"
    DEPTH_MAX = 20.0
    OUT_FIG = Path(common_root) / "notebook_replots_oct_clean" / "check_depth_bias.png"
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)

    TRUE_COLOR = "#2a78d6"
    PRED_COLOR = "#eb6834"


    # ============================================================
    # LOAD
    # ============================================================

    preview = np.load(RUN_DIR / "test_predictions_preview.npz")
    y_true = preview["y_true"].astype(np.float64)       # (N, 20, 50)
    y_pred = preview["y_pred"].astype(np.float64)
    n_rows = y_true.shape[1]
    row_depth = (np.arange(n_rows) + 0.5) * DEPTH_MAX / n_rows     # depth of each row centre (m)
    deep = row_depth >= DEEP_FROM_M

    depth_csv = pd.read_csv(RUN_DIR / "test_depthwise_metrics.csv")   # all test samples
    history = pd.read_csv(RUN_DIR / "history.csv")

    config = {}
    if (RUN_DIR / "config.json").is_file():
        config = json.loads((RUN_DIR / "config.json").read_text())

    field = {}
    for label in ["drillfield_June28_raw", "drillfield_June28_lisousi"]:
        path = RUN_DIR / "real_field_predictions" / f"{label}_predictions_mps.npy"
        if path.is_file():
            field[label.replace("drillfield_June28_", "")] = np.load(path).astype(np.float64)   # (n_shots, 20, 50)


    # ============================================================
    # 1. TEST SET: BIAS BY DEPTH
    # ============================================================

    mean_true = y_true.mean(axis=(0, 2))
    mean_pred = y_pred.mean(axis=(0, 2))

    print("\n1) Test set, by depth (first 256 samples for the means; bias uses all test samples)")
    print(f"{'Depth (m)':>10}{'Mean true':>12}{'Mean pred':>12}{'Bias (all)':>12}{'MAE (all)':>11}")
    for i in range(n_rows):
        print(
            f"{row_depth[i]:>10.1f}{mean_true[i]:>12.0f}{mean_pred[i]:>12.0f}"
            f"{depth_csv['bias_mps_pred_minus_true'][i]:>+12.0f}{depth_csv['mae_mps'][i]:>11.0f}"
        )

    deep_bias = float(depth_csv["bias_mps_pred_minus_true"][deep].mean())
    shallow_bias = float(depth_csv["bias_mps_pred_minus_true"][~deep].mean())
    print(f"\nMean bias, shallower than {DEEP_FROM_M:g} m: {shallow_bias:+.0f} m/s")
    print(f"Mean bias, deeper than {DEEP_FROM_M:g} m:     {deep_bias:+.0f} m/s")


    # ============================================================
    # 2. TEST SET: DOES THE MODEL SHRINK DEEP VALUES TOWARDS THE AVERAGE?
    # ============================================================

    t = y_true[:, deep, :].ravel()
    p = y_pred[:, deep, :].ravel()
    slope, intercept = np.polyfit(t, p, 1)

    edges = np.unique(np.percentile(t, np.linspace(0, 100, 11)))
    bin_id = np.clip(np.digitize(t, edges[1:-1]), 0, len(edges) - 2)
    bin_true = np.array([t[bin_id == b].mean() for b in range(len(edges) - 1)])
    bin_pred = np.array([p[bin_id == b].mean() for b in range(len(edges) - 1)])

    print(f"\n2) Deep cells (>= {DEEP_FROM_M:g} m): predicted vs true")
    print(f"   slope = {slope:.2f}   (1.0 = no shrinking; below about 0.8 = strong regression to the mean)")
    print(f"{'True (bin mean)':>17}{'Predicted':>12}{'Difference':>12}")
    for bt, bp in zip(bin_true, bin_pred):
        print(f"{bt:>17.0f}{bp:>12.0f}{bp - bt:>+12.0f}")


    # ============================================================
    # 3. TRAINING HISTORY AND NOISE LEVEL
    # ============================================================

    best = history.loc[history["val_mae_mps"].idxmin()]
    print(f"\n3) Training: best epoch {int(best['epoch'])}, val MAE {best['val_mae_mps']:.1f} m/s")
    print("   val MAE just before and after each learning-rate drop:")
    lr_change = history.index[history["lr"].diff().fillna(0) != 0].tolist()
    for idx in lr_change:
        before = history.loc[max(idx - 3, 0):idx - 1, "val_mae_mps"]
        print(
            f"   epoch {int(history.loc[idx, 'epoch']):>3}: lr {history.loc[idx - 1, 'lr']:.0e} -> "
            f"{history.loc[idx, 'lr']:.0e}; val MAE over the 3 epochs before: "
            + ", ".join(f"{v:.1f}" for v in before)
        )
    print("   (if val MAE was still falling quickly right before a drop, training was cut short)")

    noise = config.get("augment_config", {}).get("psd_snr_noise", {})
    if noise:
        ratios = np.asarray(noise["receiver_noise_over_signal"])
        dist = np.asarray(noise["receiver_distances_m"])
        print("\n   Training noise, noise RMS / signal RMS per receiver distance:")
        for d in sorted(set(dist.tolist())):
            print(f"     {d:>4.0f} m: {ratios[dist == d][0]:.2f}")
        print("   (values near or above 1 at far receivers mean the far traces, which carry the")
        print("    deep information, are mostly noise in training)")


    # ============================================================
    # 4. FIELD DATA: RAW vs. LiSouSi (3D->2D corrected)
    # ============================================================

    if field:
        print("\n4) Field predictions, mean Vs by depth (m/s)")
        print(f"{'Depth (m)':>10}" + "".join(f"{k:>12}" for k in field))
        for i in range(n_rows):
            print(f"{row_depth[i]:>10.1f}" + "".join(f"{v[:, i, :].mean():>12.0f}" for v in field.values()))


    # ============================================================
    # FIGURE
    # ============================================================

    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "Times", "Liberation Serif", "STIXGeneral"],
                         "mathtext.fontset": "stix", "font.size": 10})

    n_panels = 4 if field else 3
    fig, axes = plt.subplots(1, n_panels, figsize=(3.0 * n_panels, 3.6), constrained_layout=True)

    ax = axes[0]
    ax.plot(mean_true, row_depth, color=TRUE_COLOR, linewidth=2, label="True")
    ax.plot(mean_pred, row_depth, color=PRED_COLOR, linewidth=2, linestyle="--", label="Predicted")
    ax.set_xlabel("Mean Vs (m/s)")
    ax.set_ylabel("Depth (m)")
    ax.set_title("(a) Test set, mean profile", fontsize=10)
    ax.legend(frameon=False)

    ax = axes[1]
    ax.axvline(0, color="0.5", linewidth=0.8)
    ax.plot(depth_csv["bias_mps_pred_minus_true"], row_depth, color=PRED_COLOR, linewidth=2, marker="o", markersize=3)
    ax.set_xlabel("Bias, predicted − true (m/s)")
    ax.set_title("(b) Test set, bias", fontsize=10)

    ax = axes[2]
    lim = [min(t.min(), p.min()), max(t.max(), p.max())]
    rng = np.random.default_rng(0)
    pick = rng.choice(t.size, size=min(4000, t.size), replace=False)
    ax.scatter(t[pick], p[pick], s=3, color="0.75", linewidths=0, rasterized=True)
    ax.plot(lim, lim, color="0.3", linewidth=1, linestyle="--", label="1:1")
    ax.plot(bin_true, bin_pred, color=PRED_COLOR, linewidth=2, marker="o", markersize=4, label="Binned mean")
    ax.set_xlabel("True Vs (m/s)")
    ax.set_ylabel("Predicted Vs (m/s)")
    ax.set_title(f"(c) Cells deeper than {DEEP_FROM_M:g} m (slope {slope:.2f})", fontsize=10)
    ax.legend(frameon=False, loc="upper left")

    if field:
        ax = axes[3]
        for (label, values), color in zip(field.items(), [TRUE_COLOR, PRED_COLOR]):
            ax.plot(values.mean(axis=(0, 2)), row_depth, color=color, linewidth=2, label=label)
        ax.set_xlabel("Mean Vs (m/s)")
        ax.set_title("(d) Field data, mean profile", fontsize=10)
        ax.legend(frameon=False)

    for ax in axes:
        if ax is not axes[2]:
            ax.set_ylim(DEPTH_MAX, 0)
        ax.grid(True, color="0.9", linewidth=0.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    fig.savefig(OUT_FIG, dpi=300)
    plt.close("all")
    print(f"\nSaved figure to: {OUT_FIG}")

    return {}



FIGURES = [
    # (short name, function, needs the training folder)
    ("fig1 Array 4 padding 0 ms + contrast depth", figure_1_array4_padding0, False),
    ("fig2 prediction robustness", figure_2_robustness, False),
    ("fig3 seven arrays", figure_3_seven_arrays, False),
    ("fig4 five shots vs stacked", figure_4_shots_vs_stacked, False),
    ("P-3D depth to rock vs mHVSR", figure_p3d_mhvsr_depth_to_rock, False),
    ("rock threshold sweep", figure_rock_threshold_sweep, False),
    ("P-3D volume", figure_p3d_volume, False),
    ("depth bias check", figure_depth_bias_check, True),
]


def make_figures(root: Path, run_id: str, run_dir: Optional[Path]) -> Dict[str, Any]:
    """Make every figure for one run. A figure that fails is reported and skipped."""
    results: Dict[str, Any] = {}
    for name, function, needs_run_dir in FIGURES:
        if needs_run_dir and run_dir is None:
            print(f"\n--- {name}: skipped (no single training folder for {run_id})")
            continue
        print(f"\n--- {name} ---")
        try:
            results[function.__name__] = function(root, run_id, hvsr_dir=HVSR_DIR, run_dir=run_dir)
        except Exception:
            print(f"!!! {name} failed for {run_id}:")
            traceback.print_exc()
        finally:
            plt.close("all")
    return results


# ============================================================
# SUMMARY TABLE OF ALL RUNS
# ============================================================
def read_test_metrics(run_dir: Optional[Path]) -> Tuple[float, float]:
    """Synthetic test-set MAE (m/s) and MAPE (%) from the training folder."""
    try:
        m = json.loads((Path(run_dir) / "test_metrics.json").read_text())
        return float(m["mae_mps"]), float(m["mape_percent"])
    except Exception:
        return float("nan"), float("nan")


def summary_rows(run_id: str, model_ids: Sequence[str], fig: Dict[str, Any]) -> List[Dict[str, Any]]:
    """One row per model, from the metrics the figure functions returned."""

    def mean_of(func_name, column, model_id):
        try:
            df = fig[func_name]["metrics"]
            return float(df.loc[df["model_id"] == model_id, column].mean())
        except Exception:
            return float("nan")

    p3d_rock_vs = fig.get("figure_p3d_mhvsr_depth_to_rock", {}).get("rock_vs", float("nan"))
    rows = []
    for model_id in model_ids:
        if model_id in PROPOSED_RUNS:
            run_dir = TRAINING_RUNS_DIR / PROPOSED_RUNS[model_id]["run_dir"]
            seed = TRAIN_CONFIGS.get(model_id, {}).get("seed", "")
        elif model_id == SEED_AVERAGE["id"]:
            run_dir = None
            seed = " ".join(str(TRAIN_CONFIGS.get(m, {}).get("seed", "?")) for m in SEED_AVERAGE["members"])
        else:
            run_dir, seed = None, ""
        test_mae, test_mape = read_test_metrics(run_dir) if run_dir is not None else (float("nan"), float("nan"))
        try:
            sweep = fig["figure_rock_threshold_sweep"]["results"]
            sel = sweep[(sweep["model_id"] == model_id) & (np.isclose(sweep["rock_vs_threshold_m_s"], 550.0))]
            p3d_550 = float(sel["mad_site_m"].iloc[0]) if len(sel) else float("nan")
        except Exception:
            p3d_550 = float("nan")
        try:
            contrast = float(fig["figure_1_array4_padding0"]["contrast_mad"][model_id])
        except Exception:
            contrast = float("nan")
        rows.append({
            "run": run_id,
            "model_id": model_id,
            "model": MODEL_TITLES[model_id].replace("\n", " "),
            "seed": seed,
            "test_mae_mps": test_mae,
            "test_mape_pct": test_mape,
            "robustness_mape_pct": mean_of("figure_2_robustness", "mape_vs_padding_0ms_percent", model_id),
            "robustness_ssim": mean_of("figure_2_robustness", "ssim_vs_padding_0ms", model_id),
            "seven_arrays_mape_pct": mean_of("figure_3_seven_arrays", "mape_vs_array4_percent", model_id),
            "seven_arrays_ssim": mean_of("figure_3_seven_arrays", "ssim_vs_array4", model_id),
            "shots_mape_pct": mean_of("figure_4_shots_vs_stacked", "mape_vs_stacked_percent", model_id),
            "shots_ssim": mean_of("figure_4_shots_vs_stacked", "ssim_vs_stacked", model_id),
            "contrast_depth_mad_m": contrast,
            f"p3d_mad_{p3d_rock_vs:g}_m": mean_of("figure_p3d_mhvsr_depth_to_rock", "mad_site_m", model_id),
            "p3d_mad_550_m": p3d_550,
        })
    return rows


def write_summary(rows: List[Dict[str, Any]], out_csv: Path) -> None:
    import pandas as pd

    table = pd.DataFrame(rows)
    numeric = [c for c in table.columns if c not in ("run", "model_id", "model", "seed")]
    seed_runs = table[table["model_id"].isin(SEED_AVERAGE["members"])]
    if len(seed_runs) >= 2:
        n = len(seed_runs)
        mean_row = {"run": f"mean of {n} seed runs", "model_id": "", "model": "", "seed": ""}
        std_row = {"run": f"std of {n} seed runs", "model_id": "", "model": "", "seed": ""}
        for c in numeric:
            mean_row[c] = float(seed_runs[c].mean())
            std_row[c] = float(seed_runs[c].std(ddof=1))
        table = pd.concat([table, pd.DataFrame([mean_row, std_row])], ignore_index=True)
    table.to_csv(out_csv, index=False)

    short = {
        "test_mae_mps": "test MAE", "test_mape_pct": "test MAPE",
        "robustness_mape_pct": "robust MAPE", "robustness_ssim": "robust SSIM",
        "seven_arrays_mape_pct": "7-arr MAPE", "seven_arrays_ssim": "7-arr SSIM",
        "shots_mape_pct": "shots MAPE", "shots_ssim": "shots SSIM",
        "contrast_depth_mad_m": "contrast MAD", "p3d_mad_550_m": "P3D MAD 550",
    }
    show = table.rename(columns={c: short.get(c, c.replace("p3d_mad_", "P3D MAD ").replace("_m", ""))
                                 for c in numeric})
    show["name"] = [mid if mid else run for mid, run in zip(show["model_id"], show["run"])]
    cols = ["name", "seed"] + [c for c in show.columns if c not in ("run", "model_id", "model", "seed", "name")]
    print("\n" + "=" * 60)
    print("SUMMARY OF ALL RUNS (MAPE in %, MAD in m; lower MAPE/MAD and higher SSIM are better)")
    print("test = synthetic test set; robust / 7-arr / shots = field tests; contrast and P3D = depth vs HVSR")
    print("=" * 60)
    with pd.option_context("display.width", 250, "display.max_columns", 50):
        print(show[cols].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\nSaved summary table to: {out_csv}")


# ============================================================
# MAIN
# ============================================================
def main() -> None:
    set_seed(SEED)

    print("torch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    mean_id = SEED_AVERAGE["id"]
    known = list(PROPOSED_RUNS) + [mean_id]
    unknown = [r for r in RUNS_TO_DO if r not in known]
    if unknown:
        raise ValueError(f"RUNS_TO_DO has unknown runs {unknown}; choose from {known}")
    runs = list(RUNS_TO_DO)
    for run_id in list(runs):
        if run_id in OPTIONAL_RUNS and not Path(CHECKPOINTS[run_id]).is_file():
            print(f"WARNING: checkpoint of {run_id} not found ({CHECKPOINTS[run_id]}); skipping this run.")
            runs.remove(run_id)
    needed = BASE_MODEL_ORDER + [r for r in runs if r in PROPOSED_RUNS]
    if mean_id in runs:
        needed += [m for m in SEED_AVERAGE["members"] if m not in needed]

    # basic checks
    for label, path in [("OCT arrays NPZ", OCT_ARRAYS_NPZ), ("Unstacked NPZ", UNSTACKED_NPZ)]:
        if not Path(path).is_file():
            raise FileNotFoundError(f"{label} not found: {path}")
    for model_id in needed:
        if not Path(CHECKPOINTS[model_id]).is_file():
            raise FileNotFoundError(f"Checkpoint for {model_id} not found: {CHECKPOINTS[model_id]}")
    if not Path(HVSR_CSV).is_file():
        print("WARNING: HVSR CSV not found. Figures will be saved without HVSR overlay.")

    if APPLY_LINE_SOURCE_CORRECTION:
        print(f"3D->2D line-source correction: ON, method {LINE_SOURCE_METHOD!r}, outputs in {COMMON_OUT_BASE}")
        if LINE_SOURCE_METHOD not in ("direct_wave", "single_velocity", "hybrid"):
            raise ValueError(f"Unknown LINE_SOURCE_METHOD {LINE_SOURCE_METHOD!r}")
        if len(RECEIVER_OFFSETS_M) != EXPECTED_RECEIVERS:
            raise ValueError(f"RECEIVER_OFFSETS_M has {len(RECEIVER_OFFSETS_M)} values, expected {EXPECTED_RECEIVERS}")
    else:
        print(f"3D->2D line-source correction: OFF (the OCT files are already corrected), outputs in {COMMON_OUT_BASE}")
    for model_id in sorted(SPECTROGRAM_MODELS & set(needed)):
        print(f"Spectrogram shape {model_id}:", spectrogram_shape(model_id))

    # load every model once; the five other models are reused for all runs
    print("Loading models...")
    models: Dict[str, Any] = {}
    for model_id in needed:
        print(f"  Loading {model_id}: {CHECKPOINTS[model_id]}")
        models[model_id], train_config = load_model(model_id, CHECKPOINTS[model_id], device)
        check_inference_matches_training(model_id, train_config)
        TRAIN_CONFIGS[model_id] = train_config
        if model_id in PROPOSED_RUNS:
            seed = train_config.get("seed")
            print(f"    seed {seed}")
            if seed is not None:
                MODEL_TITLES[model_id] = f"Proposed, {PROPOSED_RUNS[model_id]['label']} (seed {seed})\nw/ preproc. and aug."
    if mean_id in runs:
        members = SEED_AVERAGE["members"]
        models[mean_id] = SeedAverage([(m, models[m]) for m in members])
        seeds = [str(TRAIN_CONFIGS[m].get("seed", "?")) for m in members]
        MODEL_TITLES[mean_id] = f"Proposed, {SEED_AVERAGE['label']} (seeds {', '.join(seeds)})\nw/ preproc. and aug."
        print(f"  Seed average {mean_id} = mean of {members}")
    print("All models loaded.")

    summary: List[Dict[str, Any]] = []
    for run_id in runs:
        if run_id == mean_id:
            run = {"label": SEED_AVERAGE["label"], "folder": SEED_AVERAGE["folder"],
                   "members": SEED_AVERAGE["members"], **GOOD_CONFIG}
            run_dir = None
        else:
            run = PROPOSED_RUNS[run_id]
            run_dir = TRAINING_RUNS_DIR / run["run_dir"]
        model_order = BASE_MODEL_ORDER + [run_id]
        root = mkdir(COMMON_OUT_BASE / run["folder"])
        print("\n" + "=" * 60)
        print(f"{run_id}: {MODEL_TITLES[run_id].replace(chr(10), ' ')}")
        print(f"Outputs: {root}")
        print("=" * 60)

        run_meta: Dict[str, Any] = {
            "script": "run_all6_common_prediction_exports_oct_array4_ai31.py",
            "device": str(device),
            "common_out_dir": str(root),
            "proposed_run": {"id": run_id, **{k: (list(v) if isinstance(v, tuple) else v) for k, v in run.items()}},
            "seed": (TRAIN_CONFIGS.get(run_id, {}).get("seed") if run_id != mean_id
                     else [TRAIN_CONFIGS[m].get("seed") for m in SEED_AVERAGE["members"]]),
            "model_order": model_order,
            "model_titles": {m: MODEL_TITLES[m] for m in model_order},
            "checkpoints": {m: str(CHECKPOINTS[m]) for m in model_order if m in CHECKPOINTS},
            "time_bandpass_hz": {m: list(TIME_BANDPASS_HZ[m]) for m in model_order if m in TIME_BANDPASS_HZ},
            "line_source_correction": line_source_settings(),
            "tasks": {},
        }
        if run_id == mean_id:
            run_meta["checkpoints"][run_id] = [str(CHECKPOINTS[m]) for m in SEED_AVERAGE["members"]]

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

        if MAKE_FIGURES:
            if not (RUN_ROBUSTNESS and RUN_SEVEN_ARRAYS and RUN_FIVE_SHOTS):
                print("\nNote: some tests are off; the figures that need them use older files or fail.")
            print("\nMaking the figures...")
            fig = make_figures(root, run_id, run_dir)
            # the two Vantassel models with preprocessing are the same in every run: report them once
            report = ([] if summary else ["ai_21", "ai_20"]) + [run_id]
            summary += summary_rows(run["folder"], report, fig)

    if summary:
        write_summary(summary, COMMON_OUT_BASE / "summary_all_runs.csv")
    print("\nDone.")
    print("Outputs saved in:", COMMON_OUT_BASE, "(one folder per run; figures in notebook_replots_oct_clean/)")


if __name__ == "__main__":
    main()
