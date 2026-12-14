#!/usr/bin/env python3
"""
Standalone branch permutation analysis for ai_20: VB2025 proposed preaug model trained with PSD/SNR colored-noise augmentation.

This script is for ai_20 models trained by:
    train_vantassel_paper24_preaug_psd_snr_noise.py

It loads best_model.pt from /projects/genfwiml/meysam/final_runs/ai_20, rebuilds the same VB2025 proposed
time+frequency CNN architecture, rebuilds the same robust-preprocessed clean test
dataset, and performs permutation tests on the two learned model branches:

    time branch
    FFT branch
    both branches together

Important:
- This script does NOT retrain the model.
- Test-time data uses the same robust preprocessing as the training script:
  DC correction, 20 ms taper, 20-50 Hz Butterworth filter, max-abs normalization
  excluding receivers 11 and 12, and FFT abs channel.
- Training augmentation and PSD/SNR colored noise are NOT applied during permutation testing.
- The loaded model was trained with PSD/SNR colored noise, but the test set is clean.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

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
# Vs preprocessing: target is 20 x 50 in m/s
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
# Waveform preprocessing: same robust VB2025 preaug test-time pipeline
# ============================================================

def sanitize_waveform_shape(waveform, expected_receivers=24, expected_time=500) -> np.ndarray:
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
    if cosine_taper_ms <= 0:
        return waveforms.astype(np.float32)
    t = waveforms.shape[-1]
    window = cosine_taper(t, cosine_taper_ms * 2 / t)
    return (waveforms * window[np.newaxis, np.newaxis, :]).astype(np.float32)


def butter_bandpass_sos(
    waveforms: np.ndarray,
    low_hz: float,
    high_hz: float,
    fs: float = 1000.0,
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
    """
    Return (N,2,24,500):
      channel 0 = robust-preprocessed time waveform
      channel 1 = absolute rFFT amplitude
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

    return np.transpose(out, (0, 3, 1, 2)).astype(np.float32)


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
    waveform = waveform_24xt[None, :, :].astype(np.float32)

    if dc_correction:
        waveform = get_dc_corrected(waveform)

    waveform = apply_taper_repo_style(waveform, cosine_taper_ms)
    waveform = butter_bandpass_sos(waveform, low_hz=filter_low, high_hz=filter_high, fs=1000.0, order=5)
    waveform = max_abs_normalize_waveform(waveform, exclude_receivers=list(norm_x_excl_receivers))
    x = make_time_abs_input_from_processed(waveform, fft_size_eq_time=fft_size_eq_time)
    return x[0]


# ============================================================
# VB2025 proposed model architecture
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

        # Remove receiver indices 11 and 12.
        x_keep = torch.cat([x[:, :, :11, :], x[:, :, 13:, :]], dim=2)

        # Learned time branch.
        input_1 = x_keep[:, 0:1, :, ::2]  # (N,1,22,250)

        # Learned FFT branch.
        input_2 = x_keep[:, 1:2, :, self.rfft_n[0]: self.rfft_n[1]]
        input_2 = self.scale_fft(input_2)

        x1 = self.branch1(input_1)
        x2 = self.branch2(input_2)
        merged = torch.cat([x1, x2], dim=1)
        out = self.after_merge(merged)
        return out.view(-1, self.output_shape[0], self.output_shape[1])


def init_keras_he_uniform(module):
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


class FWIPreaugTestDataset(Dataset):
    def __init__(
        self,
        files: Sequence[str],
        *,
        expected_time: int = 500,
        dc_correction: bool = True,
        cosine_taper_ms: float = 20.0,
        filter_low: float = 20.0,
        filter_high: float = 50.0,
        norm_x_excl_receivers: Sequence[int] = (11, 12),
        fft_size_eq_time: bool = False,
    ):
        self.files = list(files)
        self.sample_index = build_sample_index(files)
        self.expected_time = expected_time

        self.preprocess_kwargs = {
            "dc_correction": dc_correction,
            "cosine_taper_ms": cosine_taper_ms,
            "filter_low": filter_low,
            "filter_high": filter_high,
            "norm_x_excl_receivers": tuple(norm_x_excl_receivers),
            "fft_size_eq_time": bool(fft_size_eq_time),
        }

        self._h5_handles = {}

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

        x_np = robust_preprocess_to_model_input(waveform, **self.preprocess_kwargs)
        y_np = preprocess_vs(vs_raw)

        return torch.from_numpy(x_np).float(), torch.from_numpy(y_np).float()


# ============================================================
# Metrics and permutation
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


def permute_batch_input(x: torch.Tensor, mode: str) -> torch.Tensor:
    """
    Permute selected input branch channels across samples in the current batch.
    This breaks the branch-label pairing while preserving the branch distribution.
    """
    if mode == "none":
        return x

    xp = x.clone()
    batch_size = xp.shape[0]
    if batch_size <= 1:
        return xp

    perm = torch.randperm(batch_size, device=xp.device)

    if mode == "time":
        xp[:, 0, :, :] = xp[perm, 0, :, :]
    elif mode == "fft":
        xp[:, 1, :, :] = xp[perm, 1, :, :]
    elif mode == "both":
        xp = xp[perm, :, :, :]
    else:
        raise ValueError(f"Unknown permutation mode: {mode}")

    return xp


@torch.no_grad()
def evaluate_with_optional_permutation(
    model,
    loader,
    device,
    *,
    permutation_mode: str = "none",
    print_every: int = 100,
):
    model.eval()

    y_true_all = []
    y_pred_all = []
    t0 = time.time()
    total_samples = 0

    for batch_idx, (x, y) in enumerate(loader, start=1):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        x_eval = permute_batch_input(x, permutation_mode)
        pred = model(x_eval)

        y_true_all.append(y.cpu().numpy())
        y_pred_all.append(pred.cpu().numpy())

        total_samples += x.shape[0]
        if print_every > 0 and (batch_idx % print_every == 0 or batch_idx == len(loader)):
            elapsed = time.time() - t0
            print(
                f"  mode={permutation_mode:>4s} | batch {batch_idx:05d}/{len(loader):05d} | "
                f"samples/s={total_samples / max(elapsed, 1e-12):.1f}",
                flush=True,
            )

    y_true = np.concatenate(y_true_all, axis=0)
    y_pred = np.concatenate(y_pred_all, axis=0)
    metrics = regression_metrics_np(y_true, y_pred)
    metrics["num_samples"] = int(y_true.shape[0])
    return metrics


def load_checkpoint_into_model(model: nn.Module, checkpoint_path: Path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        checkpoint_epoch = checkpoint.get("epoch", None)
    elif isinstance(checkpoint, dict):
        state_dict = checkpoint
        checkpoint_epoch = None
    else:
        raise ValueError(f"Unsupported checkpoint format: {type(checkpoint)}")

    model.load_state_dict(state_dict)
    return checkpoint, checkpoint_epoch


def plot_permutation_summary(summary_rows, output_dir: Path):
    modes = [row["mode"] for row in summary_rows]
    delta_mape = [row["delta_mape_percent_mean"] for row in summary_rows]
    delta_mae = [row["delta_mae_mps_mean"] for row in summary_rows]

    plt.figure(figsize=(7, 5))
    plt.bar(modes, delta_mape)
    plt.xlabel("Permutation mode")
    plt.ylabel("Delta MAPE percentage points")
    plt.title("VB2025 branch permutation: MAPE increase")
    plt.tight_layout()
    plt.savefig(output_dir / "permutation_delta_mape_points.png", dpi=200)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.bar(modes, delta_mae)
    plt.xlabel("Permutation mode")
    plt.ylabel("Delta MAE (m/s)")
    plt.title("VB2025 branch permutation: MAE increase")
    plt.tight_layout()
    plt.savefig(output_dir / "permutation_delta_mae_mps.png", dpi=200)
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--run_dir", type=str, default="/projects/genfwiml/meysam/final_runs/ai_20", help="Training output directory containing best_model.pt.")
    parser.add_argument("--checkpoint", type=str, default="", help="Optional checkpoint path. Defaults to <run_dir>/best_model.pt.")
    parser.add_argument("--test_dir", type=str, default="/projects/genfwiml/models_with_waveforms/testing")
    parser.add_argument("--output_dir", type=str, default="", help="Defaults to <run_dir>/branch_permutation_test")

    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--prefetch_factor", type=int, default=2)
    parser.add_argument("--print_every", type=int, default=100)
    parser.add_argument("--expected_time", type=int, default=500)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--deterministic", action="store_true")

    parser.add_argument("--perm_repeats", type=int, default=5)
    parser.add_argument(
        "--perm_modes",
        type=str,
        nargs="*",
        default=["time", "fft", "both"],
        choices=["time", "fft", "both"],
        help="time=permute channel 0, fft=permute channel 1, both=permute both channels together.",
    )

    # Same robust preprocessing arguments as the training SLURM.
    parser.add_argument("--dc_correction", action="store_true", default=True)
    parser.add_argument("--no_dc_correction", action="store_true")
    parser.add_argument("--cosine_taper_ms", type=float, default=20.0)
    parser.add_argument("--filter_low", type=float, default=20.0)
    parser.add_argument("--filter_high", type=float, default=50.0)
    parser.add_argument("--norm_x_excl_receivers", type=int, nargs="*", default=[11, 12])
    parser.add_argument("--fft_size_eq_time", action="store_true")

    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed, deterministic=args.deterministic)

    run_dir = Path(args.run_dir)
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else run_dir / "best_model.pt"
    output_dir = Path(args.output_dir) if args.output_dir else run_dir / "branch_permutation_test"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory does not exist: {run_dir}")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")
    if not Path(args.test_dir).exists():
        raise FileNotFoundError(f"Test directory does not exist: {args.test_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dc_correction = False if args.no_dc_correction else True
    preprocess_kwargs = {
        "dc_correction": dc_correction,
        "cosine_taper_ms": args.cosine_taper_ms,
        "filter_low": args.filter_low,
        "filter_high": args.filter_high,
        "norm_x_excl_receivers": args.norm_x_excl_receivers,
        "fft_size_eq_time": bool(args.fft_size_eq_time),
    }

    print("============================================================")
    print("AI-20 VB2025 proposed preaug + PSD/SNR colored-noise loaded-model permutation analysis")
    print("============================================================")
    print(f"Device          : {device}")
    print(f"Run dir         : {run_dir}")
    print(f"Checkpoint      : {checkpoint_path}")
    print(f"Test dir        : {args.test_dir}")
    print(f"Output dir      : {output_dir}")
    print(f"Permutation reps: {args.perm_repeats}")
    print(f"Permutation mode: {args.perm_modes}")
    print(f"Preprocess args : {json.dumps(preprocess_kwargs, indent=2)}")
    print("============================================================", flush=True)

    test_files = discover_hdf5_files(args.test_dir)
    test_dataset = FWIPreaugTestDataset(
        test_files,
        expected_time=args.expected_time,
        **preprocess_kwargs,
    )

    generator = torch.Generator()
    generator.manual_seed(args.seed)

    loader_common = {
        "num_workers": args.num_workers,
        "pin_memory": torch.cuda.is_available(),
        "drop_last": False,
        "worker_init_fn": seed_worker,
    }
    if args.num_workers > 0:
        loader_common.update(
            {
                "persistent_workers": True,
                "prefetch_factor": args.prefetch_factor,
            }
        )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        generator=generator,
        **loader_common,
    )

    model = VantasselAndBhochhibhoya2025Torch().to(device)
    checkpoint, checkpoint_epoch = load_checkpoint_into_model(model, checkpoint_path, device)

    print(f"Test files   : {len(test_files)}")
    print(f"Test samples : {len(test_dataset)}")
    print(f"Loaded epoch : {checkpoint_epoch}")
    print("============================================================", flush=True)

    baseline = evaluate_with_optional_permutation(
        model,
        test_loader,
        device,
        permutation_mode="none",
        print_every=args.print_every,
    )
    print("BASELINE")
    print(json.dumps(baseline, indent=2), flush=True)

    with open(output_dir / "permutation_baseline.json", "w") as f:
        json.dump(baseline, f, indent=2)

    repeat_rows = []
    summary_rows = []

    for mode in args.perm_modes:
        mode_metrics = []

        for rep in range(1, args.perm_repeats + 1):
            rep_seed = args.seed + 1009 * rep + 7919 * len(mode)
            torch.manual_seed(rep_seed)
            np.random.seed(rep_seed)
            random.seed(rep_seed)

            print("============================================================")
            print(f"PERMUTATION mode={mode} repeat={rep}/{args.perm_repeats}")
            print("============================================================", flush=True)

            metrics = evaluate_with_optional_permutation(
                model,
                test_loader,
                device,
                permutation_mode=mode,
                print_every=args.print_every,
            )
            metrics["mode"] = mode
            metrics["repeat"] = rep
            metrics["delta_mae_mps"] = metrics["mae_mps"] - baseline["mae_mps"]
            metrics["delta_mape_percent"] = metrics["mape_percent"] - baseline["mape_percent"]
            mode_metrics.append(metrics)
            repeat_rows.append(metrics)

            print(json.dumps(metrics, indent=2), flush=True)

        delta_mae = np.array([m["delta_mae_mps"] for m in mode_metrics], dtype=np.float64)
        delta_mape = np.array([m["delta_mape_percent"] for m in mode_metrics], dtype=np.float64)
        mae = np.array([m["mae_mps"] for m in mode_metrics], dtype=np.float64)
        mape = np.array([m["mape_percent"] for m in mode_metrics], dtype=np.float64)

        summary = {
            "mode": mode,
            "repeats": int(args.perm_repeats),
            "mae_mps_mean": float(np.mean(mae)),
            "mae_mps_std": float(np.std(mae, ddof=1)) if len(mae) > 1 else 0.0,
            "mape_percent_mean": float(np.mean(mape)),
            "mape_percent_std": float(np.std(mape, ddof=1)) if len(mape) > 1 else 0.0,
            "delta_mae_mps_mean": float(np.mean(delta_mae)),
            "delta_mae_mps_std": float(np.std(delta_mae, ddof=1)) if len(delta_mae) > 1 else 0.0,
            "delta_mape_percent_mean": float(np.mean(delta_mape)),
            "delta_mape_percent_std": float(np.std(delta_mape, ddof=1)) if len(delta_mape) > 1 else 0.0,
        }
        summary_rows.append(summary)

    repeat_csv = output_dir / "permutation_repeats.csv"
    repeat_keys = [
        "mode",
        "repeat",
        "mae_mps",
        "rmse_mps",
        "mape_percent",
        "bias_mps_pred_minus_true",
        "median_absolute_error_mps",
        "r2",
        "pearson_r",
        "delta_mae_mps",
        "delta_mape_percent",
        "num_samples",
    ]
    with open(repeat_csv, "w") as f:
        f.write(",".join(repeat_keys) + "\n")
        for row in repeat_rows:
            f.write(",".join(str(row.get(k, "")) for k in repeat_keys) + "\n")

    summary_json = output_dir / "permutation_summary.json"
    with open(summary_json, "w") as f:
        json.dump(
            {
                "baseline": baseline,
                "summary": summary_rows,
                "checkpoint": str(checkpoint_path),
                "run_dir": str(run_dir),
                "test_dir": str(args.test_dir),
                "preprocess_kwargs": preprocess_kwargs,
                "note": (
                    "AI-20 was trained with PSD/SNR colored noise, but this permutation test uses clean test data. "
                    "The VB2025 proposed model has two learned branches: time channel and FFT channel. "
                    "'both' permutes both branches together."
                ),
            },
            f,
            indent=2,
        )

    summary_csv = output_dir / "permutation_summary.csv"
    summary_keys = [
        "mode",
        "repeats",
        "mae_mps_mean",
        "mae_mps_std",
        "mape_percent_mean",
        "mape_percent_std",
        "delta_mae_mps_mean",
        "delta_mae_mps_std",
        "delta_mape_percent_mean",
        "delta_mape_percent_std",
    ]
    with open(summary_csv, "w") as f:
        f.write(",".join(summary_keys) + "\n")
        for row in summary_rows:
            f.write(",".join(str(row.get(k, "")) for k in summary_keys) + "\n")

    plot_permutation_summary(summary_rows, output_dir)

    print("============================================================")
    print("PERMUTATION SUMMARY")
    print("============================================================")
    print(json.dumps(summary_rows, indent=2))
    print("============================================================")
    print(f"Saved results in: {output_dir}")
    print("============================================================")


if __name__ == "__main__":
    main()
