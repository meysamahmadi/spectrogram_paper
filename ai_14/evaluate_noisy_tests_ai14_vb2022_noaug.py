#!/usr/bin/env python3
"""
AI-14 noisy-test evaluation, layer-count/noise interaction, and branch permutation.

Model:
    ai_14
    Vantassel et al. 2022-style single time-domain CNN
    trained on same 2025 H5 data with paper19_noaug settings.

Saved run:
    /projects/genfwiml/meysam/final_runs/ai_14

This script does NOT train. It loads the saved checkpoint and evaluates:

    clean test, optional
    low colored-noise test
    medium colored-noise test
    high colored-noise test

For each dataset it saves:
    - prediction metrics
    - sample-level metrics
    - layer-count metrics
    - baseline predictions, optional

It also runs branch permutation under each dataset:
    baseline
    permute_time
    permute_fft
    permute_both

For ai_14, the 2022 architecture uses only x[:,0] time-domain channel.
Therefore:
    permute_fft should be a near-no-effect control.
    permute_time should strongly degrade performance.
    permute_both should behave similarly to permute_time.

Default noisy test folders:
    /projects/genfwiml/models_with_waveforms_colored_noise_severity_tests/low/testing
    /projects/genfwiml/models_with_waveforms_colored_noise_severity_tests/medium/testing
    /projects/genfwiml/models_with_waveforms_colored_noise_severity_tests/high/testing
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ============================================================
# HDF5 discovery and target preprocessing
# ============================================================

def discover_hdf5_files(folder: str) -> List[str]:
    files = sorted(glob.glob(os.path.join(folder, "*.hdf5")))
    if not files:
        files = sorted(glob.glob(os.path.join(folder, "*.h5")))
    if not files:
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


def get_n_layers_from_open_h5(f: h5py.File, model_id: int) -> int:
    key = str(int(model_id))

    if "boundary_data" not in f:
        raise KeyError("H5 file does not contain boundary_data group.")

    if key not in f["boundary_data"]:
        raise KeyError(f"boundary_data/{key} not found.")

    shape = f["boundary_data"][key].shape

    if len(shape) != 2:
        raise ValueError(f"Expected boundary_data/{key} to be 2D, got shape {shape}")

    if shape[1] != 61:
        raise ValueError(f"Expected boundary_data/{key}.shape[1] == 61, got shape {shape}")

    return int(shape[0] + 1)


# ============================================================
# AI-14 noaug preprocessing
# ============================================================

def sanitize_waveform_shape(waveform, expected_receivers=24, expected_time=500):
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


def max_abs_normalize_waveform(waveform_batch, exclude_receivers=None, eps=1e-12):
    """
    Normalize each sample by the max absolute value. Relative amplitude between
    traces is preserved. Excluded receivers do not affect the scale.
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


def rfft_scaled(amplitude, n=None):
    """Same rFFT scaling used in the original utility code: rfft * 2/min(T,n)."""
    if n is None:
        n = amplitude.shape[-1]
    fft = np.fft.rfft(amplitude, n=n, axis=-1)
    fft *= 2.0 / min(amplitude.shape[-1], n)
    return fft


def make_time_abs_input(
    waveform_24xt,
    normalize_x=True,
    norm_x_excl_receivers=(11, 12),
    fft_size_eq_time=False,
):
    """
    Create model input as (2, 24, 500):
      channel 0 = time waveform
      channel 1 = absolute rFFT amplitude placed in the first frequency bins

    AI-14 model uses channel 0 only but expects the full 2-channel tensor.
    """
    waveform = waveform_24xt[None, :, :].astype(np.float32)

    if normalize_x:
        waveform_for_time_and_fft = max_abs_normalize_waveform(
            waveform,
            exclude_receivers=list(norm_x_excl_receivers),
        )
    else:
        waveform_for_time_and_fft = waveform

    t = waveform_for_time_and_fft.shape[-1]
    n_fft = (t * 2 - 1) if fft_size_eq_time else t

    fft_abs = np.abs(rfft_scaled(waveform_for_time_and_fft, n=n_fft)).astype(np.float32)

    out = np.zeros(waveform_for_time_and_fft.shape + (2,), dtype=np.float32)
    out[..., 0] = waveform_for_time_and_fft
    out[..., :fft_abs.shape[-1], 1] = fft_abs

    out = out[0]  # (24, 500, 2)
    if out.shape != (24, 500, 2):
        raise ValueError(f"Expected preprocessed input shape (24,500,2), got {out.shape}")

    return np.transpose(out, (2, 0, 1)).astype(np.float32)  # (2, 24, 500)


# ============================================================
# Model architecture
# ============================================================

def init_keras_he_uniform(module):
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.kaiming_uniform_(module.weight, a=0.0, mode="fan_in", nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class VantasselEtAl2022ArchitectureTorch(nn.Module):
    """
    AI-14 Vantassel et al. (2022)-style CNN architecture adapted to:
        input  = (2, 24, 500)
        output = (20, 50)

    It uses only:
        x[:, 0:1, :, :]
    and ignores:
        x[:, 1:2, :, :]
    """
    def __init__(self):
        super().__init__()

        self.name = "VantasselEtAl2022Architecture_same_data"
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
            flat_dim = int(encoded.numel())

        self.flatten = nn.Flatten()
        self.decoder = nn.Linear(flat_dim, self.output_shape[0] * self.output_shape[1])

        self.apply(init_keras_he_uniform)

    def forward(self, x):
        assert x.ndim == 4, f"Expected 4D input, got {x.shape}"
        assert x.shape[1:] == self.input_shape, (
            f"Expected input shape (batch,{self.input_shape}), got {x.shape}"
        )

        x_time = x[:, 0:1, :, :]
        z = self.encoder(x_time)
        z = self.flatten(z)
        out = self.decoder(z)
        return out.view(-1, self.output_shape[0], self.output_shape[1])


# ============================================================
# Dataset
# ============================================================

class AI14Dataset(Dataset):
    def __init__(
        self,
        files: Sequence[str],
        *,
        expected_time: int = 500,
        normalize_x: bool = True,
        norm_x_excl_receivers: Sequence[int] = (11, 12),
        fft_size_eq_time: bool = False,
    ):
        self.files = list(files)
        self.sample_index = build_sample_index(files)
        self.expected_time = int(expected_time)
        self.normalize_x = bool(normalize_x)
        self.norm_x_excl_receivers = tuple(int(i) for i in norm_x_excl_receivers)
        self.fft_size_eq_time = bool(fft_size_eq_time)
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
            raise ValueError("AI-14 expects expected_time=500.")

        x_np = make_time_abs_input(
            waveform,
            normalize_x=self.normalize_x,
            norm_x_excl_receivers=self.norm_x_excl_receivers,
            fft_size_eq_time=self.fft_size_eq_time,
        )
        y_np = preprocess_vs(vs_raw)
        n_layers = get_n_layers_from_open_h5(f, local_idx)

        return (
            torch.from_numpy(x_np).float(),
            torch.from_numpy(y_np).float(),
            int(n_layers),
            os.path.basename(file_path),
            int(local_idx),
        )


# ============================================================
# Checkpoint loading
# ============================================================

def clean_state_dict_keys(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out = {}
    for k, v in state_dict.items():
        kk = k
        if kk.startswith("module."):
            kk = kk[len("module."):]
        if kk.startswith("model."):
            kk = kk[len("model."):]
        out[kk] = v
    return out


def torch_load_checkpoint(checkpoint_path: Path, device: torch.device):
    try:
        return torch.load(str(checkpoint_path), map_location=device, weights_only=False)
    except TypeError:
        return torch.load(str(checkpoint_path), map_location=device)


def extract_state_dict(checkpoint):
    if hasattr(checkpoint, "state_dict"):
        return checkpoint.state_dict()

    if not isinstance(checkpoint, dict):
        raise TypeError(f"Unsupported checkpoint type: {type(checkpoint)}")

    for key in ["model_state_dict", "state_dict", "model"]:
        if key in checkpoint and isinstance(checkpoint[key], dict):
            return checkpoint[key]

    return checkpoint


def find_checkpoint(job_dir: Path, explicit_checkpoint: Optional[str]) -> Path:
    if explicit_checkpoint:
        p = Path(explicit_checkpoint)
        if p.exists():
            return p
        raise FileNotFoundError(f"Provided --checkpoint does not exist: {p}")

    preferred_names = [
        "best_model.pt",
        "best_model.pth",
        "model_best.pt",
        "checkpoint_best.pt",
        "last_model.pt",
        "last_model.pth",
        "checkpoint_last.pt",
    ]

    for name in preferred_names:
        p = job_dir / name
        if p.exists():
            return p

    all_ckpts = sorted(list(job_dir.glob("*.pt")) + list(job_dir.glob("*.pth")))
    if all_ckpts:
        print("WARNING: checkpoint name is nonstandard. Using:")
        print(f"    {all_ckpts[0]}")
        return all_ckpts[0]

    raise FileNotFoundError(f"No checkpoint .pt/.pth found in {job_dir}")


def load_model(checkpoint_path: Path, device: torch.device) -> nn.Module:
    model = VantasselEtAl2022ArchitectureTorch().to(device)
    checkpoint = torch_load_checkpoint(checkpoint_path, device)
    state_dict = clean_state_dict_keys(extract_state_dict(checkpoint))
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


# ============================================================
# Metrics
# ============================================================

def sample_metrics_np(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-12):
    err = y_pred - y_true
    abs_err = np.abs(err)
    mae = np.mean(abs_err, axis=(1, 2))
    rmse = np.sqrt(np.mean(err * err, axis=(1, 2)))
    mape = np.mean(abs_err / np.maximum(np.abs(y_true), eps), axis=(1, 2)) * 100.0
    bias = np.mean(err, axis=(1, 2))
    return mae, rmse, mape, bias


def aggregate_pixel_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, object]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    err = y_pred - y_true
    abs_err = np.abs(err)

    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err * err)))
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


def summarize_layer_rows(sample_rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    groups = defaultdict(list)
    for r in sample_rows:
        groups[(r["dataset"], float(r["severity_multiplier"]), int(r["n_layers"]))].append(r)

    out = []
    for (dataset, severity_multiplier, n_layers) in sorted(groups.keys(), key=lambda x: (x[1], x[2], x[0])):
        rows = groups[(dataset, severity_multiplier, n_layers)]
        mape = np.asarray([float(r["sample_mape_percent"]) for r in rows], dtype=float)
        mae = np.asarray([float(r["sample_mae_mps"]) for r in rows], dtype=float)
        rmse = np.asarray([float(r["sample_rmse_mps"]) for r in rows], dtype=float)

        out.append(
            {
                "dataset": dataset,
                "severity_multiplier": float(severity_multiplier),
                "n_layers": int(n_layers),
                "count": int(len(rows)),
                "mean_sample_mape_percent": float(np.mean(mape)),
                "median_sample_mape_percent": float(np.median(mape)),
                "std_sample_mape_percent": float(np.std(mape, ddof=1)) if len(mape) > 1 else 0.0,
                "min_sample_mape_percent": float(np.min(mape)),
                "max_sample_mape_percent": float(np.max(mape)),
                "mean_sample_mae_mps": float(np.mean(mae)),
                "mean_sample_rmse_mps": float(np.mean(rmse)),
            }
        )
    return out


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# Branch permutation
# ============================================================

def make_derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    if n <= 1:
        return np.arange(n)
    order = rng.permutation(n)
    perm = np.arange(n)
    perm[order] = np.roll(order, 1)
    return perm


def apply_branch_permutation(x: torch.Tensor, condition: str, rng: np.random.Generator) -> torch.Tensor:
    """
    x shape: (B, 2, 24, 500)

    baseline:
        no permutation

    permute_time:
        x[:,0,:,:] is permuted across samples

    permute_fft:
        x[:,1,:,:] is permuted across samples

    permute_both:
        x[:,0,:,:] and x[:,1,:,:] are permuted together across samples
    """
    if condition == "baseline":
        return x

    b = x.shape[0]
    if b <= 1:
        return x

    x_perm = x.clone()

    if condition == "permute_time":
        perm = torch.as_tensor(make_derangement(b, rng), dtype=torch.long, device=x.device)
        x_perm[:, 0, :, :] = x[perm, 0, :, :]
    elif condition == "permute_fft":
        perm = torch.as_tensor(make_derangement(b, rng), dtype=torch.long, device=x.device)
        x_perm[:, 1, :, :] = x[perm, 1, :, :]
    elif condition == "permute_both":
        perm = torch.as_tensor(make_derangement(b, rng), dtype=torch.long, device=x.device)
        x_perm[:, :, :, :] = x[perm, :, :, :]
    else:
        raise ValueError(f"Unknown permutation condition: {condition}")

    return x_perm


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    dataset_name: str,
    severity_multiplier: float,
    condition: str,
    repeat: int,
    seed: int,
    print_every: int,
    collect_predictions: bool,
    collect_sample_rows: bool,
) -> Tuple[Dict[str, object], List[Dict[str, object]], Optional[np.ndarray], Optional[np.ndarray]]:
    model.eval()
    rng = np.random.default_rng(seed)

    y_true_all = []
    y_pred_all = []
    sample_rows = []

    sample_mae_all = []
    sample_rmse_all = []
    sample_mape_all = []
    sample_bias_all = []

    global_index = 0

    for batch_idx, batch in enumerate(loader, start=1):
        x, y, n_layers, file_names, local_indices = batch

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        x_eval = apply_branch_permutation(x, condition=condition, rng=rng)
        pred = model(x_eval)

        y_np = y.detach().cpu().numpy()
        pred_np = pred.detach().cpu().numpy()

        sample_mae, sample_rmse, sample_mape, sample_bias = sample_metrics_np(y_np, pred_np)

        sample_mae_all.append(sample_mae)
        sample_rmse_all.append(sample_rmse)
        sample_mape_all.append(sample_mape)
        sample_bias_all.append(sample_bias)

        if collect_predictions:
            y_true_all.append(y_np.astype(np.float32))
            y_pred_all.append(pred_np.astype(np.float32))

        if collect_sample_rows:
            for j in range(len(sample_mape)):
                sample_rows.append(
                    {
                        "dataset": dataset_name,
                        "severity_multiplier": float(severity_multiplier),
                        "condition": condition,
                        "repeat": int(repeat),
                        "global_index": int(global_index),
                        "file_name": str(file_names[j]),
                        "local_model_id": int(local_indices[j]),
                        "n_layers": int(n_layers[j]),
                        "sample_mae_mps": float(sample_mae[j]),
                        "sample_rmse_mps": float(sample_rmse[j]),
                        "sample_mape_percent": float(sample_mape[j]),
                        "sample_bias_mps_pred_minus_true": float(sample_bias[j]),
                    }
                )
                global_index += 1
        else:
            global_index += len(sample_mape)

        if print_every > 0 and (batch_idx % print_every == 0 or batch_idx == len(loader)):
            print(
                f"{dataset_name:>8s} | {condition:>13s} repeat={repeat:02d} | "
                f"batch {batch_idx:05d}/{len(loader):05d} | samples={global_index}",
                flush=True,
            )

    sample_mae_all = np.concatenate(sample_mae_all, axis=0)
    sample_rmse_all = np.concatenate(sample_rmse_all, axis=0)
    sample_mape_all = np.concatenate(sample_mape_all, axis=0)
    sample_bias_all = np.concatenate(sample_bias_all, axis=0)

    y_true = np.concatenate(y_true_all, axis=0) if collect_predictions else None
    y_pred = np.concatenate(y_pred_all, axis=0) if collect_predictions else None

    if collect_predictions:
        pixel_metrics = aggregate_pixel_metrics(y_true, y_pred)
    else:
        pixel_metrics = {
            "mae_mps": float(np.mean(sample_mae_all)),
            "rmse_mps": float(np.mean(sample_rmse_all)),
            "mape_percent": float(np.mean(sample_mape_all)),
            "bias_mps_pred_minus_true": float(np.mean(sample_bias_all)),
            "median_absolute_error_mps": None,
            "r2": None,
            "pearson_r": None,
        }

    summary = {
        "dataset": dataset_name,
        "severity_multiplier": float(severity_multiplier),
        "condition": condition,
        "repeat": int(repeat),
        "num_samples": int(len(sample_mape_all)),
        **pixel_metrics,
        "mean_sample_mae_mps": float(np.mean(sample_mae_all)),
        "median_sample_mae_mps": float(np.median(sample_mae_all)),
        "mean_sample_rmse_mps": float(np.mean(sample_rmse_all)),
        "median_sample_rmse_mps": float(np.median(sample_rmse_all)),
        "mean_sample_mape_percent": float(np.mean(sample_mape_all)),
        "median_sample_mape_percent": float(np.median(sample_mape_all)),
        "std_sample_mape_percent": float(np.std(sample_mape_all, ddof=1)) if len(sample_mape_all) > 1 else 0.0,
        "min_sample_mape_percent": float(np.min(sample_mape_all)),
        "max_sample_mape_percent": float(np.max(sample_mape_all)),
    }

    return summary, sample_rows, y_true, y_pred


def summarize_permutation_repeats(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    groups = defaultdict(list)
    for r in rows:
        groups[(r["dataset"], float(r["severity_multiplier"]), r["condition"])].append(r)

    out = []
    for key in sorted(groups.keys(), key=lambda x: (x[1], x[0], x[2])):
        dataset, severity_multiplier, condition = key
        vals = groups[key]
        mape = np.asarray([float(r["mean_sample_mape_percent"]) for r in vals], dtype=float)
        mae = np.asarray([float(r["mean_sample_mae_mps"]) for r in vals], dtype=float)
        rmse = np.asarray([float(r["mean_sample_rmse_mps"]) for r in vals], dtype=float)

        out.append(
            {
                "dataset": dataset,
                "severity_multiplier": float(severity_multiplier),
                "condition": condition,
                "num_repeats": int(len(vals)),
                "mean_of_repeat_mape_percent": float(np.mean(mape)),
                "std_of_repeat_mape_percent": float(np.std(mape, ddof=1)) if len(mape) > 1 else 0.0,
                "mean_of_repeat_mae_mps": float(np.mean(mae)),
                "std_of_repeat_mae_mps": float(np.std(mae, ddof=1)) if len(mae) > 1 else 0.0,
                "mean_of_repeat_rmse_mps": float(np.mean(rmse)),
                "std_of_repeat_rmse_mps": float(np.std(rmse, ddof=1)) if len(rmse) > 1 else 0.0,
            }
        )
    return out


def compute_branch_importance(permutation_summary: List[Dict[str, object]]) -> List[Dict[str, object]]:
    by_key = {}
    for r in permutation_summary:
        by_key[(r["dataset"], float(r["severity_multiplier"]), r["condition"])] = r

    out = []
    for r in permutation_summary:
        if r["condition"] == "baseline":
            continue

        key = (r["dataset"], float(r["severity_multiplier"]), "baseline")
        if key not in by_key:
            continue
        base = by_key[key]

        out.append(
            {
                "dataset": r["dataset"],
                "severity_multiplier": float(r["severity_multiplier"]),
                "condition": r["condition"],
                "baseline_mape_percent": float(base["mean_of_repeat_mape_percent"]),
                "permuted_mape_percent": float(r["mean_of_repeat_mape_percent"]),
                "delta_mape_percent": float(r["mean_of_repeat_mape_percent"]) - float(base["mean_of_repeat_mape_percent"]),
                "baseline_mae_mps": float(base["mean_of_repeat_mae_mps"]),
                "permuted_mae_mps": float(r["mean_of_repeat_mae_mps"]),
                "delta_mae_mps": float(r["mean_of_repeat_mae_mps"]) - float(base["mean_of_repeat_mae_mps"]),
            }
        )
    return out


# ============================================================
# Plotting
# ============================================================

def plot_noise_severity_mape(dataset_summary: List[Dict[str, object]], out_path: Path) -> None:
    rows = sorted(dataset_summary, key=lambda r: float(r["severity_multiplier"]))
    x = [float(r["severity_multiplier"]) for r in rows]
    y = [float(r["mean_sample_mape_percent"]) for r in rows]
    labels = [str(r["dataset"]) for r in rows]

    plt.figure(figsize=(8, 5))
    plt.plot(x, y, marker="o")
    for xi, yi, lab in zip(x, y, labels):
        plt.annotate(lab, (xi, yi), textcoords="offset points", xytext=(5, 5), fontsize=8)
    plt.xlabel("Colored-noise severity multiplier")
    plt.ylabel("Mean sample MAPE (%)")
    plt.title("AI-14 MAPE versus colored-noise severity")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=250)
    plt.close()


def plot_layer_noise_interaction(layer_rows: List[Dict[str, object]], out_path: Path) -> None:
    by_layer = defaultdict(list)
    for r in layer_rows:
        by_layer[int(r["n_layers"])].append(r)

    plt.figure(figsize=(9, 6))
    for n_layers in sorted(by_layer):
        rows = sorted(by_layer[n_layers], key=lambda r: float(r["severity_multiplier"]))
        x = [float(r["severity_multiplier"]) for r in rows]
        y = [float(r["mean_sample_mape_percent"]) for r in rows]
        plt.plot(x, y, marker="o", label=f"{n_layers} layers")

    plt.xlabel("Colored-noise severity multiplier")
    plt.ylabel("Mean sample MAPE (%)")
    plt.title("AI-14 layer-count plus noise interaction")
    plt.legend(ncol=2, fontsize=8)
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=250)
    plt.close()


def compute_layer_degradation(layer_rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    clean_by_layer = {}
    for r in layer_rows:
        if str(r["dataset"]).lower() == "clean" or float(r["severity_multiplier"]) == 0.0:
            clean_by_layer[int(r["n_layers"])] = r

    out = []
    if not clean_by_layer:
        return out

    for r in layer_rows:
        if str(r["dataset"]).lower() == "clean" or float(r["severity_multiplier"]) == 0.0:
            continue
        n_layers = int(r["n_layers"])
        if n_layers not in clean_by_layer:
            continue
        base = clean_by_layer[n_layers]
        out.append(
            {
                "dataset": r["dataset"],
                "severity_multiplier": float(r["severity_multiplier"]),
                "n_layers": n_layers,
                "clean_mean_mape_percent": float(base["mean_sample_mape_percent"]),
                "noisy_mean_mape_percent": float(r["mean_sample_mape_percent"]),
                "delta_mape_percent": float(r["mean_sample_mape_percent"]) - float(base["mean_sample_mape_percent"]),
                "relative_delta_mape": (
                    float(r["mean_sample_mape_percent"]) - float(base["mean_sample_mape_percent"])
                ) / max(float(base["mean_sample_mape_percent"]), 1e-12),
            }
        )
    return out


def plot_layer_degradation(degradation_rows: List[Dict[str, object]], out_path: Path) -> None:
    if not degradation_rows:
        return

    by_layer = defaultdict(list)
    for r in degradation_rows:
        by_layer[int(r["n_layers"])].append(r)

    plt.figure(figsize=(9, 6))
    for n_layers in sorted(by_layer):
        rows = sorted(by_layer[n_layers], key=lambda r: float(r["severity_multiplier"]))
        x = [float(r["severity_multiplier"]) for r in rows]
        y = [float(r["delta_mape_percent"]) for r in rows]
        plt.plot(x, y, marker="o", label=f"{n_layers} layers")

    plt.axhline(0.0, linewidth=1)
    plt.xlabel("Colored-noise severity multiplier")
    plt.ylabel("ΔMAPE from clean (%)")
    plt.title("AI-14 noisy degradation by layer count")
    plt.legend(ncol=2, fontsize=8)
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=250)
    plt.close()


def plot_branch_importance(delta_rows: List[Dict[str, object]], out_path: Path) -> None:
    if not delta_rows:
        return

    conditions = ["permute_time", "permute_fft", "permute_both"]
    datasets = sorted(set(r["dataset"] for r in delta_rows), key=lambda d: min(float(r["severity_multiplier"]) for r in delta_rows if r["dataset"] == d))

    x = np.arange(len(datasets), dtype=float)
    width = 0.22

    plt.figure(figsize=(10, 6))
    for i, cond in enumerate(conditions):
        vals = []
        for ds in datasets:
            match = [r for r in delta_rows if r["dataset"] == ds and r["condition"] == cond]
            vals.append(float(match[0]["delta_mape_percent"]) if match else np.nan)
        plt.bar(x + (i - 1) * width, vals, width=width, label=cond)

    plt.axhline(0.0, linewidth=1)
    plt.xticks(x, datasets)
    plt.ylabel("ΔMAPE from baseline (%)")
    plt.xlabel("Test dataset")
    plt.title("AI-14 branch permutation under noisy test data")
    plt.legend()
    plt.grid(True, axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=250)
    plt.close()


# ============================================================
# Main
# ============================================================

def parse_dataset_specs(args) -> List[Tuple[str, float, str]]:
    specs = []

    if args.include_clean:
        specs.append(("clean", 0.0, args.clean_test_dir))

    # name:severity:path
    for raw in args.test_specs:
        parts = raw.split(":", 2)
        if len(parts) != 3:
            raise ValueError(
                f"Bad --test_specs entry: {raw}. Use name:severity_multiplier:path"
            )
        name, sev, path = parts
        specs.append((name, float(sev), path))

    return specs


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--job_dir", type=str, default="/projects/genfwiml/meysam/final_runs/ai_14")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)

    parser.add_argument("--clean_test_dir", type=str, default="/projects/genfwiml/models_with_waveforms/testing")
    parser.add_argument("--include_clean", action="store_true", default=True)
    parser.add_argument("--no_clean", dest="include_clean", action="store_false")

    parser.add_argument(
        "--test_specs",
        type=str,
        nargs="*",
        default=[
            "low:0.5:/projects/genfwiml/models_with_waveforms_colored_noise_severity_tests/low/testing",
            "medium:1.0:/projects/genfwiml/models_with_waveforms_colored_noise_severity_tests/medium/testing",
            "high:2.0:/projects/genfwiml/models_with_waveforms_colored_noise_severity_tests/high/testing",
        ],
        help="Each entry must be name:severity_multiplier:path",
    )

    parser.add_argument("--preset", type=str, default="paper19_noaug", choices=["paper19_noaug", "strict_no_preaug"])
    parser.add_argument("--expected_time", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--prefetch_factor", type=int, default=2)
    parser.add_argument("--print_every", type=int, default=20)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=7)

    parser.add_argument("--perm_repeats", type=int, default=5)
    parser.add_argument("--skip_branch_permutation", action="store_true")

    parser.add_argument("--save_predictions", action="store_true", default=True)
    parser.add_argument("--no_save_predictions", dest="save_predictions", action="store_false")

    args, unknown = parser.parse_known_args()
    return args


def main():
    args = parse_args()

    job_dir = Path(args.job_dir)
    checkpoint_path = find_checkpoint(job_dir, args.checkpoint)
    output_dir = Path(args.output_dir) if args.output_dir else job_dir / "noisy_test_evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    normalize_x = True if args.preset == "paper19_noaug" else False

    dataset_specs = parse_dataset_specs(args)

    print("=" * 80)
    print("AI-14 noisy-test evaluation")
    print("Vantassel 2022-style single time-domain CNN")
    print(f"Job dir     : {job_dir}")
    print(f"Checkpoint  : {checkpoint_path}")
    print(f"Output dir  : {output_dir}")
    print(f"Device      : {device}")
    print(f"Preset      : {args.preset}")
    print(f"Datasets    : {dataset_specs}")
    print("=" * 80)

    model = load_model(checkpoint_path, device)

    dataset_summary_rows: List[Dict[str, object]] = []
    baseline_sample_rows_all: List[Dict[str, object]] = []
    permutation_repeat_rows: List[Dict[str, object]] = []

    for dataset_name, severity_multiplier, test_dir in dataset_specs:
        print("=" * 80)
        print(f"Evaluating dataset: {dataset_name}")
        print(f"Severity multiplier: {severity_multiplier}")
        print(f"Test dir: {test_dir}")
        print("=" * 80)

        test_files = discover_hdf5_files(test_dir)
        dataset = AI14Dataset(
            test_files,
            expected_time=args.expected_time,
            normalize_x=normalize_x,
            norm_x_excl_receivers=(11, 12),
            fft_size_eq_time=False,
        )

        loader_kwargs = dict(
            dataset=dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            drop_last=False,
        )
        if args.num_workers > 0:
            loader_kwargs["prefetch_factor"] = args.prefetch_factor
            loader_kwargs["persistent_workers"] = True

        loader = DataLoader(**loader_kwargs)

        # Baseline prediction and metrics.
        baseline_summary, baseline_sample_rows, y_true, y_pred = evaluate_model(
            model,
            loader,
            device,
            dataset_name=dataset_name,
            severity_multiplier=severity_multiplier,
            condition="baseline",
            repeat=0,
            seed=args.seed,
            print_every=args.print_every,
            collect_predictions=True,
            collect_sample_rows=True,
        )

        dataset_summary_rows.append(baseline_summary)
        baseline_sample_rows_all.extend(baseline_sample_rows)

        if args.save_predictions:
            pred_path = output_dir / f"predictions_{dataset_name}.npz"
            np.savez_compressed(
                pred_path,
                y_true=y_true.astype(np.float32),
                y_pred=y_pred.astype(np.float32),
            )
            baseline_summary["prediction_npz"] = str(pred_path)

        # Branch permutation under this dataset.
        if not args.skip_branch_permutation:
            permutation_repeat_rows.append(baseline_summary.copy())

            conditions = ["permute_time", "permute_fft", "permute_both"]
            for cond_idx, condition in enumerate(conditions):
                for repeat in range(1, args.perm_repeats + 1):
                    condition_seed = int(args.seed + 1009 * repeat + 7919 * cond_idx + int(severity_multiplier * 10000))
                    perm_summary, _, _, _ = evaluate_model(
                        model,
                        loader,
                        device,
                        dataset_name=dataset_name,
                        severity_multiplier=severity_multiplier,
                        condition=condition,
                        repeat=repeat,
                        seed=condition_seed,
                        print_every=args.print_every,
                        collect_predictions=False,
                        collect_sample_rows=False,
                    )
                    permutation_repeat_rows.append(perm_summary)

        try:
            dataset.close()
        except Exception:
            pass

    # Save baseline summaries.
    metrics_csv = output_dir / "metrics_by_dataset.csv"
    sample_csv = output_dir / "sample_metrics_baseline.csv"
    layer_csv = output_dir / "layer_metrics_baseline.csv"

    layer_rows = summarize_layer_rows(baseline_sample_rows_all)

    write_csv(metrics_csv, dataset_summary_rows)
    write_csv(sample_csv, baseline_sample_rows_all)
    write_csv(layer_csv, layer_rows)

    # Layer-count + noise degradation from clean.
    degradation_rows = compute_layer_degradation(layer_rows)
    degradation_csv = output_dir / "layer_noise_degradation_vs_clean.csv"
    write_csv(degradation_csv, degradation_rows)

    # Branch permutation summaries.
    perm_repeat_csv = output_dir / "branch_permutation_repeats.csv"
    perm_summary_csv = output_dir / "branch_permutation_summary.csv"
    branch_delta_csv = output_dir / "branch_importance_delta_mape.csv"

    if permutation_repeat_rows:
        write_csv(perm_repeat_csv, permutation_repeat_rows)
        perm_summary_rows = summarize_permutation_repeats(permutation_repeat_rows)
        branch_delta_rows = compute_branch_importance(perm_summary_rows)
        write_csv(perm_summary_csv, perm_summary_rows)
        write_csv(branch_delta_csv, branch_delta_rows)
    else:
        perm_summary_rows = []
        branch_delta_rows = []

    # Plots.
    plot_noise_severity_mape(dataset_summary_rows, output_dir / "noise_severity_mape.png")
    plot_layer_noise_interaction(layer_rows, output_dir / "layer_noise_interaction_mape.png")
    plot_layer_degradation(degradation_rows, output_dir / "layer_noise_degradation_vs_clean.png")
    plot_branch_importance(branch_delta_rows, output_dir / "branch_permutation_delta_mape.png")

    run_summary = {
        "model": "ai_14",
        "architecture": "Vantassel et al. 2022-style single time-domain CNN",
        "job_dir": str(job_dir),
        "checkpoint": str(checkpoint_path),
        "output_dir": str(output_dir),
        "preset": str(args.preset),
        "normalize_x": bool(normalize_x),
        "datasets": [
            {"name": n, "severity_multiplier": float(s), "test_dir": p}
            for n, s, p in dataset_specs
        ],
        "branch_permutation": {
            "enabled": not bool(args.skip_branch_permutation),
            "perm_repeats": int(args.perm_repeats),
            "conditions": ["baseline", "permute_time", "permute_fft", "permute_both"],
            "note": (
                "AI-14 uses only the time-domain channel. "
                "permute_fft is expected to be a near-no-effect control."
            ),
        },
        "outputs": {
            "metrics_by_dataset": str(metrics_csv),
            "sample_metrics_baseline": str(sample_csv),
            "layer_metrics_baseline": str(layer_csv),
            "layer_noise_degradation_vs_clean": str(degradation_csv),
            "branch_permutation_repeats": str(perm_repeat_csv),
            "branch_permutation_summary": str(perm_summary_csv),
            "branch_importance_delta_mape": str(branch_delta_csv),
            "noise_severity_mape_plot": str(output_dir / "noise_severity_mape.png"),
            "layer_noise_interaction_plot": str(output_dir / "layer_noise_interaction_mape.png"),
            "layer_noise_degradation_plot": str(output_dir / "layer_noise_degradation_vs_clean.png"),
            "branch_permutation_plot": str(output_dir / "branch_permutation_delta_mape.png"),
        },
    }

    with open(output_dir / "noisy_test_evaluation_run_summary.json", "w") as f:
        json.dump(run_summary, f, indent=2)

    print("=" * 80)
    print("DONE: AI-14 noisy-test evaluation")
    print(f"Saved metrics        : {metrics_csv}")
    print(f"Saved sample metrics : {sample_csv}")
    print(f"Saved layer metrics  : {layer_csv}")
    if permutation_repeat_rows:
        print(f"Saved permutation    : {perm_summary_csv}")
    print(f"Output directory     : {output_dir}")
    print("=" * 80)

    print("Dataset-level MAPE:")
    for r in dataset_summary_rows:
        print(
            f"  {r['dataset']:>8s} | severity={float(r['severity_multiplier']):.2f} | "
            f"mean sample MAPE={float(r['mean_sample_mape_percent']):.3f}% | "
            f"pixel MAPE={float(r['mape_percent']):.3f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
