#!/usr/bin/env python3
"""
AI-16 noisy-test evaluation, layer-count/noise interaction, and branch permutation.

Model:
    ai_16
    VB2025 proposed time+FFT CNN core
    + true 2D-CNN spectrogram branch
    + branch gates ON
    + auxiliary heads OFF
    + branch dropout OFF
    + no robust preprocessing
    + no training augmentation

Saved run:
    default primary: /projects/genfwiml/meysam/ai_16
    fallback:        /projects/genfwiml/meysam/final_runs/ai_16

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

It also runs branch permutation under each dataset.

Permutation conditions:
    baseline
    permute_time
    permute_fft
    permute_spectrogram
    permute_time_spectrogram
    permute_all

For ai_16:
    - time branch uses x[:,0,:,:]
    - FFT branch uses x[:,1,:,:]
    - spectrogram branch uses x_spec

Therefore:
    permute_time, permute_fft, and permute_spectrogram each measure one branch contribution.
    pairwise permutations show two-branch dependence.
    permute_all should produce the strongest degradation.

The original training script is imported so the model class, FWIDataset, and
spectrogram preprocessing match the ai_16 setup as closely as possible.
"""

from __future__ import annotations

import argparse
import csv
import glob
import importlib.util
import inspect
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
from torch.utils.data import DataLoader


# ============================================================
# Import original training script
# ============================================================

def resolve_train_script(job_dir: Path, explicit_train_script: Optional[str]) -> Path:
    if explicit_train_script:
        p = Path(explicit_train_script)
        if p.exists():
            return p
        raise FileNotFoundError(f"Provided --train_script does not exist: {p}")

    candidates = [
        job_dir / "train_vantassel_spectrogram_2dcnn_no_preproc_noaug.py",
        Path.cwd() / "train_vantassel_spectrogram_2dcnn_no_preproc_noaug.py",
        Path("/projects/genfwiml/meysam/ai_16/train_vantassel_spectrogram_2dcnn_no_preproc_noaug.py"),
        Path("/projects/genfwiml/meysam/final_runs/ai_16/train_vantassel_spectrogram_2dcnn_no_preproc_noaug.py"),
        Path("/projects/genfwiml/meysam/train_vantassel_spectrogram_2dcnn_no_preproc_noaug.py"),
    ]

    for p in candidates:
        if p.exists():
            return p

    raise FileNotFoundError(
        "Could not find train_vantassel_spectrogram_2dcnn_no_preproc_noaug.py. "
        "Pass it explicitly with --train_script."
    )


def import_training_module(train_script: Path):
    spec = importlib.util.spec_from_file_location("ai16_train_module", str(train_script))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import module from {train_script}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def call_with_supported_kwargs(callable_obj, **kwargs):
    sig = inspect.signature(callable_obj)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if has_var_kw:
        return callable_obj(**kwargs)
    accepted = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return callable_obj(**accepted)


# ============================================================
# HDF5 helpers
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


class LayerCounter:
    def __init__(self):
        self.handles: Dict[str, h5py.File] = {}

    def get(self, file_path: str, local_idx: int) -> int:
        if file_path not in self.handles:
            self.handles[file_path] = h5py.File(file_path, "r")
        return get_n_layers_from_open_h5(self.handles[file_path], local_idx)

    def close(self):
        for h in self.handles.values():
            try:
                h.close()
            except Exception:
                pass
        self.handles = {}


# ============================================================
# Checkpoint/model loading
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


def get_spectrogram_shape(module, args) -> Tuple[int, int]:
    if hasattr(module, "spectrogram_shape"):
        out = call_with_supported_kwargs(
            module.spectrogram_shape,
            expected_time=args.expected_time,
            fs=args.spec_fs,
            nperseg=args.spec_nperseg,
            noverlap=args.spec_noverlap,
            nfft=args.spec_nfft,
            freq_min=args.spec_freq_min,
            freq_max=args.spec_freq_max,
        )
        if len(out) >= 2:
            return int(out[0]), int(out[1])

    # Fallback formula using scipy through the training module if available.
    import scipy.signal
    dummy = np.zeros((1, args.expected_time), dtype=np.float32)
    freqs, times, _ = scipy.signal.stft(
        dummy,
        fs=args.spec_fs,
        nperseg=args.spec_nperseg,
        noverlap=args.spec_noverlap,
        nfft=args.spec_nfft,
        axis=-1,
        boundary=None,
        padded=False,
    )
    mask = np.ones_like(freqs, dtype=bool)
    if args.spec_freq_min is not None:
        mask &= freqs >= float(args.spec_freq_min)
    if args.spec_freq_max is not None:
        mask &= freqs <= float(args.spec_freq_max)
    return int(np.sum(mask)), int(len(times))


def load_model(module, checkpoint_path: Path, device: torch.device, args) -> nn.Module:
    if not hasattr(module, "VantasselAndBhochhibhoya2025SpectrogramTorch"):
        raise AttributeError("Training script does not contain VantasselAndBhochhibhoya2025SpectrogramTorch.")

    spec_n_freq, spec_n_frames = get_spectrogram_shape(module, args)
    model = call_with_supported_kwargs(
        module.VantasselAndBhochhibhoya2025SpectrogramTorch,
        spec_n_freq=spec_n_freq,
        spec_n_frames=spec_n_frames,
        use_branch_gates=args.use_branch_gates,
        use_aux_heads=False,
    ).to(device)

    checkpoint = torch_load_checkpoint(checkpoint_path, device)
    state_dict = clean_state_dict_keys(extract_state_dict(checkpoint))

    model.load_state_dict(state_dict, strict=True)
    model.eval()

    print(f"Loaded model class: VantasselAndBhochhibhoya2025SpectrogramTorch")
    print(f"Spectrogram shape : F={spec_n_freq}, frames={spec_n_frames}")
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


def aggregate_from_sample_arrays(
    dataset_name: str,
    severity_multiplier: float,
    condition: str,
    repeat: int,
    sample_mae: np.ndarray,
    sample_rmse: np.ndarray,
    sample_mape: np.ndarray,
    sample_bias: np.ndarray,
    *,
    pixel_metrics: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    if pixel_metrics is None:
        pixel_metrics = {
            "mae_mps": float(np.mean(sample_mae)),
            "rmse_mps": float(np.mean(sample_rmse)),
            "mape_percent": float(np.mean(sample_mape)),
            "bias_mps_pred_minus_true": float(np.mean(sample_bias)),
            "median_absolute_error_mps": None,
            "r2": None,
            "pearson_r": None,
        }

    return {
        "dataset": dataset_name,
        "severity_multiplier": float(severity_multiplier),
        "condition": condition,
        "repeat": int(repeat),
        "num_samples": int(len(sample_mape)),
        **pixel_metrics,
        "mean_sample_mae_mps": float(np.mean(sample_mae)),
        "median_sample_mae_mps": float(np.median(sample_mae)),
        "mean_sample_rmse_mps": float(np.mean(sample_rmse)),
        "median_sample_rmse_mps": float(np.median(sample_rmse)),
        "mean_sample_mape_percent": float(np.mean(sample_mape)),
        "median_sample_mape_percent": float(np.median(sample_mape)),
        "std_sample_mape_percent": float(np.std(sample_mape, ddof=1)) if len(sample_mape) > 1 else 0.0,
        "min_sample_mape_percent": float(np.min(sample_mape)),
        "max_sample_mape_percent": float(np.max(sample_mape)),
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
# Dataset creation
# ============================================================

def make_dataset(module, test_dir: str, args):
    """
    Build the ai_16 test dataset using the original no-preprocessing/no-augmentation
    dataset API from the training script.

    No robust preprocessing is applied here:
        no dc_correction
        no cosine_taper_ms
        no 20-50 Hz bandpass filter

    Test-time augmentation/noise is also off. The noisy test folders are fixed HDF5
    datasets, so the script only reads them and applies the model's normal input
    representation: time, FFT, and/or spectrogram.
    """
    if hasattr(module, "discover_hdf5_files"):
        files = module.discover_hdf5_files(test_dir)
    else:
        files = discover_hdf5_files(test_dir)

    if not hasattr(module, "FWIDataset"):
        raise AttributeError("Training script does not contain FWIDataset.")

    dataset_class = module.FWIDataset

    dataset = call_with_supported_kwargs(
        dataset_class,
        files=files,
        expected_time=args.expected_time,
        training=False,
        augment=False,
        base_seed=args.seed,
        preset=getattr(args, "preset", None),
        normalize_x=args.normalize_x,
        norm_x_excl_receivers=args.norm_x_excl_receivers,
        fft_size_eq_time=False,
        spec_fs=args.spec_fs,
        spec_nperseg=args.spec_nperseg,
        spec_noverlap=args.spec_noverlap,
        spec_nfft=args.spec_nfft,
        spec_freq_min=args.spec_freq_min,
        spec_freq_max=args.spec_freq_max,
        spec_log_scale=args.spec_log_scale,
        spec_normalize=True,
        dc_correction=False,
        cosine_taper_ms=0.0,
        filter_low=20.0,
        filter_high=50.0,
        spec_source="raw_norm",
        spec_filter_low=5.0,
        spec_filter_high=120.0,
        p_flip=0.0,
        p_negate=0.0,
        max_time_shift_ms=0.0,
        enable_jitter=False,
    )

    if not hasattr(dataset, "sample_index"):
        print("WARNING: dataset has no sample_index. Building sample_index independently.")
        dataset.sample_index = build_sample_index(files)

    return dataset, list(dataset.sample_index), files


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


def apply_branch_permutation_pair(
    x: torch.Tensor,
    x_spec: torch.Tensor,
    condition: str,
    rng: np.random.Generator,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    x shape      : (B, 2, 24, 500)
    x_spec shape : (B, 24, F, T_stft)
    """
    if condition == "baseline":
        return x, x_spec

    b = x.shape[0]
    if b <= 1:
        return x, x_spec

    x_perm = x.clone()
    x_spec_perm = x_spec.clone()

    if condition == "permute_time":
        perm = torch.as_tensor(make_derangement(b, rng), dtype=torch.long, device=x.device)
        x_perm[:, 0, :, :] = x[perm, 0, :, :]

    elif condition == "permute_fft":
        perm = torch.as_tensor(make_derangement(b, rng), dtype=torch.long, device=x.device)
        x_perm[:, 1, :, :] = x[perm, 1, :, :]

    elif condition == "permute_spectrogram":
        perm = torch.as_tensor(make_derangement(b, rng), dtype=torch.long, device=x.device)
        x_spec_perm[:, :, :, :] = x_spec[perm, :, :, :]

    elif condition == "permute_time_fft":
        perm = torch.as_tensor(make_derangement(b, rng), dtype=torch.long, device=x.device)
        x_perm[:, 0, :, :] = x[perm, 0, :, :]
        x_perm[:, 1, :, :] = x[perm, 1, :, :]

    elif condition == "permute_time_spectrogram":
        perm = torch.as_tensor(make_derangement(b, rng), dtype=torch.long, device=x.device)
        x_perm[:, 0, :, :] = x[perm, 0, :, :]
        x_spec_perm[:, :, :, :] = x_spec[perm, :, :, :]

    elif condition == "permute_fft_spectrogram":
        perm = torch.as_tensor(make_derangement(b, rng), dtype=torch.long, device=x.device)
        x_perm[:, 1, :, :] = x[perm, 1, :, :]
        x_spec_perm[:, :, :, :] = x_spec[perm, :, :, :]

    elif condition == "permute_all":
        perm = torch.as_tensor(make_derangement(b, rng), dtype=torch.long, device=x.device)
        x_perm[:, :, :, :] = x[perm, :, :, :]
        x_spec_perm[:, :, :, :] = x_spec[perm, :, :, :]

    else:
        raise ValueError(f"Unknown permutation condition: {condition}")

    return x_perm, x_spec_perm


def unpack_batch(batch):
    if not isinstance(batch, (list, tuple)):
        raise ValueError(f"Unsupported batch type: {type(batch)}")
    if len(batch) < 2:
        raise ValueError(f"Expected at least x,y in batch, got length {len(batch)}")

    x_obj = batch[0]
    y = batch[1]

    if not isinstance(x_obj, (list, tuple)) or len(x_obj) != 2:
        raise ValueError("AI-16 dataset should return ((x_time_fft, x_spec), y).")

    return x_obj[0], x_obj[1], y


@torch.no_grad()
def evaluate_dataset_all_conditions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    dataset_name: str,
    severity_multiplier: float,
    sample_index: Sequence[Tuple[str, int]],
    seed: int,
    print_every: int,
    collect_predictions: bool,
    save_baseline_sample_rows: bool,
    branch_conditions: Sequence[str],
    perm_repeats: int,
) -> Tuple[
    Dict[str, object],
    List[Dict[str, object]],
    Optional[np.ndarray],
    Optional[np.ndarray],
    List[Dict[str, object]],
]:
    """
    Efficiently evaluates baseline and all permutation conditions using a single
    pass through the DataLoader, so STFT/HDF5 preprocessing is not repeated
    for every branch-permutation condition.
    """
    model.eval()
    layer_counter = LayerCounter()

    y_true_baseline = []
    y_pred_baseline = []
    baseline_sample_rows: List[Dict[str, object]] = []

    baseline_mae = []
    baseline_rmse = []
    baseline_mape = []
    baseline_bias = []

    # Storage for permutation summaries:
    # key = (condition, repeat), values = list of per-batch arrays
    perm_store = {
        (condition, repeat): {"mae": [], "rmse": [], "mape": [], "bias": []}
        for condition in branch_conditions
        for repeat in ([0] if condition == "baseline" else range(1, perm_repeats + 1))
    }

    global_index = 0

    for batch_idx, batch in enumerate(loader, start=1):
        x, x_spec, y = unpack_batch(batch)

        x = x.to(device, non_blocking=True)
        x_spec = x_spec.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        y_np = y.detach().cpu().numpy()

        # Baseline
        pred = model(x, x_spec)
        if isinstance(pred, (tuple, list)):
            pred = pred[0]
        pred_np = pred.detach().cpu().numpy()

        sm_mae, sm_rmse, sm_mape, sm_bias = sample_metrics_np(y_np, pred_np)

        baseline_mae.append(sm_mae)
        baseline_rmse.append(sm_rmse)
        baseline_mape.append(sm_mape)
        baseline_bias.append(sm_bias)

        perm_store[("baseline", 0)]["mae"].append(sm_mae)
        perm_store[("baseline", 0)]["rmse"].append(sm_rmse)
        perm_store[("baseline", 0)]["mape"].append(sm_mape)
        perm_store[("baseline", 0)]["bias"].append(sm_bias)

        if collect_predictions:
            y_true_baseline.append(y_np.astype(np.float32))
            y_pred_baseline.append(pred_np.astype(np.float32))

        if save_baseline_sample_rows:
            for j in range(len(sm_mape)):
                file_path, local_idx = sample_index[global_index]
                n_layers = layer_counter.get(file_path, int(local_idx))
                baseline_sample_rows.append(
                    {
                        "dataset": dataset_name,
                        "severity_multiplier": float(severity_multiplier),
                        "condition": "baseline",
                        "repeat": 0,
                        "global_index": int(global_index),
                        "file_name": os.path.basename(str(file_path)),
                        "file_path": str(file_path),
                        "local_model_id": int(local_idx),
                        "n_layers": int(n_layers),
                        "sample_mae_mps": float(sm_mae[j]),
                        "sample_rmse_mps": float(sm_rmse[j]),
                        "sample_mape_percent": float(sm_mape[j]),
                        "sample_bias_mps_pred_minus_true": float(sm_bias[j]),
                    }
                )
                global_index += 1
        else:
            global_index += len(sm_mape)

        # Permutation conditions
        for cond_idx, condition in enumerate(branch_conditions):
            if condition == "baseline":
                continue

            for repeat in range(1, perm_repeats + 1):
                condition_seed = int(seed + 1009 * repeat + 7919 * cond_idx + int(severity_multiplier * 10000) + batch_idx)
                rng = np.random.default_rng(condition_seed)

                x_eval, x_spec_eval = apply_branch_permutation_pair(x, x_spec, condition, rng)
                pred_perm = model(x_eval, x_spec_eval)
                if isinstance(pred_perm, (tuple, list)):
                    pred_perm = pred_perm[0]
                pred_perm_np = pred_perm.detach().cpu().numpy()

                pm_mae, pm_rmse, pm_mape, pm_bias = sample_metrics_np(y_np, pred_perm_np)

                perm_store[(condition, repeat)]["mae"].append(pm_mae)
                perm_store[(condition, repeat)]["rmse"].append(pm_rmse)
                perm_store[(condition, repeat)]["mape"].append(pm_mape)
                perm_store[(condition, repeat)]["bias"].append(pm_bias)

        if print_every > 0 and (batch_idx % print_every == 0 or batch_idx == len(loader)):
            print(
                f"{dataset_name:>8s} | batch {batch_idx:05d}/{len(loader):05d} | "
                f"samples={global_index}",
                flush=True,
            )

    layer_counter.close()

    y_true_arr = np.concatenate(y_true_baseline, axis=0) if collect_predictions else None
    y_pred_arr = np.concatenate(y_pred_baseline, axis=0) if collect_predictions else None

    baseline_mae_arr = np.concatenate(baseline_mae, axis=0)
    baseline_rmse_arr = np.concatenate(baseline_rmse, axis=0)
    baseline_mape_arr = np.concatenate(baseline_mape, axis=0)
    baseline_bias_arr = np.concatenate(baseline_bias, axis=0)

    pixel_metrics = aggregate_pixel_metrics(y_true_arr, y_pred_arr) if collect_predictions else None

    baseline_summary = aggregate_from_sample_arrays(
        dataset_name,
        severity_multiplier,
        "baseline",
        0,
        baseline_mae_arr,
        baseline_rmse_arr,
        baseline_mape_arr,
        baseline_bias_arr,
        pixel_metrics=pixel_metrics,
    )

    permutation_repeat_rows = []
    for (condition, repeat), data in perm_store.items():
        mae_arr = np.concatenate(data["mae"], axis=0)
        rmse_arr = np.concatenate(data["rmse"], axis=0)
        mape_arr = np.concatenate(data["mape"], axis=0)
        bias_arr = np.concatenate(data["bias"], axis=0)
        permutation_repeat_rows.append(
            aggregate_from_sample_arrays(
                dataset_name,
                severity_multiplier,
                condition,
                repeat,
                mae_arr,
                rmse_arr,
                mape_arr,
                bias_arr,
                pixel_metrics=pixel_metrics if condition == "baseline" and repeat == 0 else None,
            )
        )

    return baseline_summary, baseline_sample_rows, y_true_arr, y_pred_arr, permutation_repeat_rows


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
    plt.title("AI-16 MAPE versus colored-noise severity")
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
    plt.title("AI-16 layer-count plus noise interaction")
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
    plt.title("AI-16 noisy degradation by layer count")
    plt.legend(ncol=2, fontsize=8)
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=250)
    plt.close()


def plot_branch_importance(delta_rows: List[Dict[str, object]], out_path: Path) -> None:
    if not delta_rows:
        return

    conditions = sorted(set(r["condition"] for r in delta_rows))
    preferred = ["permute_time", "permute_fft", "permute_spectrogram", "permute_time_fft", "permute_time_spectrogram", "permute_fft_spectrogram", "permute_all"]
    conditions = [c for c in preferred if c in conditions] + [c for c in conditions if c not in preferred]

    datasets = sorted(
        set(r["dataset"] for r in delta_rows),
        key=lambda d: min(float(r["severity_multiplier"]) for r in delta_rows if r["dataset"] == d),
    )

    x = np.arange(len(datasets), dtype=float)
    width = min(0.8 / max(len(conditions), 1), 0.18)

    plt.figure(figsize=(12, 6))
    offset_center = (len(conditions) - 1) / 2.0
    for i, cond in enumerate(conditions):
        vals = []
        for ds in datasets:
            match = [r for r in delta_rows if r["dataset"] == ds and r["condition"] == cond]
            vals.append(float(match[0]["delta_mape_percent"]) if match else np.nan)
        plt.bar(x + (i - offset_center) * width, vals, width=width, label=cond)

    plt.axhline(0.0, linewidth=1)
    plt.xticks(x, datasets)
    plt.ylabel("ΔMAPE from baseline (%)")
    plt.xlabel("Test dataset")
    plt.title("AI-16 branch permutation under noisy test data")
    plt.legend(fontsize=8)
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

    for raw in args.test_specs:
        raw = str(raw).strip()

        # This makes the parser robust to accidental blank shell arguments.
        if not raw:
            continue

        parts = raw.split(":", 2)
        if len(parts) != 3:
            raise ValueError(f"Bad --test_specs entry: {raw}. Use name:severity_multiplier:path")

        name, sev, path = parts
        name = name.strip()
        path = path.strip()

        if not name or not path:
            raise ValueError(f"Bad --test_specs entry: {raw}. Use name:severity_multiplier:path")

        specs.append((name, float(sev), path))

    return specs


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--job_dir", type=str, default="/projects/genfwiml/meysam/ai_16")
    parser.add_argument("--train_script", type=str, default=None)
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
    )

    parser.add_argument("--expected_time", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--prefetch_factor", type=int, default=2)
    parser.add_argument("--print_every", type=int, default=20)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=7)

    # Test-time no-preprocessing settings.
    # normalize_x keeps the max-abs input scaling used by this no-preproc/noaug run.
    parser.add_argument("--normalize_x", action="store_true", default=True)
    parser.add_argument("--no_normalize_x", dest="normalize_x", action="store_false")
    parser.add_argument("--norm_x_excl_receivers", type=int, nargs="*", default=[11, 12])

    # Spectrogram settings matching ai_16.
    parser.add_argument("--spec_fs", type=float, default=1000.0)
    parser.add_argument("--spec_nperseg", type=int, default=128)
    parser.add_argument("--spec_noverlap", type=int, default=96)
    parser.add_argument("--spec_nfft", type=int, default=128)
    parser.add_argument("--spec_freq_min", type=float, default=5.0)
    parser.add_argument("--spec_freq_max", type=float, default=150.0)
    parser.add_argument("--spec_log_scale", type=float, default=50.0)
    parser.add_argument("--use_branch_gates", action="store_true", default=True)
    parser.add_argument("--no_branch_gates", dest="use_branch_gates", action="store_false")

    parser.add_argument("--perm_repeats", type=int, default=5)
    parser.add_argument("--skip_branch_permutation", action="store_true")

    parser.add_argument("--save_predictions", action="store_true", default=True)
    parser.add_argument("--no_save_predictions", dest="save_predictions", action="store_false")

    args, unknown = parser.parse_known_args()
    return args


def main():
    args = parse_args()

    job_dir = Path(args.job_dir)
    train_script = resolve_train_script(job_dir, args.train_script)
    checkpoint_path = find_checkpoint(job_dir, args.checkpoint)

    output_dir = Path(args.output_dir) if args.output_dir else job_dir / "noisy_test_evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    dataset_specs = parse_dataset_specs(args)
    branch_conditions = [
        "baseline",
        "permute_time",
        "permute_fft",
        "permute_spectrogram",
        "permute_time_fft",
        "permute_time_spectrogram",
        "permute_fft_spectrogram",
        "permute_all",
    ]

    print("=" * 80)
    print("AI-16 noisy-test evaluation")
    print("VB2025 time+FFT CNN + true 2D spectrogram branch, no preprocessing/no augmentation")
    print(f"Job dir     : {job_dir}")
    print(f"Train script: {train_script}")
    print(f"Checkpoint  : {checkpoint_path}")
    print(f"Output dir  : {output_dir}")
    print(f"Device      : {device}")
    print(f"Datasets    : {dataset_specs}")
    print("=" * 80)

    module = import_training_module(train_script)
    model = load_model(module, checkpoint_path, device, args)

    dataset_summary_rows: List[Dict[str, object]] = []
    baseline_sample_rows_all: List[Dict[str, object]] = []
    permutation_repeat_rows_all: List[Dict[str, object]] = []

    for dataset_name, severity_multiplier, test_dir in dataset_specs:
        print("=" * 80)
        print(f"Evaluating dataset: {dataset_name}")
        print(f"Severity multiplier: {severity_multiplier}")
        print(f"Test dir: {test_dir}")
        print("=" * 80)

        dataset, sample_index, test_files = make_dataset(module, test_dir, args)
        print(f"Test files  : {len(test_files)}")
        print(f"Test samples: {len(dataset)}")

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

        if args.skip_branch_permutation:
            conditions_for_this_run = ["baseline"]
            perm_repeats = 0
        else:
            conditions_for_this_run = branch_conditions
            perm_repeats = args.perm_repeats

        baseline_summary, baseline_sample_rows, y_true, y_pred, perm_rows = evaluate_dataset_all_conditions(
            model,
            loader,
            device,
            dataset_name=dataset_name,
            severity_multiplier=severity_multiplier,
            sample_index=sample_index,
            seed=args.seed,
            print_every=args.print_every,
            collect_predictions=True,
            save_baseline_sample_rows=True,
            branch_conditions=conditions_for_this_run,
            perm_repeats=perm_repeats,
        )

        dataset_summary_rows.append(baseline_summary)
        baseline_sample_rows_all.extend(baseline_sample_rows)
        permutation_repeat_rows_all.extend(perm_rows)

        if args.save_predictions:
            pred_path = output_dir / f"predictions_{dataset_name}.npz"
            np.savez_compressed(
                pred_path,
                y_true=y_true.astype(np.float32),
                y_pred=y_pred.astype(np.float32),
            )
            baseline_summary["prediction_npz"] = str(pred_path)

        try:
            dataset.close()
        except Exception:
            pass

    metrics_csv = output_dir / "metrics_by_dataset.csv"
    sample_csv = output_dir / "sample_metrics_baseline.csv"
    layer_csv = output_dir / "layer_metrics_baseline.csv"

    layer_rows = summarize_layer_rows(baseline_sample_rows_all)

    write_csv(metrics_csv, dataset_summary_rows)
    write_csv(sample_csv, baseline_sample_rows_all)
    write_csv(layer_csv, layer_rows)

    degradation_rows = compute_layer_degradation(layer_rows)
    degradation_csv = output_dir / "layer_noise_degradation_vs_clean.csv"
    write_csv(degradation_csv, degradation_rows)

    perm_repeat_csv = output_dir / "branch_permutation_repeats.csv"
    perm_summary_csv = output_dir / "branch_permutation_summary.csv"
    branch_delta_csv = output_dir / "branch_importance_delta_mape.csv"

    if permutation_repeat_rows_all:
        write_csv(perm_repeat_csv, permutation_repeat_rows_all)
        perm_summary_rows = summarize_permutation_repeats(permutation_repeat_rows_all)
        branch_delta_rows = compute_branch_importance(perm_summary_rows)
        write_csv(perm_summary_csv, perm_summary_rows)
        write_csv(branch_delta_csv, branch_delta_rows)
    else:
        perm_summary_rows = []
        branch_delta_rows = []

    plot_noise_severity_mape(dataset_summary_rows, output_dir / "noise_severity_mape.png")
    plot_layer_noise_interaction(layer_rows, output_dir / "layer_noise_interaction_mape.png")
    plot_layer_degradation(degradation_rows, output_dir / "layer_noise_degradation_vs_clean.png")
    plot_branch_importance(branch_delta_rows, output_dir / "branch_permutation_delta_mape.png")

    run_summary = {
        "model": "ai_16",
        "architecture": "VB2025 time+FFT CNN + true 2D-CNN spectrogram branch, no preprocessing/no augmentation",
        "job_dir": str(job_dir),
        "train_script": str(train_script),
        "checkpoint": str(checkpoint_path),
        "output_dir": str(output_dir),
        "test_preprocessing": {
            "normalize_x": bool(args.normalize_x),
            "dc_correction": False,
            "cosine_taper_ms": 0.0,
            "bandpass_filter": None,
            "norm_x_excl_receivers": list(args.norm_x_excl_receivers),
            "augmentation_used_during_test": False,
            "training_augmentation": False,
            "psd_snr_noise_used_during_test": False,
        },
        "spectrogram": {
            "spec_fs": float(args.spec_fs),
            "spec_nperseg": int(args.spec_nperseg),
            "spec_noverlap": int(args.spec_noverlap),
            "spec_nfft": int(args.spec_nfft),
            "spec_freq_min": float(args.spec_freq_min) if args.spec_freq_min is not None else None,
            "spec_freq_max": float(args.spec_freq_max) if args.spec_freq_max is not None else None,
            "spec_log_scale": float(args.spec_log_scale),
            "use_branch_gates": bool(args.use_branch_gates),
        },
        "datasets": [
            {"name": n, "severity_multiplier": float(s), "test_dir": p}
            for n, s, p in dataset_specs
        ],
        "branch_permutation": {
            "enabled": not bool(args.skip_branch_permutation),
            "perm_repeats": int(args.perm_repeats),
            "conditions": branch_conditions,
            "note": (
                "AI-16 uses time-domain, FFT-amplitude, and spectrogram branches. "
                "permute_time, permute_fft, and permute_spectrogram each measure one branch contribution."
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
    print("DONE: AI-16 noisy-test evaluation")
    print(f"Saved metrics        : {metrics_csv}")
    print(f"Saved sample metrics : {sample_csv}")
    print(f"Saved layer metrics  : {layer_csv}")
    if permutation_repeat_rows_all:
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
