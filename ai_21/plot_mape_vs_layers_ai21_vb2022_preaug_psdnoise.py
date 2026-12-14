#!/usr/bin/env python3
"""
Plot test-sample MAPE versus number of layers for ai_21.

This script is for the Vantassel et al. 2022-style single time-wavefield CNN
trained with:
    train_vantassel_2022_arch_preaug_same_data_psd_snr_noise.py

Default job folder:
    /projects/genfwiml/meysam/final_runs/ai_21

Training setup:
    - same H5 train/val/test data as VB2025 runs
    - robust preprocessing ON
    - flip/negate/time-shift augmentation used during training
    - original white jitter OFF
    - PSD/SNR colored noise ON during training only
    - 2022-style time-domain architecture
    - FFT channel may be produced by the data pipeline, but the architecture uses the time-domain branch

Test evaluation:
    - clean test data
    - augmentation OFF
    - PSD/SNR colored noise OFF
    - robust preprocessing ON

Layer count:
    n_layers = boundary_data/<model_id>.shape[0] + 1

Outputs:
    <job_dir>/mape_vs_layers_test/
        sample_mape_vs_layers.csv
        mape_by_layers_summary.csv
        mape_vs_n_layers_scatter.png
        mean_mape_vs_n_layers.png
        mape_vs_layers_run_summary.json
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
import scipy.signal

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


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
        job_dir / "train_vantassel_2022_arch_preaug_same_data_psd_snr_noise.py",
        Path.cwd() / "train_vantassel_2022_arch_preaug_same_data_psd_snr_noise.py",
        Path("/projects/genfwiml/meysam/train_vantassel_2022_arch_preaug_same_data_psd_snr_noise.py"),
    ]

    for p in candidates:
        if p.exists():
            return p

    raise FileNotFoundError(
        "Could not find train_vantassel_2022_arch_preaug_same_data_psd_snr_noise.py. "
        "Pass it explicitly with --train_script."
    )


def import_training_module(train_script: Path):
    spec = importlib.util.spec_from_file_location("ai21_train_module", str(train_script))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import module from {train_script}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ============================================================
# Generic helpers for model/dataset loading
# ============================================================

def call_with_supported_kwargs(callable_obj, **kwargs):
    sig = inspect.signature(callable_obj)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())

    if has_var_kw:
        return callable_obj(**kwargs)

    accepted = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return callable_obj(**accepted)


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

    all_pt = sorted(list(job_dir.glob("*.pt")) + list(job_dir.glob("*.pth")))
    if all_pt:
        print("WARNING: checkpoint name was not standard. Using first .pt/.pth file:")
        print(f"    {all_pt[0]}")
        return all_pt[0]

    raise FileNotFoundError(f"No checkpoint .pt/.pth found in {job_dir}")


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

    # Maybe checkpoint itself is a raw state dict.
    return checkpoint


def clean_state_dict_keys(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out = {}

    for k, v in state_dict.items():
        kk = k
        if kk.startswith("module."):
            kk = kk[len("module.") :]
        if kk.startswith("model."):
            kk = kk[len("model.") :]
        out[kk] = v

    return out


def candidate_model_classes(module):
    candidates = []

    for name, obj in inspect.getmembers(module, inspect.isclass):
        try:
            is_module = issubclass(obj, nn.Module)
        except TypeError:
            is_module = False

        if not is_module or obj is nn.Module:
            continue

        low = name.lower()

        # Exclude helper modules/losses.
        if any(token in low for token in ["loss", "scaling", "flatten"]):
            continue

        score = 0
        for token in ["2022", "vantassel", "cnn", "model", "torch", "arch", "wavefield"]:
            if token in low:
                score += 1

        candidates.append((score, name, obj))

    candidates.sort(key=lambda x: (-x[0], x[1]))
    return candidates


def instantiate_candidate_model(model_class, expected_time: int):
    kwargs = dict(
        expected_time=expected_time,
        n_time=expected_time,
        time_samples=expected_time,
        input_time=expected_time,
        expected_receivers=24,
        n_receivers=24,
        input_receivers=24,
        input_channels=1,
        in_channels=1,
        out_shape=(20, 50),
        output_shape=(20, 50),
        target_shape=(20, 50),
    )

    return call_with_supported_kwargs(model_class, **kwargs)


def load_ai21_model(module, checkpoint_path: Path, device: torch.device, expected_time: int):
    checkpoint = torch_load_checkpoint(checkpoint_path, device)

    # Rare case: full model object was saved.
    if isinstance(checkpoint, nn.Module):
        model = checkpoint.to(device)
        model.eval()
        return model

    state_dict = clean_state_dict_keys(extract_state_dict(checkpoint))

    attempts = []

    for score, name, model_class in candidate_model_classes(module):
        try:
            model = instantiate_candidate_model(model_class, expected_time=expected_time).to(device)
            model.load_state_dict(state_dict, strict=True)
            model.eval()
            print(f"Loaded model class: {name}")
            return model
        except Exception as e:
            attempts.append((name, str(e)))

    msg = ["Could not load checkpoint into any nn.Module class from the training script."]
    msg.append("Tried these classes:")
    for name, err in attempts:
        msg.append(f"  - {name}: {err[:500]}")
    msg.append("")
    msg.append("This usually means the class name/constructor is unusual, or the wrong training script was imported.")
    raise RuntimeError("\n".join(msg))


# ============================================================
# HDF5 and layer count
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
# Fallback dataset if imported FWIDataset is unavailable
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
        raise ValueError("Proportion p must be less than 0.5.")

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


def max_abs_normalize_waveform(
    waveform_batch: np.ndarray,
    exclude_receivers: Optional[Sequence[int]] = None,
    eps: float = 1e-12,
) -> np.ndarray:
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


def robust_preprocess_to_time_fft(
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

    t = waveform.shape[-1]
    n_fft = (t * 2 - 1) if fft_size_eq_time else t
    fft_abs = np.abs(rfft_scaled(waveform, n=n_fft)).astype(np.float32)

    out = np.zeros(waveform.shape + (2,), dtype=np.float32)
    out[..., 0] = waveform.astype(np.float32)
    out[..., :fft_abs.shape[-1], 1] = fft_abs

    return np.transpose(out, (0, 3, 1, 2))[0].astype(np.float32)  # (2,24,500)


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


class FallbackH5FWITestDataset(Dataset):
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
        self.sample_index = build_sample_index(self.files)
        self.expected_time = int(expected_time)
        self.dc_correction = bool(dc_correction)
        self.cosine_taper_ms = float(cosine_taper_ms)
        self.filter_low = float(filter_low)
        self.filter_high = float(filter_high)
        self.norm_x_excl_receivers = tuple(int(i) for i in norm_x_excl_receivers)
        self.fft_size_eq_time = bool(fft_size_eq_time)
        self._h5_handles = {}

    def __len__(self):
        return len(self.sample_index)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_h5_handles"] = {}
        return state

    def _get_h5(self, file_path: str):
        handle = self._h5_handles.get(file_path)
        if handle is None:
            handle = h5py.File(file_path, "r")
            self._h5_handles[file_path] = handle
        return handle

    def __getitem__(self, idx):
        file_path, local_idx = self.sample_index[idx]
        f = self._get_h5(file_path)

        waveform_raw = f["data_after_utils"]["waveforms_r30"][local_idx]
        vs_raw = f["data_after_utils"]["vs"][local_idx]

        waveform = sanitize_waveform_shape(waveform_raw, expected_receivers=24, expected_time=self.expected_time)

        x_np = robust_preprocess_to_time_fft(
            waveform,
            dc_correction=self.dc_correction,
            cosine_taper_ms=self.cosine_taper_ms,
            filter_low=self.filter_low,
            filter_high=self.filter_high,
            norm_x_excl_receivers=self.norm_x_excl_receivers,
            fft_size_eq_time=self.fft_size_eq_time,
        )

        y_np = preprocess_vs(vs_raw)

        return torch.from_numpy(x_np).float(), torch.from_numpy(y_np).float()


def make_dataset(module, test_files, args):
    """
    Prefer the exact FWIDataset from the training script. Fall back to an internal
    implementation if FWIDataset is not available.
    """
    if hasattr(module, "FWIDataset"):
        dataset_class = module.FWIDataset

        kwargs = dict(
            files=test_files,
            expected_time=args.expected_time,
            training=False,
            augment=False,
            base_seed=7,
            dc_correction=args.dc_correction,
            cosine_taper_ms=args.cosine_taper_ms,
            filter_low=args.filter_low,
            filter_high=args.filter_high,
            norm_x_excl_receivers=args.norm_x_excl_receivers,
            fft_size_eq_time=bool(args.fft_size_eq_time),
            # Explicitly keep test clean even though training used augmentation/PSD noise.
            p_flip=0.0,
            p_negate=0.0,
            max_time_shift_ms=0.0,
            jitter_pmf=None,
            psd_snr_noise_config=None,
        )

        dataset = call_with_supported_kwargs(dataset_class, **kwargs)

        if hasattr(dataset, "sample_index"):
            return dataset

        print("WARNING: imported FWIDataset has no sample_index. Falling back to internal dataset.")

    return FallbackH5FWITestDataset(
        test_files,
        expected_time=args.expected_time,
        dc_correction=args.dc_correction,
        cosine_taper_ms=args.cosine_taper_ms,
        filter_low=args.filter_low,
        filter_high=args.filter_high,
        norm_x_excl_receivers=args.norm_x_excl_receivers,
        fft_size_eq_time=args.fft_size_eq_time,
    )


# ============================================================
# Batch/forward handling
# ============================================================

def unpack_batch(batch):
    """
    Handles common dataset outputs:
        (x, y)
        ((x, something_else), y)
        (x, x_fft, y)
    """
    if not isinstance(batch, (list, tuple)):
        raise ValueError(f"Unsupported batch type: {type(batch)}")

    if len(batch) == 2:
        x, y = batch
        if isinstance(x, (list, tuple)):
            x = x[0]
        return x, y

    if len(batch) >= 3:
        x = batch[0]
        y = batch[-1]
        if isinstance(x, (list, tuple)):
            x = x[0]
        return x, y

    raise ValueError(f"Unsupported batch structure with length {len(batch)}")


def forward_model(model, x):
    """
    For ai_21, the 2022 architecture should use the time-domain branch only.
    Depending on the training script, x may be:
        (N, 1, 24, 500)
        (N, 2, 24, 500)
    If x has two channels and the model does not accept it, retry with x[:,0:1].
    """
    try:
        out = model(x)
    except Exception as e_full:
        if x.ndim == 4 and x.shape[1] >= 2:
            try:
                out = model(x[:, 0:1, :, :])
            except Exception:
                raise e_full
        else:
            raise e_full

    if isinstance(out, (tuple, list)):
        out = out[0]

    return out


def ensure_prediction_shape(pred: torch.Tensor) -> torch.Tensor:
    if pred.ndim == 2 and pred.shape[1] == 20 * 50:
        return pred.view(-1, 20, 50)

    if pred.ndim == 4 and pred.shape[1] == 1 and pred.shape[2:] == (20, 50):
        return pred[:, 0, :, :]

    if pred.ndim == 3 and pred.shape[1:] == (20, 50):
        return pred

    raise ValueError(f"Unexpected prediction shape: {tuple(pred.shape)}")


# ============================================================
# Metrics and plotting
# ============================================================

def sample_mape_percent(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    denom = np.maximum(np.abs(y_true), eps)
    return np.mean(np.abs(y_pred - y_true) / denom, axis=(1, 2)) * 100.0


def summarize_by_layers(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    groups = defaultdict(list)

    for r in rows:
        groups[int(r["n_layers"])].append(float(r["sample_mape_percent"]))

    summary = []

    for n_layers in sorted(groups):
        vals = np.asarray(groups[n_layers], dtype=float)
        summary.append(
            {
                "n_layers": int(n_layers),
                "count": int(vals.size),
                "mean_mape_percent": float(np.mean(vals)),
                "median_mape_percent": float(np.median(vals)),
                "std_mape_percent": float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0,
                "min_mape_percent": float(np.min(vals)),
                "max_mape_percent": float(np.max(vals)),
            }
        )

    return summary


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"No rows to write for {path}")

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_scatter(rows: List[Dict[str, object]], out_path: Path) -> None:
    n_layers = np.asarray([int(r["n_layers"]) for r in rows], dtype=float)
    mape = np.asarray([float(r["sample_mape_percent"]) for r in rows], dtype=float)

    rng = np.random.default_rng(7)
    x_jitter = n_layers + rng.normal(0.0, 0.045, size=n_layers.shape)

    plt.figure(figsize=(8, 5))
    plt.scatter(x_jitter, mape, s=14, alpha=0.35)
    plt.xlabel("Number of layers")
    plt.ylabel("Sample MAPE (%)")
    plt.title("AI-21 test sample MAPE versus number of layers")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=250)
    plt.close()


def plot_group_mean(summary_rows: List[Dict[str, object]], out_path: Path) -> None:
    layers = np.asarray([int(r["n_layers"]) for r in summary_rows], dtype=float)
    means = np.asarray([float(r["mean_mape_percent"]) for r in summary_rows], dtype=float)
    stds = np.asarray([float(r["std_mape_percent"]) for r in summary_rows], dtype=float)
    counts = np.asarray([int(r["count"]) for r in summary_rows], dtype=float)

    sem = stds / np.sqrt(np.maximum(counts, 1.0))

    plt.figure(figsize=(8, 5))
    plt.errorbar(layers, means, yerr=sem, marker="o", capsize=4)
    plt.xlabel("Number of layers")
    plt.ylabel("Mean sample MAPE (%)")
    plt.title("AI-21 mean test MAPE by number of layers")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=250)
    plt.close()


# ============================================================
# Main
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--job_dir", type=str, default="/projects/genfwiml/meysam/final_runs/ai_21")
    parser.add_argument("--train_script", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--test_dir", type=str, default="/projects/genfwiml/models_with_waveforms/testing")
    parser.add_argument("--output_dir", type=str, default=None)

    parser.add_argument("--expected_time", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--prefetch_factor", type=int, default=2)
    parser.add_argument("--print_every", type=int, default=20)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])

    # Robust preprocessing settings from ai_21 SLURM.
    parser.add_argument("--dc_correction", action="store_true", default=True)
    parser.add_argument("--no_dc_correction", dest="dc_correction", action="store_false")
    parser.add_argument("--cosine_taper_ms", type=float, default=20.0)
    parser.add_argument("--filter_low", type=float, default=20.0)
    parser.add_argument("--filter_high", type=float, default=50.0)
    parser.add_argument("--norm_x_excl_receivers", type=int, nargs="*", default=[11, 12])
    parser.add_argument("--fft_size_eq_time", action="store_true", default=False)

    args, unknown = parser.parse_known_args()
    return args


def main():
    args = parse_args()

    job_dir = Path(args.job_dir)
    train_script = resolve_train_script(job_dir, args.train_script)
    checkpoint_path = find_checkpoint(job_dir, args.checkpoint)

    output_dir = Path(args.output_dir) if args.output_dir else job_dir / "mape_vs_layers_test"
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    print("=" * 80)
    print("AI-21 Vantassel 2022-style CNN with VB2025 preaug + PSD/SNR colored-noise training")
    print("MAPE versus number of layers")
    print(f"Job dir     : {job_dir}")
    print(f"Train script: {train_script}")
    print(f"Checkpoint  : {checkpoint_path}")
    print(f"Test dir    : {args.test_dir}")
    print(f"Output dir  : {output_dir}")
    print(f"Device      : {device}")
    print("=" * 80)

    module = import_training_module(train_script)
    model = load_ai21_model(module, checkpoint_path, device, expected_time=args.expected_time)

    if hasattr(module, "discover_hdf5_files"):
        test_files = module.discover_hdf5_files(args.test_dir)
    else:
        test_files = discover_hdf5_files(args.test_dir)

    print(f"Found test HDF5 files: {len(test_files)}")

    dataset = make_dataset(module, test_files, args)
    print(f"Test samples: {len(dataset)}")

    if hasattr(dataset, "sample_index"):
        sample_index = list(dataset.sample_index)
    else:
        sample_index = build_sample_index(test_files)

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

    layer_counter = LayerCounter()
    rows: List[Dict[str, object]] = []
    global_counter = 0

    model.eval()

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader, start=1):
            x, y = unpack_batch(batch)

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            pred = forward_model(model, x)
            pred = ensure_prediction_shape(pred)

            y_np = y.detach().cpu().numpy()
            pred_np = pred.detach().cpu().numpy()
            batch_mape = sample_mape_percent(y_np, pred_np)

            for j in range(len(batch_mape)):
                file_path, local_idx = sample_index[global_counter]
                n_layers = layer_counter.get(file_path, int(local_idx))

                rows.append(
                    {
                        "global_index": int(global_counter),
                        "file_name": os.path.basename(file_path),
                        "file_path": str(file_path),
                        "local_model_id": int(local_idx),
                        "n_layers": int(n_layers),
                        "sample_mape_percent": float(batch_mape[j]),
                    }
                )

                global_counter += 1

            if args.print_every > 0 and (batch_idx % args.print_every == 0 or batch_idx == len(loader)):
                print(
                    f"batch {batch_idx:05d}/{len(loader):05d} | "
                    f"samples processed = {global_counter}",
                    flush=True,
                )

    layer_counter.close()

    sample_csv = output_dir / "sample_mape_vs_layers.csv"
    summary_csv = output_dir / "mape_by_layers_summary.csv"
    scatter_png = output_dir / "mape_vs_n_layers_scatter.png"
    mean_png = output_dir / "mean_mape_vs_n_layers.png"

    write_csv(sample_csv, rows)

    summary_rows = summarize_by_layers(rows)
    write_csv(summary_csv, summary_rows)

    plot_scatter(rows, scatter_png)
    plot_group_mean(summary_rows, mean_png)

    all_mapes = np.asarray([float(r["sample_mape_percent"]) for r in rows], dtype=float)

    run_summary = {
        "job_dir": str(job_dir),
        "train_script": str(train_script),
        "checkpoint": str(checkpoint_path),
        "test_dir": str(args.test_dir),
        "num_test_samples": int(len(rows)),
        "overall_mean_sample_mape_percent": float(np.mean(all_mapes)),
        "overall_median_sample_mape_percent": float(np.median(all_mapes)),
        "overall_min_sample_mape_percent": float(np.min(all_mapes)),
        "overall_max_sample_mape_percent": float(np.max(all_mapes)),
        "n_layers_min": int(min(int(r["n_layers"]) for r in rows)),
        "n_layers_max": int(max(int(r["n_layers"]) for r in rows)),
        "input_settings": {
            "architecture": "Vantassel 2022-style single time-wavefield CNN",
            "expected_time": int(args.expected_time),
            "robust_preprocessing": True,
            "dc_correction": bool(args.dc_correction),
            "cosine_taper_ms": float(args.cosine_taper_ms),
            "filter_low": float(args.filter_low),
            "filter_high": float(args.filter_high),
            "norm_x_excl_receivers": list(args.norm_x_excl_receivers),
            "fft_channel_produced_by_pipeline": True,
            "architecture_uses_time_domain": True,
            "augmentation_used_during_test": False,
            "psd_snr_noise_used_during_test": False,
            "white_jitter_training": False,
            "psd_snr_colored_noise_training": True,
        },
        "outputs": {
            "sample_csv": str(sample_csv),
            "summary_csv": str(summary_csv),
            "scatter_png": str(scatter_png),
            "mean_png": str(mean_png),
        },
    }

    with open(output_dir / "mape_vs_layers_run_summary.json", "w") as f:
        json.dump(run_summary, f, indent=2)

    print("=" * 80)
    print("Done.")
    print(f"Saved sample CSV : {sample_csv}")
    print(f"Saved summary CSV: {summary_csv}")
    print(f"Saved scatter    : {scatter_png}")
    print(f"Saved mean plot  : {mean_png}")
    print("=" * 80)

    print("Summary by number of layers:")
    for r in summary_rows:
        print(
            f"  layers={r['n_layers']} | count={r['count']} | "
            f"mean MAPE={r['mean_mape_percent']:.3f}% | "
            f"median={r['median_mape_percent']:.3f}% | "
            f"min={r['min_mape_percent']:.3f}% | "
            f"max={r['max_mape_percent']:.3f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
