#!/usr/bin/env python3
"""
Load a trained Vantassel et al. (2022)-style model checkpoint and run
permutation tests on the test set.

This script is designed for the existing Vantassel 2022 no-augmentation code:
    train_vantassel_2022_arch_same_data.py

It DOES NOT retrain the model.
It rebuilds the same dataset/model, loads best_model.pt or another checkpoint,
and measures how test metrics change when one input channel is permuted across
samples in each batch.

Important interpretation for this architecture:
- The dataset returns x with shape (N, 2, 24, 500):
    x[:, 0] = time-domain waveform
    x[:, 1] = FFT-amplitude channel
- The Vantassel 2022 model uses only x[:, 0:1, :, :] and ignores x[:, 1].
- Therefore, permuting the time channel should strongly hurt performance.
- Permuting the FFT channel should have almost no effect; this is expected.

Example:
python run_vb2022_loaded_model_permutation.py \
    --run_dir /projects/genfwiml/fwi_training_runs/vb2022_arch_same_data_noaug_YYYYMMDD_HHMMSS \
    --test_dir /projects/genfwiml/models_with_waveforms/testing \
    --preset paper19_noaug \
    --batch_size 32 \
    --num_workers 8 \
    --perm_repeats 5
"""

import argparse
import csv
import glob
import json
import math
import os
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import h5py
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed: int = 7, deterministic: bool = False):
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


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# ============================================================
# Vs cropping/pooling: target is 20 x 50 in m/s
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


def preprocess_vs(vs_raw):
    vs = np.asarray(vs_raw)
    if vs.ndim == 2:
        vs = vs[None, ...]

    vs = truncate_read_files_vs(vs)
    vs = pooling_multi(vs, kernel_size_2d=(4, 4), method="mean")[0]

    if vs.shape != (20, 50):
        raise ValueError(f"Expected Vs target shape (20,50), got {vs.shape}")
    return vs.astype(np.float32)


# ============================================================
# Waveform handling, matching the no-augmentation Vantassel 2022 code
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
    """Same rFFT scaling used in the training code: rfft * 2/min(T,n)."""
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
# Model architecture: same Vantassel 2022 model as training code
# ============================================================

class VantasselEtAl2022ArchitectureTorch(nn.Module):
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
            self.encoded_shape = tuple(encoded.shape[1:])
            flat_dim = int(encoded.numel())

        self.flatten = nn.Flatten()
        self.decoder = nn.Linear(flat_dim, self.output_shape[0] * self.output_shape[1])

        self.apply(init_keras_he_uniform)

    def forward(self, x):
        assert x.ndim == 4, f"Expected 4D input, got {x.shape}"
        assert x.shape[1:] == self.input_shape, (
            f"Expected input shape (batch,{self.input_shape}), got {x.shape}"
        )

        # This architecture uses only the time-domain channel.
        x_time = x[:, 0:1, :, :]  # (N, 1, 24, 500)

        z = self.encoder(x_time)
        z = self.flatten(z)
        out = self.decoder(z)
        return out.view(-1, self.output_shape[0], self.output_shape[1])


def init_keras_he_uniform(module):
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.kaiming_uniform_(module.weight, a=0.0, mode="fan_in", nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)


# ============================================================
# Dataset
# ============================================================

def discover_hdf5_files(folder):
    files = sorted(glob.glob(os.path.join(folder, "*.hdf5")))
    if len(files) == 0:
        files = sorted(glob.glob(os.path.join(folder, "*.h5")))
    if len(files) == 0:
        raise FileNotFoundError(f"No .hdf5 or .h5 files found in {folder}")
    return files


def build_sample_index(files):
    sample_index = []
    for file_path in files:
        with h5py.File(file_path, "r") as f:
            n_samples = f["data_after_utils"]["waveforms_r30"].shape[0]
        for i in range(n_samples):
            sample_index.append((file_path, i))
    return sample_index


class FWIDataset(Dataset):
    def __init__(
        self,
        files,
        expected_time=500,
        normalize_x=True,
        norm_x_excl_receivers=(11, 12),
        fft_size_eq_time=False,
    ):
        self.files = files
        self.sample_index = build_sample_index(files)
        self.expected_time = expected_time
        self.normalize_x = bool(normalize_x)
        self.norm_x_excl_receivers = tuple(norm_x_excl_receivers)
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
        for handle in self._h5_handles.values():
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

        x_np = make_time_abs_input(
            waveform,
            normalize_x=self.normalize_x,
            norm_x_excl_receivers=self.norm_x_excl_receivers,
            fft_size_eq_time=self.fft_size_eq_time,
        )
        y_np = preprocess_vs(vs_raw)

        return torch.from_numpy(x_np).float(), torch.from_numpy(y_np).float()


# ============================================================
# Metrics and permutation analysis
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


def _permute_input_channel(x, branch_name: str):
    """Permute one input channel across samples in the batch."""
    batch_size = x.shape[0]
    perm = torch.randperm(batch_size, device=x.device)
    x_perm = x.clone()

    if branch_name == "time":
        x_perm[:, 0:1, :, :] = x_perm[perm, 0:1, :, :]
    elif branch_name == "fft":
        x_perm[:, 1:2, :, :] = x_perm[perm, 1:2, :, :]
    elif branch_name == "both":
        x_perm = x_perm[perm, :, :, :]
    else:
        raise ValueError(f"Unknown branch_name={branch_name!r}. Use time, fft, or both.")

    return x_perm


@torch.no_grad()
def evaluate_model(model, loader, device, *, branch_name=None, criterion=None):
    model.eval()
    y_true_all = []
    y_pred_all = []
    total_loss = 0.0
    total_samples = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        if branch_name is not None:
            x = _permute_input_channel(x, branch_name)

        pred = model(x)

        if criterion is not None:
            loss = criterion(pred, y)
            total_loss += float(loss.item()) * y.shape[0]

        total_samples += y.shape[0]
        y_true_all.append(y.cpu().numpy())
        y_pred_all.append(pred.cpu().numpy())

    y_true = np.concatenate(y_true_all, axis=0)
    y_pred = np.concatenate(y_pred_all, axis=0)
    metrics = regression_metrics_np(y_true, y_pred)
    metrics["num_samples"] = int(total_samples)
    if criterion is not None:
        metrics["loss_mae_mps"] = float(total_loss / total_samples)
    return metrics


def summarize_repeats(rows: List[Dict[str, float]], baseline: Dict[str, float]):
    branches = sorted(set(row["branch"] for row in rows))
    summary = []
    for branch in branches:
        b_rows = [r for r in rows if r["branch"] == branch]
        summary.append({
            "branch": branch,
            "baseline_mape_percent": baseline["mape_percent"],
            "mean_permuted_mape_percent": float(np.mean([r["permuted_mape_percent"] for r in b_rows])),
            "std_permuted_mape_percent": float(np.std([r["permuted_mape_percent"] for r in b_rows])),
            "mean_delta_mape_points": float(np.mean([r["delta_mape_points"] for r in b_rows])),
            "std_delta_mape_points": float(np.std([r["delta_mape_points"] for r in b_rows])),
            "mean_relative_mape_increase_percent": float(np.mean([r["relative_mape_increase_percent"] for r in b_rows])),
            "baseline_mae_mps": baseline["mae_mps"],
            "mean_permuted_mae_mps": float(np.mean([r["permuted_mae_mps"] for r in b_rows])),
            "mean_delta_mae_mps": float(np.mean([r["delta_mae_mps"] for r in b_rows])),
        })
    return summary


def write_csv(path: Path, rows: List[Dict]):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def plot_summary(summary_rows: List[Dict], output_dir: Path):
    labels = [row["branch"] for row in summary_rows]

    vals = [row["mean_delta_mape_points"] for row in summary_rows]
    plt.figure(figsize=(8, 5))
    plt.bar(labels, vals)
    plt.ylabel("MAPE increase (percentage points)")
    plt.xlabel("Permuted input channel")
    plt.title("Permutation importance: delta MAPE")
    plt.tight_layout()
    plt.savefig(output_dir / "permutation_delta_mape_points.png", dpi=250)
    plt.close()

    vals = [row["mean_delta_mae_mps"] for row in summary_rows]
    plt.figure(figsize=(8, 5))
    plt.bar(labels, vals)
    plt.ylabel("MAE increase (m/s)")
    plt.xlabel("Permuted input channel")
    plt.title("Permutation importance: delta MAE")
    plt.tight_layout()
    plt.savefig(output_dir / "permutation_delta_mae_mps.png", dpi=250)
    plt.close()


def load_checkpoint_into_model(model, checkpoint_path: Path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        return checkpoint
    if isinstance(checkpoint, dict):
        # Support raw state_dict checkpoints too.
        model.load_state_dict(checkpoint)
        return {"model_state_dict": checkpoint}
    raise ValueError(f"Unsupported checkpoint format in {checkpoint_path}")


# ============================================================
# Main
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--run_dir", type=str, default="", help="Training output directory containing best_model.pt and config.json.")
    parser.add_argument("--checkpoint", type=str, default="", help="Optional explicit checkpoint path. Defaults to run_dir/best_model.pt.")
    parser.add_argument("--test_dir", type=str, default="", help="Test HDF5 directory. Defaults to config.json test_dir or standard project test dir.")
    parser.add_argument("--output_dir", type=str, default="", help="Output directory. Defaults to run_dir/permutation_analysis_loaded_model.")

    parser.add_argument("--preset", type=str, default="", choices=["", "paper19_noaug", "strict_no_preaug"])
    parser.add_argument("--expected_time", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--prefetch_factor", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--perm_repeats", type=int, default=5)
    parser.add_argument(
        "--branches",
        nargs="+",
        default=["time", "fft", "both"],
        choices=["time", "fft", "both"],
        help="Input channels to permute across samples. FFT should have near-zero effect for this 2022 model.",
    )

    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed, deterministic=args.deterministic)

    run_dir = Path(args.run_dir).expanduser().resolve() if args.run_dir else None
    config = {}
    if run_dir is not None:
        config_path = run_dir / "config.json"
        if config_path.exists():
            with open(config_path, "r") as f:
                config = json.load(f)
            print(f"Loaded config: {config_path}")
        else:
            print(f"No config.json found in run_dir: {run_dir}")

    checkpoint_path = Path(args.checkpoint).expanduser().resolve() if args.checkpoint else None
    if checkpoint_path is None:
        if run_dir is None:
            raise ValueError("Provide either --run_dir or --checkpoint.")
        checkpoint_path = run_dir / "best_model.pt"

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    test_dir = args.test_dir or config.get("test_dir", "/projects/genfwiml/models_with_waveforms/testing")
    expected_time = args.expected_time if args.expected_time > 0 else int(config.get("expected_time", 500))
    preset = args.preset or config.get("preset", "paper19_noaug")

    if preset == "paper19_noaug":
        normalize_x = True
    elif preset == "strict_no_preaug":
        normalize_x = False
    else:
        raise ValueError(f"Unknown preset: {preset}")

    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else None
    if output_dir is None:
        if run_dir is not None:
            output_dir = run_dir / "permutation_analysis_loaded_model"
        else:
            output_dir = checkpoint_path.parent / "permutation_analysis_loaded_model"
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("============================================================")
    print("Loaded-model permutation test: Vantassel 2022 noaug architecture")
    print("============================================================")
    print(f"Device       : {device}")
    print(f"Checkpoint   : {checkpoint_path}")
    print(f"Test dir     : {test_dir}")
    print(f"Output dir   : {output_dir}")
    print(f"Preset       : {preset}")
    print(f"Normalize x  : {normalize_x}")
    print(f"Branches     : {args.branches}")
    print(f"Repeats      : {args.perm_repeats}")
    print("============================================================", flush=True)

    test_files = discover_hdf5_files(test_dir)
    test_dataset = FWIDataset(
        test_files,
        expected_time=expected_time,
        normalize_x=normalize_x,
        norm_x_excl_receivers=(11, 12),
        fft_size_eq_time=False,
    )

    loader_common = {
        "num_workers": args.num_workers,
        "pin_memory": torch.cuda.is_available(),
        "drop_last": False,
        "worker_init_fn": seed_worker,
        "shuffle": False,
    }
    if args.num_workers > 0:
        loader_common.update({"persistent_workers": True, "prefetch_factor": args.prefetch_factor})

    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, **loader_common)

    model = VantasselEtAl2022ArchitectureTorch().to(device)
    checkpoint = load_checkpoint_into_model(model, checkpoint_path, device)
    criterion = nn.L1Loss()

    print("Running baseline evaluation...")
    baseline = evaluate_model(model, test_loader, device, branch_name=None, criterion=criterion)

    with open(output_dir / "permutation_baseline.json", "w") as f:
        json.dump(baseline, f, indent=2)

    print("Baseline:")
    print(json.dumps(baseline, indent=2))

    rows = []
    for branch in args.branches:
        for rep in range(1, args.perm_repeats + 1):
            print(f"Running permutation: branch={branch}, repeat={rep}/{args.perm_repeats}", flush=True)
            metrics = evaluate_model(model, test_loader, device, branch_name=branch, criterion=criterion)
            row = {
                "branch": branch,
                "repeat": rep,
                "baseline_mape_percent": baseline["mape_percent"],
                "permuted_mape_percent": metrics["mape_percent"],
                "delta_mape_points": metrics["mape_percent"] - baseline["mape_percent"],
                "relative_mape_increase_percent": 100.0 * (metrics["mape_percent"] - baseline["mape_percent"]) / max(baseline["mape_percent"], 1e-12),
                "baseline_mae_mps": baseline["mae_mps"],
                "permuted_mae_mps": metrics["mae_mps"],
                "delta_mae_mps": metrics["mae_mps"] - baseline["mae_mps"],
                "baseline_rmse_mps": baseline["rmse_mps"],
                "permuted_rmse_mps": metrics["rmse_mps"],
                "delta_rmse_mps": metrics["rmse_mps"] - baseline["rmse_mps"],
                "permuted_r2": metrics["r2"],
            }
            rows.append(row)
            print(json.dumps(row, indent=2), flush=True)

    summary = summarize_repeats(rows, baseline)

    write_csv(output_dir / "permutation_repeats.csv", rows)
    write_csv(output_dir / "permutation_summary.csv", summary)
    with open(output_dir / "permutation_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    plot_summary(summary, output_dir)

    run_info = {
        "checkpoint": str(checkpoint_path),
        "test_dir": test_dir,
        "output_dir": str(output_dir),
        "preset": preset,
        "normalize_x": normalize_x,
        "expected_time": expected_time,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "branches": args.branches,
        "perm_repeats": args.perm_repeats,
        "note": "For this Vantassel 2022 architecture, FFT permutation should have near-zero effect because the model forward pass ignores x[:,1].",
    }
    with open(output_dir / "permutation_run_info.json", "w") as f:
        json.dump(run_info, f, indent=2)

    print("============================================================")
    print("PERMUTATION SUMMARY")
    print("============================================================")
    for row in summary:
        print(
            f"{row['branch']:>6s} | "
            f"delta_MAPE={row['mean_delta_mape_points']:.4f} points | "
            f"relative={row['mean_relative_mape_increase_percent']:.2f}% | "
            f"delta_MAE={row['mean_delta_mae_mps']:.4f} m/s"
        )
    print("============================================================")
    print(f"Saved outputs in: {output_dir}")


if __name__ == "__main__":
    main()
