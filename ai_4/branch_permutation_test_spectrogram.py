#!/usr/bin/env python3
"""
Branch-level permutation test for the VB2025 robust + spectrogram model.

This script does NOT retrain the model. It imports the already-existing training
script, rebuilds the test Dataset/model with the same preprocessing and
spectrogram settings, loads best_model.pt, then evaluates test performance after
permuting one input branch at a time:

  - time branch:        x[:, 0, :, :]
  - FFT branch:         x[:, 1, :, :]
  - spectrogram branch: x_spec

Interpretation:
If permuting a branch increases MAE/MAPE a lot, the trained model relies on that
branch. If the metric barely changes, that branch is probably not helping much.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def import_training_module(train_script: str):
    script_path = Path(train_script).expanduser().resolve()
    if not script_path.exists():
        raise FileNotFoundError(f"Training script not found: {script_path}")

    spec = importlib.util.spec_from_file_location("vb2025_spec_train_module", str(script_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import training script: {script_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_json_if_exists(path: Path) -> Dict:
    if path.exists():
        with open(path, "r") as f:
            return json.load(f)
    return {}


def pick(config: Dict, key: str, default):
    value = config.get(key, default)
    return default if value is None else value


def get_run_config(run_dir: str) -> Dict:
    run_path = Path(run_dir).expanduser().resolve()
    cfg = load_json_if_exists(run_path / "config.json")
    if not cfg:
        print(f"Warning: no config.json found in {run_path}; using CLI/default settings.", flush=True)
    return cfg


def get_checkpoint_path(run_dir: str, checkpoint: str) -> Path:
    if checkpoint:
        ckpt = Path(checkpoint).expanduser().resolve()
    else:
        ckpt = Path(run_dir).expanduser().resolve() / "best_model.pt"
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    return ckpt


def make_loaders_and_model(args, train_mod, config: Dict):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    test_dir = args.test_dir or pick(config, "test_dir", "/projects/genfwiml/models_with_waveforms/testing")
    expected_time = int(pick(config, "expected_time", args.expected_time))

    dc_correction = bool(pick(config, "dc_correction", True))
    if args.no_dc_correction:
        dc_correction = False

    cosine_taper_ms = float(pick(config, "cosine_taper_ms", args.cosine_taper_ms))
    filter_low = float(pick(config, "filter_low", args.filter_low))
    filter_high = float(pick(config, "filter_high", args.filter_high))
    norm_x_excl_receivers = pick(config, "norm_x_excl_receivers", args.norm_x_excl_receivers)
    fft_size_eq_time = bool(pick(config, "fft_size_eq_time", False))

    spec_fs = float(pick(config, "spec_fs", args.spec_fs))
    spec_nperseg = int(pick(config, "spec_nperseg", args.spec_nperseg))
    spec_noverlap = int(pick(config, "spec_noverlap", args.spec_noverlap))
    spec_nfft = int(pick(config, "spec_nfft", args.spec_nfft))
    spec_freq_min = pick(config, "spec_freq_min", args.spec_freq_min)
    spec_freq_max = pick(config, "spec_freq_max", args.spec_freq_max)
    spec_log_scale = float(pick(config, "spec_log_scale", args.spec_log_scale))

    # The training script stores no_spec_normalize as a boolean CLI arg, while its
    # spectrogram_config stores normalize_per_sample. Prefer the latter if present.
    saved_spec_cfg = config.get("spectrogram_config", {}) if isinstance(config.get("spectrogram_config", {}), dict) else {}
    if "normalize_per_sample" in saved_spec_cfg:
        spec_normalize = bool(saved_spec_cfg["normalize_per_sample"])
    else:
        spec_normalize = not bool(pick(config, "no_spec_normalize", False))

    n_spec_freq, n_spec_frames, spec_flat_width = train_mod.spectrogram_shape(
        expected_time=expected_time,
        fs=spec_fs,
        nperseg=spec_nperseg,
        noverlap=spec_noverlap,
        nfft=spec_nfft,
        freq_min=spec_freq_min,
        freq_max=spec_freq_max,
    )

    preprocess_kwargs = {
        "dc_correction": dc_correction,
        "cosine_taper_ms": cosine_taper_ms,
        "filter_low": filter_low,
        "filter_high": filter_high,
        "norm_x_excl_receivers": norm_x_excl_receivers,
        "fft_size_eq_time": fft_size_eq_time,
    }
    spec_dataset_kwargs = {
        "spec_fs": spec_fs,
        "spec_nperseg": spec_nperseg,
        "spec_noverlap": spec_noverlap,
        "spec_nfft": spec_nfft,
        "spec_freq_min": spec_freq_min,
        "spec_freq_max": spec_freq_max,
        "spec_log_scale": spec_log_scale,
        "spec_normalize": spec_normalize,
    }

    test_files = train_mod.discover_hdf5_files(test_dir)
    test_dataset = train_mod.FWIDataset(
        test_files,
        expected_time=expected_time,
        training=False,
        augment=False,
        base_seed=args.seed,
        **preprocess_kwargs,
        **spec_dataset_kwargs,
    )

    loader_common = {
        "num_workers": args.num_workers,
        "pin_memory": torch.cuda.is_available() and device.type == "cuda",
        "drop_last": False,
    }
    if hasattr(train_mod, "seed_worker"):
        loader_common["worker_init_fn"] = train_mod.seed_worker
    if args.num_workers > 0:
        loader_common.update({"persistent_workers": True, "prefetch_factor": args.prefetch_factor})

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        **loader_common,
    )

    model = train_mod.VantasselAndBhochhibhoya2025SpectrogramTorch(
        spec_flat_width=spec_flat_width,
    ).to(device)

    info = {
        "device": str(device),
        "test_dir": test_dir,
        "num_test_files": len(test_files),
        "num_test_samples": len(test_dataset),
        "expected_time": expected_time,
        "preprocess_kwargs": preprocess_kwargs,
        "spectrogram": {
            **spec_dataset_kwargs,
            "n_frequency_bins": n_spec_freq,
            "n_stft_frames": n_spec_frames,
            "flat_width": spec_flat_width,
        },
    }
    return test_loader, model, device, info


def permute_one_branch(x: torch.Tensor, x_spec: torch.Tensor, branch: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return copies with one branch permuted across samples in the current batch."""
    if branch == "baseline":
        return x, x_spec

    bs = x.shape[0]
    if bs < 2:
        return x, x_spec

    perm = torch.randperm(bs, device=x.device)
    xp = x.clone()
    xsp = x_spec.clone()

    if branch == "time":
        xp[:, 0:1, :, :] = xp[perm, 0:1, :, :]
    elif branch == "fft":
        xp[:, 1:2, :, :] = xp[perm, 1:2, :, :]
    elif branch == "spectrogram":
        xsp = xsp[perm, :, :, :]
    elif branch == "time_fft":
        xp = xp[perm, :, :, :]
    elif branch == "time_spectrogram":
        xp[:, 0:1, :, :] = xp[perm, 0:1, :, :]
        xsp = xsp[perm, :, :, :]
    elif branch == "fft_spectrogram":
        xp[:, 1:2, :, :] = xp[perm, 1:2, :, :]
        xsp = xsp[perm, :, :, :]
    elif branch == "all":
        # Same permutation for all branches, so the full input is paired internally,
        # but mismatched to the target y. This is a sanity check, not a single-branch score.
        xp = xp[perm, :, :, :]
        xsp = xsp[perm, :, :, :]
    else:
        raise ValueError(f"Unknown branch: {branch}")

    return xp, xsp


@torch.no_grad()
def evaluate_branch(model, loader, device, metrics_fn, branch: str, max_batches: int = 0) -> Dict:
    model.eval()
    y_true_all: List[np.ndarray] = []
    y_pred_all: List[np.ndarray] = []

    t0 = time.time()
    n_seen = 0

    for batch_idx, (x_pack, y) in enumerate(loader, start=1):
        if max_batches > 0 and batch_idx > max_batches:
            break

        x, x_spec = x_pack
        x = x.to(device, non_blocking=True)
        x_spec = x_spec.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        x_eval, x_spec_eval = permute_one_branch(x, x_spec, branch)
        pred = model(x_eval, x_spec_eval)

        y_true_all.append(y.cpu().numpy())
        y_pred_all.append(pred.cpu().numpy())
        n_seen += int(y.shape[0])

        if batch_idx % 100 == 0:
            elapsed = time.time() - t0
            print(
                f"  {branch:>14s} | batch {batch_idx:05d}/{len(loader):05d} | "
                f"samples={n_seen} | samples/s={n_seen / max(elapsed, 1e-12):.1f}",
                flush=True,
            )

    y_true = np.concatenate(y_true_all, axis=0)
    y_pred = np.concatenate(y_pred_all, axis=0)
    metrics = metrics_fn(y_true, y_pred)
    metrics["num_samples"] = int(y_true.shape[0])
    metrics["branch"] = branch
    return metrics


def write_rows_csv(path: Path, rows: List[Dict], columns: Sequence[str]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in columns})


def summarize_rows(rows: List[Dict], baseline: Dict) -> List[Dict]:
    branches = sorted({r["branch"] for r in rows if r["branch"] != "baseline"})
    out = []
    for branch in branches:
        br = [r for r in rows if r["branch"] == branch]
        mape_vals = np.array([r["mape_percent"] for r in br], dtype=float)
        mae_vals = np.array([r["mae_mps"] for r in br], dtype=float)
        rmse_vals = np.array([r["rmse_mps"] for r in br], dtype=float)
        out.append({
            "branch": branch,
            "num_repeats": len(br),
            "baseline_mape_percent": baseline["mape_percent"],
            "mean_mape_percent": float(np.mean(mape_vals)),
            "std_mape_percent": float(np.std(mape_vals, ddof=1)) if len(mape_vals) > 1 else 0.0,
            "delta_mape_percent": float(np.mean(mape_vals) - baseline["mape_percent"]),
            "baseline_mae_mps": baseline["mae_mps"],
            "mean_mae_mps": float(np.mean(mae_vals)),
            "std_mae_mps": float(np.std(mae_vals, ddof=1)) if len(mae_vals) > 1 else 0.0,
            "delta_mae_mps": float(np.mean(mae_vals) - baseline["mae_mps"]),
            "mean_rmse_mps": float(np.mean(rmse_vals)),
        })
    out.sort(key=lambda r: r["delta_mape_percent"], reverse=True)
    return out


def plot_summary(summary_rows: List[Dict], output_dir: Path) -> None:
    if not summary_rows:
        return
    branches = [r["branch"] for r in summary_rows]
    delta_mape = [r["delta_mape_percent"] for r in summary_rows]
    delta_mae = [r["delta_mae_mps"] for r in summary_rows]

    plt.figure(figsize=(8, 5))
    plt.bar(branches, delta_mape)
    plt.xlabel("Permuted branch")
    plt.ylabel("MAPE increase relative to baseline (%)")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(output_dir / "branch_permutation_delta_mape.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.bar(branches, delta_mae)
    plt.xlabel("Permuted branch")
    plt.ylabel("MAE increase relative to baseline (m/s)")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(output_dir / "branch_permutation_delta_mae.png", dpi=200)
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--run_dir", type=str, required=True, help="Existing training run directory.")
    parser.add_argument("--train_script", type=str, required=True, help="Path to train_vantassel_paper24_preaug_spectrogram_fixed.py.")
    parser.add_argument("--checkpoint", type=str, default="", help="Checkpoint path. Default: run_dir/best_model.pt")
    parser.add_argument("--test_dir", type=str, default="", help="Override test dir. Default: from run config or standard path.")
    parser.add_argument("--output_dir", type=str, default="", help="Output dir. Default: run_dir/branch_permutation_TIMESTAMP")

    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--prefetch_factor", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--cpu", action="store_true")

    parser.add_argument("--num_repeats", type=int, default=3)
    parser.add_argument("--max_batches", type=int, default=0, help="0 means full test set. Use e.g. 20 for debugging.")
    parser.add_argument(
        "--branches",
        type=str,
        nargs="+",
        default=["time", "fft", "spectrogram"],
        choices=["time", "fft", "spectrogram", "time_fft", "time_spectrogram", "fft_spectrogram", "all"],
    )

    # Fallback defaults if config.json is missing or incomplete.
    parser.add_argument("--expected_time", type=int, default=500)
    parser.add_argument("--no_dc_correction", action="store_true")
    parser.add_argument("--cosine_taper_ms", type=float, default=20.0)
    parser.add_argument("--filter_low", type=float, default=20.0)
    parser.add_argument("--filter_high", type=float, default=50.0)
    parser.add_argument("--norm_x_excl_receivers", type=int, nargs="*", default=[11, 12])
    parser.add_argument("--spec_fs", type=float, default=1000.0)
    parser.add_argument("--spec_nperseg", type=int, default=64)
    parser.add_argument("--spec_noverlap", type=int, default=48)
    parser.add_argument("--spec_nfft", type=int, default=64)
    parser.add_argument("--spec_freq_min", type=float, default=None)
    parser.add_argument("--spec_freq_max", type=float, default=None)
    parser.add_argument("--spec_log_scale", type=float, default=100.0)

    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_mod = import_training_module(args.train_script)
    if hasattr(train_mod, "set_seed"):
        train_mod.set_seed(args.seed)

    run_dir = Path(args.run_dir).expanduser().resolve()
    config = get_run_config(str(run_dir))
    checkpoint_path = get_checkpoint_path(str(run_dir), args.checkpoint)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    if args.output_dir:
        output_dir = Path(args.output_dir).expanduser().resolve()
    else:
        output_dir = run_dir / f"branch_permutation_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("============================================================")
    print("BRANCH PERMUTATION TEST: VB2025 + SPECTROGRAM")
    print("============================================================")
    print(f"Run dir        : {run_dir}")
    print(f"Train script   : {Path(args.train_script).resolve()}")
    print(f"Checkpoint     : {checkpoint_path}")
    print(f"Output dir     : {output_dir}")
    print(f"Branches       : {args.branches}")
    print(f"Repeats        : {args.num_repeats}")
    print(f"Max batches    : {args.max_batches if args.max_batches > 0 else 'full test set'}")
    print("============================================================", flush=True)

    test_loader, model, device, info = make_loaders_and_model(args, train_mod, config)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    with open(output_dir / "permutation_config.json", "w") as f:
        json.dump({
            "run_dir": str(run_dir),
            "checkpoint": str(checkpoint_path),
            "train_script": str(Path(args.train_script).resolve()),
            "args": vars(args),
            "loaded_run_config_subset": config,
            "dataset_model_info": info,
        }, f, indent=2)

    print("Running baseline evaluation...", flush=True)
    baseline = evaluate_branch(
        model,
        test_loader,
        device,
        train_mod.regression_metrics_np,
        branch="baseline",
        max_batches=args.max_batches,
    )
    print(
        f"Baseline | MAE={baseline['mae_mps']:.6e} m/s | "
        f"MAPE={baseline['mape_percent']:.3f}% | RMSE={baseline['rmse_mps']:.6e} m/s",
        flush=True,
    )

    rows: List[Dict] = []
    rows.append({"branch": "baseline", "repeat": 0, **baseline, "delta_mape_percent": 0.0, "delta_mae_mps": 0.0})

    for branch in args.branches:
        for repeat in range(1, args.num_repeats + 1):
            # Different random permutation per repeat.
            seed = args.seed + 1009 * repeat + 9176 * (args.branches.index(branch) + 1)
            torch.manual_seed(seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed)

            print(f"Running permutation: branch={branch}, repeat={repeat}/{args.num_repeats}", flush=True)
            metrics = evaluate_branch(
                model,
                test_loader,
                device,
                train_mod.regression_metrics_np,
                branch=branch,
                max_batches=args.max_batches,
            )
            metrics["repeat"] = repeat
            metrics["delta_mape_percent"] = float(metrics["mape_percent"] - baseline["mape_percent"])
            metrics["delta_mae_mps"] = float(metrics["mae_mps"] - baseline["mae_mps"])
            rows.append(metrics)
            print(
                f"  {branch} repeat {repeat} | "
                f"MAE={metrics['mae_mps']:.6e} m/s | "
                f"MAPE={metrics['mape_percent']:.3f}% | "
                f"delta_MAPE={metrics['delta_mape_percent']:.3f}% | "
                f"delta_MAE={metrics['delta_mae_mps']:.6e} m/s",
                flush=True,
            )

    columns = [
        "branch", "repeat", "num_samples",
        "mae_mps", "rmse_mps", "mape_percent", "bias_mps_pred_minus_true", "median_absolute_error_mps", "r2", "pearson_r",
        "delta_mae_mps", "delta_mape_percent",
    ]
    write_rows_csv(output_dir / "branch_permutation_repeats.csv", rows, columns)

    summary_rows = summarize_rows(rows, baseline)
    summary_columns = [
        "branch", "num_repeats",
        "baseline_mape_percent", "mean_mape_percent", "std_mape_percent", "delta_mape_percent",
        "baseline_mae_mps", "mean_mae_mps", "std_mae_mps", "delta_mae_mps", "mean_rmse_mps",
    ]
    write_rows_csv(output_dir / "branch_permutation_summary.csv", summary_rows, summary_columns)

    with open(output_dir / "branch_permutation_results.json", "w") as f:
        json.dump({"baseline": baseline, "repeats": rows, "summary": summary_rows}, f, indent=2)

    plot_summary(summary_rows, output_dir)

    print("============================================================")
    print("PERMUTATION SUMMARY")
    print("Higher delta_MAPE / delta_MAE = branch is more important")
    print("============================================================")
    for row in summary_rows:
        print(
            f"{row['branch']:>18s} | "
            f"delta_MAPE={row['delta_mape_percent']:.3f}% | "
            f"delta_MAE={row['delta_mae_mps']:.6e} m/s | "
            f"mean_MAPE={row['mean_mape_percent']:.3f}%",
            flush=True,
        )
    print(f"Outputs saved in: {output_dir}")


if __name__ == "__main__":
    main()
