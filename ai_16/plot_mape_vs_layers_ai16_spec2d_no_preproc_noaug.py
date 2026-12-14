#!/usr/bin/env python3
"""
Plot test-sample MAPE versus number of layers for ai_16.

This script is for the VB2025 time+FFT+true 2D spectrogram model trained with:
    train_vantassel_spectrogram_2dcnn_no_preproc_noaug.py

Default job folder:
    /projects/genfwiml/meysam/final_runs/ai_16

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
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import h5py
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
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


# ============================================================
# Checkpoint loading
# ============================================================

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
        # Rare case: full model object was saved.
        return checkpoint.state_dict()

    if not isinstance(checkpoint, dict):
        raise TypeError(f"Unsupported checkpoint type: {type(checkpoint)}")

    for key in ["model_state_dict", "state_dict", "model"]:
        if key in checkpoint and isinstance(checkpoint[key], dict):
            return checkpoint[key]

    # Maybe the checkpoint itself is a raw state dict.
    return checkpoint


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


def load_ai16_model(
    module,
    checkpoint_path: Path,
    device: torch.device,
    *,
    spec_n_freq: int,
    spec_n_frames: int,
    use_branch_gates: bool,
    use_aux_heads: bool,
):
    if not hasattr(module, "VantasselAndBhochhibhoya2025SpectrogramTorch"):
        raise AttributeError(
            "Imported training script does not contain "
            "VantasselAndBhochhibhoya2025SpectrogramTorch."
        )

    model = module.VantasselAndBhochhibhoya2025SpectrogramTorch(
        spec_n_freq=spec_n_freq,
        spec_n_frames=spec_n_frames,
        use_branch_gates=use_branch_gates,
        use_aux_heads=use_aux_heads,
    ).to(device)

    checkpoint = torch_load_checkpoint(checkpoint_path, device)
    state_dict = clean_state_dict_keys(extract_state_dict(checkpoint))

    missing, unexpected = model.load_state_dict(state_dict, strict=False)

    # For this model, strict loading should normally have no missing/unexpected keys.
    # Use a clear error if major model weights do not match.
    serious_missing = [k for k in missing if not k.startswith("_")]
    serious_unexpected = [k for k in unexpected if not k.startswith("_")]

    if serious_missing or serious_unexpected:
        print("WARNING: state_dict did not load perfectly with strict=False.")
        print(f"Missing keys    : {serious_missing[:20]}")
        print(f"Unexpected keys : {serious_unexpected[:20]}")
        print("Trying strict=True now to fail loudly if this is the wrong architecture.")
        model.load_state_dict(state_dict, strict=True)

    model.eval()
    return model


# ============================================================
# Layer count and metrics
# ============================================================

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


def sample_mape_percent(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Sample-level MAPE.
    y_true/y_pred shape: (N, 20, 50)
    returns shape: (N,)
    """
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
    plt.title("AI-16 test sample MAPE versus number of layers")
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
    plt.title("AI-16 mean test MAPE by number of layers")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=250)
    plt.close()


# ============================================================
# Main
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--job_dir", type=str, default="/projects/genfwiml/meysam/final_runs/ai_16")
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

    # No-preproc/noaug input settings from the original ai_16 SLURM.
    parser.add_argument("--normalize_x", action="store_true", default=True)
    parser.add_argument("--no_normalize_x", action="store_true")
    parser.add_argument("--norm_x_excl_receivers", type=int, nargs="*", default=[11, 12])
    parser.add_argument("--fft_size_eq_time", action="store_true", default=False)

    # Spectrogram branch settings from the original ai_16 SLURM.
    parser.add_argument("--spec_fs", type=float, default=1000.0)
    parser.add_argument("--spec_nperseg", type=int, default=128)
    parser.add_argument("--spec_noverlap", type=int, default=96)
    parser.add_argument("--spec_nfft", type=int, default=128)
    parser.add_argument("--spec_freq_min", type=float, default=5.0)
    parser.add_argument("--spec_freq_max", type=float, default=150.0)
    parser.add_argument("--spec_log_scale", type=float, default=50.0)
    parser.add_argument("--no_spec_normalize", action="store_true")

    # Architecture contribution settings from the original ai_16 SLURM.
    parser.add_argument("--use_branch_gates", action="store_true", default=True)
    parser.add_argument("--no_branch_gates", action="store_true")
    parser.add_argument("--use_aux_heads", action="store_true", default=False)
    parser.add_argument("--no_aux_heads", action="store_true", default=True)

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

    normalize_x = bool(args.normalize_x and not args.no_normalize_x)
    spec_normalize = not args.no_spec_normalize
    use_branch_gates = bool(args.use_branch_gates and not args.no_branch_gates)
    use_aux_heads = bool(args.use_aux_heads and not args.no_aux_heads)

    print("=" * 80)
    print("AI-16 VB2025 time+FFT+true 2D spectrogram no-preproc/noaug")
    print("MAPE versus number of layers")
    print(f"Job dir     : {job_dir}")
    print(f"Train script: {train_script}")
    print(f"Checkpoint  : {checkpoint_path}")
    print(f"Test dir    : {args.test_dir}")
    print(f"Output dir  : {output_dir}")
    print(f"Device      : {device}")
    print("=" * 80)

    module = import_training_module(train_script)

    n_spec_freq, n_spec_frames, spec_flat_width = module.spectrogram_shape(
        expected_time=args.expected_time,
        fs=args.spec_fs,
        nperseg=args.spec_nperseg,
        noverlap=args.spec_noverlap,
        nfft=args.spec_nfft,
        freq_min=args.spec_freq_min,
        freq_max=args.spec_freq_max,
    )

    print(f"Spectrogram bins   : {n_spec_freq}")
    print(f"Spectrogram frames : {n_spec_frames}")
    print(f"Spectrogram F*T    : {spec_flat_width}")

    model = load_ai16_model(
        module,
        checkpoint_path,
        device,
        spec_n_freq=n_spec_freq,
        spec_n_frames=n_spec_frames,
        use_branch_gates=use_branch_gates,
        use_aux_heads=use_aux_heads,
    )

    test_files = module.discover_hdf5_files(args.test_dir)
    print(f"Found test HDF5 files: {len(test_files)}")

    test_dataset = module.FWIDataset(
        test_files,
        expected_time=args.expected_time,
        training=False,
        augment=False,
        base_seed=7,
        normalize_x=normalize_x,
        norm_x_excl_receivers=args.norm_x_excl_receivers,
        fft_size_eq_time=bool(args.fft_size_eq_time),
        spec_fs=args.spec_fs,
        spec_nperseg=args.spec_nperseg,
        spec_noverlap=args.spec_noverlap,
        spec_nfft=args.spec_nfft,
        spec_freq_min=args.spec_freq_min,
        spec_freq_max=args.spec_freq_max,
        spec_log_scale=args.spec_log_scale,
        spec_normalize=spec_normalize,
    )

    print(f"Test samples: {len(test_dataset)}")

    loader_kwargs = dict(
        dataset=test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    if args.num_workers > 0:
        loader_kwargs["prefetch_factor"] = args.prefetch_factor
        loader_kwargs["persistent_workers"] = True

    test_loader = DataLoader(**loader_kwargs)

    rows: List[Dict[str, object]] = []
    layer_counter = LayerCounter()
    global_index = 0

    model.eval()

    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader, start=1):
            inputs, y = batch
            x, x_spec = inputs

            x = x.to(device, non_blocking=True)
            x_spec = x_spec.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            pred = model(x, x_spec)

            y_np = y.detach().cpu().numpy()
            pred_np = pred.detach().cpu().numpy()
            batch_mape = sample_mape_percent(y_np, pred_np)

            batch_size_actual = len(batch_mape)

            for j in range(batch_size_actual):
                file_path, local_idx = test_dataset.sample_index[global_index]
                n_layers = layer_counter.get(file_path, int(local_idx))

                rows.append(
                    {
                        "global_index": int(global_index),
                        "file_name": os.path.basename(file_path),
                        "file_path": str(file_path),
                        "local_model_id": int(local_idx),
                        "n_layers": int(n_layers),
                        "sample_mape_percent": float(batch_mape[j]),
                    }
                )

                global_index += 1

            if args.print_every > 0 and (batch_idx % args.print_every == 0 or batch_idx == len(test_loader)):
                print(
                    f"batch {batch_idx:05d}/{len(test_loader):05d} | "
                    f"samples processed = {global_index}",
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
            "normalize_x": bool(normalize_x),
            "norm_x_excl_receivers": list(args.norm_x_excl_receivers),
            "fft_size_eq_time": bool(args.fft_size_eq_time),
        },
        "spectrogram_settings": {
            "spec_fs": float(args.spec_fs),
            "spec_nperseg": int(args.spec_nperseg),
            "spec_noverlap": int(args.spec_noverlap),
            "spec_nfft": int(args.spec_nfft),
            "spec_freq_min": float(args.spec_freq_min),
            "spec_freq_max": float(args.spec_freq_max),
            "spec_log_scale": float(args.spec_log_scale),
            "spec_normalize": bool(spec_normalize),
            "n_spec_freq": int(n_spec_freq),
            "n_spec_frames": int(n_spec_frames),
        },
        "architecture_settings": {
            "use_branch_gates": bool(use_branch_gates),
            "use_aux_heads": bool(use_aux_heads),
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
