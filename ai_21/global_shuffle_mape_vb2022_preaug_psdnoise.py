#!/usr/bin/env python3
"""
Global input-shuffle permutation test for the Vantassel et al. (2022)
architecture trained with robust preprocessing + PSD/SNR colored-noise augmentation.

This script reports ONLY what the user asked for:
    baseline MAPE
    MAPE after shuffling the whole input waveform
    delta MAPE = shuffled MAPE - baseline MAPE

Important:
- The permutation is applied to the input X only.
- The target Vs image y is NOT shuffled, because MAPE is defined against the true Vs.
- For this 2022 architecture, the model uses only the time-domain channel x[:, 0, :, :].
  Therefore, the default permutation shuffles all 24 x 500 time-domain pixels.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset


def import_training_module(train_script: str):
    train_script = Path(train_script).resolve()
    if not train_script.is_file():
        raise FileNotFoundError(f"Training script not found: {train_script}")

    module_name = f"vb2022_train_module_{abs(hash(str(train_script))) % 10**10}"
    spec = importlib.util.spec_from_file_location(module_name, str(train_script))
    module = importlib.util.module_from_spec(spec)

    old_sys_path = list(sys.path)
    sys.path.insert(0, str(train_script.parent))
    try:
        spec.loader.exec_module(module)  # type: ignore[union-attr]
    finally:
        sys.path = old_sys_path

    return module


def get_state_dict(checkpoint):
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"]
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    if isinstance(checkpoint, dict):
        if any(torch.is_tensor(v) for v in checkpoint.values()):
            return checkpoint
    raise ValueError(f"Unsupported checkpoint format: {type(checkpoint)}")


def strip_module_prefix(state_dict):
    if not any(str(k).startswith("module.") for k in state_dict.keys()):
        return state_dict
    return {str(k).replace("module.", "", 1): v for k, v in state_dict.items()}


def build_test_dataset(train_module, args):
    test_files = train_module.discover_hdf5_files(args.test_dir)

    preprocess_kwargs = {
        "dc_correction": not args.no_dc_correction,
        "cosine_taper_ms": args.cosine_taper_ms,
        "filter_low": args.filter_low,
        "filter_high": args.filter_high,
        "norm_x_excl_receivers": args.norm_x_excl_receivers,
        "fft_size_eq_time": args.fft_size_eq_time,
    }

    dataset = train_module.FWIDataset(
        test_files,
        expected_time=args.expected_time,
        training=False,
        augment=False,
        base_seed=args.seed,
        **preprocess_kwargs,
    )

    if args.max_samples is not None:
        n = min(int(args.max_samples), len(dataset))
        dataset = Subset(dataset, list(range(n)))

    return dataset, test_files, preprocess_kwargs


def load_model(train_module, checkpoint_path: str, device: torch.device):
    checkpoint_path = Path(checkpoint_path).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = train_module.Vantassel2022ArchitectureTorch().to(device)

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)

    state_dict = strip_module_prefix(get_state_dict(checkpoint))
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    return model


def mape_percent_sum_count(y_true: torch.Tensor, y_pred: torch.Tensor, eps: float):
    abs_err = torch.abs(y_pred - y_true)
    denom = torch.clamp(torch.abs(y_true), min=eps)
    mape = abs_err / denom * 100.0
    return float(torch.sum(mape).detach().cpu()), int(mape.numel())


def shuffle_tensor_in_place(flat: torch.Tensor):
    # flat is a 1D view. Shuffle values in place.
    perm = torch.randperm(flat.numel(), device=flat.device)
    shuffled = flat[perm].clone()
    flat.copy_(shuffled)


def shuffle_input(x: torch.Tensor, shuffle_mode: str) -> torch.Tensor:
    """
    x shape: (B, 2, 24, 500)

    shuffle_mode options:
      sample_time_channel:
          For each sample, shuffle all 24 x 500 values of channel 0.
          This is the recommended setting for the 2022 architecture because
          its forward pass uses only x[:, 0, :, :].

      batch_time_channel:
          Shuffle all channel-0 values across the whole batch.

      sample_all_channels:
          For each sample, shuffle all 2 x 24 x 500 values.
          For this architecture this mixes FFT values into the time channel;
          it is more destructive and less physically clean.

      batch_all_channels:
          Shuffle all values across the whole batch and all channels.
          This is the most destructive option.
    """
    out = x.clone()

    if shuffle_mode == "sample_time_channel":
        for i in range(out.shape[0]):
            shuffle_tensor_in_place(out[i, 0].reshape(-1))
        return out

    if shuffle_mode == "batch_time_channel":
        shuffle_tensor_in_place(out[:, 0].reshape(-1))
        return out

    if shuffle_mode == "sample_all_channels":
        for i in range(out.shape[0]):
            shuffle_tensor_in_place(out[i].reshape(-1))
        return out

    if shuffle_mode == "batch_all_channels":
        shuffle_tensor_in_place(out.reshape(-1))
        return out

    raise ValueError(f"Unknown shuffle_mode: {shuffle_mode}")


@torch.no_grad()
def evaluate_mape(model, loader, device: torch.device, eps: float, shuffle_mode: Optional[str] = None, seed: Optional[int] = None):
    if seed is not None:
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))

    total_mape_sum = 0.0
    total_count = 0
    total_images = 0

    for batch_idx, (x, y) in enumerate(loader):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        if shuffle_mode is not None:
            x = shuffle_input(x, shuffle_mode)

        pred = model(x)
        mape_sum, count = mape_percent_sum_count(y, pred, eps=eps)

        total_mape_sum += mape_sum
        total_count += count
        total_images += int(y.shape[0])

    return {
        "mape_percent": total_mape_sum / max(total_count, 1),
        "n_images": total_images,
        "n_pixels": total_count,
    }


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train_script",
        type=str,
        default="/projects/genfwiml/meysam/ai_21/train_vantassel_2022_arch_preaug_same_data_psd_snr_noise.py",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="/projects/genfwiml/meysam/final_runs/ai_21/best_model.pt",
    )
    parser.add_argument(
        "--test_dir",
        type=str,
        default="/projects/genfwiml/models_with_waveforms/testing",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/projects/genfwiml/meysam/permutation_tests_vb2022_global_shuffle",
    )

    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--prefetch_factor", type=int, default=2)
    parser.add_argument("--expected_time", type=int, default=500)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--eps", type=float, default=1e-12)

    parser.add_argument(
        "--shuffle_mode",
        type=str,
        default="sample_time_channel",
        choices=[
            "sample_time_channel",
            "batch_time_channel",
            "sample_all_channels",
            "batch_all_channels",
        ],
    )

    # Robust preprocessing settings, matching the training run.
    parser.add_argument("--no_dc_correction", action="store_true")
    parser.add_argument("--cosine_taper_ms", type=float, default=20.0)
    parser.add_argument("--filter_low", type=float, default=20.0)
    parser.add_argument("--filter_high", type=float, default=50.0)
    parser.add_argument("--norm_x_excl_receivers", type=int, nargs="*", default=[11, 12])
    parser.add_argument("--fft_size_eq_time", action="store_true")

    return parser.parse_args()


def main():
    args = parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 90, flush=True)
    print("GLOBAL INPUT-SHUFFLE PERMUTATION TEST", flush=True)
    print("Only output of interest: delta MAPE = shuffled MAPE - baseline MAPE", flush=True)
    print("=" * 90, flush=True)
    print(f"Device       : {device}", flush=True)
    print(f"Train script : {args.train_script}", flush=True)
    print(f"Checkpoint   : {args.checkpoint}", flush=True)
    print(f"Test dir     : {args.test_dir}", flush=True)
    print(f"Output dir   : {args.output_dir}", flush=True)
    print(f"Shuffle mode : {args.shuffle_mode}", flush=True)
    print(f"Repeats      : {args.repeats}", flush=True)
    print("=" * 90, flush=True)

    train_module = import_training_module(args.train_script)
    dataset, test_files, preprocess_kwargs = build_test_dataset(train_module, args)

    loader_kwargs = {
        "batch_size": args.batch_size,
        "shuffle": False,
        "num_workers": args.num_workers,
        "pin_memory": torch.cuda.is_available(),
        "drop_last": False,
    }
    if args.num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = args.prefetch_factor
        if hasattr(train_module, "seed_worker"):
            loader_kwargs["worker_init_fn"] = train_module.seed_worker

    loader = DataLoader(dataset, **loader_kwargs)

    model = load_model(train_module, args.checkpoint, device=device)

    config = {
        "train_script": args.train_script,
        "checkpoint": args.checkpoint,
        "test_dir": args.test_dir,
        "test_files": test_files,
        "output_dir": args.output_dir,
        "device": str(device),
        "n_test_images": len(dataset),
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "expected_time": args.expected_time,
        "seed": args.seed,
        "repeats": args.repeats,
        "shuffle_mode": args.shuffle_mode,
        "eps": args.eps,
        "preprocess_kwargs": preprocess_kwargs,
        "important_note": "The input X is shuffled. The target Vs y is not shuffled because MAPE is computed against true Vs.",
    }
    with open(output_dir / "global_shuffle_config.json", "w") as f:
        json.dump(config, f, indent=2)

    t0 = time.time()

    print("Computing baseline MAPE...", flush=True)
    baseline = evaluate_mape(
        model,
        loader,
        device=device,
        eps=args.eps,
        shuffle_mode=None,
        seed=args.seed,
    )
    baseline_mape = float(baseline["mape_percent"])
    print(f"Baseline MAPE = {baseline_mape:.6f} %", flush=True)

    rows: List[Dict[str, float]] = []
    for repeat in range(args.repeats):
        repeat_seed = args.seed + 1009 * (repeat + 1)
        print(f"Shuffle repeat {repeat + 1}/{args.repeats} | seed={repeat_seed}", flush=True)

        shuffled = evaluate_mape(
            model,
            loader,
            device=device,
            eps=args.eps,
            shuffle_mode=args.shuffle_mode,
            seed=repeat_seed,
        )
        shuffled_mape = float(shuffled["mape_percent"])
        delta_mape = shuffled_mape - baseline_mape

        row = {
            "repeat": repeat,
            "seed": repeat_seed,
            "n_images": int(shuffled["n_images"]),
            "baseline_mape_percent": baseline_mape,
            "shuffled_mape_percent": shuffled_mape,
            "delta_mape_percent": delta_mape,
        }
        rows.append(row)

        print(
            f"  shuffled MAPE = {shuffled_mape:.6f} % | "
            f"delta MAPE = {delta_mape:.6f} percentage points",
            flush=True,
        )

    long_df = pd.DataFrame(rows)

    summary = {
        "shuffle_mode": args.shuffle_mode,
        "n_images": int(baseline["n_images"]),
        "baseline_mape_percent": baseline_mape,
        "shuffled_mape_percent_mean": float(long_df["shuffled_mape_percent"].mean()),
        "shuffled_mape_percent_std": float(long_df["shuffled_mape_percent"].std(ddof=1)) if len(long_df) > 1 else 0.0,
        "delta_mape_percent_mean": float(long_df["delta_mape_percent"].mean()),
        "delta_mape_percent_std": float(long_df["delta_mape_percent"].std(ddof=1)) if len(long_df) > 1 else 0.0,
        "repeats": int(args.repeats),
        "runtime_seconds": float(time.time() - t0),
    }
    summary_df = pd.DataFrame([summary])

    long_path = output_dir / "global_input_shuffle_mape_long.csv"
    summary_path = output_dir / "global_input_shuffle_mape_summary.csv"
    json_path = output_dir / "global_input_shuffle_mape_summary.json"

    long_df.to_csv(long_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 90, flush=True)
    print("FINAL ANSWER", flush=True)
    print("=" * 90, flush=True)
    print(f"Baseline MAPE                    : {summary['baseline_mape_percent']:.6f} %", flush=True)
    print(f"Shuffled MAPE mean               : {summary['shuffled_mape_percent_mean']:.6f} %", flush=True)
    print(f"MAPE increase mean               : {summary['delta_mape_percent_mean']:.6f} percentage points", flush=True)
    print(f"MAPE increase std                : {summary['delta_mape_percent_std']:.6f} percentage points", flush=True)
    print("=" * 90, flush=True)
    print("Saved:", flush=True)
    print(long_path, flush=True)
    print(summary_path, flush=True)
    print(json_path, flush=True)


if __name__ == "__main__":
    main()
