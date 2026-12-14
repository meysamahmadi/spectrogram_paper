#!/usr/bin/env python3
"""
Real-field inference for the Vantassel & Bhochhibhoya (2025) proposed
no-augmentation / paper19-style PyTorch model.

This script loads a trained checkpoint from a previous run, preprocesses real
field waveform .npy files using the same time+absolute-FFT input recipe as the
paper19_noaug training code, predicts 20 x 50 Vs images, and saves PNG/NPY
outputs.

Important:
- This is real-field INFERENCE, not true evaluation, unless a reference 20x50 Vs
  image is provided. Real field data normally has no ground-truth 20x50 Vs label.
- For the VT field example, the Lisousi/3D-to-2D corrected waveform is usually
  the more appropriate input than raw waveform.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn


# ============================================================
# Waveform preprocessing copied to match paper19_noaug training
# ============================================================

def standardize_waveform_samples(array, expected_receivers=24):
    """
    Convert common real-field .npy shapes into a batch of waveforms.

    Accepted shapes after squeeze:
      (24, T)
      (T, 24)
      (N, 24, T)
      (N, T, 24)
      (24, T, N)   interpreted as N samples
    """
    arr = np.asarray(array)
    arr = np.squeeze(arr)

    samples = []

    if arr.ndim == 2:
        if arr.shape[0] == expected_receivers:
            samples = [arr]
        elif arr.shape[1] == expected_receivers:
            samples = [arr.T]
        else:
            raise ValueError(
                f"Cannot identify receiver dimension in 2D array {arr.shape}. "
                f"One dimension must be {expected_receivers}."
            )

    elif arr.ndim == 3:
        # N, 24, T
        if arr.shape[1] == expected_receivers:
            samples = [arr[i] for i in range(arr.shape[0])]
        # N, T, 24
        elif arr.shape[2] == expected_receivers:
            samples = [arr[i].T for i in range(arr.shape[0])]
        # 24, T, N
        elif arr.shape[0] == expected_receivers:
            samples = [arr[:, :, i] for i in range(arr.shape[2])]
        else:
            raise ValueError(
                f"Cannot identify receiver dimension in 3D array {arr.shape}. "
                f"One dimension must be {expected_receivers}."
            )
    else:
        raise ValueError(f"Expected 2D or 3D real-field array after squeeze, got {arr.shape}")

    clean = []
    for s in samples:
        s = np.asarray(s, dtype=np.float32)
        if s.shape[0] != expected_receivers:
            raise ValueError(f"Internal error: sample has shape {s.shape}, expected receiver dimension first.")
        clean.append(s)

    return clean


def zero_prefix_and_trim(waveform_24xt, expected_time=500, fs=1000.0, pad_time_ms=0.0):
    """
    Match the original zero_padding_and_trim_each behavior:
      pad zeros at the BEGINNING, then trim to expected_time samples.

    pad_time_ms=20 means insert 20 zero samples at fs=1000 Hz, then keep
    the first 500 samples of the padded trace.
    """
    waveform = np.asarray(waveform_24xt, dtype=np.float32)
    if waveform.ndim != 2 or waveform.shape[0] != 24:
        raise ValueError(f"Expected waveform shape (24,T), got {waveform.shape}")

    pad_samples = int(round((pad_time_ms / 1000.0) * fs))
    if pad_samples < 0:
        raise ValueError("pad_time_ms must be >= 0")

    if pad_samples > 0:
        waveform = np.pad(waveform, ((0, 0), (pad_samples, 0)), mode="constant")

    if waveform.shape[1] > expected_time:
        waveform = waveform[:, :expected_time]
    elif waveform.shape[1] < expected_time:
        waveform = np.pad(waveform, ((0, 0), (0, expected_time - waveform.shape[1])), mode="constant")

    return waveform.astype(np.float32)


def max_abs_normalize_waveform(waveform_batch, exclude_receivers=(11, 12), eps=1e-12):
    """
    Normalize each sample by max absolute value. Relative amplitudes between
    traces are preserved. Excluded receivers do not affect the normalization.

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
    waveform_24x500,
    normalize_x=True,
    norm_x_excl_receivers=(11, 12),
    fft_size_eq_time=False,
):
    """
    Create model input as (2, 24, 500):
      channel 0 = time waveform
      channel 1 = absolute rFFT amplitude stored in the first frequency bins

    This matches the no-augmentation training code: no DC correction, no taper,
    no bandpass filter, no target normalization.
    """
    waveform = waveform_24x500[None, :, :].astype(np.float32)

    if normalize_x:
        waveform_for_time_and_fft = max_abs_normalize_waveform(
            waveform,
            exclude_receivers=tuple(norm_x_excl_receivers),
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

    return np.transpose(out, (2, 0, 1)).astype(np.float32)  # (2,24,500)


# ============================================================
# Model architecture: same as trained paper19_noaug proposed model
# ============================================================

class ScalingTorch(nn.Module):
    def __init__(self, fft_scale):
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

    def forward(self, x):
        assert x.ndim == 4, f"Expected 4D input, got {x.shape}"
        assert x.shape[1:] == self.input_shape, (
            f"Expected input shape (batch,{self.input_shape}), got {x.shape}"
        )

        x_keep = torch.cat([x[:, :, :11, :], x[:, :, 13:, :]], dim=2)

        input_1 = x_keep[:, 0:1, :, ::2]
        input_2 = x_keep[:, 1:2, :, self.rfft_n[0]: self.rfft_n[1]]
        input_2 = self.scale_fft(input_2)

        x1 = self.branch1(input_1)
        x2 = self.branch2(input_2)
        merged = torch.cat([x1, x2], dim=1)
        out = self.after_merge(merged)
        return out.view(-1, self.output_shape[0], self.output_shape[1])


# ============================================================
# Plotting / reporting
# ============================================================

def plot_vs_image(vs, path, title, vmin=0.0, vmax=2000.0, cmap="gist_earth_r"):
    plt.figure(figsize=(9, 4.2))
    im = plt.imshow(
        vs,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        extent=[5, 55, 20, 0],
        interpolation="none",
        aspect="auto",
    )
    plt.xlabel("Distance (m)")
    plt.ylabel("Depth (m)")
    plt.title(title)
    cbar = plt.colorbar(im, fraction=0.046, pad=0.04)
    cbar.set_label("Vs (m/s)")
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def plot_waveform_debug(waveform_24x500, path, title):
    plt.figure(figsize=(9, 5))
    scale = np.max(np.abs(waveform_24x500)) + 1e-12
    offsets = np.arange(waveform_24x500.shape[0])
    t_ms = np.arange(waveform_24x500.shape[1])
    for i in range(waveform_24x500.shape[0]):
        plt.plot(t_ms, waveform_24x500[i] / scale + offsets[i], linewidth=0.8)
    plt.xlabel("Time sample / ms at fs=1000 Hz")
    plt.ylabel("Receiver index + normalized amplitude")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=250)
    plt.close()


def load_checkpoint(model, checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
        return ckpt
    if isinstance(ckpt, dict):
        # Fallback: assume raw state dict.
        model.load_state_dict(ckpt)
        return {"raw_state_dict": True}
    raise ValueError(f"Unsupported checkpoint format in {checkpoint_path}")


def infer_one_file(
    model,
    npy_path,
    output_dir,
    device,
    expected_time,
    fs,
    pad_time_ms,
    normalize_x,
    norm_x_excl_receivers,
    fft_size_eq_time,
    vmin,
    vmax,
    max_plots,
):
    raw = np.load(npy_path, allow_pickle=False)
    samples_raw = standardize_waveform_samples(raw, expected_receivers=24)

    preds = []
    used_waveforms = []

    model.eval()
    with torch.no_grad():
        for i, wf_raw in enumerate(samples_raw):
            wf = zero_prefix_and_trim(
                wf_raw,
                expected_time=expected_time,
                fs=fs,
                pad_time_ms=pad_time_ms,
            )
            x_np = make_time_abs_input(
                wf,
                normalize_x=normalize_x,
                norm_x_excl_receivers=norm_x_excl_receivers,
                fft_size_eq_time=fft_size_eq_time,
            )
            x = torch.from_numpy(x_np).float().unsqueeze(0).to(device)
            pred = model(x).cpu().numpy()[0].astype(np.float32)
            preds.append(pred)
            used_waveforms.append(wf)

    preds = np.stack(preds, axis=0).astype(np.float32)
    used_waveforms = np.stack(used_waveforms, axis=0).astype(np.float32)

    stem = Path(npy_path).stem
    file_out = output_dir / stem
    file_out.mkdir(parents=True, exist_ok=True)

    np.save(file_out / f"{stem}_predictions_mps.npy", preds)
    np.save(file_out / f"{stem}_waveforms_used_24x500.npy", used_waveforms)

    n_plot = min(max_plots, preds.shape[0])
    for i in range(n_plot):
        plot_vs_image(
            preds[i],
            file_out / f"{stem}_prediction_{i:03d}.png",
            title=f"{stem} predicted Vs, sample {i}",
            vmin=vmin,
            vmax=vmax,
        )
        plot_waveform_debug(
            used_waveforms[i],
            file_out / f"{stem}_waveform_used_{i:03d}.png",
            title=f"{stem} waveform used, sample {i}",
        )

    if preds.shape[0] > 1:
        mean_pred = np.mean(preds, axis=0)
        std_pred = np.std(preds, axis=0)
        np.save(file_out / f"{stem}_prediction_mean_mps.npy", mean_pred.astype(np.float32))
        np.save(file_out / f"{stem}_prediction_std_mps.npy", std_pred.astype(np.float32))
        plot_vs_image(
            mean_pred,
            file_out / f"{stem}_prediction_mean.png",
            title=f"{stem} mean predicted Vs",
            vmin=vmin,
            vmax=vmax,
        )

    return {
        "file": str(npy_path),
        "input_raw_shape": list(raw.shape),
        "num_samples": int(preds.shape[0]),
        "waveforms_used_shape": list(used_waveforms.shape),
        "predictions_shape": list(preds.shape),
        "prediction_min_mps": float(np.min(preds)),
        "prediction_max_mps": float(np.max(preds)),
        "prediction_mean_mps": float(np.mean(preds)),
        "prediction_std_mps": float(np.std(preds)),
        "output_dir": str(file_out),
    }


# ============================================================
# Main
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run_dir",
        type=str,
        default="/projects/genfwiml/fwi_training_runs/vb2025_proposed_noaug_paper19_20260612_112732",
        help="Training run directory containing best_model.pt and config.json.",
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional checkpoint path. Default: run_dir/best_model.pt")
    parser.add_argument("--output_dir", type=str, default=None, help="Default: run_dir/real_field_predictions_from_best")

    parser.add_argument(
        "--real_field_files",
        nargs="+",
        default=[
            "/projects/genfwiml/meysam/real_field_data_numpy/drillfield_June28_lisousi.npy",
            "/projects/genfwiml/meysam/real_field_data_numpy/drillfield_June28_raw.npy",
        ],
        help="One or more real-field .npy files to predict.",
    )

    parser.add_argument("--expected_time", type=int, default=500)
    parser.add_argument("--fs", type=float, default=1000.0)
    parser.add_argument(
        "--pad_time_ms",
        type=float,
        default=20.0,
        help="Zero padding added at the beginning before trimming. 20 ms matches the earlier field notebook call pad_time=0.020.",
    )
    parser.add_argument("--max_plots", type=int, default=20)
    parser.add_argument("--vmin", type=float, default=0.0)
    parser.add_argument("--vmax", type=float, default=2000.0)

    parser.add_argument(
        "--normalize_x",
        action="store_true",
        default=None,
        help="Force max-abs waveform normalization. If omitted, read from run config; fallback True.",
    )
    parser.add_argument(
        "--no_normalize_x",
        action="store_true",
        help="Force no max-abs waveform normalization.",
    )
    parser.add_argument("--fft_size_eq_time", action="store_true", help="Use n_fft=2*T-1. Default False to match paper19_noaug run.")

    return parser.parse_args()


def main():
    args = parse_args()

    run_dir = Path(args.run_dir)
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else run_dir / "best_model.pt"
    output_dir = Path(args.output_dir) if args.output_dir else run_dir / "real_field_predictions_from_best"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    config_path = run_dir / "config.json"
    config = {}
    if config_path.exists():
        with open(config_path, "r") as f:
            config = json.load(f)

    if args.no_normalize_x:
        normalize_x = False
    elif args.normalize_x is True:
        normalize_x = True
    else:
        normalize_x = bool(
            config.get("preprocess_config", {}).get("normalize_x", True)
        )

    norm_x_excl_receivers = tuple(
        config.get("preprocess_config", {}).get("norm_x_excl_receivers", [11, 12])
    )

    fft_size_eq_time = bool(args.fft_size_eq_time)
    if not args.fft_size_eq_time:
        fft_size_eq_time = bool(
            config.get("preprocess_config", {}).get("fft_size_eq_time", False)
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VantasselAndBhochhibhoya2025Torch().to(device)
    ckpt_info = load_checkpoint(model, checkpoint_path, device)
    model.eval()

    print("============================================================")
    print("VB2025 NO-AUG PROPOSED MODEL - REAL FIELD INFERENCE")
    print("============================================================")
    print(f"Device              : {device}")
    print(f"Run dir             : {run_dir}")
    print(f"Checkpoint          : {checkpoint_path}")
    print(f"Output dir          : {output_dir}")
    print(f"normalize_x         : {normalize_x}")
    print(f"norm exclude rec    : {norm_x_excl_receivers}")
    print(f"fft_size_eq_time    : {fft_size_eq_time}")
    print(f"pad_time_ms         : {args.pad_time_ms}")
    print("============================================================")

    reports = []
    for file_str in args.real_field_files:
        npy_path = Path(file_str)
        if not npy_path.exists():
            print(f"WARNING: missing file, skipping: {npy_path}")
            reports.append({"file": str(npy_path), "status": "missing"})
            continue

        print(f"Predicting: {npy_path}")
        report = infer_one_file(
            model=model,
            npy_path=npy_path,
            output_dir=output_dir,
            device=device,
            expected_time=args.expected_time,
            fs=args.fs,
            pad_time_ms=args.pad_time_ms,
            normalize_x=normalize_x,
            norm_x_excl_receivers=norm_x_excl_receivers,
            fft_size_eq_time=fft_size_eq_time,
            vmin=args.vmin,
            vmax=args.vmax,
            max_plots=args.max_plots,
        )
        report["status"] = "ok"
        reports.append(report)
        print(
            f"  saved to {report['output_dir']} | "
            f"shape={report['predictions_shape']} | "
            f"mean={report['prediction_mean_mps']:.2f} m/s"
        )

    final_report = {
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": ckpt_info.get("epoch", None) if isinstance(ckpt_info, dict) else None,
        "output_dir": str(output_dir),
        "preprocessing": {
            "expected_time": args.expected_time,
            "fs": args.fs,
            "pad_time_ms": args.pad_time_ms,
            "normalize_x": normalize_x,
            "norm_x_excl_receivers": list(norm_x_excl_receivers),
            "fft_size_eq_time": fft_size_eq_time,
            "dc_correction": False,
            "taper": False,
            "filter": None,
            "norm_vs": False,
        },
        "files": reports,
    }

    with open(output_dir / "real_field_prediction_report.json", "w") as f:
        json.dump(final_report, f, indent=2)

    print("============================================================")
    print("REAL FIELD INFERENCE COMPLETE")
    print(f"Report: {output_dir / 'real_field_prediction_report.json'}")
    print("============================================================")


if __name__ == "__main__":
    main()
