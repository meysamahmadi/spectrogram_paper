#!/usr/bin/env python3
"""
Real-field inference for the VB2025 no-augmentation spectrogram model.

This script is for the spectrogram architecture trained by:
    train_vantassel_paper19_noaug_spectrogram.py

It loads best_model.pt from a training run directory, rebuilds the same
Time + FFT + Spectrogram model, preprocesses real field .npy waveforms,
and saves predicted 20 x 50 Vs images in m/s.

Important:
- Real field data does not have a true 20 x 50 Vs label here, so this is
  inference/prediction, not MAPE evaluation.
- By default, pad_time_ms=20 to mimic the earlier field notebook call:
      get_prediction(model, raw_waveform, 0.020)
"""

import argparse
import json
import os
import math
from pathlib import Path

import numpy as np
import scipy.signal

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn


# ============================================================
# Waveform preprocessing: must match the spectrogram training code
# ============================================================

def sanitize_waveform_shape(waveform, expected_receivers=24):
    """Return waveform as (24, T), without trimming time yet."""
    waveform = np.asarray(waveform)
    waveform = np.squeeze(waveform)

    if waveform.ndim != 2:
        raise ValueError(f"Expected waveform to be 2D after squeeze, got {waveform.shape}")

    if waveform.shape[0] == expected_receivers:
        pass
    elif waveform.shape[1] == expected_receivers:
        waveform = waveform.T
    else:
        raise ValueError(
            f"Cannot identify receiver dimension. Expected {expected_receivers} receivers, got {waveform.shape}"
        )

    return waveform.astype(np.float32)


def zero_prefix_and_trim(waveform_24xt, expected_time=500, pad_time_ms=20.0, fs=1000.0):
    """
    Mimic zero_padding_and_trim_each(..., pad_time=0.020, upto_time=500 ms).

    Input : (24, T)
    Output: (24, expected_time)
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


def max_abs_normalize_waveform(waveform_batch, exclude_receivers=None, eps=1e-12):
    """
    Normalize each sample by its max absolute waveform value.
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


def make_time_abs_input_and_waveform_for_spec(
    waveform_24xt,
    normalize_x=True,
    norm_x_excl_receivers=(11, 12),
    fft_size_eq_time=False,
):
    """
    Create model input as (2, 24, 500):
      channel 0 = time waveform
      channel 1 = absolute rFFT amplitude stored in the first frequency bins

    Also return waveform_for_spec with shape (24, 500), the same time waveform
    used in channel 0.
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

    x_time_abs = np.transpose(out, (2, 0, 1)).astype(np.float32)  # (2,24,500)
    waveform_for_spec = waveform_for_time_and_fft[0].astype(np.float32)  # (24,500)
    return x_time_abs, waveform_for_spec


def make_spectrogram_input(
    waveform_for_spec,
    fs=1000.0,
    nperseg=64,
    noverlap=56,
    nfft=128,
    remove_receivers=True,
    spec_log1p=False,
    spec_scale=1.0,
):
    """
    Make receiver-wise spectrogram input.

    Input : waveform_for_spec (24,500)
    Output: spec (22,F,T) when remove_receivers=True
    """
    waveform_for_spec = np.asarray(waveform_for_spec, dtype=np.float32)
    specs = []

    for rec in range(waveform_for_spec.shape[0]):
        _, _, sxx = scipy.signal.spectrogram(
            waveform_for_spec[rec],
            fs=fs,
            window="hann",
            nperseg=nperseg,
            noverlap=noverlap,
            nfft=nfft,
            detrend=False,
            scaling="density",
            mode="magnitude",
        )
        specs.append(sxx.astype(np.float32))

    spec = np.stack(specs, axis=0)  # (24,F,T)

    if remove_receivers:
        spec = np.concatenate([spec[:11], spec[13:]], axis=0)

    if spec_log1p:
        spec = np.log1p(spec).astype(np.float32)

    if spec_scale != 1.0:
        spec = (spec * float(spec_scale)).astype(np.float32)

    if spec.ndim != 3:
        raise ValueError(f"Expected spectrogram shape (R,F,T), got {spec.shape}")
    if remove_receivers and spec.shape[0] != 22:
        raise ValueError(f"Expected 22 spectrogram receiver channels, got {spec.shape}")

    return spec.astype(np.float32)


# ============================================================
# Spectrogram architecture: same as training code
# ============================================================

class ScalingTorch(nn.Module):
    def __init__(self, fft_scale):
        super().__init__()
        self.fft_scale = float(fft_scale)

    def forward(self, x):
        return self.fft_scale * x


class VantasselSpectrogramCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.name = "VB2025_Time_FFT_Spectrogram_NoAug"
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

        self.time_branch = nn.Sequential(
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

        self.fft_branch = nn.Sequential(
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

        self.time_fft_trunk = nn.Sequential(
            nn.Conv2d(c128 * 2, 512 * self.coeff_2, kernel_size=(1, 3)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2)),
            nn.Conv2d(512 * self.coeff_2, 1024 * self.coeff_2, kernel_size=(3, 3)),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )

        self.spec_branch = nn.Sequential(
            nn.Conv2d(22, c32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(c32, c64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(c64, c128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(c128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )

        self.head = nn.Sequential(
            nn.Linear(1024 * self.coeff_2 + 256, 500 * self.coeff_2),
            nn.ReLU(),
            nn.Linear(500 * self.coeff_2, self.output_shape[0] * self.output_shape[1]),
        )

    def forward(self, x_time_abs, x_spec):
        assert x_time_abs.ndim == 4, f"Expected 4D x_time_abs, got {x_time_abs.shape}"
        assert x_time_abs.shape[1:] == self.input_shape, (
            f"Expected x_time_abs shape (batch,{self.input_shape}), got {x_time_abs.shape}"
        )
        assert x_spec.ndim == 4, f"Expected 4D x_spec, got {x_spec.shape}"
        assert x_spec.shape[1] == 22, f"Expected x_spec channel dimension=22, got {x_spec.shape}"

        x_keep = torch.cat([x_time_abs[:, :, :11, :], x_time_abs[:, :, 13:, :]], dim=2)

        input_time = x_keep[:, 0:1, :, ::2]
        input_fft = x_keep[:, 1:2, :, self.rfft_n[0]: self.rfft_n[1]]
        input_fft = self.scale_fft(input_fft)

        z_time = self.time_branch(input_time)
        z_fft = self.fft_branch(input_fft)
        z_time_fft = torch.cat([z_time, z_fft], dim=1)
        z_time_fft = self.time_fft_trunk(z_time_fft)

        z_spec = self.spec_branch(x_spec)
        z = torch.cat([z_time_fft, z_spec], dim=1)

        out = self.head(z)
        return out.view(-1, self.output_shape[0], self.output_shape[1])


# ============================================================
# Real-field data loading and plotting
# ============================================================

def load_real_field_waveforms(npy_path, expected_receivers=24):
    """
    Load common real-field array shapes and return (N,24,T).

    Accepted shapes include:
      (24,T), (T,24), (N,24,T), (N,T,24), and arrays with singleton dims.
    """
    arr = np.load(npy_path, allow_pickle=False)
    arr = np.asarray(arr)
    arr = np.squeeze(arr)

    samples = []
    if arr.ndim == 2:
        samples = [sanitize_waveform_shape(arr, expected_receivers=expected_receivers)]
    elif arr.ndim == 3:
        if arr.shape[1] == expected_receivers:
            samples = [sanitize_waveform_shape(arr[i], expected_receivers=expected_receivers) for i in range(arr.shape[0])]
        elif arr.shape[2] == expected_receivers:
            samples = [sanitize_waveform_shape(arr[i], expected_receivers=expected_receivers) for i in range(arr.shape[0])]
        elif arr.shape[0] == expected_receivers:
            # Treat last dimension as sample index only if the array looks like (24,T,N).
            # Otherwise this is just one sample (24,T,extra singleton already squeezed out would not happen).
            if arr.shape[2] > 1 and arr.shape[1] >= 100:
                samples = [sanitize_waveform_shape(arr[:, :, i], expected_receivers=expected_receivers) for i in range(arr.shape[2])]
            else:
                samples = [sanitize_waveform_shape(arr, expected_receivers=expected_receivers)]
        else:
            raise ValueError(f"Cannot interpret 3D real-field array shape {arr.shape}")
    else:
        raise ValueError(f"Cannot interpret real-field array shape {arr.shape}")

    return np.stack(samples, axis=0).astype(np.float32)


def save_waveform_plot(waveform_24x500, output_path, title):
    plt.figure(figsize=(9, 5))
    scale = np.max(np.abs(waveform_24x500)) + 1e-12
    offset = 1.5
    t = np.arange(waveform_24x500.shape[1])
    for i in range(waveform_24x500.shape[0]):
        plt.plot(t, waveform_24x500[i] / scale + i * offset, linewidth=0.7)
    plt.xlabel("Sample")
    plt.ylabel("Receiver index + offset")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_spectrogram_plot(x_spec, output_path, title):
    # Plot first receiver-channel spectrogram as sanity check.
    arr = x_spec[0]
    plt.figure(figsize=(6, 4))
    im = plt.imshow(arr, aspect="auto", origin="lower")
    plt.xlabel("Spectrogram time bin")
    plt.ylabel("Frequency bin")
    plt.title(title)
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_vs_plot(vs, output_path, title, vmin=None, vmax=None):
    if vmin is None:
        vmin = float(np.nanmin(vs))
    if vmax is None:
        vmax = float(np.nanmax(vs))
    plt.figure(figsize=(8, 4))
    im = plt.imshow(vs, aspect="auto", origin="upper", vmin=vmin, vmax=vmax, cmap="gist_earth_r")
    plt.xlabel("Horizontal cell")
    plt.ylabel("Depth row")
    plt.title(title)
    plt.colorbar(im, label="Vs (m/s)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


@torch.no_grad()
def predict_one_file(
    model,
    npy_path,
    device,
    output_dir,
    normalize_x=True,
    norm_x_excl_receivers=(11, 12),
    fft_size_eq_time=False,
    expected_time=500,
    pad_time_ms=20.0,
    fs=1000.0,
    nperseg=64,
    noverlap=56,
    nfft=128,
    spec_log1p=False,
    spec_scale=1.0,
    batch_size=32,
    max_plots=20,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    waveforms_raw = load_real_field_waveforms(npy_path, expected_receivers=24)

    all_x_time = []
    all_x_spec = []
    all_waveforms_used = []

    for i in range(waveforms_raw.shape[0]):
        waveform_used = zero_prefix_and_trim(
            waveforms_raw[i],
            expected_time=expected_time,
            pad_time_ms=pad_time_ms,
            fs=fs,
        )
        x_time_abs, waveform_for_spec = make_time_abs_input_and_waveform_for_spec(
            waveform_used,
            normalize_x=normalize_x,
            norm_x_excl_receivers=norm_x_excl_receivers,
            fft_size_eq_time=fft_size_eq_time,
        )
        x_spec = make_spectrogram_input(
            waveform_for_spec,
            fs=fs,
            nperseg=nperseg,
            noverlap=noverlap,
            nfft=nfft,
            remove_receivers=True,
            spec_log1p=spec_log1p,
            spec_scale=spec_scale,
        )
        all_x_time.append(x_time_abs)
        all_x_spec.append(x_spec)
        all_waveforms_used.append(waveform_used)

    x_time_np = np.stack(all_x_time, axis=0).astype(np.float32)
    x_spec_np = np.stack(all_x_spec, axis=0).astype(np.float32)
    waveforms_used_np = np.stack(all_waveforms_used, axis=0).astype(np.float32)

    preds = []
    for start in range(0, x_time_np.shape[0], batch_size):
        xb_time = torch.from_numpy(x_time_np[start:start + batch_size]).float().to(device)
        xb_spec = torch.from_numpy(x_spec_np[start:start + batch_size]).float().to(device)
        pred = model(xb_time, xb_spec).cpu().numpy()
        preds.append(pred)

    preds = np.concatenate(preds, axis=0).astype(np.float32)

    stem = Path(npy_path).stem
    np.save(output_dir / f"{stem}_predictions_mps.npy", preds)
    np.save(output_dir / f"{stem}_waveforms_used_24x500.npy", waveforms_used_np)
    np.save(output_dir / f"{stem}_x_time_abs.npy", x_time_np)
    np.save(output_dir / f"{stem}_x_spec.npy", x_spec_np)

    n_plot = min(max_plots, preds.shape[0])
    for i in range(n_plot):
        save_vs_plot(
            preds[i],
            output_dir / f"{stem}_prediction_{i:03d}.png",
            title=f"{stem}: spectrogram model prediction {i}",
        )
        save_waveform_plot(
            waveforms_used_np[i],
            output_dir / f"{stem}_waveform_used_{i:03d}.png",
            title=f"{stem}: waveform used by model {i}",
        )
        save_spectrogram_plot(
            x_spec_np[i],
            output_dir / f"{stem}_spectrogram_input_{i:03d}.png",
            title=f"{stem}: spectrogram input receiver-channel 0, sample {i}",
        )

    if preds.shape[0] > 1:
        mean_pred = np.mean(preds, axis=0)
        np.save(output_dir / f"{stem}_prediction_mean_mps.npy", mean_pred.astype(np.float32))
        save_vs_plot(
            mean_pred,
            output_dir / f"{stem}_prediction_mean.png",
            title=f"{stem}: mean spectrogram-model prediction",
        )

    return {
        "file": str(npy_path),
        "status": "ok",
        "input_raw_shape": list(waveforms_raw.shape),
        "waveforms_used_shape": list(waveforms_used_np.shape),
        "x_time_abs_shape": list(x_time_np.shape),
        "x_spec_shape": list(x_spec_np.shape),
        "prediction_shape": list(preds.shape),
        "prediction_min_mps": float(np.nanmin(preds)),
        "prediction_max_mps": float(np.nanmax(preds)),
        "prediction_mean_mps": float(np.nanmean(preds)),
        "prediction_std_mps": float(np.nanstd(preds)),
        "saved_predictions": str(output_dir / f"{stem}_predictions_mps.npy"),
    }


# ============================================================
# Main
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run_dir",
        type=str,
        required=True,
        help="Training run directory containing best_model.pt and config.json.",
    )
    parser.add_argument("--checkpoint_name", type=str, default="best_model.pt")
    parser.add_argument("--output_subdir", type=str, default="real_field_predictions_spectrogram_from_best")

    parser.add_argument(
        "--real_field_files",
        nargs="+",
        default=[
            "/projects/genfwiml/meysam/real_field_data_numpy/drillfield_June28_lisousi.npy",
            "/projects/genfwiml/meysam/real_field_data_numpy/drillfield_June28_raw.npy",
        ],
    )

    parser.add_argument("--expected_time", type=int, default=500)
    parser.add_argument("--pad_time_ms", type=float, default=20.0)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_plots", type=int, default=20)

    # Optional overrides. If not passed, values are read from config.json where possible.
    parser.add_argument("--preset", type=str, default=None, choices=[None, "paper19_noaug", "strict_no_preaug"])
    parser.add_argument("--fs", type=float, default=None)
    parser.add_argument("--nperseg", type=int, default=None)
    parser.add_argument("--noverlap", type=int, default=None)
    parser.add_argument("--nfft", type=int, default=None)
    parser.add_argument("--spec_log1p", action="store_true")
    parser.add_argument("--spec_scale", type=float, default=None)
    parser.add_argument("--device", type=str, default="cuda")

    return parser.parse_args()


def read_config(run_dir):
    config_path = Path(run_dir) / "config.json"
    if not config_path.exists():
        print(f"Warning: config.json not found at {config_path}. Using defaults.")
        return {}
    with open(config_path, "r") as f:
        return json.load(f)


def get_config_value(args_value, config, key, default):
    return args_value if args_value is not None else config.get(key, default)


def main():
    args = parse_args()
    run_dir = Path(args.run_dir)
    checkpoint_path = run_dir / args.checkpoint_name
    output_dir = run_dir / args.output_subdir
    output_dir.mkdir(parents=True, exist_ok=True)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

    config = read_config(run_dir)

    preset = args.preset if args.preset is not None else config.get("preset", "paper19_noaug")
    if preset == "paper19_noaug":
        normalize_x = True
    elif preset == "strict_no_preaug":
        normalize_x = False
    else:
        print(f"Warning: unknown preset {preset!r}; assuming normalize_x=True.")
        normalize_x = True

    fs = float(get_config_value(args.fs, config, "fs", 1000.0))
    nperseg = int(get_config_value(args.nperseg, config, "nperseg", 64))
    noverlap = int(get_config_value(args.noverlap, config, "noverlap", 56))
    nfft = int(get_config_value(args.nfft, config, "nfft", 128))
    spec_scale = float(get_config_value(args.spec_scale, config, "spec_scale", 1.0))
    # If --spec_log1p is not passed, read from config. If passed, force True.
    spec_log1p = bool(args.spec_log1p or config.get("spec_log1p", False))

    if args.device == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    print("============================================================")
    print("VB2025 SPECTROGRAM REAL-FIELD INFERENCE")
    print("============================================================")
    print(f"Run dir      : {run_dir}")
    print(f"Checkpoint   : {checkpoint_path}")
    print(f"Output dir   : {output_dir}")
    print(f"Device       : {device}")
    print(f"Preset       : {preset}")
    print(f"normalize_x  : {normalize_x}")
    print(f"pad_time_ms  : {args.pad_time_ms}")
    print(f"Spectrogram  : fs={fs}, nperseg={nperseg}, noverlap={noverlap}, nfft={nfft}, log1p={spec_log1p}, scale={spec_scale}")
    print("============================================================")

    model = VantasselSpectrogramCNN().to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    report = {
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint_path),
        "output_dir": str(output_dir),
        "note": "Real field has no true 20x50 Vs label here, so this is inference/prediction, not MAPE evaluation.",
        "settings": {
            "preset": preset,
            "normalize_x": normalize_x,
            "norm_x_excl_receivers": [11, 12],
            "fft_size_eq_time": False,
            "expected_time": args.expected_time,
            "pad_time_ms": args.pad_time_ms,
            "fs": fs,
            "nperseg": nperseg,
            "noverlap": noverlap,
            "nfft": nfft,
            "spec_log1p": spec_log1p,
            "spec_scale": spec_scale,
        },
        "files": [],
    }

    for file_path in args.real_field_files:
        file_path = Path(file_path)
        if not file_path.exists():
            print(f"Warning: real-field file missing, skipping: {file_path}")
            report["files"].append({"file": str(file_path), "status": "missing"})
            continue

        file_output_dir = output_dir / file_path.stem
        print(f"Predicting: {file_path}")
        item = predict_one_file(
            model=model,
            npy_path=file_path,
            device=device,
            output_dir=file_output_dir,
            normalize_x=normalize_x,
            norm_x_excl_receivers=(11, 12),
            fft_size_eq_time=False,
            expected_time=args.expected_time,
            pad_time_ms=args.pad_time_ms,
            fs=fs,
            nperseg=nperseg,
            noverlap=noverlap,
            nfft=nfft,
            spec_log1p=spec_log1p,
            spec_scale=spec_scale,
            batch_size=args.batch_size,
            max_plots=args.max_plots,
        )
        report["files"].append(item)
        print(json.dumps(item, indent=2))

    report_path = output_dir / "real_field_prediction_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print("============================================================")
    print("REAL-FIELD SPECTROGRAM INFERENCE COMPLETE")
    print(f"Report saved: {report_path}")
    print("============================================================")


if __name__ == "__main__":
    main()
