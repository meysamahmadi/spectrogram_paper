#!/usr/bin/env python3
"""
Predict real-field Vs profiles with ai_14.

This script is for the Vantassel et al. (2022)-style single-branch
time-domain CNN trained in ai_14.

It loads:
    /projects/genfwiml/meysam/final_runs/ai_14/best_model.pt

It predicts real-field data from:
    /projects/genfwiml/meysam/real_field_data_numpy/drillfield_June28_raw.npy
    /projects/genfwiml/meysam/real_field_data_numpy/drillfield_June28_lisousi.npy

Outputs are saved under:
    /projects/genfwiml/meysam/final_runs/ai_14/real_field_predictions

The preprocessing matches ai_14 paper19_noaug:
    - expected_time = 500
    - no DC correction
    - no taper
    - no bandpass filter
    - max-abs waveform normalization is ON by default
    - receivers 11 and 12 are excluded from the normalization scale
    - the model receives a 2-channel tensor for compatibility, but uses only x[:, 0]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ============================================================
# Waveform preprocessing copied/adapted from ai_14 training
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
    Normalize each sample by max absolute value.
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
    """Same rFFT scaling used in the ai_14 training code: rfft * 2/min(T,n)."""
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
    Create input as (2, 24, 500):
      channel 0 = time waveform
      channel 1 = absolute rFFT amplitude placed in the first frequency bins

    The ai_14 model uses only channel 0. Channel 1 is still created so the
    input tensor shape matches training.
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
# Model architecture copied/adapted from ai_14 training
# ============================================================

def init_keras_he_uniform(module):
    """Closer to Keras kernel_initializer='he_uniform' + zero bias."""
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.kaiming_uniform_(module.weight, a=0.0, mode="fan_in", nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class VantasselEtAl2022ArchitectureTorch(nn.Module):
    """
    Vantassel et al. (2022)-style CNN architecture adapted to current data:
        input  : (2, 24, 500), but only the time channel x[:, 0:1] is used
        output : (20, 50), Vs in m/s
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

        x_time = x[:, 0:1, :, :]
        z = self.encoder(x_time)
        z = self.flatten(z)
        out = self.decoder(z)

        return out.view(-1, self.output_shape[0], self.output_shape[1])


# ============================================================
# Real-field data handling
# ============================================================

def load_numpy_payload(path):
    """
    Load .npy or .npz real-field data. If the payload is a dict/object, choose
    the most likely numeric waveform array.
    """
    path = Path(path)

    if path.suffix.lower() == ".npz":
        data = np.load(path, allow_pickle=True)
        candidates = []
        preferred_names = ["waveforms", "waveform", "data", "x", "raw", "records", "traces"]
        for key in data.files:
            value = data[key]
            if isinstance(value, np.ndarray) and value.ndim >= 2 and np.issubdtype(value.dtype, np.number):
                score = 0
                for i, name in enumerate(preferred_names):
                    if name in key.lower():
                        score = len(preferred_names) - i
                        break
                candidates.append((score, key, value))
        if not candidates:
            raise ValueError(f"No numeric waveform-like array found in {path}. Keys: {data.files}")
        candidates.sort(reverse=True, key=lambda x: (x[0], x[2].ndim, x[2].size))
        key = candidates[0][1]
        print(f"Loaded array key '{key}' from {path}")
        return candidates[0][2]

    arr = np.load(path, allow_pickle=True)

    if isinstance(arr, np.ndarray) and np.issubdtype(arr.dtype, np.number):
        return arr

    obj = None
    if isinstance(arr, np.ndarray) and arr.dtype == object:
        if arr.shape == ():
            obj = arr.item()
        elif arr.size == 1:
            obj = arr.flat[0]

    if isinstance(obj, dict):
        candidates = []
        preferred_names = ["waveforms", "waveform", "data", "x", "raw", "records", "traces"]
        for key, value in obj.items():
            value = np.asarray(value)
            if value.ndim >= 2 and np.issubdtype(value.dtype, np.number):
                score = 0
                for i, name in enumerate(preferred_names):
                    if name in str(key).lower():
                        score = len(preferred_names) - i
                        break
                candidates.append((score, str(key), value))
        if not candidates:
            raise ValueError(f"No numeric waveform-like array found inside object dict in {path}.")
        candidates.sort(reverse=True, key=lambda x: (x[0], x[2].ndim, x[2].size))
        key = candidates[0][1]
        print(f"Loaded array key '{key}' from object dict in {path}")
        return candidates[0][2]

    if isinstance(arr, np.ndarray) and arr.dtype == object:
        try:
            return np.stack([np.asarray(v) for v in arr.flat], axis=0)
        except Exception as exc:
            raise ValueError(f"Could not convert object array from {path} to stacked waveforms: {exc}")

    raise ValueError(f"Unsupported numpy payload in {path}: type={type(arr)}, dtype={getattr(arr, 'dtype', None)}")


def standardize_real_waveforms_array(arr, expected_receivers=24, expected_time=500):
    """
    Convert a real-field array into standardized waveforms of shape:
        (N, 24, expected_time)

    Supported common shapes:
        (24, T)
        (N, 24, T)
        (N, T, 24)
        (24, T, N)
        higher-dimensional arrays with one receiver axis of length 24
    """
    arr = np.asarray(arr)

    if np.iscomplexobj(arr):
        print("WARNING: input array is complex. Using real part only.")
        arr = np.real(arr)

    arr = np.squeeze(arr)

    if arr.ndim < 2:
        raise ValueError(f"Expected at least 2D real-field array, got shape {arr.shape}")

    if arr.ndim == 2:
        waveform = sanitize_waveform_shape(
            arr,
            expected_receivers=expected_receivers,
            expected_time=expected_time,
        )
        return waveform[None, :, :]

    receiver_axes = [i for i, size in enumerate(arr.shape) if size == expected_receivers]
    if not receiver_axes:
        raise ValueError(
            f"Could not find receiver axis of length {expected_receivers} in real-field shape {arr.shape}."
        )

    if arr.ndim >= 3 and arr.shape[1] == expected_receivers:
        receiver_axis = 1
    elif arr.ndim >= 3 and arr.shape[2] == expected_receivers:
        receiver_axis = 2
    elif arr.shape[0] == expected_receivers:
        receiver_axis = 0
    else:
        receiver_axis = receiver_axes[0]

    non_receiver_axes = [i for i in range(arr.ndim) if i != receiver_axis]

    time_candidates = [i for i in non_receiver_axes if arr.shape[i] >= expected_time]
    if time_candidates:
        time_axis = max(time_candidates, key=lambda i: arr.shape[i])
    else:
        time_axis = max(non_receiver_axes, key=lambda i: arr.shape[i])

    sample_axes = [i for i in range(arr.ndim) if i not in (receiver_axis, time_axis)]

    order = sample_axes + [receiver_axis, time_axis]
    moved = np.transpose(arr, axes=order)

    sample_shape = moved.shape[:-2]
    n_samples = int(np.prod(sample_shape)) if sample_shape else 1

    moved = moved.reshape(n_samples, moved.shape[-2], moved.shape[-1])

    standardized = []
    for i in range(moved.shape[0]):
        standardized.append(
            sanitize_waveform_shape(
                moved[i],
                expected_receivers=expected_receivers,
                expected_time=expected_time,
            )
        )

    return np.stack(standardized, axis=0).astype(np.float32)


class RealFieldDataset(Dataset):
    def __init__(
        self,
        waveforms,
        expected_time=500,
        normalize_x=True,
        norm_x_excl_receivers=(11, 12),
        fft_size_eq_time=False,
    ):
        self.waveforms = np.asarray(waveforms, dtype=np.float32)
        self.expected_time = int(expected_time)
        self.normalize_x = bool(normalize_x)
        self.norm_x_excl_receivers = tuple(norm_x_excl_receivers)
        self.fft_size_eq_time = bool(fft_size_eq_time)

    def __len__(self):
        return self.waveforms.shape[0]

    def __getitem__(self, idx):
        waveform = sanitize_waveform_shape(
            self.waveforms[idx],
            expected_receivers=24,
            expected_time=self.expected_time,
        )
        x_np = make_time_abs_input(
            waveform,
            normalize_x=self.normalize_x,
            norm_x_excl_receivers=self.norm_x_excl_receivers,
            fft_size_eq_time=self.fft_size_eq_time,
        )
        return torch.from_numpy(x_np).float(), int(idx)


# ============================================================
# Prediction and plots
# ============================================================

def strip_module_prefix(state_dict):
    if not any(key.startswith("module.") for key in state_dict.keys()):
        return state_dict
    return {key.replace("module.", "", 1): value for key, value in state_dict.items()}


def load_checkpoint_model(checkpoint_path, device):
    model = VantasselEtAl2022ArchitectureTorch().to(device)

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        checkpoint_info = {
            "checkpoint_epoch": checkpoint.get("epoch", None),
            "train_metrics": checkpoint.get("train_metrics", None),
            "val_metrics": checkpoint.get("val_metrics", None),
            "config": checkpoint.get("config", None),
        }
    elif isinstance(checkpoint, dict):
        state_dict = checkpoint
        checkpoint_info = {"checkpoint_epoch": None}
    else:
        raise ValueError(f"Unsupported checkpoint format: {type(checkpoint)}")

    state_dict = strip_module_prefix(state_dict)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    return model, checkpoint_info


@torch.no_grad()
def predict_dataset(model, dataset, batch_size, num_workers, device):
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    preds = []
    indices = []

    for batch_idx, (x, idx) in enumerate(loader, start=1):
        x = x.to(device, non_blocking=True)
        pred = model(x).detach().cpu().numpy().astype(np.float32)
        preds.append(pred)
        indices.append(np.asarray(idx, dtype=np.int64))

        print(f"  batch {batch_idx:04d}/{len(loader):04d} predicted", flush=True)

    return np.concatenate(preds, axis=0), np.concatenate(indices, axis=0)


def plot_real_predictions(predictions, output_dir, label, max_plots=20):
    plot_dir = Path(output_dir) / f"{label}_plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    n = min(int(max_plots), predictions.shape[0])

    vmin = float(np.nanpercentile(predictions[:n], 1))
    vmax = float(np.nanpercentile(predictions[:n], 99))

    for i in range(n):
        pred = predictions[i]

        fig, ax = plt.subplots(1, 1, figsize=(6.4, 3.8))
        im = ax.imshow(
            pred,
            aspect="auto",
            origin="upper",
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_title(f"{label} prediction {i:03d}")
        ax.set_xlabel("Horizontal cell")
        ax.set_ylabel("Depth row")
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Predicted Vs (m/s)")

        fig.tight_layout()
        fig.savefig(plot_dir / f"{label}_prediction_{i:03d}.png", dpi=200)
        plt.close(fig)


def summarize_predictions(predictions, standardized_waveforms, model_input_shape, source_path, label):
    return {
        "label": label,
        "source_path": str(source_path),
        "n_predictions": int(predictions.shape[0]),
        "standardized_waveform_shape": list(standardized_waveforms.shape),
        "model_input_shape_single_sample": list(model_input_shape),
        "prediction_shape": list(predictions.shape),
        "prediction_min_mps": float(np.nanmin(predictions)),
        "prediction_p01_mps": float(np.nanpercentile(predictions, 1)),
        "prediction_mean_mps": float(np.nanmean(predictions)),
        "prediction_median_mps": float(np.nanmedian(predictions)),
        "prediction_p99_mps": float(np.nanpercentile(predictions, 99)),
        "prediction_max_mps": float(np.nanmax(predictions)),
        "prediction_std_mps": float(np.nanstd(predictions)),
    }


def predict_real_field_file(
    model,
    path,
    label,
    output_dir,
    *,
    expected_time,
    normalize_x,
    norm_x_excl_receivers,
    fft_size_eq_time,
    batch_size,
    num_workers,
    max_plots,
    save_waveforms,
    device,
):
    if not path:
        return None

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Real-field file not found: {path}")

    print("============================================================")
    print(f"Predicting real-field file: {label}")
    print(f"Input: {path}")
    print("============================================================")

    payload = load_numpy_payload(path)
    print(f"Original payload shape: {np.asarray(payload).shape}")

    standardized_waveforms = standardize_real_waveforms_array(
        payload,
        expected_receivers=24,
        expected_time=expected_time,
    )
    print(f"Standardized waveform shape: {standardized_waveforms.shape}")

    dataset = RealFieldDataset(
        standardized_waveforms,
        expected_time=expected_time,
        normalize_x=normalize_x,
        norm_x_excl_receivers=norm_x_excl_receivers,
        fft_size_eq_time=fft_size_eq_time,
    )

    example_x, _ = dataset[0]

    predictions, indices = predict_dataset(
        model=model,
        dataset=dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        device=device,
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    npz_path = out_dir / f"{label}_predictions.npz"

    save_kwargs = {
        "predictions_mps": predictions.astype(np.float32),
        "indices": indices.astype(np.int64),
        "source_path": np.asarray(str(path)),
        "standardized_waveform_shape": np.asarray(standardized_waveforms.shape),
        "model_input_shape_single_sample": np.asarray(example_x.shape),
    }

    if save_waveforms:
        save_kwargs["standardized_waveforms"] = standardized_waveforms.astype(np.float32)

    np.savez_compressed(npz_path, **save_kwargs)

    stats_rows = []
    for i in range(predictions.shape[0]):
        pred = predictions[i]
        stats_rows.append(
            {
                "index": int(i),
                "pred_min_mps": float(np.nanmin(pred)),
                "pred_p01_mps": float(np.nanpercentile(pred, 1)),
                "pred_mean_mps": float(np.nanmean(pred)),
                "pred_median_mps": float(np.nanmedian(pred)),
                "pred_p99_mps": float(np.nanpercentile(pred, 99)),
                "pred_max_mps": float(np.nanmax(pred)),
                "pred_std_mps": float(np.nanstd(pred)),
            }
        )
    stats_csv = out_dir / f"{label}_prediction_stats.csv"
    pd.DataFrame(stats_rows).to_csv(stats_csv, index=False)

    plot_real_predictions(
        predictions=predictions,
        output_dir=out_dir,
        label=label,
        max_plots=max_plots,
    )

    report = summarize_predictions(
        predictions=predictions,
        standardized_waveforms=standardized_waveforms,
        model_input_shape=example_x.shape,
        source_path=path,
        label=label,
    )
    report["predictions_npz"] = str(npz_path)
    report["prediction_stats_csv"] = str(stats_csv)
    report["plots_dir"] = str(out_dir / f"{label}_plots")
    report["save_waveforms"] = bool(save_waveforms)

    return report


# ============================================================
# Args
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--job_dir", type=str, default="/projects/genfwiml/meysam/final_runs/ai_14")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--output_dir", type=str, default="")

    parser.add_argument(
        "--real_field_raw",
        type=str,
        default="/projects/genfwiml/meysam/real_field_data_numpy/drillfield_June28_raw.npy",
    )
    parser.add_argument(
        "--real_field_lisousi",
        type=str,
        default="/projects/genfwiml/meysam/real_field_data_numpy/drillfield_June28_lisousi.npy",
    )

    parser.add_argument("--expected_time", type=int, default=500)

    parser.set_defaults(normalize_x=None)
    parser.add_argument("--normalize_x", dest="normalize_x", action="store_true")
    parser.add_argument("--no_normalize_x", dest="normalize_x", action="store_false")
    parser.add_argument("--norm_x_excl_receivers", type=int, nargs="*", default=[11, 12])
    parser.add_argument("--fft_size_eq_time", action="store_true")

    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_plots", type=int, default=20)
    parser.add_argument("--save_waveforms", action="store_true")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])

    return parser.parse_args()


def main():
    args = parse_args()

    job_dir = Path(args.job_dir)

    if args.checkpoint:
        checkpoint_path = Path(args.checkpoint)
    else:
        candidates = [
            job_dir / "best_model.pt",
            job_dir / "best_model.pth",
            job_dir / "model_best.pt",
            job_dir / "checkpoint_best.pt",
            job_dir / "last_model.pt",
            job_dir / "last_model.pth",
        ]
        checkpoint_path = None
        for candidate in candidates:
            if candidate.is_file():
                checkpoint_path = candidate
                break
        if checkpoint_path is None:
            raise FileNotFoundError(
                "Could not find checkpoint. Checked:\n"
                + "\n".join(str(c) for c in candidates)
            )

    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = job_dir / "real_field_predictions"

    output_dir.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    # ai_14 paper19_noaug uses max-abs normalization by default.
    normalize_x = True if args.normalize_x is None else bool(args.normalize_x)

    print("============================================================")
    print("AI-14 real-field prediction")
    print(f"Job dir          : {job_dir}")
    print(f"Checkpoint       : {checkpoint_path}")
    print(f"Output dir       : {output_dir}")
    print(f"Device           : {device}")
    print(f"Expected time    : {args.expected_time}")
    print(f"Normalize x      : {normalize_x}")
    print(f"Excluded receivers for norm scale: {args.norm_x_excl_receivers}")
    print("============================================================")

    model, checkpoint_info = load_checkpoint_model(
        checkpoint_path=checkpoint_path,
        device=device,
    )

    reports = []

    reports.append(
        predict_real_field_file(
            model=model,
            path=args.real_field_raw,
            label="drillfield_June28_raw",
            output_dir=output_dir,
            expected_time=args.expected_time,
            normalize_x=normalize_x,
            norm_x_excl_receivers=args.norm_x_excl_receivers,
            fft_size_eq_time=args.fft_size_eq_time,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            max_plots=args.max_plots,
            save_waveforms=args.save_waveforms,
            device=device,
        )
    )

    reports.append(
        predict_real_field_file(
            model=model,
            path=args.real_field_lisousi,
            label="drillfield_June28_lisousi",
            output_dir=output_dir,
            expected_time=args.expected_time,
            normalize_x=normalize_x,
            norm_x_excl_receivers=args.norm_x_excl_receivers,
            fft_size_eq_time=args.fft_size_eq_time,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            max_plots=args.max_plots,
            save_waveforms=args.save_waveforms,
            device=device,
        )
    )

    reports = [report for report in reports if report is not None]

    full_report = {
        "model": "ai_14",
        "architecture": "VantasselEtAl2022ArchitectureTorch, single time-domain branch",
        "job_dir": str(job_dir),
        "checkpoint": str(checkpoint_path),
        "output_dir": str(output_dir),
        "device": str(device),
        "expected_time": int(args.expected_time),
        "normalize_x": bool(normalize_x),
        "norm_x_excl_receivers": list(args.norm_x_excl_receivers),
        "fft_size_eq_time": bool(args.fft_size_eq_time),
        "checkpoint_info": checkpoint_info,
        "real_field_reports": reports,
    }

    report_path = output_dir / "real_field_prediction_report.json"
    with open(report_path, "w") as f:
        json.dump(full_report, f, indent=2)

    print("============================================================")
    print("Real-field prediction complete")
    print(f"Report: {report_path}")
    print(f"Output dir: {output_dir}")
    print("============================================================")


if __name__ == "__main__":
    main()
