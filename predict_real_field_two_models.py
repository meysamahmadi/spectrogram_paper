#!/usr/bin/env python3

import json
import time
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import scipy.signal
import matplotlib.pyplot as plt


RAW_PATH = "/projects/genfwiml/meysam/real_field_data_numpy/drillfield_June28_raw.npy"
LISOUSI_PATH = "/projects/genfwiml/meysam/real_field_data_numpy/drillfield_June28_lisousi.npy"

TWO_BRANCH_RUN_DIR = "/projects/genfwiml/fwi_training_runs/vantassel_fwi_20260526_141255"
SPEC_RUN_DIR = "/projects/genfwiml/fwi_training_runs/vantassel_fwi_spectrogram_20260526_150553"

OUTPUT_ROOT = "/projects/genfwiml/meysam/real_field_predictions_separate"


def load_json_if_exists(path):
    path = Path(path)
    if path.exists():
        with open(path, "r") as f:
            return json.load(f)
    return {}


def find_checkpoint(run_dir):
    run_dir = Path(run_dir)
    if (run_dir / "best_model.pt").exists():
        return run_dir / "best_model.pt"
    if (run_dir / "last_model.pt").exists():
        return run_dir / "last_model.pt"
    raise FileNotFoundError(f"No checkpoint found in {run_dir}")


def get_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            return checkpoint["model_state_dict"]
        if "state_dict" in checkpoint:
            return checkpoint["state_dict"]
    return checkpoint


def strip_module_prefix(state_dict):
    out = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            out[k[len("module."):]] = v
        else:
            out[k] = v
    return out


def load_npy(path):
    arr = np.load(path, allow_pickle=True)
    if isinstance(arr, np.ndarray) and arr.shape == () and arr.dtype == object:
        arr = arr.item()
    return arr


def extract_array(obj, name):
    if isinstance(obj, np.ndarray):
        return obj

    if isinstance(obj, dict):
        print(f"{name} is dictionary. Keys: {list(obj.keys())}")

        possible_keys = [
            "waveform", "waveforms", "data", "x", "X",
            "raw", "signal", "signals", "trace", "traces",
            "waveforms_r30",
        ]

        for k in possible_keys:
            if k in obj:
                print(f"Using key {k!r} for {name}")
                return np.asarray(obj[k])

        raise ValueError(f"Could not find waveform key in {name}")

    raise TypeError(f"Unsupported object type for {name}: {type(obj)}")


def orient_to_24_by_time(a, expected_receivers=24):
    a = np.squeeze(np.asarray(a))

    if a.ndim != 2:
        raise ValueError(f"Expected 2D array, got {a.shape}")

    if a.shape[0] == expected_receivers:
        return a.astype(np.float32)

    if a.shape[1] == expected_receivers:
        return a.T.astype(np.float32)

    raise ValueError(f"Cannot identify receiver dimension in shape {a.shape}")


def crop_or_pad(x, expected_time=500):
    if x.shape[-1] > expected_time:
        return x[..., :expected_time]

    if x.shape[-1] < expected_time:
        pad = expected_time - x.shape[-1]
        return np.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, pad)], mode="constant")

    return x


def window_real_data(arr, expected_receivers=24, expected_time=500, stride=500):
    arr = np.squeeze(np.asarray(arr))

    if arr.ndim == 2:
        x = orient_to_24_by_time(arr, expected_receivers)

        if x.shape[-1] <= expected_time:
            return crop_or_pad(x, expected_time)[None, :, :].astype(np.float32)

        windows = []
        starts = list(range(0, x.shape[-1] - expected_time + 1, stride))

        if starts[-1] != x.shape[-1] - expected_time:
            starts.append(x.shape[-1] - expected_time)

        for s in starts:
            windows.append(x[:, s:s + expected_time])

        return np.stack(windows, axis=0).astype(np.float32)

    if arr.ndim == 3:
        if arr.shape[1] == expected_receivers:
            x = arr
        elif arr.shape[2] == expected_receivers:
            x = np.transpose(arr, (0, 2, 1))
        elif arr.shape[0] == expected_receivers:
            x = np.transpose(arr, (2, 0, 1))
        else:
            raise ValueError(f"Cannot identify receiver dimension in shape {arr.shape}")

        all_windows = []
        for i in range(x.shape[0]):
            xi = x[i].astype(np.float32)
            wi = window_real_data(
                xi,
                expected_receivers=expected_receivers,
                expected_time=expected_time,
                stride=stride,
            )
            all_windows.append(wi)

        return np.concatenate(all_windows, axis=0).astype(np.float32)

    raise ValueError(f"Unsupported real data shape: {arr.shape}")


def dc_correct(x):
    return x - np.mean(x, axis=-1, keepdims=True)


def rfft_scaled(x, n=None, axis=-1):
    if n is None:
        n = x.shape[-1]
    y = np.fft.rfft(x, n=n, axis=axis)
    y *= 2 / min(x.shape[-1], n)
    return y


def make_time_fft_input_one(waveform, expected_time=500):
    waveform = np.asarray(waveform, dtype=np.float32)
    waveform = dc_correct(waveform)

    n_time = waveform.shape[-1]
    n_fft = n_time * 2 - 1

    fft_amp = np.abs(rfft_scaled(waveform, n=n_fft, axis=-1)).astype(np.float32)

    fft_channel = np.zeros_like(waveform, dtype=np.float32)
    fft_channel[:, :fft_amp.shape[-1]] = fft_amp

    waveform = waveform / (np.max(np.abs(waveform)) + 1e-12)
    fft_channel = fft_channel / (np.max(np.abs(fft_channel)) + 1e-12)

    x = np.stack([waveform, fft_channel], axis=0).astype(np.float32)

    if x.shape != (2, 24, expected_time):
        raise ValueError(f"Expected shape (2, 24, {expected_time}), got {x.shape}")

    return x, waveform


def make_spectrogram_one(waveform_dc_norm, fs=1000.0, nperseg=64, noverlap=56, nfft=128):
    specs = []

    for rec in range(waveform_dc_norm.shape[0]):
        _, _, sxx = scipy.signal.spectrogram(
            waveform_dc_norm[rec],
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

    spec = np.stack(specs, axis=0)

    spec = np.concatenate([spec[:11], spec[13:]], axis=0)
    spec = spec / (np.max(np.abs(spec)) + 1e-12)

    return spec.astype(np.float32)


def build_inputs(samples, expected_time=500, fs=1000.0, nperseg=64, noverlap=56, nfft=128):
    x_tf_list = []
    x_spec_list = []

    for i in range(samples.shape[0]):
        x_tf, waveform_dc_norm = make_time_fft_input_one(samples[i], expected_time)
        x_spec = make_spectrogram_one(
            waveform_dc_norm,
            fs=fs,
            nperseg=nperseg,
            noverlap=noverlap,
            nfft=nfft,
        )

        x_tf_list.append(x_tf)
        x_spec_list.append(x_spec)

    return (
        np.stack(x_tf_list, axis=0).astype(np.float32),
        np.stack(x_spec_list, axis=0).astype(np.float32),
    )


class ScalingTorch(nn.Module):
    def __init__(self, fft_scale):
        super().__init__()
        self.fft_scale = fft_scale

    def forward(self, x):
        return self.fft_scale * x


class TwoBranchFWIModel(nn.Module):
    def __init__(self, branch_name_style="branch1_branch2"):
        super().__init__()

        self.rfft_n = [1, 251]
        self.fft_scale = 1000

        coeff = 2
        c32 = 32 * coeff
        c64 = 64 * coeff
        c128 = 128 * coeff

        self.scale_fft = ScalingTorch(self.fft_scale)
        self.branch_name_style = branch_name_style

        time_branch = nn.Sequential(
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

        fft_branch = nn.Sequential(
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

        if branch_name_style == "branch1_branch2":
            self.branch1 = time_branch
            self.branch2 = fft_branch
        elif branch_name_style == "branch_1_branch_2":
            self.branch_1 = time_branch
            self.branch_2 = fft_branch
        elif branch_name_style == "time_fft":
            self.time_branch = time_branch
            self.fft_branch = fft_branch
        else:
            raise ValueError(branch_name_style)

        self.after_merge = nn.Sequential(
            nn.Conv2d(c128 * 2, 512 * coeff, kernel_size=(1, 3)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2)),
            nn.Conv2d(512 * coeff, 1024 * coeff, kernel_size=(3, 3)),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(1024 * coeff, 1000),
            nn.ReLU(),
            nn.Linear(1000, 1000),
        )

    def forward(self, x):
        x_keep = torch.cat([x[:, :, :11, :], x[:, :, 13:, :]], dim=2)

        x_time = x_keep[:, 0:1, :, ::2]
        x_fft = x_keep[:, 1:2, :, self.rfft_n[0]:self.rfft_n[1]]
        x_fft = self.scale_fft(x_fft)

        if self.branch_name_style == "branch1_branch2":
            z_time = self.branch1(x_time)
            z_fft = self.branch2(x_fft)
        elif self.branch_name_style == "branch_1_branch_2":
            z_time = self.branch_1(x_time)
            z_fft = self.branch_2(x_fft)
        else:
            z_time = self.time_branch(x_time)
            z_fft = self.fft_branch(x_fft)

        z = torch.cat([z_time, z_fft], dim=1)
        y = self.after_merge(z)
        return y.view(-1, 20, 50)


class VantasselSpectrogramCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.rfft_n = [1, 251]
        self.fft_scale = 1000

        coeff = 2
        c32 = 32 * coeff
        c64 = 64 * coeff
        c128 = 128 * coeff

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

        self.time_fft_merge_trunk = nn.Sequential(
            nn.Conv2d(c128 * 2, 512 * coeff, kernel_size=(1, 3)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2)),
            nn.Conv2d(512 * coeff, 1024 * coeff, kernel_size=(3, 3)),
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
            nn.Linear(1024 * coeff + 256, 1000),
            nn.ReLU(),
            nn.Linear(1000, 1000),
        )

    def forward(self, x_tf, x_spec):
        x_keep = torch.cat([x_tf[:, :, :11, :], x_tf[:, :, 13:, :]], dim=2)

        x_time = x_keep[:, 0:1, :, ::2]
        x_fft = x_keep[:, 1:2, :, self.rfft_n[0]:self.rfft_n[1]]
        x_fft = self.scale_fft(x_fft)

        z_time = self.time_branch(x_time)
        z_fft = self.fft_branch(x_fft)

        z_tf = torch.cat([z_time, z_fft], dim=1)
        z_tf = self.time_fft_merge_trunk(z_tf)

        z_spec = self.spec_branch(x_spec)

        z = torch.cat([z_tf, z_spec], dim=1)
        y = self.head(z)

        return y.view(-1, 20, 50)


def detect_branch_style(state):
    keys = list(state.keys())

    if any(k.startswith("branch1.") for k in keys):
        return "branch1_branch2"

    if any(k.startswith("branch_1.") for k in keys):
        return "branch_1_branch_2"

    if any(k.startswith("time_branch.") for k in keys):
        return "time_fft"

    raise ValueError("Could not detect two-branch checkpoint style.")


def load_two_branch_model(run_dir, device):
    ckpt_path = find_checkpoint(run_dir)
    checkpoint = torch.load(ckpt_path, map_location=device)
    state = strip_module_prefix(get_state_dict(checkpoint))

    style = detect_branch_style(state)

    model = TwoBranchFWIModel(branch_name_style=style).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()

    print(f"Loaded two-branch model: {ckpt_path}")
    print(f"Branch style: {style}")

    return model


def load_spectrogram_model(run_dir, device):
    ckpt_path = find_checkpoint(run_dir)
    checkpoint = torch.load(ckpt_path, map_location=device)
    state = strip_module_prefix(get_state_dict(checkpoint))

    model = VantasselSpectrogramCNN().to(device)
    model.load_state_dict(state, strict=True)
    model.eval()

    print(f"Loaded spectrogram model: {ckpt_path}")

    return model


@torch.no_grad()
def predict_two_branch(model, x_tf, device, batch_size=32):
    preds = []

    for i in range(0, x_tf.shape[0], batch_size):
        xb = torch.from_numpy(x_tf[i:i + batch_size]).float().to(device)
        pred = model(xb).cpu().numpy()
        preds.append(pred)

    return np.concatenate(preds, axis=0).astype(np.float32)


@torch.no_grad()
def predict_spectrogram(model, x_tf, x_spec, device, batch_size=32):
    preds = []

    for i in range(0, x_tf.shape[0], batch_size):
        xb = torch.from_numpy(x_tf[i:i + batch_size]).float().to(device)
        sb = torch.from_numpy(x_spec[i:i + batch_size]).float().to(device)
        pred = model(xb, sb).cpu().numpy()
        preds.append(pred)

    return np.concatenate(preds, axis=0).astype(np.float32)


def denormalize(y, vs_min, vs_max):
    return y * (vs_max - vs_min) + vs_min


def summarize_prediction(name, pred_mps):
    return {
        "name": name,
        "shape": list(pred_mps.shape),
        "min_mps": float(np.min(pred_mps)),
        "max_mps": float(np.max(pred_mps)),
        "mean_mps": float(np.mean(pred_mps)),
        "std_mps": float(np.std(pred_mps)),
        "p01_mps": float(np.percentile(pred_mps, 1)),
        "p50_mps": float(np.percentile(pred_mps, 50)),
        "p99_mps": float(np.percentile(pred_mps, 99)),
    }


def save_prediction_plot(pred_mps, path, title):
    mean_pred = np.mean(pred_mps, axis=0)

    plt.figure(figsize=(8, 5))
    plt.imshow(mean_pred, aspect="auto", origin="lower")
    plt.colorbar(label="Predicted Vs (m/s)")
    plt.title(title)
    plt.xlabel("Horizontal index")
    plt.ylabel("Depth index")
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--raw_path", default=RAW_PATH)
    parser.add_argument("--lisousi_path", default=LISOUSI_PATH)

    parser.add_argument("--two_branch_run_dir", default=TWO_BRANCH_RUN_DIR)
    parser.add_argument("--spec_run_dir", default=SPEC_RUN_DIR)

    parser.add_argument("--output_root", default=OUTPUT_ROOT)

    parser.add_argument("--expected_time", type=int, default=500)
    parser.add_argument("--stride", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=32)

    parser.add_argument("--fs", type=float, default=1000.0)
    parser.add_argument("--nperseg", type=int, default=64)
    parser.add_argument("--noverlap", type=int, default=56)
    parser.add_argument("--nfft", type=int, default=128)

    parser.add_argument("--vs_min", type=float, default=None)
    parser.add_argument("--vs_max", type=float, default=None)

    args = parser.parse_args()

    output_dir = Path(args.output_root) / f"separate_predictions_{time.strftime('%Y%m%d_%H%M%S')}"
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    two_config = load_json_if_exists(Path(args.two_branch_run_dir) / "config.json")
    spec_config = load_json_if_exists(Path(args.spec_run_dir) / "config.json")

    vs_min = args.vs_min
    vs_max = args.vs_max

    if vs_min is None:
        vs_min = spec_config.get("vs_min", two_config.get("vs_min", None))

    if vs_max is None:
        vs_max = spec_config.get("vs_max", two_config.get("vs_max", None))

    if vs_min is None or vs_max is None:
        raise ValueError("vs_min/vs_max not found. Provide --vs_min and --vs_max.")

    vs_min = float(vs_min)
    vs_max = float(vs_max)

    fs = float(spec_config.get("fs", args.fs))
    nperseg = int(spec_config.get("nperseg", args.nperseg))
    noverlap = int(spec_config.get("noverlap", args.noverlap))
    nfft = int(spec_config.get("nfft", args.nfft))

    print("=" * 80)
    print("SEPARATE REAL FIELD PREDICTIONS")
    print("=" * 80)
    print(f"Device: {device}")
    print(f"Output: {output_dir}")
    print(f"Vs min/max: {vs_min}, {vs_max}")
    print("=" * 80)

    raw_arr = extract_array(load_npy(args.raw_path), "raw")
    lisousi_arr = extract_array(load_npy(args.lisousi_path), "lisousi")

    raw_samples = window_real_data(raw_arr, expected_time=args.expected_time, stride=args.stride)
    lisousi_samples = window_real_data(lisousi_arr, expected_time=args.expected_time, stride=args.stride)

    print(f"raw_samples shape    : {raw_samples.shape}")
    print(f"lisousi_samples shape: {lisousi_samples.shape}")

    raw_x_tf, raw_x_spec = build_inputs(
        raw_samples,
        expected_time=args.expected_time,
        fs=fs,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
    )

    lisousi_x_tf, lisousi_x_spec = build_inputs(
        lisousi_samples,
        expected_time=args.expected_time,
        fs=fs,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
    )

    two_model = load_two_branch_model(args.two_branch_run_dir, device)
    spec_model = load_spectrogram_model(args.spec_run_dir, device)

    pred_raw_two_norm = predict_two_branch(two_model, raw_x_tf, device, args.batch_size)
    pred_lisousi_two_norm = predict_two_branch(two_model, lisousi_x_tf, device, args.batch_size)

    pred_raw_spec_norm = predict_spectrogram(spec_model, raw_x_tf, raw_x_spec, device, args.batch_size)
    pred_lisousi_spec_norm = predict_spectrogram(spec_model, lisousi_x_tf, lisousi_x_spec, device, args.batch_size)

    pred_raw_two_mps = denormalize(pred_raw_two_norm, vs_min, vs_max)
    pred_lisousi_two_mps = denormalize(pred_lisousi_two_norm, vs_min, vs_max)

    pred_raw_spec_mps = denormalize(pred_raw_spec_norm, vs_min, vs_max)
    pred_lisousi_spec_mps = denormalize(pred_lisousi_spec_norm, vs_min, vs_max)

    np.save(output_dir / "prediction_raw_two_branch_norm.npy", pred_raw_two_norm)
    np.save(output_dir / "prediction_raw_two_branch_mps.npy", pred_raw_two_mps)

    np.save(output_dir / "prediction_lisousi_two_branch_norm.npy", pred_lisousi_two_norm)
    np.save(output_dir / "prediction_lisousi_two_branch_mps.npy", pred_lisousi_two_mps)

    np.save(output_dir / "prediction_raw_spectrogram_norm.npy", pred_raw_spec_norm)
    np.save(output_dir / "prediction_raw_spectrogram_mps.npy", pred_raw_spec_mps)

    np.save(output_dir / "prediction_lisousi_spectrogram_norm.npy", pred_lisousi_spec_norm)
    np.save(output_dir / "prediction_lisousi_spectrogram_mps.npy", pred_lisousi_spec_mps)

    np.savez_compressed(
        output_dir / "all_predictions_separate.npz",
        raw_samples=raw_samples,
        lisousi_samples=lisousi_samples,
        raw_x_tf=raw_x_tf,
        raw_x_spec=raw_x_spec,
        lisousi_x_tf=lisousi_x_tf,
        lisousi_x_spec=lisousi_x_spec,
        pred_raw_two_norm=pred_raw_two_norm,
        pred_raw_two_mps=pred_raw_two_mps,
        pred_lisousi_two_norm=pred_lisousi_two_norm,
        pred_lisousi_two_mps=pred_lisousi_two_mps,
        pred_raw_spec_norm=pred_raw_spec_norm,
        pred_raw_spec_mps=pred_raw_spec_mps,
        pred_lisousi_spec_norm=pred_lisousi_spec_norm,
        pred_lisousi_spec_mps=pred_lisousi_spec_mps,
        vs_min=np.array(vs_min),
        vs_max=np.array(vs_max),
    )

    summaries = [
        summarize_prediction("raw data + two-branch model", pred_raw_two_mps),
        summarize_prediction("lisousi data + two-branch model", pred_lisousi_two_mps),
        summarize_prediction("raw data + spectrogram model", pred_raw_spec_mps),
        summarize_prediction("lisousi data + spectrogram model", pred_lisousi_spec_mps),
    ]

    with open(output_dir / "prediction_summaries.json", "w") as f:
        json.dump(summaries, f, indent=2)

    for s in summaries:
        print("\n" + "-" * 80)
        print(s["name"])
        print("-" * 80)
        print(f"shape : {s['shape']}")
        print(f"min   : {s['min_mps']:.3f} m/s")
        print(f"max   : {s['max_mps']:.3f} m/s")
        print(f"mean  : {s['mean_mps']:.3f} m/s")
        print(f"std   : {s['std_mps']:.3f} m/s")
        print(f"p01   : {s['p01_mps']:.3f} m/s")
        print(f"p50   : {s['p50_mps']:.3f} m/s")
        print(f"p99   : {s['p99_mps']:.3f} m/s")

    save_prediction_plot(
        pred_raw_two_mps,
        plot_dir / "raw_two_branch_mean_prediction.png",
        "Raw data | Two-branch model",
    )

    save_prediction_plot(
        pred_lisousi_two_mps,
        plot_dir / "lisousi_two_branch_mean_prediction.png",
        "Lisousi data | Two-branch model",
    )

    save_prediction_plot(
        pred_raw_spec_mps,
        plot_dir / "raw_spectrogram_mean_prediction.png",
        "Raw data | Spectrogram model",
    )

    save_prediction_plot(
        pred_lisousi_spec_mps,
        plot_dir / "lisousi_spectrogram_mean_prediction.png",
        "Lisousi data | Spectrogram model",
    )

    with open(output_dir / "run_config.json", "w") as f:
        json.dump(
            {
                "raw_path": args.raw_path,
                "lisousi_path": args.lisousi_path,
                "two_branch_run_dir": args.two_branch_run_dir,
                "spec_run_dir": args.spec_run_dir,
                "vs_min": vs_min,
                "vs_max": vs_max,
                "device": str(device),
                "raw_samples_shape": list(raw_samples.shape),
                "lisousi_samples_shape": list(lisousi_samples.shape),
                "raw_x_tf_shape": list(raw_x_tf.shape),
                "raw_x_spec_shape": list(raw_x_spec.shape),
                "lisousi_x_tf_shape": list(lisousi_x_tf.shape),
                "lisousi_x_spec_shape": list(lisousi_x_spec.shape),
            },
            f,
            indent=2,
        )

    print("\n" + "=" * 80)
    print("DONE")
    print("=" * 80)
    print(f"Saved separate predictions in: {output_dir}")
    print(f"Plots saved in: {plot_dir}")


if __name__ == "__main__":
    main()