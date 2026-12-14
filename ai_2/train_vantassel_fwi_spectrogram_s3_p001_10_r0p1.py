import os
import glob
import json
import math
import copy
import argparse
from pathlib import Path

import h5py
import numpy as np
import scipy.signal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed=7):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================
# Vs preprocessing
# Same target logic as before: crop + pool to 20 x 50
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
    trunc_y_index = get_trunc_y_or_z_index(
        y_lim, del_y, trunc_start_y, trunc_end_y
    )
    trunc_z_index = get_trunc_y_or_z_index(
        z_lim, del_z, trunc_start_z, trunc_end_z
    )

    return vs[:, :, trunc_y_index][:, trunc_z_index, :]


def pooling_multi(array, kernel_size_2d=(4, 4), method="mean", dtype="float32"):
    assert array.ndim == 3, f"Expected array shape (N, Z, Y), got {array.shape}"

    kz, ky = kernel_size_2d
    n, z, y = array.shape

    if z % kz != 0 or y % ky != 0:
        raise ValueError(
            f"Array shape {array.shape} is not divisible by pooling kernel {kernel_size_2d}"
        )

    array = array.reshape(n, z // kz, kz, y // ky, ky)

    if method == "mean":
        pooled = np.nanmean(array, axis=(2, 4))
    elif method == "max":
        pooled = np.nanmax(array, axis=(2, 4))
    else:
        raise ValueError("method must be 'mean' or 'max'")

    return pooled.astype(dtype)


def preprocess_vs(vs_raw):
    vs = np.asarray(vs_raw)

    if vs.ndim == 2:
        vs = vs[None, ...]

    vs = truncate_read_files_vs(
        vs,
        y_lim=60,
        del_y=0.25,
        trunc_start_y=5,
        trunc_end_y=55,
        z_lim=25,
        del_z=0.25,
        trunc_start_z=0,
        trunc_end_z=20,
    )

    vs = pooling_multi(vs, kernel_size_2d=(4, 4), method="mean")[0]

    if vs.shape != (20, 50):
        raise ValueError(f"Expected Vs target shape (20, 50), got {vs.shape}")

    return vs.astype(np.float32)


# ============================================================
# Waveform preprocessing
# Time + FFT channel, based on your previous preprocessing logic
# ============================================================

def sanitize_waveform_shape(waveform, expected_receivers=24, expected_time=500):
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

    if waveform.shape[0] != expected_receivers:
        raise ValueError(f"Expected {expected_receivers} receivers, got {waveform.shape[0]}")

    n_time = waveform.shape[1]

    if n_time > expected_time:
        waveform = waveform[:, :expected_time]
    elif n_time < expected_time:
        pad_width = expected_time - n_time
        waveform = np.pad(waveform, ((0, 0), (0, pad_width)), mode="constant")

    return waveform.astype(np.float32)


def dc_correct_batch(waveforms):
    return waveforms - np.mean(waveforms, axis=2, keepdims=True)


def rfft(amplitude, **kwargs):
    n = kwargs.get("n", amplitude.shape[-1])
    fft = np.fft.rfft(amplitude, **kwargs)
    fft *= 2 / min(amplitude.shape[-1], n)
    return fft


def make_time_fft_input(waveform, expected_time=500, normalize=True):
    """
    Input:
        waveform: (24, 500)

    Output:
        x_time_fft: (2, 24, 500)
            channel 0 = time-domain waveform
            channel 1 = FFT amplitude stored into length 500
    """

    waveform = waveform.astype(np.float32)
    waveform = waveform[None, :, :]
    waveform = dc_correct_batch(waveform)[0]

    n_time = waveform.shape[-1]
    n_fft = n_time * 2 - 1

    fft_complex = rfft(waveform, n=n_fft, axis=-1)
    fft_amp = np.abs(fft_complex).astype(np.float32)

    fft_channel = np.zeros_like(waveform, dtype=np.float32)
    fft_channel[:, :fft_amp.shape[-1]] = fft_amp

    if normalize:
        time_max = np.max(np.abs(waveform)) + 1e-12
        fft_max = np.max(np.abs(fft_channel)) + 1e-12

        waveform = waveform / time_max
        fft_channel = fft_channel / fft_max

    x = np.stack([waveform, fft_channel], axis=0)

    if x.shape != (2, 24, expected_time):
        raise ValueError(f"Expected time/FFT input shape (2, 24, {expected_time}), got {x.shape}")

    return x.astype(np.float32), waveform.astype(np.float32)


# ============================================================
# Spectrogram preprocessing
# ============================================================

def make_spectrogram_input(
    waveform_dc,
    fs=1000.0,
    nperseg=64,
    noverlap=56,
    nfft=128,
    remove_receivers=True,
    normalize=True,
):
    """
    Input:
        waveform_dc: (24, 500), already DC corrected

    Output:
        spec_input: (22, F, T) if remove_receivers=True
                    receiver dimension is used as CNN channel dimension
    """

    specs = []

    for rec in range(waveform_dc.shape[0]):
        f, t, sxx = scipy.signal.spectrogram(
            waveform_dc[rec],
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

    if remove_receivers:
        spec = np.concatenate([spec[:11], spec[13:]], axis=0)

    if normalize:
        spec = spec / (np.max(np.abs(spec)) + 1e-12)

    return spec.astype(np.float32)


# ============================================================
# File discovery and sample indexing
# ============================================================

def discover_hdf5_files(folder):
    files = sorted(glob.glob(os.path.join(folder, "*.hdf5")))

    if len(files) == 0:
        files = sorted(glob.glob(os.path.join(folder, "*.h5")))

    if len(files) == 0:
        raise FileNotFoundError(f"No HDF5 files found in {folder}")

    return files


def build_sample_index(files):
    sample_index = []

    for file_path in files:
        with h5py.File(file_path, "r") as f:
            n_samples = f["data_after_utils"]["waveforms_r30"].shape[0]

        for i in range(n_samples):
            sample_index.append((file_path, i))

    return sample_index


def compute_train_vs_min_max(train_files):
    print("Computing train Vs min/max after cropping and pooling...")

    global_min = np.inf
    global_max = -np.inf
    count = 0

    for file_path in train_files:
        print(f"  scanning {file_path}")

        with h5py.File(file_path, "r") as f:
            vs_dataset = f["data_after_utils"]["vs"]

            for i in range(vs_dataset.shape[0]):
                vs = preprocess_vs(vs_dataset[i])
                global_min = min(global_min, float(np.nanmin(vs)))
                global_max = max(global_max, float(np.nanmax(vs)))
                count += 1

    if count == 0:
        raise RuntimeError("No training samples found.")

    print(f"Train Vs min = {global_min}")
    print(f"Train Vs max = {global_max}")

    return global_min, global_max


# ============================================================
# Dataset
# ============================================================

class FWISpectrogramDataset(Dataset):
    def __init__(
        self,
        files,
        expected_time=500,
        vs_min=None,
        vs_max=None,
        fs=1000.0,
        nperseg=64,
        noverlap=56,
        nfft=128,
    ):
        self.files = files
        self.sample_index = build_sample_index(files)

        self.expected_time = expected_time
        self.vs_min = vs_min
        self.vs_max = vs_max

        self.fs = fs
        self.nperseg = nperseg
        self.noverlap = noverlap
        self.nfft = nfft

    def __len__(self):
        return len(self.sample_index)

    def __getitem__(self, idx):
        file_path, local_idx = self.sample_index[idx]

        with h5py.File(file_path, "r") as f:
            waveform_raw = f["data_after_utils"]["waveforms_r30"][local_idx]
            vs_raw = f["data_after_utils"]["vs"][local_idx]

        waveform = sanitize_waveform_shape(
            waveform_raw,
            expected_receivers=24,
            expected_time=self.expected_time,
        )

        x_time_fft, waveform_dc = make_time_fft_input(
            waveform,
            expected_time=self.expected_time,
            normalize=True,
        )

        x_spec = make_spectrogram_input(
            waveform_dc,
            fs=self.fs,
            nperseg=self.nperseg,
            noverlap=self.noverlap,
            nfft=self.nfft,
            remove_receivers=True,
            normalize=True,
        )

        y = preprocess_vs(vs_raw)

        if self.vs_min is not None and self.vs_max is not None:
            y = (y - self.vs_min) / (self.vs_max - self.vs_min + 1e-12)

        x_time_fft = torch.from_numpy(x_time_fft).float()
        x_spec = torch.from_numpy(x_spec).float()
        y = torch.from_numpy(y).float()

        return x_time_fft, x_spec, y


# ============================================================
# New three-branch AI architecture
# ============================================================

class ScalingTorch(nn.Module):
    def __init__(self, fft_scale):
        super().__init__()
        self.fft_scale = fft_scale

    def forward(self, x):
        return self.fft_scale * x


class VantasselSpectrogramCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.name = "VantasselAndBhochhibhoya2025_Time_FFT_Spectrogram"

        self.input_shape = (2, 24, 500)
        self.output_shape = (20, 50)

        self.rfft_n = [1, 251]
        self.fft_scale = 1000

        self.coeff = 2

        c32 = 32 * self.coeff
        c64 = 64 * self.coeff
        c128 = 128 * self.coeff

        self.scale_fft = ScalingTorch(self.fft_scale)

        # --------------------------------------------------------
        # Branch 1: time-domain waveform
        # Input after slicing: (batch, 1, 22, 250)
        # --------------------------------------------------------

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

        # --------------------------------------------------------
        # Branch 2: FFT amplitude
        # Input after slicing: (batch, 1, 22, 250)
        # --------------------------------------------------------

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

        # --------------------------------------------------------
        # Original merged time + FFT trunk
        # This preserves the idea of merging the two original branches.
        # --------------------------------------------------------

        self.time_fft_merge_trunk = nn.Sequential(
            nn.Conv2d(c128 * 2, 512 * self.coeff, kernel_size=(1, 3)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2)),

            nn.Conv2d(512 * self.coeff, 1024 * self.coeff, kernel_size=(3, 3)),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )

        # --------------------------------------------------------
        # Branch 3: spectrogram branch
        # Input: (batch, 22, F, T)
        # 22 receiver spectrograms are treated as CNN channels.
        # --------------------------------------------------------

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

        # --------------------------------------------------------
        # Final regression head
        # Time+FFT trunk output = 2048
        # Spectrogram branch output = 256
        # Total = 2304
        # --------------------------------------------------------

        self.head = nn.Sequential(
            nn.Linear(1024 * self.coeff + 256, 1000),
            nn.ReLU(),
            nn.Linear(1000, self.output_shape[0] * self.output_shape[1]),
        )

    def forward(self, x_time_fft, x_spec):
        """
        x_time_fft:
            shape = (batch, 2, 24, 500)

        x_spec:
            shape = (batch, 22, F, T)

        output:
            shape = (batch, 20, 50)
        """

        assert x_time_fft.ndim == 4, f"Expected 4D x_time_fft, got {x_time_fft.shape}"
        assert x_time_fft.shape[1:] == self.input_shape, (
            f"Expected x_time_fft shape (batch, {self.input_shape}), got {x_time_fft.shape}"
        )

        assert x_spec.ndim == 4, f"Expected 4D x_spec, got {x_spec.shape}"
        assert x_spec.shape[1] == 22, (
            f"Expected x_spec to have 22 receiver channels, got {x_spec.shape}"
        )

        # Remove receivers 11 and 12 from time/FFT input.
        x_keep = torch.cat(
            [x_time_fft[:, :, :11, :], x_time_fft[:, :, 13:, :]],
            dim=2,
        )

        # Time branch
        input_time = x_keep[:, 0:1, :, ::2]

        # FFT branch
        input_fft = x_keep[:, 1:2, :, self.rfft_n[0]: self.rfft_n[1]]
        input_fft = self.scale_fft(input_fft)

        z_time = self.time_branch(input_time)
        z_fft = self.fft_branch(input_fft)

        z_time_fft = torch.cat([z_time, z_fft], dim=1)
        z_time_fft = self.time_fft_merge_trunk(z_time_fft)

        z_spec = self.spec_branch(x_spec)

        z = torch.cat([z_time_fft, z_spec], dim=1)

        out = self.head(z)
        out = out.view(-1, self.output_shape[0], self.output_shape[1])

        return out




# ============================================================
# Metrics, plotting, and real-field inference helpers
# ============================================================

def denormalize_vs(y_norm, vs_min, vs_max):
    return y_norm * (vs_max - vs_min) + vs_min


def regression_metrics_np(y_true_norm, y_pred_norm, vs_min, vs_max):
    """
    Compute global and zone-wise metrics in both normalized units and real Vs units.

    y_true_norm, y_pred_norm: arrays with shape (N, 20, 50)
    """
    y_true_norm = np.asarray(y_true_norm, dtype=np.float64)
    y_pred_norm = np.asarray(y_pred_norm, dtype=np.float64)

    y_true = denormalize_vs(y_true_norm, vs_min, vs_max)
    y_pred = denormalize_vs(y_pred_norm, vs_min, vs_max)

    err_norm = y_pred_norm - y_true_norm
    err = y_pred - y_true
    abs_err = np.abs(err)

    mse_norm = float(np.mean(err_norm ** 2))
    mae_norm = float(np.mean(np.abs(err_norm)))
    rmse_norm = float(np.sqrt(mse_norm))

    mse_mps = float(np.mean(err ** 2))
    mae_mps = float(np.mean(abs_err))
    rmse_mps = float(np.sqrt(mse_mps))
    median_ae_mps = float(np.median(abs_err))
    bias_mps = float(np.mean(err))

    denom = np.maximum(np.abs(y_true), 1e-12)
    mape_percent = float(np.mean(abs_err / denom) * 100.0)

    yt = y_true.reshape(-1)
    yp = y_pred.reshape(-1)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / (ss_tot + 1e-12))

    if np.std(yt) < 1e-12 or np.std(yp) < 1e-12:
        pearson_r = float("nan")
    else:
        pearson_r = float(np.corrcoef(yt, yp)[0, 1])

    # Depth zones are based on rows of the 20 x 50 Vs output.
    zones = {
        "shallow_rows_0_5": slice(0, 5),
        "middle_rows_5_12": slice(5, 12),
        "deep_rows_12_20": slice(12, 20),
    }

    zone_metrics = {}
    for name, sl in zones.items():
        zerr = err[:, sl, :]
        zabs = np.abs(zerr)
        zone_metrics[f"mae_mps_{name}"] = float(np.mean(zabs))
        zone_metrics[f"rmse_mps_{name}"] = float(np.sqrt(np.mean(zerr ** 2)))
        zone_metrics[f"bias_mps_{name}"] = float(np.mean(zerr))

    depthwise = {
        "depth_row": np.arange(y_true.shape[1], dtype=int),
        "mae_mps": np.mean(abs_err, axis=(0, 2)),
        "rmse_mps": np.sqrt(np.mean(err ** 2, axis=(0, 2))),
        "bias_mps": np.mean(err, axis=(0, 2)),
        "mae_norm": np.mean(np.abs(err_norm), axis=(0, 2)),
        "rmse_norm": np.sqrt(np.mean(err_norm ** 2, axis=(0, 2))),
    }

    metrics = {
        "mse_norm": mse_norm,
        "mae_norm": mae_norm,
        "rmse_norm": rmse_norm,
        "mse_mps": mse_mps,
        "mae_mps": mae_mps,
        "rmse_mps": rmse_mps,
        "median_ae_mps": median_ae_mps,
        "bias_mps": bias_mps,
        "mape_percent": mape_percent,
        "r2": r2,
        "pearson_r": pearson_r,
    }
    metrics.update(zone_metrics)

    return metrics, depthwise


def save_depthwise_csv(depthwise, path):
    header = "depth_row,mae_mps,rmse_mps,bias_mps,mae_norm,rmse_norm"
    arr = np.column_stack([
        depthwise["depth_row"],
        depthwise["mae_mps"],
        depthwise["rmse_mps"],
        depthwise["bias_mps"],
        depthwise["mae_norm"],
        depthwise["rmse_norm"],
    ])
    np.savetxt(path, arr, delimiter=",", header=header, comments="", fmt=["%d", "%.8g", "%.8g", "%.8g", "%.8g", "%.8g"])


def save_depthwise_plot(depthwise, path):
    plt.figure(figsize=(6, 7))
    plt.plot(depthwise["mae_mps"], depthwise["depth_row"], marker="o", label="MAE")
    plt.plot(depthwise["rmse_mps"], depthwise["depth_row"], marker="s", label="RMSE")
    plt.gca().invert_yaxis()
    plt.xlabel("Error (m/s)")
    plt.ylabel("Depth row")
    plt.title("Depth-wise test error")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def save_training_curves(history_csv, output_dir):
    try:
        data = np.genfromtxt(history_csv, delimiter=",", names=True)
        if data.size == 0:
            return
        plt.figure(figsize=(7, 5))
        plt.plot(data["epoch"], data["train_loss"], label="train loss")
        plt.plot(data["epoch"], data["val_loss"], label="val loss")
        plt.xlabel("Epoch")
        plt.ylabel("MSE loss (normalized)")
        plt.title("Training and validation loss")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "training_validation_loss.png"), dpi=300)
        plt.close()

        plt.figure(figsize=(7, 5))
        plt.plot(data["epoch"], data["train_mae"], label="train MAE")
        plt.plot(data["epoch"], data["val_mae"], label="val MAE")
        plt.xlabel("Epoch")
        plt.ylabel("MAE (normalized)")
        plt.title("Training and validation MAE")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "training_validation_mae.png"), dpi=300)
        plt.close()
    except Exception as exc:
        print(f"Warning: could not save training curves: {exc}")


def save_test_prediction_plots(y_true_norm, y_pred_norm, vs_min, vs_max, output_dir, max_examples=12):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    y_true = denormalize_vs(y_true_norm, vs_min, vs_max)
    y_pred = denormalize_vs(y_pred_norm, vs_min, vs_max)
    err = y_pred - y_true

    n = min(max_examples, y_true.shape[0])
    for i in range(n):
        vmin = float(min(np.min(y_true[i]), np.min(y_pred[i])))
        vmax = float(max(np.max(y_true[i]), np.max(y_pred[i])))
        emax = float(np.max(np.abs(err[i])) + 1e-12)

        fig, axs = plt.subplots(1, 3, figsize=(13, 4))
        im0 = axs[0].imshow(y_true[i], aspect="auto", origin="upper", vmin=vmin, vmax=vmax)
        axs[0].set_title("True Vs (m/s)")
        plt.colorbar(im0, ax=axs[0], fraction=0.046, pad=0.04)

        im1 = axs[1].imshow(y_pred[i], aspect="auto", origin="upper", vmin=vmin, vmax=vmax)
        axs[1].set_title("Predicted Vs (m/s)")
        plt.colorbar(im1, ax=axs[1], fraction=0.046, pad=0.04)

        im2 = axs[2].imshow(err[i], aspect="auto", origin="upper", vmin=-emax, vmax=emax)
        axs[2].set_title("Prediction - True (m/s)")
        plt.colorbar(im2, ax=axs[2], fraction=0.046, pad=0.04)

        for ax in axs:
            ax.set_xlabel("Horizontal cell")
            ax.set_ylabel("Depth row")

        plt.tight_layout()
        plt.savefig(output_dir / f"test_prediction_{i:03d}.png", dpi=300)
        plt.close(fig)


def load_real_field_waveforms(npy_path, expected_receivers=24, expected_time=500):
    """
    Loads real-field NumPy waveform data and converts it to a list/array of samples.

    Accepted common shapes:
      (24, T), (T, 24), (N, 24, T), (N, T, 24), or arrays with singleton dimensions.
    Each sample is finally sanitized to (24, expected_time).
    """
    arr = np.load(npy_path)
    arr = np.asarray(arr)
    arr = np.squeeze(arr)

    if arr.ndim == 2:
        samples = [arr]
    elif arr.ndim == 3:
        if arr.shape[1] == expected_receivers:
            samples = [arr[i] for i in range(arr.shape[0])]
        elif arr.shape[2] == expected_receivers:
            samples = [arr[i].T for i in range(arr.shape[0])]
        elif arr.shape[0] == expected_receivers:
            samples = [arr]
        else:
            raise ValueError(
                f"Cannot interpret real-field array shape {arr.shape}. Expected one dimension to be {expected_receivers}."
            )
    elif arr.ndim > 3:
        # Flatten all leading dimensions and keep the last two as waveform-like dimensions.
        reshaped = arr.reshape((-1,) + arr.shape[-2:])
        samples = [reshaped[i] for i in range(reshaped.shape[0])]
    else:
        raise ValueError(f"Cannot interpret real-field array shape {arr.shape}")

    clean = []
    for s in samples:
        clean.append(
            sanitize_waveform_shape(
                s,
                expected_receivers=expected_receivers,
                expected_time=expected_time,
            )
        )

    return np.stack(clean, axis=0).astype(np.float32)


@torch.no_grad()
def predict_real_field_file(
    model,
    npy_path,
    device,
    output_dir,
    vs_min,
    vs_max,
    expected_time=500,
    fs=1000.0,
    nperseg=64,
    noverlap=56,
    nfft=128,
    prefix="real_field",
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    waveforms = load_real_field_waveforms(
        npy_path,
        expected_receivers=24,
        expected_time=expected_time,
    )

    preds_norm = []
    model.eval()

    for i, waveform in enumerate(waveforms):
        x_time_fft, waveform_dc = make_time_fft_input(
            waveform,
            expected_time=expected_time,
            normalize=True,
        )
        x_spec = make_spectrogram_input(
            waveform_dc,
            fs=fs,
            nperseg=nperseg,
            noverlap=noverlap,
            nfft=nfft,
            remove_receivers=True,
            normalize=True,
        )

        x_time_fft_t = torch.from_numpy(x_time_fft).float().unsqueeze(0).to(device)
        x_spec_t = torch.from_numpy(x_spec).float().unsqueeze(0).to(device)

        pred_norm = model(x_time_fft_t, x_spec_t).cpu().numpy()[0]
        preds_norm.append(pred_norm)

        pred_mps = denormalize_vs(pred_norm, vs_min, vs_max)

        plt.figure(figsize=(8, 4))
        im = plt.imshow(pred_mps, aspect="auto", origin="upper")
        plt.colorbar(im, label="Vs (m/s)")
        plt.xlabel("Horizontal cell")
        plt.ylabel("Depth row")
        plt.title(f"Real-field prediction: {prefix}, sample {i}")
        plt.tight_layout()
        plt.savefig(output_dir / f"{prefix}_prediction_{i:03d}.png", dpi=300)
        plt.close()

    preds_norm = np.stack(preds_norm, axis=0)
    preds_mps = denormalize_vs(preds_norm, vs_min, vs_max)

    np.save(output_dir / f"{prefix}_predictions_norm.npy", preds_norm.astype(np.float32))
    np.save(output_dir / f"{prefix}_predictions_mps.npy", preds_mps.astype(np.float32))

    if preds_mps.shape[0] > 1:
        mean_pred = np.mean(preds_mps, axis=0)
        plt.figure(figsize=(8, 4))
        im = plt.imshow(mean_pred, aspect="auto", origin="upper")
        plt.colorbar(im, label="Vs (m/s)")
        plt.xlabel("Horizontal cell")
        plt.ylabel("Depth row")
        plt.title(f"Mean real-field prediction: {prefix}")
        plt.tight_layout()
        plt.savefig(output_dir / f"{prefix}_prediction_mean.png", dpi=300)
        plt.close()

    return {
        "file": str(npy_path),
        "prefix": prefix,
        "n_samples": int(preds_mps.shape[0]),
        "prediction_shape": list(preds_mps.shape),
        "saved_predictions_mps": str(output_dir / f"{prefix}_predictions_mps.npy"),
        "saved_predictions_norm": str(output_dir / f"{prefix}_predictions_norm.npy"),
    }


@torch.no_grad()
def evaluate_detailed(model, loader, criterion, device, vs_min, vs_max):
    model.eval()

    total_loss = 0.0
    total_mae = 0.0
    total_samples = 0
    y_true_list = []
    y_pred_list = []

    for x_time_fft, x_spec, y in loader:
        x_time_fft = x_time_fft.to(device, non_blocking=True)
        x_spec = x_spec.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        pred = model(x_time_fft, x_spec)
        loss = criterion(pred, y)

        batch_size = y.shape[0]
        total_loss += loss.item() * batch_size
        total_mae += torch.mean(torch.abs(pred - y)).item() * batch_size
        total_samples += batch_size

        y_true_list.append(y.cpu().numpy())
        y_pred_list.append(pred.cpu().numpy())

    y_true_norm = np.concatenate(y_true_list, axis=0)
    y_pred_norm = np.concatenate(y_pred_list, axis=0)

    metrics, depthwise = regression_metrics_np(
        y_true_norm=y_true_norm,
        y_pred_norm=y_pred_norm,
        vs_min=vs_min,
        vs_max=vs_max,
    )

    # Preserve the previous names too.
    metrics["loss"] = total_loss / total_samples
    metrics["mae"] = total_mae / total_samples

    return metrics, depthwise, y_true_norm, y_pred_norm


# ============================================================
# Training and evaluation
# ============================================================

def train_one_epoch(model, loader, optimizer, criterion, device, use_amp=False):
    model.train()

    total_loss = 0.0
    total_mae = 0.0
    total_samples = 0

    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    for x_time_fft, x_spec, y in loader:
        x_time_fft = x_time_fft.to(device, non_blocking=True)
        x_spec = x_spec.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=use_amp):
            pred = model(x_time_fft, x_spec)
            loss = criterion(pred, y)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_size = y.shape[0]
        total_loss += loss.item() * batch_size
        total_mae += torch.mean(torch.abs(pred.detach() - y)).item() * batch_size
        total_samples += batch_size

    return {
        "loss": total_loss / total_samples,
        "mae": total_mae / total_samples,
    }


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()

    total_loss = 0.0
    total_mae = 0.0
    total_samples = 0

    for x_time_fft, x_spec, y in loader:
        x_time_fft = x_time_fft.to(device, non_blocking=True)
        x_spec = x_spec.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        pred = model(x_time_fft, x_spec)
        loss = criterion(pred, y)

        batch_size = y.shape[0]
        total_loss += loss.item() * batch_size
        total_mae += torch.mean(torch.abs(pred - y)).item() * batch_size
        total_samples += batch_size

    return {
        "loss": total_loss / total_samples,
        "mae": total_mae / total_samples,
    }


@torch.no_grad()
def save_test_examples(model, loader, device, output_dir, max_batches=2):
    model.eval()

    x_time_fft_list = []
    x_spec_list = []
    y_true_list = []
    y_pred_list = []

    for batch_id, (x_time_fft, x_spec, y) in enumerate(loader):
        if batch_id >= max_batches:
            break

        x_time_fft_gpu = x_time_fft.to(device)
        x_spec_gpu = x_spec.to(device)

        pred = model(x_time_fft_gpu, x_spec_gpu)

        x_time_fft_list.append(x_time_fft.numpy())
        x_spec_list.append(x_spec.numpy())
        y_true_list.append(y.numpy())
        y_pred_list.append(pred.cpu().numpy())

    np.savez_compressed(
        os.path.join(output_dir, "test_example_predictions_spectrogram_model.npz"),
        x_time_fft=np.concatenate(x_time_fft_list, axis=0),
        x_spec=np.concatenate(x_spec_list, axis=0),
        y_true=np.concatenate(y_true_list, axis=0),
        y_pred=np.concatenate(y_pred_list, axis=0),
    )


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train_dir",
        type=str,
        default="/projects/genfwiml/models_with_waveforms/training",
    )
    parser.add_argument(
        "--val_dir",
        type=str,
        default="/projects/genfwiml/models_with_waveforms/validation",
    )
    parser.add_argument(
        "--test_dir",
        type=str,
        default="/projects/genfwiml/models_with_waveforms/testing",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./vantassel_fwi_spectrogram_output",
    )

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--optimizer_name", type=str, default="Adam", choices=["Adam", "AdamW"])
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-6)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--expected_time", type=int, default=500)

    parser.add_argument("--fs", type=float, default=1000.0)
    parser.add_argument("--nperseg", type=int, default=64)
    parser.add_argument("--noverlap", type=int, default=56)
    parser.add_argument("--nfft", type=int, default=128)

    parser.add_argument(
        "--real_field_dir",
        type=str,
        default="/projects/genfwiml/meysam/real_field_data_numpy",
    )
    parser.add_argument(
        "--real_field_files",
        nargs="+",
        default=["drillfield_June28_raw.npy", "drillfield_June28_lisousi.npy"],
    )
    parser.add_argument("--max_test_plots", type=int, default=12)

    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--early_stop_patience", type=int, default=20)
    parser.add_argument("--lr_reduce_patience", type=int, default=10)
    parser.add_argument("--lr_reduce_factor", type=float, default=0.1)

    args = parser.parse_args()

    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("============================================================")
    print("THREE-BRANCH FWI TRAINING START")
    print("============================================================")
    print(f"Device: {device}")
    print(f"Train dir: {args.train_dir}")
    print(f"Val dir  : {args.val_dir}")
    print(f"Test dir : {args.test_dir}")
    print(f"Output   : {args.output_dir}")
    print("============================================================")

    train_files = discover_hdf5_files(args.train_dir)
    val_files = discover_hdf5_files(args.val_dir)
    test_files = discover_hdf5_files(args.test_dir)

    print(f"Number of train files: {len(train_files)}")
    print(f"Number of val files  : {len(val_files)}")
    print(f"Number of test files : {len(test_files)}")

    vs_min, vs_max = compute_train_vs_min_max(train_files)

    config = vars(args)
    config.update(
        {
            "hyperparameter_tag": "s3_p001_10_r0p1",
            "lr_schedule_description": "initial lr=0.001, reduce by factor 0.1 after 10 epochs with no validation improvement",
            "device": str(device),
            "train_files": train_files,
            "val_files": val_files,
            "test_files": test_files,
            "vs_min": vs_min,
            "vs_max": vs_max,
            "architecture": "time_fft_spectrogram_three_branch",
            "time_fft_input_shape": [2, 24, 500],
            "spectrogram_input_shape": "batch x 22 x frequency_bins x time_bins",
            "output_shape": [20, 50],
        }
    )

    with open(output_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    train_dataset = FWISpectrogramDataset(
        files=train_files,
        expected_time=args.expected_time,
        vs_min=vs_min,
        vs_max=vs_max,
        fs=args.fs,
        nperseg=args.nperseg,
        noverlap=args.noverlap,
        nfft=args.nfft,
    )

    val_dataset = FWISpectrogramDataset(
        files=val_files,
        expected_time=args.expected_time,
        vs_min=vs_min,
        vs_max=vs_max,
        fs=args.fs,
        nperseg=args.nperseg,
        noverlap=args.noverlap,
        nfft=args.nfft,
    )

    test_dataset = FWISpectrogramDataset(
        files=test_files,
        expected_time=args.expected_time,
        vs_min=vs_min,
        vs_max=vs_max,
        fs=args.fs,
        nperseg=args.nperseg,
        noverlap=args.noverlap,
        nfft=args.nfft,
    )

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples  : {len(val_dataset)}")
    print(f"Test samples : {len(test_dataset)}")

    # Test one sample to print shapes before training.
    x_time_fft_0, x_spec_0, y_0 = train_dataset[0]
    print("Example sample shapes:")
    print(f"  x_time_fft: {tuple(x_time_fft_0.shape)}")
    print(f"  x_spec    : {tuple(x_spec_0.shape)}")
    print(f"  y         : {tuple(y_0.shape)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    model = VantasselSpectrogramCNN().to(device)

    criterion = nn.MSELoss()
    if args.optimizer_name == "Adam":
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
    elif args.optimizer_name == "AdamW":
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
    else:
        raise ValueError(f"Unsupported optimizer_name: {args.optimizer_name}")

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=args.lr_reduce_factor,
        patience=args.lr_reduce_patience,
    )

    print("Hyperparameter setting: s3_p001_10_r0p1")
    print(f"Optimizer          : {args.optimizer_name}")
    print(f"Batch size         : {args.batch_size}")
    print(f"Initial LR         : {args.lr}")
    print(f"LR reduce patience : {args.lr_reduce_patience}")
    print(f"LR reduce factor   : {args.lr_reduce_factor}")
    print(f"Early stop patience: {args.early_stop_patience}")

    best_val_loss = math.inf
    best_epoch = -1
    patience_counter = 0

    history_path = output_dir / "history.csv"

    with open(history_path, "w") as f:
        f.write("epoch,train_loss,train_mae,val_loss,val_mae,lr\n")

    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            use_amp=args.amp and torch.cuda.is_available(),
        )

        val_metrics = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train_loss={train_metrics['loss']:.6e} | "
            f"train_mae={train_metrics['mae']:.6e} | "
            f"val_loss={val_metrics['loss']:.6e} | "
            f"val_mae={val_metrics['mae']:.6e} | "
            f"lr={current_lr:.3e}"
        )

        with open(history_path, "a") as f:
            f.write(
                f"{epoch},"
                f"{train_metrics['loss']},"
                f"{train_metrics['mae']},"
                f"{val_metrics['loss']},"
                f"{val_metrics['mae']},"
                f"{current_lr}\n"
            )

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_metrics": train_metrics,
                "val_metrics": val_metrics,
                "config": config,
            },
            output_dir / "last_model.pt",
        )

        scheduler.step(val_metrics["loss"])

        new_lr = optimizer.param_groups[0]["lr"]
        if new_lr != current_lr:
            print(f"  LR reduced by scheduler: {current_lr:.3e} -> {new_lr:.3e}")

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            patience_counter = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "train_metrics": train_metrics,
                    "val_metrics": val_metrics,
                    "config": config,
                },
                output_dir / "best_model.pt",
            )

            print(f"  New best model saved at epoch {epoch}")

        else:
            patience_counter += 1

        if patience_counter >= args.early_stop_patience:
            print(
                f"Early stopping triggered. "
                f"Best epoch: {best_epoch}, best val loss: {best_val_loss:.6e}"
            )
            break

    print("============================================================")
    print("Loading best model for testing")
    print("============================================================")

    checkpoint = torch.load(output_dir / "best_model.pt", map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_metrics, test_depthwise, y_true_norm, y_pred_norm = evaluate_detailed(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
        vs_min=vs_min,
        vs_max=vs_max,
    )

    print("============================================================")
    print("TEST RESULTS")
    print("============================================================")
    print(f"Test loss / MSE norm : {test_metrics['loss']:.6e}")
    print(f"Test MAE norm        : {test_metrics['mae_norm']:.6e}")
    print(f"Test RMSE norm       : {test_metrics['rmse_norm']:.6e}")
    print(f"Test MAE m/s         : {test_metrics['mae_mps']:.6e}")
    print(f"Test RMSE m/s        : {test_metrics['rmse_mps']:.6e}")
    print(f"Test median AE m/s   : {test_metrics['median_ae_mps']:.6e}")
    print(f"Test bias m/s        : {test_metrics['bias_mps']:.6e}")
    print(f"Test MAPE %          : {test_metrics['mape_percent']:.6e}")
    print(f"Test R2              : {test_metrics['r2']:.6e}")
    print(f"Test Pearson r       : {test_metrics['pearson_r']:.6e}")
    print(f"Shallow MAE m/s      : {test_metrics['mae_mps_shallow_rows_0_5']:.6e}")
    print(f"Middle MAE m/s       : {test_metrics['mae_mps_middle_rows_5_12']:.6e}")
    print(f"Deep MAE m/s         : {test_metrics['mae_mps_deep_rows_12_20']:.6e}")

    with open(output_dir / "test_metrics.json", "w") as f:
        json.dump(test_metrics, f, indent=2)

    save_depthwise_csv(test_depthwise, output_dir / "test_depthwise_metrics.csv")
    save_depthwise_plot(test_depthwise, output_dir / "test_depthwise_error.png")
    save_training_curves(str(history_path), str(output_dir))

    save_test_prediction_plots(
        y_true_norm=y_true_norm,
        y_pred_norm=y_pred_norm,
        vs_min=vs_min,
        vs_max=vs_max,
        output_dir=output_dir / "test_prediction_plots",
        max_examples=args.max_test_plots,
    )

    save_test_examples(
        model=model,
        loader=test_loader,
        device=device,
        output_dir=str(output_dir),
        max_batches=2,
    )

    print("============================================================")
    print("REAL FIELD PREDICTIONS")
    print("============================================================")

    real_output_dir = output_dir / "real_field_predictions"
    real_reports = []
    for real_file in args.real_field_files:
        real_path = Path(args.real_field_dir) / real_file
        if not real_path.exists():
            print(f"Warning: real-field file not found, skipping: {real_path}")
            real_reports.append({"file": str(real_path), "status": "missing"})
            continue

        prefix = Path(real_file).stem
        print(f"Predicting real-field file: {real_path}")
        report = predict_real_field_file(
            model=model,
            npy_path=real_path,
            device=device,
            output_dir=real_output_dir,
            vs_min=vs_min,
            vs_max=vs_max,
            expected_time=args.expected_time,
            fs=args.fs,
            nperseg=args.nperseg,
            noverlap=args.noverlap,
            nfft=args.nfft,
            prefix=prefix,
        )
        report["status"] = "ok"
        real_reports.append(report)

    with open(output_dir / "real_field_prediction_report.json", "w") as f:
        json.dump(real_reports, f, indent=2)

    print(f"Real-field prediction outputs saved in: {real_output_dir}")

    print("============================================================")
    print("TRAINING COMPLETE")
    print(f"Best epoch: {best_epoch}")
    print(f"Best val loss: {best_val_loss:.6e}")
    print(f"Outputs saved in: {output_dir}")
    print("============================================================")


if __name__ == "__main__":
    main()