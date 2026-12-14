#!/usr/bin/env python3
"""
Train a spectrogram-branch version of the Vantassel & Bhochhibhoya (2025)
synthetic no-augmentation run.

Goal:
- Keep the training recipe the same as train_vantassel_paper19_noaug.py.
- Change only the model/input architecture by adding a spectrogram branch.

Same as the paper19/no-augmentation baseline:
- No on-the-fly augmentation.
- No DC correction, no 20 ms taper, no 20-50 Hz bandpass filter by default.
- Target Vs is NOT normalized; the model predicts Vs directly in m/s.
- Loss is MAE/L1, not MSE.
- Adam lr=0.001, batch size=32, 60 epochs, StepLR gamma=0.1 every 10 epochs.

Architecture difference:
- Original time + absolute-rFFT branches are kept.
- A third branch receives receiver-wise spectrograms computed from the same waveform
  representation used by the time/FFT input.
"""

import argparse
import glob
import json
import math
import os
import random
import time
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
# Waveform handling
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
    Normalize each sample by the max absolute value. Relative amplitude between
    traces is preserved. Excluded receivers do not affect the scale.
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
      channel 1 = absolute rFFT amplitude placed in the first frequency bins

    Also return waveform_for_spec with shape (24, 500). This is the exact same
    time waveform used in channel 0, before receivers 11 and 12 are removed by
    the model/spectrogram branch.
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

    x_time_abs = np.transpose(out, (2, 0, 1)).astype(np.float32)  # (2, 24, 500)
    waveform_for_spec = waveform_for_time_and_fft[0].astype(np.float32)  # (24, 500)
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

    Input:
        waveform_for_spec: (24, 500), usually the same normalized waveform used
        as the time branch input.

    Output:
        spec: (22, F, T) if remove_receivers=True.
              The receiver dimension is used as the CNN channel dimension.

    No additional max-normalization is applied here by default. This keeps the
    preprocessing as close as possible to the no-augmentation baseline; the only
    new information is the spectrogram representation.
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

    spec = np.stack(specs, axis=0)  # (24, F, T)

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
# Model architecture
# ============================================================

class ScalingTorch(nn.Module):
    def __init__(self, fft_scale):
        super().__init__()
        self.fft_scale = float(fft_scale)

    def forward(self, x):
        return self.fft_scale * x


class VantasselSpectrogramCNN(nn.Module):
    """
    Three-branch model:
      1) time branch from the VB2025 architecture
      2) absolute-rFFT branch from the VB2025 architecture
      3) spectrogram branch

    The original time+FFT trunk is preserved up to the global-average-pooled
    feature vector. The spectrogram feature vector is concatenated before the
    final dense regression head.
    """
    def __init__(self):
        super().__init__()

        self.name = "VB2025_Time_FFT_Spectrogram_NoAug"
        self.input_shape = (2, 24, 500)
        self.output_shape = (20, 50)
        self.coeff = 2
        self.coeff_2 = 2
        self.rfft_n = [1, 251]
        self.fft_scale = 1000

        c32 = int(32 * self.coeff)     # 64
        c64 = int(64 * self.coeff)     # 128
        c128 = int(128 * self.coeff)   # 256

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

        # Same original post-concatenation convolutional trunk, but stop before
        # the dense layers so we can concatenate the spectrogram feature.
        self.time_fft_trunk = nn.Sequential(
            nn.Conv2d(c128 * 2, 512 * self.coeff_2, kernel_size=(1, 3)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2)),
            nn.Conv2d(512 * self.coeff_2, 1024 * self.coeff_2, kernel_size=(3, 3)),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )

        # Spectrogram input has 22 receiver channels and shape roughly
        # (batch, 22, frequency_bins, time_bins), e.g., (N,22,65,55).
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

        # Original time+FFT trunk feature = 2048. Spectrogram feature = 256.
        self.head = nn.Sequential(
            nn.Linear(1024 * self.coeff_2 + 256, 500 * self.coeff_2),
            nn.ReLU(),
            nn.Linear(500 * self.coeff_2, self.output_shape[0] * self.output_shape[1]),
        )

        self.apply(init_keras_he_uniform)

    def forward(self, x_time_abs, x_spec):
        assert x_time_abs.ndim == 4, f"Expected 4D x_time_abs, got {x_time_abs.shape}"
        assert x_time_abs.shape[1:] == self.input_shape, (
            f"Expected x_time_abs shape (batch,{self.input_shape}), got {x_time_abs.shape}"
        )
        assert x_spec.ndim == 4, f"Expected 4D x_spec, got {x_spec.shape}"
        assert x_spec.shape[1] == 22, f"Expected x_spec channel dimension=22, got {x_spec.shape}"

        # Remove receivers 11 and 12 from the time/FFT input, same as the base model.
        x_keep = torch.cat([x_time_abs[:, :, :11, :], x_time_abs[:, :, 13:, :]], dim=2)

        input_time = x_keep[:, 0:1, :, ::2]  # (N, 1, 22, 250)
        input_fft = x_keep[:, 1:2, :, self.rfft_n[0]: self.rfft_n[1]]
        input_fft = self.scale_fft(input_fft)

        z_time = self.time_branch(input_time)
        z_fft = self.fft_branch(input_fft)
        z_time_fft = torch.cat([z_time, z_fft], dim=1)
        z_time_fft = self.time_fft_trunk(z_time_fft)  # (N, 2048)

        z_spec = self.spec_branch(x_spec)  # (N, 256)
        z = torch.cat([z_time_fft, z_spec], dim=1)

        out = self.head(z)
        return out.view(-1, self.output_shape[0], self.output_shape[1])


def init_keras_he_uniform(module):
    """Closer to Keras kernel_initializer='he_uniform' + zero bias."""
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


class FWISpectrogramDataset(Dataset):
    def __init__(
        self,
        files,
        expected_time=500,
        normalize_x=True,
        norm_x_excl_receivers=(11, 12),
        fft_size_eq_time=False,
        fs=1000.0,
        nperseg=64,
        noverlap=56,
        nfft=128,
        spec_log1p=False,
        spec_scale=1.0,
    ):
        self.files = files
        self.sample_index = build_sample_index(files)
        self.expected_time = expected_time
        self.normalize_x = bool(normalize_x)
        self.norm_x_excl_receivers = tuple(norm_x_excl_receivers)
        self.fft_size_eq_time = bool(fft_size_eq_time)
        self.fs = float(fs)
        self.nperseg = int(nperseg)
        self.noverlap = int(noverlap)
        self.nfft = int(nfft)
        self.spec_log1p = bool(spec_log1p)
        self.spec_scale = float(spec_scale)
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
        self.close()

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

        x_time_abs, waveform_for_spec = make_time_abs_input_and_waveform_for_spec(
            waveform,
            normalize_x=self.normalize_x,
            norm_x_excl_receivers=self.norm_x_excl_receivers,
            fft_size_eq_time=self.fft_size_eq_time,
        )
        x_spec = make_spectrogram_input(
            waveform_for_spec,
            fs=self.fs,
            nperseg=self.nperseg,
            noverlap=self.noverlap,
            nfft=self.nfft,
            remove_receivers=True,
            spec_log1p=self.spec_log1p,
            spec_scale=self.spec_scale,
        )
        y_np = preprocess_vs(vs_raw)  # Vs in m/s; no normalization.

        return (
            torch.from_numpy(x_time_abs).float(),
            torch.from_numpy(x_spec).float(),
            torch.from_numpy(y_np).float(),
        )


# ============================================================
# Metrics, training, evaluation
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

    return {
        "mae_mps": mae,
        "rmse_mps": rmse,
        "mape_percent": mape,
        "bias_mps_pred_minus_true": bias,
        "median_absolute_error_mps": median_ae,
        "r2": r2,
    }


def depthwise_metrics_np(y_true, y_pred):
    err = y_pred - y_true
    abs_err = np.abs(err)
    depth_mae = np.mean(abs_err, axis=(0, 2))
    depth_mape = np.mean(abs_err / np.maximum(np.abs(y_true), 1e-12), axis=(0, 2)) * 100.0
    return depth_mae, depth_mape


def get_lr(optimizer):
    return optimizer.param_groups[0]["lr"]


def train_one_epoch(model, loader, optimizer, criterion, device, epoch, print_every=100, use_amp=False):
    model.train()
    total_loss = 0.0
    total_mae = 0.0
    total_samples = 0
    t0 = time.time()
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    for batch_idx, (x_time_abs, x_spec, y) in enumerate(loader, start=1):
        x_time_abs = x_time_abs.to(device, non_blocking=True)
        x_spec = x_spec.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            pred = model(x_time_abs, x_spec)
            loss = criterion(pred, y)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        bs = y.shape[0]
        total_loss += float(loss.item()) * bs
        total_mae += float(torch.mean(torch.abs(pred.detach() - y)).item()) * bs
        total_samples += bs

        if print_every > 0 and (batch_idx % print_every == 0 or batch_idx == len(loader)):
            elapsed = time.time() - t0
            print(
                f"  epoch {epoch:03d} | train batch {batch_idx:05d}/{len(loader):05d} | "
                f"MAE_loss={total_loss / total_samples:.6e} | "
                f"running_MAE_mps={total_mae / total_samples:.6e} | "
                f"samples/s={total_samples / max(elapsed, 1e-12):.1f}",
                flush=True,
            )

    return {"loss": total_loss / total_samples, "mae_mps": total_mae / total_samples}


@torch.no_grad()
def evaluate(model, loader, criterion, device, label="val", print_every=0, collect=False):
    model.eval()
    total_loss = 0.0
    total_mae = 0.0
    total_samples = 0
    y_true_all = []
    y_pred_all = []
    t0 = time.time()

    for batch_idx, (x_time_abs, x_spec, y) in enumerate(loader, start=1):
        x_time_abs = x_time_abs.to(device, non_blocking=True)
        x_spec = x_spec.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        pred = model(x_time_abs, x_spec)
        loss = criterion(pred, y)

        bs = y.shape[0]
        total_loss += float(loss.item()) * bs
        total_mae += float(torch.mean(torch.abs(pred - y)).item()) * bs
        total_samples += bs

        if collect:
            y_true_all.append(y.cpu().numpy())
            y_pred_all.append(pred.cpu().numpy())

        if print_every > 0 and (batch_idx % print_every == 0 or batch_idx == len(loader)):
            elapsed = time.time() - t0
            print(
                f"  {label} batch {batch_idx:05d}/{len(loader):05d} | "
                f"MAE_loss={total_loss / total_samples:.6e} | "
                f"running_MAE_mps={total_mae / total_samples:.6e} | "
                f"samples/s={total_samples / max(elapsed, 1e-12):.1f}",
                flush=True,
            )

    result = {"loss": total_loss / total_samples, "mae_mps": total_mae / total_samples}
    if collect:
        result["y_true"] = np.concatenate(y_true_all, axis=0)
        result["y_pred"] = np.concatenate(y_pred_all, axis=0)
    return result


def plot_history(history_path, output_dir):
    if not os.path.exists(history_path):
        return
    data = np.genfromtxt(history_path, delimiter=",", names=True)
    if data.size == 0:
        return
    epochs = np.atleast_1d(data["epoch"])

    plt.figure(figsize=(7, 5))
    plt.plot(epochs, np.atleast_1d(data["train_mae_mps"]), label="train MAE")
    plt.plot(epochs, np.atleast_1d(data["val_mae_mps"]), label="val MAE")
    plt.xlabel("Epoch")
    plt.ylabel("MAE (m/s)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "training_validation_mae_mps.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.plot(epochs, np.atleast_1d(data["lr"]), label="learning rate")
    plt.xlabel("Epoch")
    plt.ylabel("Learning rate")
    plt.yscale("log")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "learning_rate.png"), dpi=200)
    plt.close()


def plot_test_predictions(y_true, y_pred, output_dir, max_examples=12):
    os.makedirs(output_dir, exist_ok=True)
    n = min(max_examples, y_true.shape[0])
    for i in range(n):
        err = y_pred[i] - y_true[i]
        vmin = float(min(np.nanmin(y_true[i]), np.nanmin(y_pred[i])))
        vmax = float(max(np.nanmax(y_true[i]), np.nanmax(y_pred[i])))
        emax = float(np.nanmax(np.abs(err))) + 1e-12

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        im0 = axes[0].imshow(y_true[i], aspect="auto", origin="upper", vmin=vmin, vmax=vmax)
        axes[0].set_title("True Vs (m/s)")
        plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

        im1 = axes[1].imshow(y_pred[i], aspect="auto", origin="upper", vmin=vmin, vmax=vmax)
        axes[1].set_title("Predicted Vs (m/s)")
        plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

        im2 = axes[2].imshow(err, aspect="auto", origin="upper", vmin=-emax, vmax=emax)
        axes[2].set_title("Pred - True (m/s)")
        plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

        for ax in axes:
            ax.set_xlabel("Horizontal cell")
            ax.set_ylabel("Depth row")

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"test_prediction_{i:03d}.png"), dpi=200)
        plt.close(fig)


def plot_example_spectrogram(x_spec, output_path):
    """Save a quick sanity-check image for receiver-channel 0 of one spectrogram."""
    try:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        arr = x_spec[0].detach().cpu().numpy()
        plt.figure(figsize=(6, 4))
        im = plt.imshow(arr, aspect="auto", origin="lower")
        plt.xlabel("Spectrogram time bin")
        plt.ylabel("Frequency bin")
        plt.title("Example spectrogram input, receiver channel 0")
        plt.colorbar(im)
        plt.tight_layout()
        plt.savefig(output_path, dpi=200)
        plt.close()
    except Exception as exc:
        print(f"Warning: could not save example spectrogram: {exc}")


# ============================================================
# Main
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--train_dir", type=str, default="/projects/genfwiml/models_with_waveforms/training")
    parser.add_argument("--val_dir", type=str, default="/projects/genfwiml/models_with_waveforms/validation")
    parser.add_argument("--test_dir", type=str, default="/projects/genfwiml/models_with_waveforms/testing")
    parser.add_argument("--output_dir", type=str, default="./vantassel_paper19_noaug_spectrogram_output")

    parser.add_argument(
        "--preset",
        type=str,
        default="paper19_noaug",
        choices=["paper19_noaug", "strict_no_preaug"],
        help=(
            "paper19_noaug: no DC/taper/filter/augmentation, but keep max-abs waveform normalization before FFT/spec. "
            "strict_no_preaug: no DC/taper/filter/augmentation and no waveform normalization."
        ),
    )

    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--adam_eps", type=float, default=1e-7, help="Keras Adam default epsilon is 1e-7.")
    parser.add_argument("--lr_step_epochs", type=int, default=10)
    parser.add_argument("--lr_gamma", type=float, default=0.1)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--prefetch_factor", type=int, default=2)
    parser.add_argument("--print_every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--expected_time", type=int, default=500)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--max_test_plots", type=int, default=12)
    parser.add_argument("--save_all_test_predictions", action="store_true")

    # Spectrogram parameters. Defaults match your earlier spectrogram run.
    parser.add_argument("--fs", type=float, default=1000.0)
    parser.add_argument("--nperseg", type=int, default=64)
    parser.add_argument("--noverlap", type=int, default=56)
    parser.add_argument("--nfft", type=int, default=128)
    parser.add_argument("--spec_log1p", action="store_true")
    parser.add_argument("--spec_scale", type=float, default=1.0)

    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed, deterministic=args.deterministic)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.preset == "paper19_noaug":
        normalize_x = True
    elif args.preset == "strict_no_preaug":
        normalize_x = False
    else:
        raise ValueError(args.preset)

    preprocess_config = {
        "augmentation": False,
        "dc_correction": False,
        "cosine_taper_ms": 0.0,
        "bandpass_filter": None,
        "normalize_x": normalize_x,
        "norm_x_excl_receivers": [11, 12],
        "norm_x_fft": False,
        "norm_vs": False,
        "fft_option": "time_abs",
        "fft_size_eq_time": False,
        "target_units": "m/s",
        "spectrogram": {
            "fs": args.fs,
            "nperseg": args.nperseg,
            "noverlap": args.noverlap,
            "nfft": args.nfft,
            "source_waveform": "same waveform used in time branch after baseline max-abs normalization when preset=paper19_noaug",
            "remove_receivers": [11, 12],
            "additional_max_normalization": False,
            "log1p": args.spec_log1p,
            "scale": args.spec_scale,
        },
    }

    print("============================================================")
    print("VB2025 SPECTROGRAM MODEL - NO AUGMENTATION")
    print("Same recipe as paper19/noaug baseline; architecture adds spectrogram branch")
    print("============================================================")
    print(f"Device      : {device}")
    print(f"Preset      : {args.preset}")
    print(f"Train dir   : {args.train_dir}")
    print(f"Val dir     : {args.val_dir}")
    print(f"Test dir    : {args.test_dir}")
    print(f"Output dir  : {args.output_dir}")
    print(f"Preprocess  : {json.dumps(preprocess_config, indent=2)}")
    print("============================================================", flush=True)

    train_files = discover_hdf5_files(args.train_dir)
    val_files = discover_hdf5_files(args.val_dir)
    test_files = discover_hdf5_files(args.test_dir)

    train_dataset = FWISpectrogramDataset(
        train_files,
        expected_time=args.expected_time,
        normalize_x=normalize_x,
        norm_x_excl_receivers=(11, 12),
        fft_size_eq_time=False,
        fs=args.fs,
        nperseg=args.nperseg,
        noverlap=args.noverlap,
        nfft=args.nfft,
        spec_log1p=args.spec_log1p,
        spec_scale=args.spec_scale,
    )
    val_dataset = FWISpectrogramDataset(
        val_files,
        expected_time=args.expected_time,
        normalize_x=normalize_x,
        norm_x_excl_receivers=(11, 12),
        fft_size_eq_time=False,
        fs=args.fs,
        nperseg=args.nperseg,
        noverlap=args.noverlap,
        nfft=args.nfft,
        spec_log1p=args.spec_log1p,
        spec_scale=args.spec_scale,
    )
    test_dataset = FWISpectrogramDataset(
        test_files,
        expected_time=args.expected_time,
        normalize_x=normalize_x,
        norm_x_excl_receivers=(11, 12),
        fft_size_eq_time=False,
        fs=args.fs,
        nperseg=args.nperseg,
        noverlap=args.noverlap,
        nfft=args.nfft,
        spec_log1p=args.spec_log1p,
        spec_scale=args.spec_scale,
    )

    print(f"Train files   : {len(train_files)}")
    print(f"Val files     : {len(val_files)}")
    print(f"Test files    : {len(test_files)}")
    print(f"Train samples : {len(train_dataset)}")
    print(f"Val samples   : {len(val_dataset)}")
    print(f"Test samples  : {len(test_dataset)}")

    # Shape sanity check.
    x0, s0, y0 = train_dataset[0]
    print("Example sample shapes:")
    print(f"  x_time_abs : {tuple(x0.shape)}")
    print(f"  x_spec     : {tuple(s0.shape)}")
    print(f"  y          : {tuple(y0.shape)}")
    plot_example_spectrogram(s0, str(output_dir / "debug" / "example_spectrogram_receiver0.png"))

    generator = torch.Generator()
    generator.manual_seed(args.seed)

    loader_common = {
        "num_workers": args.num_workers,
        "pin_memory": torch.cuda.is_available(),
        "drop_last": False,
        "worker_init_fn": seed_worker,
    }
    if args.num_workers > 0:
        loader_common.update({"persistent_workers": True, "prefetch_factor": args.prefetch_factor})

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        **loader_common,
    )
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, **loader_common)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, **loader_common)

    model = VantasselSpectrogramCNN().to(device)

    # Same as the successful paper19/noaug run: MAE/L1, Vs in m/s.
    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        eps=args.adam_eps,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=args.lr_step_epochs,
        gamma=args.lr_gamma,
    )

    config = vars(args).copy()
    config.update(
        {
            "device": str(device),
            "train_files": train_files,
            "val_files": val_files,
            "test_files": test_files,
            "preprocess_config": preprocess_config,
            "criterion": "L1Loss/MAE in m/s",
            "optimizer": "Adam",
            "architecture": "VB2025 time+FFT CNN plus spectrogram branch",
            "architecture_difference_from_last_run": "only adds spectrogram branch/input; keeps no-augmentation MAE training recipe",
        }
    )
    with open(output_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    history_path = output_dir / "history.csv"
    with open(history_path, "w") as f:
        f.write("epoch,train_mae_mps,val_mae_mps,lr\n")

    best_val = math.inf
    best_epoch = -1

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            epoch=epoch,
            print_every=args.print_every,
            use_amp=args.amp and torch.cuda.is_available(),
        )
        val_metrics = evaluate(
            model,
            val_loader,
            criterion,
            device,
            label="val",
            print_every=max(args.print_every, 0),
            collect=False,
        )

        current_lr = get_lr(optimizer)
        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train_MAE={train_metrics['mae_mps']:.6e} m/s | "
            f"val_MAE={val_metrics['mae_mps']:.6e} m/s | "
            f"lr={current_lr:.3e} | "
            f"epoch_time={time.time() - t0:.1f}s",
            flush=True,
        )

        with open(history_path, "a") as f:
            f.write(f"{epoch},{train_metrics['mae_mps']},{val_metrics['mae_mps']},{current_lr}\n")

        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "config": config,
        }
        torch.save(state, output_dir / "last_model.pt")

        if val_metrics["mae_mps"] < best_val:
            best_val = val_metrics["mae_mps"]
            best_epoch = epoch
            torch.save(state, output_dir / "best_model.pt")
            print(f"  New best model saved at epoch {epoch} | best_val_MAE={best_val:.6e} m/s")

        scheduler.step()

    print("============================================================")
    print("Loading best model for final test evaluation")
    print("============================================================")
    checkpoint = torch.load(output_dir / "best_model.pt", map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_eval = evaluate(
        model,
        test_loader,
        criterion,
        device,
        label="test",
        print_every=max(args.print_every, 0),
        collect=True,
    )
    y_true = test_eval.pop("y_true")
    y_pred = test_eval.pop("y_pred")

    test_metrics = regression_metrics_np(y_true, y_pred)
    depth_mae, depth_mape = depthwise_metrics_np(y_true, y_pred)
    test_metrics.update(
        {
            "loss_mae_mps": float(test_eval["loss"]),
            "num_test_samples": int(y_true.shape[0]),
            "best_epoch": int(best_epoch),
            "best_val_mae_mps": float(best_val),
        }
    )

    print("============================================================")
    print("TEST RESULTS")
    print("============================================================")
    print(f"Best epoch          : {best_epoch}")
    print(f"Best val MAE        : {best_val:.6e} m/s")
    print(f"Test MAE            : {test_metrics['mae_mps']:.6e} m/s")
    print(f"Test RMSE           : {test_metrics['rmse_mps']:.6e} m/s")
    print(f"Test MAPE           : {test_metrics['mape_percent']:.3f} %")
    print(f"Test median AE      : {test_metrics['median_absolute_error_mps']:.6e} m/s")
    print(f"Test bias pred-true : {test_metrics['bias_mps_pred_minus_true']:.6e} m/s")
    print(f"Test R2             : {test_metrics['r2']:.6e}")
    print("============================================================")

    with open(output_dir / "test_metrics.json", "w") as f:
        json.dump(test_metrics, f, indent=2)

    with open(output_dir / "test_depthwise_metrics.csv", "w") as f:
        f.write("depth_row,mae_mps,mape_percent\n")
        for i, (mae_i, mape_i) in enumerate(zip(depth_mae, depth_mape)):
            f.write(f"{i},{float(mae_i)},{float(mape_i)}\n")

    plot_history(str(history_path), str(output_dir))
    plot_test_predictions(
        y_true,
        y_pred,
        output_dir=str(output_dir / "test_prediction_plots"),
        max_examples=args.max_test_plots,
    )

    np.savez_compressed(
        output_dir / "test_predictions_preview.npz",
        y_true=y_true[: min(256, y_true.shape[0])].astype(np.float32),
        y_pred=y_pred[: min(256, y_pred.shape[0])].astype(np.float32),
    )
    if args.save_all_test_predictions:
        np.savez_compressed(
            output_dir / "test_predictions_all.npz",
            y_true=y_true.astype(np.float32),
            y_pred=y_pred.astype(np.float32),
        )

    print(f"Outputs saved in: {output_dir}")


if __name__ == "__main__":
    main()
