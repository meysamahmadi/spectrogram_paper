#!/usr/bin/env python3
"""
Train a spectrogram-branch version of the Vantassel & Bhochhibhoya (2025)
synthetic no-augmentation run, with branch-contribution training diagnostics.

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
- Optional branch dropout and auxiliary branch heads are added to encourage the
  time, FFT, and spectrogram branches to each learn predictive features.

The core recipe is still no augmentation, no DC/taper/filter, MAE/L1 in m/s,
Adam lr=0.001, batch size 32, 60 epochs, StepLR decay every 10 epochs.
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
    Three-branch model with contribution-forcing options:
      1) time branch from the VB2025 architecture
      2) absolute-rFFT branch from the VB2025 architecture
      3) receiver-wise spectrogram branch

    The main prediction path is kept close to your no-augmentation spectrogram
    model: time and FFT feature maps are merged through the original trunk, the
    spectrogram feature vector is concatenated before the final dense head.

    Added, without changing the data recipe:
      - branch dropout during training, so the network cannot rely only on time
      - auxiliary heads for time, FFT, and spectrogram branches, so each branch
        is directly encouraged to predict Vs
    """
    def __init__(
        self,
        p_drop_time_branch=0.0,
        p_drop_fft_branch=0.0,
        p_drop_spec_branch=0.0,
    ):
        super().__init__()

        self.name = "VB2025_Time_FFT_Spectrogram_NoAug_Contribution"
        self.input_shape = (2, 24, 500)
        self.output_shape = (20, 50)
        self.coeff = 2
        self.coeff_2 = 2
        self.rfft_n = [1, 251]
        self.fft_scale = 1000

        self.p_drop_time_branch = float(p_drop_time_branch)
        self.p_drop_fft_branch = float(p_drop_fft_branch)
        self.p_drop_spec_branch = float(p_drop_spec_branch)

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

        # Same original post-concatenation convolutional trunk, stopped before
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

        # Separate small projection heads for auxiliary branch predictions.
        self.branch_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        self.time_aux_head = nn.Sequential(
            nn.Linear(c128, 500),
            nn.ReLU(),
            nn.Linear(500, self.output_shape[0] * self.output_shape[1]),
        )
        self.fft_aux_head = nn.Sequential(
            nn.Linear(c128, 500),
            nn.ReLU(),
            nn.Linear(500, self.output_shape[0] * self.output_shape[1]),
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
        self.spec_aux_head = nn.Sequential(
            nn.Linear(256, 500),
            nn.ReLU(),
            nn.Linear(500, self.output_shape[0] * self.output_shape[1]),
        )

        # Original time+FFT trunk feature = 2048. Spectrogram feature = 256.
        self.head = nn.Sequential(
            nn.Linear(1024 * self.coeff_2 + 256, 500 * self.coeff_2),
            nn.ReLU(),
            nn.Linear(500 * self.coeff_2, self.output_shape[0] * self.output_shape[1]),
        )

        self.apply(init_keras_he_uniform)

    @staticmethod
    def _apply_branch_dropout(z, p_drop: float):
        """Drop an entire branch feature map/vector per sample during training."""
        if p_drop <= 0.0:
            return z
        if p_drop >= 1.0:
            return torch.zeros_like(z)
        keep = 1.0 - p_drop
        mask_shape = [z.shape[0]] + [1] * (z.ndim - 1)
        mask = (torch.rand(mask_shape, device=z.device, dtype=z.dtype) < keep).to(z.dtype)
        return z * mask / keep

    def forward(self, x_time_abs, x_spec, return_aux=False):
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

        z_time_raw = self.time_branch(input_time)
        z_fft_raw = self.fft_branch(input_fft)
        z_spec_raw = self.spec_branch(x_spec)

        aux = None
        if return_aux:
            aux = {
                "time": self.time_aux_head(self.branch_pool(z_time_raw)).view(-1, *self.output_shape),
                "fft": self.fft_aux_head(self.branch_pool(z_fft_raw)).view(-1, *self.output_shape),
                "spectrogram": self.spec_aux_head(z_spec_raw).view(-1, *self.output_shape),
            }

        # Branch dropout is applied only to the main fusion path during training.
        z_time = z_time_raw
        z_fft = z_fft_raw
        z_spec = z_spec_raw
        if self.training:
            z_time = self._apply_branch_dropout(z_time, self.p_drop_time_branch)
            z_fft = self._apply_branch_dropout(z_fft, self.p_drop_fft_branch)
            z_spec = self._apply_branch_dropout(z_spec, self.p_drop_spec_branch)

        z_time_fft = torch.cat([z_time, z_fft], dim=1)
        z_time_fft = self.time_fft_trunk(z_time_fft)  # (N, 2048)

        z = torch.cat([z_time_fft, z_spec], dim=1)
        out = self.head(z).view(-1, self.output_shape[0], self.output_shape[1])

        if return_aux:
            return out, aux
        return out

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


def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
    epoch,
    print_every=100,
    use_amp=False,
    aux_time_weight=0.0,
    aux_fft_weight=0.0,
    aux_spec_weight=0.0,
):
    model.train()
    total_loss = 0.0
    total_main_mae = 0.0
    total_aux_time = 0.0
    total_aux_fft = 0.0
    total_aux_spec = 0.0
    total_samples = 0
    t0 = time.time()
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    use_aux = (aux_time_weight > 0.0) or (aux_fft_weight > 0.0) or (aux_spec_weight > 0.0)

    for batch_idx, (x_time_abs, x_spec, y) in enumerate(loader, start=1):
        x_time_abs = x_time_abs.to(device, non_blocking=True)
        x_spec = x_spec.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            if use_aux:
                pred, aux = model(x_time_abs, x_spec, return_aux=True)
            else:
                pred = model(x_time_abs, x_spec)
                aux = None

            main_loss = criterion(pred, y)
            loss = main_loss

            aux_time_loss = torch.zeros((), device=device)
            aux_fft_loss = torch.zeros((), device=device)
            aux_spec_loss = torch.zeros((), device=device)

            if aux is not None:
                if aux_time_weight > 0.0:
                    aux_time_loss = criterion(aux["time"], y)
                    loss = loss + aux_time_weight * aux_time_loss
                if aux_fft_weight > 0.0:
                    aux_fft_loss = criterion(aux["fft"], y)
                    loss = loss + aux_fft_weight * aux_fft_loss
                if aux_spec_weight > 0.0:
                    aux_spec_loss = criterion(aux["spectrogram"], y)
                    loss = loss + aux_spec_weight * aux_spec_loss

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        bs = y.shape[0]
        total_loss += float(loss.item()) * bs
        total_main_mae += float(main_loss.item()) * bs
        total_aux_time += float(aux_time_loss.item()) * bs
        total_aux_fft += float(aux_fft_loss.item()) * bs
        total_aux_spec += float(aux_spec_loss.item()) * bs
        total_samples += bs

        if print_every > 0 and (batch_idx % print_every == 0 or batch_idx == len(loader)):
            elapsed = time.time() - t0
            print(
                f"  epoch {epoch:03d} | train batch {batch_idx:05d}/{len(loader):05d} | "
                f"total_loss={total_loss / total_samples:.6e} | "
                f"main_MAE={total_main_mae / total_samples:.6e} | "
                f"aux_time={total_aux_time / total_samples:.6e} | "
                f"aux_fft={total_aux_fft / total_samples:.6e} | "
                f"aux_spec={total_aux_spec / total_samples:.6e} | "
                f"samples/s={total_samples / max(elapsed, 1e-12):.1f}",
                flush=True,
            )

    return {
        "loss": total_loss / total_samples,
        "mae_mps": total_main_mae / total_samples,
        "aux_time_mae_mps": total_aux_time / total_samples,
        "aux_fft_mae_mps": total_aux_fft / total_samples,
        "aux_spec_mae_mps": total_aux_spec / total_samples,
    }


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
# Branch input figures and branch permutation test
# ============================================================

def _spectrogram_axes(fs, nperseg, noverlap, nfft, expected_time=500):
    dummy = np.zeros(expected_time, dtype=np.float32)
    freqs, times, _ = scipy.signal.spectrogram(
        dummy,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        detrend=False,
        scaling="density",
        mode="magnitude",
    )
    return freqs, times


def plot_branch_inputs_example(x_time_abs, x_spec, output_dir, fs=1000.0, nperseg=64, noverlap=56, nfft=128, receiver_after_removal=10):
    """Save example time, FFT, and spectrogram branch inputs."""
    os.makedirs(output_dir, exist_ok=True)

    x = x_time_abs.detach().cpu().numpy()
    s = x_spec.detach().cpu().numpy()

    # Remove center receivers in the same way as the model.
    x_keep = np.concatenate([x[:, :11, :], x[:, 13:, :]], axis=1)  # (2,22,500)
    time_branch = x_keep[0, :, ::2]
    fft_branch = x_keep[1, :, 1:251]
    spec_branch = s  # already (22,F,T)

    time_axis = np.arange(time_branch.shape[1]) * 2.0 / fs
    freqs = np.fft.rfftfreq(500, d=1.0 / fs)[1:251]
    spec_freqs, spec_times = _spectrogram_axes(fs, nperseg, noverlap, nfft)

    # 1) receiver-time gather
    plt.figure(figsize=(10, 5))
    vmax = np.max(np.abs(time_branch)) + 1e-12
    plt.imshow(
        time_branch,
        aspect="auto",
        cmap="seismic",
        vmin=-vmax,
        vmax=vmax,
        extent=[time_axis[0], time_axis[-1], time_branch.shape[0] - 1, 0],
    )
    plt.colorbar(label="Amplitude")
    plt.xlabel("Time (s)")
    plt.ylabel("Receiver index after removing 11 and 12")
    plt.title("Time branch input")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "branch_input_time_gather.png"), dpi=200)
    plt.close()

    # 2) receiver-frequency gather
    plt.figure(figsize=(10, 5))
    plt.imshow(
        fft_branch,
        aspect="auto",
        cmap="viridis",
        extent=[freqs[0], freqs[-1], fft_branch.shape[0] - 1, 0],
    )
    plt.colorbar(label="FFT amplitude")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Receiver index after removing 11 and 12")
    plt.title("FFT branch input")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "branch_input_fft_gather.png"), dpi=200)
    plt.close()

    # 3) spectrogram for one receiver
    r = min(receiver_after_removal, spec_branch.shape[0] - 1)
    plt.figure(figsize=(9, 5))
    plt.imshow(
        spec_branch[r],
        aspect="auto",
        origin="lower",
        cmap="magma",
        extent=[spec_times[0], spec_times[-1], spec_freqs[0], spec_freqs[-1]],
    )
    plt.colorbar(label="Spectrogram amplitude")
    plt.xlabel("Spectrogram time (s)")
    plt.ylabel("Frequency (Hz)")
    plt.title(f"Spectrogram branch input, receiver {r}")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "branch_input_spectrogram_receiver.png"), dpi=200)
    plt.close()

    # 4) three-panel view for the same receiver
    fig, axes = plt.subplots(1, 3, figsize=(17, 4))
    axes[0].plot(time_axis, time_branch[r])
    axes[0].set_title(f"Time trace, receiver {r}")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude")

    axes[1].plot(freqs, fft_branch[r])
    axes[1].set_title(f"FFT amplitude, receiver {r}")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Amplitude")

    im = axes[2].imshow(
        spec_branch[r],
        aspect="auto",
        origin="lower",
        cmap="magma",
        extent=[spec_times[0], spec_times[-1], spec_freqs[0], spec_freqs[-1]],
    )
    axes[2].set_title(f"Spectrogram, receiver {r}")
    axes[2].set_xlabel("Spectrogram time (s)")
    axes[2].set_ylabel("Frequency (Hz)")
    fig.colorbar(im, ax=axes[2], label="Amplitude")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "branch_input_three_panel.png"), dpi=200)
    plt.close(fig)


@torch.no_grad()
def evaluate_with_branch_permutation(model, loader, criterion, device, branch="time", repeats=3, max_batches=0):
    """Permute one branch across samples within each batch and return metric dict."""
    model.eval()
    y_true_all = []
    y_pred_all = []
    total_loss = 0.0
    total_samples = 0

    for batch_idx, (x_time_abs, x_spec, y) in enumerate(loader, start=1):
        if max_batches and batch_idx > max_batches:
            break

        x_time_abs = x_time_abs.to(device, non_blocking=True)
        x_spec = x_spec.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        perm = torch.randperm(y.shape[0], device=device)
        x_perm = x_time_abs.clone()
        s_perm = x_spec.clone()

        if branch == "time":
            x_perm[:, 0, :, :] = x_perm[perm, 0, :, :]
        elif branch == "fft":
            x_perm[:, 1, :, :] = x_perm[perm, 1, :, :]
        elif branch == "spectrogram":
            s_perm = s_perm[perm]
        elif branch == "time_fft":
            x_perm = x_perm[perm]
        elif branch == "all":
            x_perm = x_perm[perm]
            s_perm = s_perm[perm]
        else:
            raise ValueError(f"Unknown branch: {branch}")

        pred = model(x_perm, s_perm)
        loss = criterion(pred, y)

        bs = y.shape[0]
        total_loss += float(loss.item()) * bs
        total_samples += bs
        y_true_all.append(y.cpu().numpy())
        y_pred_all.append(pred.cpu().numpy())

    y_true = np.concatenate(y_true_all, axis=0)
    y_pred = np.concatenate(y_pred_all, axis=0)
    metrics = regression_metrics_np(y_true, y_pred)
    metrics["loss_mae_mps"] = total_loss / total_samples
    return metrics


def run_branch_permutation_test(model, loader, criterion, device, output_dir, repeats=3, max_batches=0):
    os.makedirs(output_dir, exist_ok=True)

    baseline_eval = evaluate(model, loader, criterion, device, label="test_baseline", print_every=0, collect=True)
    y_true = baseline_eval.pop("y_true")
    y_pred = baseline_eval.pop("y_pred")
    baseline = regression_metrics_np(y_true, y_pred)
    baseline["loss_mae_mps"] = float(baseline_eval["loss"])

    branches = ["time", "fft", "spectrogram", "time_fft", "all"]
    rows = []
    repeat_rows = []

    for branch in branches:
        branch_metrics = []
        for rep in range(repeats):
            metrics = evaluate_with_branch_permutation(
                model,
                loader,
                criterion,
                device,
                branch=branch,
                repeats=1,
                max_batches=max_batches,
            )
            branch_metrics.append(metrics)
            repeat_rows.append({
                "branch": branch,
                "repeat": rep,
                "mae_mps": metrics["mae_mps"],
                "mape_percent": metrics["mape_percent"],
                "delta_mae_mps": metrics["mae_mps"] - baseline["mae_mps"],
                "delta_mape_points": metrics["mape_percent"] - baseline["mape_percent"],
                "relative_mape_increase_percent": 100.0 * (metrics["mape_percent"] - baseline["mape_percent"]) / max(baseline["mape_percent"], 1e-12),
            })

        mean_mae = float(np.mean([m["mae_mps"] for m in branch_metrics]))
        std_mae = float(np.std([m["mae_mps"] for m in branch_metrics]))
        mean_mape = float(np.mean([m["mape_percent"] for m in branch_metrics]))
        std_mape = float(np.std([m["mape_percent"] for m in branch_metrics]))
        rows.append({
            "branch": branch,
            "baseline_mae_mps": baseline["mae_mps"],
            "baseline_mape_percent": baseline["mape_percent"],
            "permuted_mae_mps_mean": mean_mae,
            "permuted_mae_mps_std": std_mae,
            "permuted_mape_percent_mean": mean_mape,
            "permuted_mape_percent_std": std_mape,
            "delta_mae_mps_mean": mean_mae - baseline["mae_mps"],
            "delta_mape_points_mean": mean_mape - baseline["mape_percent"],
            "relative_mape_increase_percent_mean": 100.0 * (mean_mape - baseline["mape_percent"]) / max(baseline["mape_percent"], 1e-12),
        })

    with open(os.path.join(output_dir, "branch_permutation_repeats.csv"), "w") as f:
        f.write("branch,repeat,mae_mps,mape_percent,delta_mae_mps,delta_mape_points,relative_mape_increase_percent\n")
        for r in repeat_rows:
            f.write(
                f"{r['branch']},{r['repeat']},{r['mae_mps']},{r['mape_percent']},"
                f"{r['delta_mae_mps']},{r['delta_mape_points']},{r['relative_mape_increase_percent']}\n"
            )

    with open(os.path.join(output_dir, "branch_permutation_summary.csv"), "w") as f:
        f.write(
            "branch,baseline_mae_mps,baseline_mape_percent,"
            "permuted_mae_mps_mean,permuted_mae_mps_std,"
            "permuted_mape_percent_mean,permuted_mape_percent_std,"
            "delta_mae_mps_mean,delta_mape_points_mean,relative_mape_increase_percent_mean\n"
        )
        for r in rows:
            f.write(
                f"{r['branch']},{r['baseline_mae_mps']},{r['baseline_mape_percent']},"
                f"{r['permuted_mae_mps_mean']},{r['permuted_mae_mps_std']},"
                f"{r['permuted_mape_percent_mean']},{r['permuted_mape_percent_std']},"
                f"{r['delta_mae_mps_mean']},{r['delta_mape_points_mean']},{r['relative_mape_increase_percent_mean']}\n"
            )

    with open(os.path.join(output_dir, "branch_permutation_baseline.json"), "w") as f:
        json.dump(baseline, f, indent=2)

    labels = [r["branch"] for r in rows]
    rel = [r["relative_mape_increase_percent_mean"] for r in rows]
    delta_points = [r["delta_mape_points_mean"] for r in rows]

    plt.figure(figsize=(8, 5))
    plt.bar(labels, rel)
    plt.ylabel("MAPE increase relative to baseline (%)")
    plt.xlabel("Permuted branch")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "branch_permutation_relative_mape.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.bar(labels, delta_points)
    plt.ylabel("MAPE increase (percentage points)")
    plt.xlabel("Permuted branch")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "branch_permutation_delta_mape_points.png"), dpi=200)
    plt.close()

    return {"baseline": baseline, "summary": rows}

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

    # Contribution-forcing options. These do not change the data recipe; they only
    # encourage all branches to learn usable features during training.
    parser.add_argument("--p_drop_time_branch", type=float, default=0.25)
    parser.add_argument("--p_drop_fft_branch", type=float, default=0.10)
    parser.add_argument("--p_drop_spec_branch", type=float, default=0.0)
    parser.add_argument("--aux_time_weight", type=float, default=0.03)
    parser.add_argument("--aux_fft_weight", type=float, default=0.10)
    parser.add_argument("--aux_spec_weight", type=float, default=0.30)

    # Diagnostics. These are saved after training and do not affect training.
    parser.add_argument("--do_permutation", action="store_true", default=True)
    parser.add_argument("--no_permutation", action="store_true")
    parser.add_argument("--perm_repeats", type=int, default=3)
    parser.add_argument("--perm_max_batches", type=int, default=0, help="0 means use the full test set.")
    parser.add_argument("--example_receiver", type=int, default=10)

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
        "contribution_training": {
            "p_drop_time_branch": args.p_drop_time_branch,
            "p_drop_fft_branch": args.p_drop_fft_branch,
            "p_drop_spec_branch": args.p_drop_spec_branch,
            "aux_time_weight": args.aux_time_weight,
            "aux_fft_weight": args.aux_fft_weight,
            "aux_spec_weight": args.aux_spec_weight,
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
    plot_branch_inputs_example(
        x0,
        s0,
        str(output_dir / "branch_input_example"),
        fs=args.fs,
        nperseg=args.nperseg,
        noverlap=args.noverlap,
        nfft=args.nfft,
        receiver_after_removal=args.example_receiver,
    )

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

    model = VantasselSpectrogramCNN(
        p_drop_time_branch=args.p_drop_time_branch,
        p_drop_fft_branch=args.p_drop_fft_branch,
        p_drop_spec_branch=args.p_drop_spec_branch,
    ).to(device)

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
            "architecture": "VB2025 time+FFT CNN plus spectrogram branch with branch dropout and auxiliary heads",
            "architecture_difference_from_last_run": "same no-augmentation MAE training recipe; adds branch contribution training to encourage time, FFT, and spectrogram branches",
        }
    )
    with open(output_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    history_path = output_dir / "history.csv"
    with open(history_path, "w") as f:
        f.write("epoch,train_mae_mps,train_aux_time_mae_mps,train_aux_fft_mae_mps,train_aux_spec_mae_mps,val_mae_mps,lr\n")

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
            aux_time_weight=args.aux_time_weight,
            aux_fft_weight=args.aux_fft_weight,
            aux_spec_weight=args.aux_spec_weight,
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
            f.write(
                f"{epoch},{train_metrics['mae_mps']},{train_metrics.get('aux_time_mae_mps', 0.0)},"
                f"{train_metrics.get('aux_fft_mae_mps', 0.0)},{train_metrics.get('aux_spec_mae_mps', 0.0)},"
                f"{val_metrics['mae_mps']},{current_lr}\n"
            )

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

    if args.do_permutation and not args.no_permutation:
        print("============================================================")
        print("RUNNING BRANCH PERMUTATION TEST")
        print("============================================================")
        perm_report = run_branch_permutation_test(
            model,
            test_loader,
            criterion,
            device,
            str(output_dir / "branch_permutation"),
            repeats=args.perm_repeats,
            max_batches=args.perm_max_batches,
        )
        print(json.dumps(perm_report["baseline"], indent=2))
        print("Branch permutation outputs saved in:", output_dir / "branch_permutation")

    print(f"Outputs saved in: {output_dir}")


if __name__ == "__main__":
    main()
