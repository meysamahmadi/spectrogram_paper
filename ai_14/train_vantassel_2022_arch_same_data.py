#!/usr/bin/env python3
"""
Train the Vantassel et al. (2022)-style single-branch CNN architecture
on the same train/validation/test HDF5 data used by the 2025 no-augmentation script.
Only the architecture is changed; data folders, target preprocessing, loss, optimizer,
and no-augmentation training setup are kept the same.

Important interpretation:
- No on-the-fly augmentation is used.
- No 20-50 Hz bandpass filter, no 20 ms taper, and no DC correction are used
  in the default preset.
- The target Vs image is NOT normalized. The model predicts Vs directly in m/s.
- The loss is MAE/L1, not MSE.
- The existing Dataset still creates a 2-channel tensor (time + FFT) for compatibility,
  but the 2022-style model uses only the time-domain channel.

Expected paper reference:
- The paper reports about 19% average MAPE for the proposed model without
  preprocessing and augmentation, and about 24% with preprocessing and
  augmentation. Exact reproduction still depends on the exact dataset split,
  random seed, initialization, and TensorFlow/Keras vs PyTorch differences.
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


def make_time_abs_input(
    waveform_24xt,
    normalize_x=True,
    norm_x_excl_receivers=(11, 12),
    fft_size_eq_time=False,
):
    """
    Create model input as (2, 24, 500):
      channel 0 = time waveform
      channel 1 = absolute rFFT amplitude placed in the first frequency bins

    No augmentation is done here. No filter/taper/DC is applied in the default
    no-augmentation/no-robust-preprocessing run.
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
# Model architecture
# ============================================================

class VantasselEtAl2022ArchitectureTorch(nn.Module):
    """Vantassel et al. (2022)-style CNN architecture adapted to this dataset.

    What is kept the same from the 2025 no-augmentation training script:
      - same HDF5 train/validation/test folders
      - same waveform loading and target Vs preprocessing
      - same no-augmentation preset and optimizer/loss/schedule
      - same target shape: (20, 50), Vs directly in m/s

    What changes:
      - the 2025 two-branch time+FFT architecture is replaced by the 2022
        single-branch encoder-decoder CNN.
      - the model uses only the time-domain waveform channel x[:, 0:1, :, :].
      - the FFT channel is still produced by the existing Dataset for compatibility,
        but it is ignored by this model.

    Paper architecture reference:
      Input  : 25 x 400 x 1
      Conv   : 1x3, 32
      Pool   : 1x3
      Conv   : 1x3, 32
      Pool   : 1x3
      Conv   : 1x3, 64
      Pool   : 2x3
      Conv   : 3x3, 128
      Pool   : 2x2
      Conv   : 3x3, 128
      Flatten
      Dense to image pixels

    Adaptation here:
      Input  : 24 x 500 x 1, because the current dataset has 24 receiver traces
               and 500 time samples.
      Output : 20 x 50, because the current 2025 dataset target after cropping/
               pooling is 20 x 50.
    """

    def __init__(self):
        super().__init__()

        self.name = "VantasselEtAl2022Architecture_same_data"
        self.input_shape = (2, 24, 500)   # existing Dataset output: time + FFT
        self.time_input_shape = (1, 24, 500)
        self.output_shape = (20, 50)

        self.encoder = nn.Sequential(
            # 2022 layer 1: Conv2D 1x3, 32
            nn.Conv2d(1, 32, kernel_size=(1, 3)),
            nn.ReLU(),

            # 2022 layer 2: MaxPool 1x3
            nn.MaxPool2d(kernel_size=(1, 3)),

            # 2022 layer 3: Conv2D 1x3, 32
            nn.Conv2d(32, 32, kernel_size=(1, 3)),
            nn.ReLU(),

            # 2022 layer 4: MaxPool 1x3
            nn.MaxPool2d(kernel_size=(1, 3)),

            # 2022 layer 5: Conv2D 1x3, 64
            nn.Conv2d(32, 64, kernel_size=(1, 3)),
            nn.ReLU(),

            # 2022 layer 6: MaxPool 2x3
            nn.MaxPool2d(kernel_size=(2, 3)),

            # 2022 layer 7: Conv2D 3x3, 128
            nn.Conv2d(64, 128, kernel_size=(3, 3)),
            nn.ReLU(),

            # 2022 layer 8: MaxPool 2x2
            nn.MaxPool2d(kernel_size=(2, 2)),

            # 2022 layer 9: Conv2D 3x3, 128
            nn.Conv2d(128, 128, kernel_size=(3, 3)),
            nn.ReLU(),
        )

        # Compute flatten size for the current dataset input size (24 receivers x 500 samples).
        with torch.no_grad():
            dummy = torch.zeros(1, *self.time_input_shape)
            encoded = self.encoder(dummy)
            self.encoded_shape = tuple(encoded.shape[1:])
            flat_dim = int(encoded.numel())

        # 2022 paper uses one dense layer to map encoded features directly to image pixels.
        # The original paper maps to 24x60=1440 pixels. This dataset maps to 20x50=1000 pixels.
        self.flatten = nn.Flatten()
        self.decoder = nn.Linear(flat_dim, self.output_shape[0] * self.output_shape[1])

        self.apply(init_keras_he_uniform)

    def forward(self, x):
        assert x.ndim == 4, f"Expected 4D input, got {x.shape}"
        assert x.shape[1:] == self.input_shape, (
            f"Expected input shape (batch,{self.input_shape}), got {x.shape}"
        )

        # 2022 architecture is a single time-domain wavefield CNN.
        # Existing dataset returns x[:,0] = time and x[:,1] = FFT. We ignore FFT here.
        x_time = x[:, 0:1, :, :]  # (N, 1, 24, 500)

        z = self.encoder(x_time)
        z = self.flatten(z)
        out = self.decoder(z)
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


class FWIDataset(Dataset):
    def __init__(
        self,
        files,
        expected_time=500,
        normalize_x=True,
        norm_x_excl_receivers=(11, 12),
        fft_size_eq_time=False,
    ):
        self.files = files
        self.sample_index = build_sample_index(files)
        self.expected_time = expected_time
        self.normalize_x = bool(normalize_x)
        self.norm_x_excl_receivers = tuple(norm_x_excl_receivers)
        self.fft_size_eq_time = bool(fft_size_eq_time)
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

        x_np = make_time_abs_input(
            waveform,
            normalize_x=self.normalize_x,
            norm_x_excl_receivers=self.norm_x_excl_receivers,
            fft_size_eq_time=self.fft_size_eq_time,
        )
        y_np = preprocess_vs(vs_raw)  # Vs in m/s; no normalization.

        return torch.from_numpy(x_np).float(), torch.from_numpy(y_np).float()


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

    for batch_idx, (x, y) in enumerate(loader, start=1):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            pred = model(x)
            loss = criterion(pred, y)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        bs = x.shape[0]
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

    for batch_idx, (x, y) in enumerate(loader, start=1):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        pred = model(x)
        loss = criterion(pred, y)

        bs = x.shape[0]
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


# ============================================================
# Main
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--train_dir", type=str, default="/projects/genfwiml/models_with_waveforms/training")
    parser.add_argument("--val_dir", type=str, default="/projects/genfwiml/models_with_waveforms/validation")
    parser.add_argument("--test_dir", type=str, default="/projects/genfwiml/models_with_waveforms/testing")
    parser.add_argument("--output_dir", type=str, default="./vantassel_paper19_noaug_output")

    parser.add_argument(
        "--preset",
        type=str,
        default="paper19_noaug",
        choices=["paper19_noaug", "strict_no_preaug"],
        help=(
            "paper19_noaug: no DC/taper/filter/augmentation, but keep max-abs waveform normalization before FFT. "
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
    }

    print("============================================================")
    print("VANTASSEL ET AL. 2022 ARCHITECTURE - SAME 2025 DATA")
    print("Synthetic no-augmentation run; only architecture changed")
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

    train_dataset = FWIDataset(
        train_files,
        expected_time=args.expected_time,
        normalize_x=normalize_x,
        norm_x_excl_receivers=(11, 12),
        fft_size_eq_time=False,
    )
    val_dataset = FWIDataset(
        val_files,
        expected_time=args.expected_time,
        normalize_x=normalize_x,
        norm_x_excl_receivers=(11, 12),
        fft_size_eq_time=False,
    )
    test_dataset = FWIDataset(
        test_files,
        expected_time=args.expected_time,
        normalize_x=normalize_x,
        norm_x_excl_receivers=(11, 12),
        fft_size_eq_time=False,
    )

    print(f"Train files   : {len(train_files)}")
    print(f"Val files     : {len(val_files)}")
    print(f"Test files    : {len(test_files)}")
    print(f"Train samples : {len(train_dataset)}")
    print(f"Val samples   : {len(val_dataset)}")
    print(f"Test samples  : {len(test_dataset)}")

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

    model = VantasselEtAl2022ArchitectureTorch().to(device)

    # Paper uses MAE/L1 loss and predicts Vs directly in m/s.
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
            "architecture": "VantasselEtAl2022 single-branch CNN adapted to current 24x500 input and 20x50 output",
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
