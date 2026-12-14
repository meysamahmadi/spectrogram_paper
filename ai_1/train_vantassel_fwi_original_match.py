import os
import glob
import json
import math
import copy
import argparse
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
    import random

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
            print(f"Warning: could not enable full deterministic algorithms: {exc}")


# ============================================================
# Vs cropping and pooling
# Same logic as your HDF5 reading code
# ============================================================

def get_trunc_y_or_z_index(y_or_z_lim, del_yz, trunc_start_yz, trunc_end_yz):
    curr_yz_index = np.arange(0, y_or_z_lim + del_yz / 2, del_yz)
    condition = (curr_yz_index >= trunc_start_yz) & (curr_yz_index < trunc_end_yz)
    indices = np.argwhere(condition).flatten()
    return indices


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
    assert len(kernel_size_2d) == 2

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
    elif method is None:
        pooled = array
    else:
        raise ValueError("method must be 'mean', 'max', or None")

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
# Same logic as your preprocessing code, simplified into this file
# ============================================================

def exclude_reciever_in_array(array, exclude_indices):
    if len(exclude_indices) == 0:
        return array

    all_indices = list(range(array.shape[-2]))
    assert all(index in all_indices for index in exclude_indices), (
        f"Invalid receiver index in {exclude_indices}. Valid indices: {all_indices}"
    )

    include_indices = [i for i in all_indices if i not in exclude_indices]
    sliced_array = copy.deepcopy(array[:, include_indices, :])
    return sliced_array


def data_norm_max_min(array, norm_dict, f_type, norm_x_excl_receivers=None):
    if norm_x_excl_receivers is None:
        norm_x_excl_receivers = []

    if norm_dict["norm"] is None or norm_dict["norm"] is False:
        return array.astype(f_type)

    if norm_dict["max"] == "max_abs":
        sliced_array = exclude_reciever_in_array(
            array, exclude_indices=norm_x_excl_receivers
        )
        max_val = np.max(np.abs(sliced_array), axis=(1, 2), keepdims=True)
    elif norm_dict["max"] == "max_val":
        sliced_array = exclude_reciever_in_array(
            array, exclude_indices=norm_x_excl_receivers
        )
        max_val = np.max(sliced_array, axis=(1, 2), keepdims=True)
    else:
        max_val = np.array(norm_dict["max"], dtype=np.float32)

    if norm_dict["min"] == "min_abs":
        sliced_array = exclude_reciever_in_array(
            array, exclude_indices=norm_x_excl_receivers
        )
        min_val = np.min(np.abs(sliced_array), axis=(1, 2), keepdims=True)
    elif norm_dict["min"] == "min_val":
        sliced_array = exclude_reciever_in_array(
            array, exclude_indices=norm_x_excl_receivers
        )
        min_val = np.min(sliced_array, axis=(1, 2), keepdims=True)
    else:
        min_val = np.array(norm_dict["min"], dtype=np.float32)

    eps = 1e-12
    norm_array = (array - min_val) / (max_val - min_val + eps)
    return norm_array.astype(f_type)


def get_dc_corrected(data_np):
    assert data_np.ndim == 3
    mean = np.mean(data_np, axis=2, keepdims=True)
    return data_np - mean


def cosine_taper(n, p):
    if p <= 0 or p >= 0.5:
        raise ValueError("Proportion p must be between 0 and 0.5.")

    taper_length = int(p * n)
    taper = 0.5 * (1 - np.cos(np.linspace(0, np.pi, taper_length)))
    window = np.ones(n)
    window[:taper_length] = taper
    window[-taper_length:] = taper[::-1]
    return window


def get_wn(filter_wn):
    a = filter_wn[0]
    if len(a) == 1:
        filt_min = a[0]
    elif len(a) == 2:
        filt_min = np.random.uniform(a[0], a[1])
    else:
        raise ValueError("Incorrect lower filter format")

    a = filter_wn[1]
    if len(a) == 1:
        filt_max = a[0]
    elif len(a) == 2:
        filt_max = np.random.uniform(a[0], a[1])
    else:
        raise ValueError("Incorrect upper filter format")

    return [filt_min, filt_max]


def rfft(amplitude, **kwargs):
    n = kwargs.get("n", amplitude.shape[-1])
    fft = np.fft.rfft(amplitude, **kwargs)
    fft *= 2 / min(amplitude.shape[-1], n)
    return fft


def fourier_transform(array, n, detailed_print=False, f_type="float32", option="time_abs"):
    assert option in [
        "abs",
        "real",
        "imag",
        "angle",
        "none",
        "real_imag",
        "abs_angle",
        "time_abs",
    ]

    if option == "none":
        return_array = np.zeros(array.shape + (1,), dtype=f_type)
        return_array[..., 0] = array.astype(f_type)
        fft_index = [0]
        return return_array.astype(f_type), fft_index

    fft = rfft(array, n=n)

    if option == "abs":
        return_array = np.zeros(array.shape + (1,), dtype=f_type)
        f1 = np.absolute(fft)
        return_array[..., : f1.shape[-1], 0] = f1.astype(f_type)
        fft_index = [1]

    elif option == "real":
        return_array = np.zeros(array.shape + (1,), dtype=f_type)
        f1 = np.real(fft)
        return_array[..., : f1.shape[-1], 0] = f1.astype(f_type)
        fft_index = [1]

    elif option == "imag":
        return_array = np.zeros(array.shape + (1,), dtype=f_type)
        f1 = np.imag(fft)
        return_array[..., : f1.shape[-1], 0] = f1.astype(f_type)
        fft_index = [1]

    elif option == "angle":
        return_array = np.zeros(array.shape + (1,), dtype=f_type)
        f1 = np.angle(fft)
        return_array[..., : f1.shape[-1], 0] = f1.astype(f_type)
        fft_index = [1]

    elif option == "real_imag":
        return_array = np.zeros(array.shape + (3,), dtype=f_type)
        return_array[..., 0] = array.astype(f_type)

        f1 = np.real(fft)
        f2 = np.imag(fft)

        return_array[..., : f1.shape[-1], 1] = f1.astype(f_type)
        return_array[..., : f2.shape[-1], 2] = f2.astype(f_type)
        fft_index = [0, 1, 1]

    elif option == "abs_angle":
        return_array = np.zeros(array.shape + (3,), dtype=f_type)
        return_array[..., 0] = array.astype(f_type)

        f1 = np.absolute(fft)
        f2 = np.angle(fft)

        return_array[..., : f1.shape[-1], 1] = f1.astype(f_type)
        return_array[..., : f2.shape[-1], 2] = f2.astype(f_type)
        fft_index = [0, 1, 1]

    elif option == "time_abs":
        return_array = np.zeros(array.shape + (2,), dtype=f_type)
        return_array[..., 0] = array.astype(f_type)

        f1 = np.absolute(fft)
        return_array[..., : f1.shape[-1], 1] = f1.astype(f_type)
        fft_index = [0, 1]

    else:
        raise ValueError(f"Unknown FFT option: {option}")

    return return_array.astype(f_type), fft_index


def check_get_orders(order_filter, order_norm, order_fft):
    assert order_filter in [0, 1, 2]
    assert order_norm in [0, 1, 2, 3]
    assert order_fft in [0, 1, 2, 3]

    if order_fft != 0:
        assert order_fft > order_filter

    order_fnf = {}
    order_rev = {
        "filter": order_filter,
        "norm": order_norm,
        "fft": order_fft,
    }

    keys = list(order_rev.keys())
    values = np.array(list(order_rev.values()))
    sorted_indices = np.argsort(values)

    i = 1
    for key_id in sorted_indices:
        key = keys[key_id]
        value = order_rev[key]

        if value != 0:
            if value in order_fnf:
                raise ValueError(f"Repeated order number: {value}")
            if value != i:
                raise ValueError(f"Missing order number {i}")
            order_fnf[i] = key
            i += 1

    return order_fnf


def do_filter_norm_fft(waveforms_time_np, images_np, calc, string="", **kwargs):
    if calc == "filter":
        assert waveforms_time_np.ndim == 3

        filter_wn = kwargs["filter_wn"]
        assert np.array(filter_wn).shape == (2,) or np.array(filter_wn).shape == (2, 2)

        order = 5

        if np.array(filter_wn).shape == (2,):
            wn = filter_wn
        else:
            wn = get_wn(filter_wn)

        sos = scipy.signal.butter(
            N=order,
            Wn=wn,
            btype="bandpass",
            fs=1000,
            output="sos",
        )

        waveforms_fft_processed = scipy.signal.sosfiltfilt(
            sos, waveforms_time_np, axis=-1
        )

        string += "filter -> "
        fft_index = None

    elif calc == "fft":
        assert waveforms_time_np.ndim == 3

        fft_size_eq_time = kwargs["fft_size_eq_time"]
        detailed_print = kwargs["detailed_print"]
        f_type = kwargs["f_type"]
        fft_option = kwargs["fft_option"]

        if fft_size_eq_time:
            n = waveforms_time_np.shape[-1] * 2 - 1
        else:
            n = waveforms_time_np.shape[-1]

        waveforms_fft_processed, fft_index = fourier_transform(
            waveforms_time_np,
            n=n,
            detailed_print=detailed_print,
            f_type=f_type,
            option=fft_option,
        )

        string += f"fft: {fft_option} -> "

    elif calc == "norm":
        norm_vs = kwargs["norm_vs"]
        norm_x = kwargs["norm_x"]
        norm_x_fft = kwargs["norm_x_fft"]
        f_type = kwargs["f_type"]
        fft_index = kwargs["fft_index"]
        norm_x_excl_receivers = kwargs["norm_x_excl_receivers"]

        images_np = data_norm_max_min(images_np, norm_vs, f_type)

        if waveforms_time_np.ndim == 3:
            waveforms_fft_processed = data_norm_max_min(
                waveforms_time_np,
                norm_x,
                f_type,
                norm_x_excl_receivers,
            )
            string += "norm without fft -> "

        else:
            assert waveforms_time_np.ndim == 4
            waveforms_fft_processed = waveforms_time_np.copy()

            for i, ind in enumerate(fft_index):
                assert ind in [0, 1]

                if ind == 0:
                    waveforms_fft_processed[..., i] = data_norm_max_min(
                        waveforms_fft_processed[..., i],
                        norm_x,
                        f_type,
                        norm_x_excl_receivers,
                    )
                else:
                    waveforms_fft_processed[..., i] = data_norm_max_min(
                        waveforms_fft_processed[..., i],
                        norm_x_fft,
                        f_type,
                    )

            string += "norm -> "

        fft_index = None

    else:
        raise ValueError(f"Unknown calculation step: {calc}")

    return waveforms_fft_processed, images_np, fft_index, string


def process_waveforms_images(
    waveforms_time_np,
    images_np,
    norm_x,
    norm_x_fft,
    norm_vs,
    fft_option="time_abs",
    f_type="float32",
    dc_correction=True,
    cosine_taper_ms=0,
    order_filter=0,
    order_norm=2,
    order_fft=1,
    filter_wn=None,
    norm_x_excl_receivers=None,
    fft_size_eq_time=True,
    norm_each_time_domain=False,
    detailed_print=False,
):
    if norm_x_excl_receivers is None:
        norm_x_excl_receivers = []

    assert fft_option in [
        "abs",
        "real",
        "imag",
        "angle",
        "none",
        "real_imag",
        "abs_angle",
        "time_abs",
    ]

    waveforms_time_np = waveforms_time_np.astype(f_type)
    images_np = images_np.astype(f_type)

    waveform_dim = waveforms_time_np.shape

    if dc_correction:
        waveforms_time_np = get_dc_corrected(waveforms_time_np)

    if cosine_taper_ms > 0:
        window = cosine_taper(waveform_dim[2], cosine_taper_ms * 2 / waveform_dim[2])
        waveforms_time_np *= window[np.newaxis, np.newaxis, :]

    order_fnf = check_get_orders(order_filter, order_norm, order_fft)

    fft_index = None
    string = ""

    for calc in order_fnf.values():
        if calc == "filter":
            if filter_wn is None:
                raise ValueError("filter_wn must be provided when order_filter is not 0")

            my_kwargs = {
                "filter_wn": filter_wn,
            }

        elif calc == "fft":
            my_kwargs = {
                "fft_size_eq_time": fft_size_eq_time,
                "detailed_print": detailed_print,
                "f_type": f_type,
                "fft_option": fft_option,
            }

        elif calc == "norm":
            my_kwargs = {
                "norm_vs": norm_vs,
                "norm_x": norm_x,
                "norm_x_fft": norm_x_fft,
                "f_type": f_type,
                "fft_index": fft_index,
                "norm_x_excl_receivers": norm_x_excl_receivers,
            }

        else:
            raise ValueError(f"Unknown preprocessing step: {calc}")

        waveforms_time_np, images_np, fft_index, string = do_filter_norm_fft(
            waveforms_time_np,
            images_np,
            calc,
            string,
            **my_kwargs,
        )

    if norm_each_time_domain:
        waveforms_t_only = waveforms_time_np[:, :, :, 0]
        min_arr = np.min(np.abs(waveforms_t_only), axis=(-1), keepdims=True)
        max_arr = np.max(np.abs(waveforms_t_only), axis=(-1), keepdims=True)
        waveforms_t_only = (waveforms_t_only - min_arr) / (max_arr - min_arr + 1e-12)
        waveforms_time_np[..., 0] = waveforms_t_only

    if np.any(np.isnan(waveforms_time_np)):
        raise ValueError("NaN found in input waveforms")

    if np.any(np.isinf(waveforms_time_np)):
        raise ValueError("Inf found in input waveforms")

    return waveforms_time_np.astype(f_type), images_np.astype(f_type), string


def sanitize_waveform_shape(waveform, expected_receivers=24, expected_time=500):
    waveform = np.asarray(waveform)
    waveform = np.squeeze(waveform)

    if waveform.ndim != 2:
        raise ValueError(f"Expected waveform to be 2D after squeeze, got shape {waveform.shape}")

    if waveform.shape[0] == expected_receivers:
        pass
    elif waveform.shape[1] == expected_receivers:
        waveform = waveform.T
    else:
        raise ValueError(
            f"Cannot find receiver dimension. Expected 24 receivers, got waveform shape {waveform.shape}"
        )

    n_receivers, n_time = waveform.shape

    if n_receivers != expected_receivers:
        raise ValueError(f"Expected {expected_receivers} receivers, got {n_receivers}")

    if n_time > expected_time:
        waveform = waveform[:, :expected_time]
    elif n_time < expected_time:
        pad_width = expected_time - n_time
        waveform = np.pad(waveform, ((0, 0), (0, pad_width)), mode="constant")

    return waveform.astype(np.float32)


# ============================================================
# Model architecture
# Same PyTorch architecture you provided
# ============================================================

class ScalingTorch(nn.Module):
    def __init__(self, fft_scale):
        super().__init__()
        self.fft_scale = fft_scale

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

        # Keras used kernel_initializer='he_uniform' for Conv2D and Dense layers.
        # PyTorch defaults are different, so use Kaiming/He uniform to better match
        # the original training setup when training from scratch.
        self.apply(self._init_he_uniform)

    @staticmethod
    def _init_he_uniform(module):
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_uniform_(module.weight, mode="fan_in", nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x):
        assert x.ndim == 4, f"Expected 4D input, got {x.shape}"
        assert x.shape[1:] == self.input_shape, (
            f"Expected input shape (batch, {self.input_shape}), got {x.shape}"
        )

        x_keep = torch.cat([x[:, :, :11, :], x[:, :, 13:, :]], dim=2)

        input_1 = x_keep[:, 0:1, :, ::2]

        input_2 = x_keep[:, 1:2, :, self.rfft_n[0]: self.rfft_n[1]]
        input_2 = self.scale_fft(input_2)

        x1 = self.branch1(input_1)
        x2 = self.branch2(input_2)

        merged = torch.cat([x1, x2], dim=1)

        out = self.after_merge(merged)
        out = out.view(-1, self.output_shape[0], self.output_shape[1])

        return out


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


def compute_train_vs_min_max(train_files):
    print("Computing train Vs min/max after cropping and pooling...")

    global_min = np.inf
    global_max = -np.inf
    count = 0

    for file_path in train_files:
        print(f"  scanning {file_path}")

        with h5py.File(file_path, "r") as f:
            vs_dataset = f["data_after_utils"]["vs"]
            n_samples = vs_dataset.shape[0]

            for i in range(n_samples):
                vs = preprocess_vs(vs_dataset[i])
                global_min = min(global_min, float(np.nanmin(vs)))
                global_max = max(global_max, float(np.nanmax(vs)))
                count += 1

    if count == 0:
        raise RuntimeError("No training samples found while computing Vs normalization.")

    print(f"Train Vs min = {global_min}")
    print(f"Train Vs max = {global_max}")

    return global_min, global_max


class FWIDataset(Dataset):
    def __init__(
        self,
        files,
        expected_time,
        norm_x,
        norm_x_fft,
        norm_vs,
        fft_option="time_abs",
        dc_correction=True,
        cosine_taper_ms=0,
        order_filter=1,
        order_norm=2,
        order_fft=3,
        filter_wn=None,
        norm_x_excl_receivers=None,
        fft_size_eq_time=False,
        norm_each_time_domain=False,
    ):
        self.files = files
        self.sample_index = build_sample_index(files)

        self.expected_time = expected_time
        self.norm_x = norm_x
        self.norm_x_fft = norm_x_fft
        self.norm_vs = norm_vs

        self.fft_option = fft_option
        self.dc_correction = dc_correction
        self.cosine_taper_ms = cosine_taper_ms
        self.order_filter = order_filter
        self.order_norm = order_norm
        self.order_fft = order_fft
        self.filter_wn = filter_wn
        self.norm_x_excl_receivers = [] if norm_x_excl_receivers is None else norm_x_excl_receivers
        self.fft_size_eq_time = fft_size_eq_time
        self.norm_each_time_domain = norm_each_time_domain

        # Important for speed on ARC/project storage:
        # keep one HDF5 handle open per worker instead of opening/closing
        # the same file for every single sample.
        self._h5_handles = {}

    def __len__(self):
        return len(self.sample_index)

    def __getstate__(self):
        # DataLoader workers pickle/fork the dataset. HDF5 handles cannot be
        # safely shared across workers, so each worker starts with an empty cache.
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

        vs = preprocess_vs(vs_raw)

        waveform_batch = waveform[None, :, :]
        vs_batch = vs[None, :, :]

        x_np, y_np, _ = process_waveforms_images(
            waveform_batch,
            vs_batch,
            norm_x=self.norm_x,
            norm_x_fft=self.norm_x_fft,
            norm_vs=self.norm_vs,
            fft_option=self.fft_option,
            f_type="float32",
            dc_correction=self.dc_correction,
            cosine_taper_ms=self.cosine_taper_ms,
            order_filter=self.order_filter,
            order_norm=self.order_norm,
            order_fft=self.order_fft,
            filter_wn=self.filter_wn,
            norm_x_excl_receivers=self.norm_x_excl_receivers,
            fft_size_eq_time=self.fft_size_eq_time,
            norm_each_time_domain=self.norm_each_time_domain,
        )

        x_np = x_np[0]

        if x_np.shape != (24, self.expected_time, 2):
            raise ValueError(
                f"Expected preprocessed waveform shape (24, {self.expected_time}, 2), got {x_np.shape}"
            )

        x_np = np.transpose(x_np, (2, 0, 1))

        if x_np.shape != (2, 24, self.expected_time):
            raise ValueError(
                f"Expected PyTorch input shape (2, 24, {self.expected_time}), got {x_np.shape}"
            )

        y_np = y_np[0]

        if y_np.shape != (20, 50):
            raise ValueError(f"Expected target shape (20, 50), got {y_np.shape}")

        x = torch.from_numpy(x_np).float()
        y = torch.from_numpy(y_np).float()

        return x, y


# ============================================================
# Train / evaluation functions
# ============================================================

def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
    use_amp=False,
    epoch=None,
    print_every=100,
):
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

        batch_size = x.shape[0]
        total_loss += loss.item() * batch_size
        total_mae += torch.mean(torch.abs(pred.detach() - y)).item() * batch_size
        total_samples += batch_size

        if print_every > 0 and (batch_idx % print_every == 0 or batch_idx == len(loader)):
            elapsed = time.time() - t0
            samples_per_sec = total_samples / max(elapsed, 1e-12)
            epoch_text = f"epoch {epoch:03d} | " if epoch is not None else ""
            print(
                f"  {epoch_text}train batch {batch_idx:05d}/{len(loader):05d} | "
                f"running_loss={total_loss / total_samples:.6e} | "
                f"running_mae={total_mae / total_samples:.6e} | "
                f"samples/s={samples_per_sec:.1f}",
                flush=True,
            )

    return {
        "loss": total_loss / total_samples,
        "mae": total_mae / total_samples,
    }


@torch.no_grad()
def evaluate(model, loader, criterion, device, label="val", print_every=0):
    model.eval()

    total_loss = 0.0
    total_mae = 0.0
    total_samples = 0
    t0 = time.time()

    for batch_idx, (x, y) in enumerate(loader, start=1):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        pred = model(x)
        loss = criterion(pred, y)

        batch_size = x.shape[0]
        total_loss += loss.item() * batch_size
        total_mae += torch.mean(torch.abs(pred - y)).item() * batch_size
        total_samples += batch_size

        if print_every > 0 and (batch_idx % print_every == 0 or batch_idx == len(loader)):
            elapsed = time.time() - t0
            samples_per_sec = total_samples / max(elapsed, 1e-12)
            print(
                f"  {label} batch {batch_idx:05d}/{len(loader):05d} | "
                f"running_loss={total_loss / total_samples:.6e} | "
                f"running_mae={total_mae / total_samples:.6e} | "
                f"samples/s={samples_per_sec:.1f}",
                flush=True,
            )

    return {
        "loss": total_loss / total_samples,
        "mae": total_mae / total_samples,
    }


@torch.no_grad()
def save_test_examples(model, loader, device, output_dir, max_batches=2):
    model.eval()

    xs = []
    ys = []
    preds = []

    for batch_id, (x, y) in enumerate(loader):
        if batch_id >= max_batches:
            break

        x = x.to(device)
        pred = model(x).cpu().numpy()

        xs.append(x.cpu().numpy())
        ys.append(y.numpy())
        preds.append(pred)

    xs = np.concatenate(xs, axis=0)
    ys = np.concatenate(ys, axis=0)
    preds = np.concatenate(preds, axis=0)

    np.savez_compressed(
        os.path.join(output_dir, "test_example_predictions.npz"),
        x=xs,
        y_true=ys,
        y_pred=preds,
    )




# ============================================================
# Extended metrics, plots, and real-field inference
# Added without changing the model architecture
# ============================================================

def unnormalize_vs(y, vs_min=None, vs_max=None, norm_vs=None):
    """
    Original TensorFlow model used norm_vs={'norm': False}, so predictions and targets
    are already in m/s. This helper only unnormalizes if norm_vs['norm'] is True.
    """
    if norm_vs is not None and norm_vs.get("norm", False):
        if vs_min is None or vs_max is None:
            raise ValueError("vs_min and vs_max are required when norm_vs['norm'] is True")
        return y * (vs_max - vs_min) + vs_min
    return y


def _safe_float(value):
    value = float(value)
    if math.isnan(value) or math.isinf(value):
        return None
    return value


def compute_regression_metrics(y_true, y_pred, vs_min=None, vs_max=None, norm_vs=None):
    y_true_model = np.asarray(y_true, dtype=np.float64)
    y_pred_model = np.asarray(y_pred, dtype=np.float64)

    y_true_mps = unnormalize_vs(y_true_model, vs_min=vs_min, vs_max=vs_max, norm_vs=norm_vs)
    y_pred_mps = unnormalize_vs(y_pred_model, vs_min=vs_min, vs_max=vs_max, norm_vs=norm_vs)

    err_model = y_pred_model - y_true_model
    err_mps = y_pred_mps - y_true_mps

    mse_model = np.mean(err_model ** 2)
    mae_model = np.mean(np.abs(err_model))
    rmse_model = np.sqrt(mse_model)

    mae_mps = np.mean(np.abs(err_mps))
    rmse_mps = np.sqrt(np.mean(err_mps ** 2))
    median_ae_mps = np.median(np.abs(err_mps))
    bias_mps = np.mean(err_mps)

    denom = np.maximum(np.abs(y_true_mps), 1e-12)
    mape_percent = np.mean(np.abs(err_mps) / denom) * 100.0

    ss_res = np.sum((y_true_mps - y_pred_mps) ** 2)
    ss_tot = np.sum((y_true_mps - np.mean(y_true_mps)) ** 2)
    r2 = 1.0 - ss_res / (ss_tot + 1e-12)

    y_true_flat = y_true_mps.reshape(-1)
    y_pred_flat = y_pred_mps.reshape(-1)
    if np.std(y_true_flat) > 0 and np.std(y_pred_flat) > 0:
        pearson_r = np.corrcoef(y_true_flat, y_pred_flat)[0, 1]
    else:
        pearson_r = np.nan

    depth_mae_mps = np.mean(np.abs(err_mps), axis=(0, 2))
    depth_rmse_mps = np.sqrt(np.mean(err_mps ** 2, axis=(0, 2)))
    depth_bias_mps = np.mean(err_mps, axis=(0, 2))

    shallow = slice(0, 5)
    middle = slice(5, 12)
    deep = slice(12, 20)

    metrics = {
        "mse_model_units": _safe_float(mse_model),
        "mae_model_units": _safe_float(mae_model),
        "rmse_model_units": _safe_float(rmse_model),
        "mae_mps": _safe_float(mae_mps),
        "rmse_mps": _safe_float(rmse_mps),
        "median_absolute_error_mps": _safe_float(median_ae_mps),
        "bias_mps_pred_minus_true": _safe_float(bias_mps),
        "mape_percent": _safe_float(mape_percent),
        "r2": _safe_float(r2),
        "pearson_r": _safe_float(pearson_r),
        "shallow_mae_mps_rows_0_4": _safe_float(np.mean(np.abs(err_mps[:, shallow, :]))),
        "middle_mae_mps_rows_5_11": _safe_float(np.mean(np.abs(err_mps[:, middle, :]))),
        "deep_mae_mps_rows_12_19": _safe_float(np.mean(np.abs(err_mps[:, deep, :]))),
    }

    depthwise = {
        "depth_row": np.arange(depth_mae_mps.size, dtype=int),
        "mae_mps": depth_mae_mps,
        "rmse_mps": depth_rmse_mps,
        "bias_mps_pred_minus_true": depth_bias_mps,
    }

    return metrics, depthwise


@torch.no_grad()
def evaluate_detailed(model, loader, criterion, device, vs_min=None, vs_max=None, norm_vs=None):
    model.eval()

    y_true_all = []
    y_pred_all = []

    total_loss = 0.0
    total_mae = 0.0
    total_samples = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        pred = model(x)
        loss = criterion(pred, y)

        batch_size = y.shape[0]
        total_loss += loss.item() * batch_size
        total_mae += torch.mean(torch.abs(pred - y)).item() * batch_size
        total_samples += batch_size

        y_true_all.append(y.cpu().numpy())
        y_pred_all.append(pred.cpu().numpy())

    y_true_all = np.concatenate(y_true_all, axis=0)
    y_pred_all = np.concatenate(y_pred_all, axis=0)

    metrics, depthwise = compute_regression_metrics(
        y_true=y_true_all,
        y_pred=y_pred_all,
        vs_min=vs_min,
        vs_max=vs_max,
        norm_vs=norm_vs,
    )

    # Keep old keys too, so old post-processing scripts do not break.
    metrics["loss"] = _safe_float(total_loss / total_samples)
    metrics["mae"] = _safe_float(total_mae / total_samples)
    metrics["num_samples"] = int(total_samples)

    return metrics, depthwise, y_true_all, y_pred_all


def save_depthwise_metrics_csv(depthwise, output_path):
    with open(output_path, "w") as f:
        f.write("depth_row,mae_mps,rmse_mps,bias_mps_pred_minus_true\n")
        for row, mae, rmse, bias in zip(
            depthwise["depth_row"],
            depthwise["mae_mps"],
            depthwise["rmse_mps"],
            depthwise["bias_mps_pred_minus_true"],
        ):
            f.write(f"{int(row)},{float(mae)},{float(rmse)},{float(bias)}\n")


def plot_history(history_path, output_dir):
    if not os.path.exists(history_path):
        return

    data = np.genfromtxt(history_path, delimiter=",", names=True)
    if data.size == 0:
        return

    epochs = np.atleast_1d(data["epoch"])

    plt.figure(figsize=(7, 5))
    plt.plot(epochs, np.atleast_1d(data["train_loss"]), label="train loss")
    plt.plot(epochs, np.atleast_1d(data["val_loss"]), label="val loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE loss, normalized")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "training_validation_loss.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.plot(epochs, np.atleast_1d(data["train_mae"]), label="train MAE")
    plt.plot(epochs, np.atleast_1d(data["val_mae"]), label="val MAE")
    plt.xlabel("Epoch")
    plt.ylabel("MAE, normalized")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "training_validation_mae.png"), dpi=200)
    plt.close()


def plot_depthwise_metrics(depthwise, output_path):
    rows = depthwise["depth_row"]

    plt.figure(figsize=(7, 5))
    plt.plot(rows, depthwise["mae_mps"], marker="o", label="MAE")
    plt.plot(rows, depthwise["rmse_mps"], marker="s", label="RMSE")
    plt.axhline(0.0, linewidth=0.8)
    plt.xlabel("Depth row")
    plt.ylabel("Error (m/s)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_test_predictions(y_true_model, y_pred_model, vs_min, vs_max, output_dir, max_examples=12, norm_vs=None):
    os.makedirs(output_dir, exist_ok=True)

    y_true = unnormalize_vs(y_true_model, vs_min=vs_min, vs_max=vs_max, norm_vs=norm_vs)
    y_pred = unnormalize_vs(y_pred_model, vs_min=vs_min, vs_max=vs_max, norm_vs=norm_vs)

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


def standardize_real_waveform_array(array, expected_receivers=24, expected_time=500):
    arr = np.asarray(array)
    arr = np.squeeze(arr)

    if arr.ndim == 2:
        samples = [sanitize_waveform_shape(arr, expected_receivers, expected_time)]
    elif arr.ndim == 3:
        # Try to interpret as (N, 24, T) first, then (N, T, 24), then (24, T, N).
        samples = []
        if arr.shape[1] == expected_receivers or arr.shape[2] == expected_receivers:
            for i in range(arr.shape[0]):
                samples.append(sanitize_waveform_shape(arr[i], expected_receivers, expected_time))
        elif arr.shape[0] == expected_receivers:
            # Last dimension is treated as sample index.
            for i in range(arr.shape[2]):
                samples.append(sanitize_waveform_shape(arr[:, :, i], expected_receivers, expected_time))
        else:
            raise ValueError(
                f"Cannot interpret real-field array shape {arr.shape}. Expected (24,T), (N,24,T), or (N,T,24)."
            )
    else:
        raise ValueError(f"Real-field array must be 2D or 3D after squeeze, got {arr.shape}")

    return np.stack(samples, axis=0).astype(np.float32)


def preprocess_real_waveforms(
    waveforms,
    expected_time,
    norm_x,
    norm_x_fft,
    norm_vs,
    dc_correction,
    cosine_taper_ms,
    order_filter,
    order_norm,
    order_fft,
    filter_wn,
    norm_x_excl_receivers,
    fft_size_eq_time,
    norm_each_time_domain,
):
    dummy_vs = np.zeros((waveforms.shape[0], 20, 50), dtype=np.float32)

    x_np, _, _ = process_waveforms_images(
        waveforms,
        dummy_vs,
        norm_x=norm_x,
        norm_x_fft=norm_x_fft,
        norm_vs=norm_vs,
        fft_option="time_abs",
        f_type="float32",
        dc_correction=dc_correction,
        cosine_taper_ms=cosine_taper_ms,
        order_filter=order_filter,
        order_norm=order_norm,
        order_fft=order_fft,
        filter_wn=filter_wn,
        norm_x_excl_receivers=norm_x_excl_receivers,
        fft_size_eq_time=fft_size_eq_time,
        norm_each_time_domain=norm_each_time_domain,
    )

    if x_np.shape[1:] != (24, expected_time, 2):
        raise ValueError(f"Expected real-field processed shape (N,24,{expected_time},2), got {x_np.shape}")

    x_np = np.transpose(x_np, (0, 3, 1, 2))
    return x_np.astype(np.float32)


@torch.no_grad()
def predict_real_field_file(
    model,
    npy_path,
    device,
    output_dir,
    label,
    expected_time,
    norm_x,
    norm_x_fft,
    norm_vs,
    vs_min,
    vs_max,
    dc_correction,
    cosine_taper_ms,
    order_filter,
    order_norm,
    order_fft,
    filter_wn,
    norm_x_excl_receivers,
    fft_size_eq_time,
    norm_each_time_domain,
    batch_size=32,
    max_plots=20,
):
    if not os.path.exists(npy_path):
        print(f"Real-field file not found, skipping: {npy_path}")
        return {"label": label, "path": npy_path, "status": "missing"}

    os.makedirs(output_dir, exist_ok=True)

    raw = np.load(npy_path, allow_pickle=False)
    waveforms = standardize_real_waveform_array(
        raw,
        expected_receivers=24,
        expected_time=expected_time,
    )

    x_np = preprocess_real_waveforms(
        waveforms=waveforms,
        expected_time=expected_time,
        norm_x=norm_x,
        norm_x_fft=norm_x_fft,
        norm_vs=norm_vs,
        dc_correction=dc_correction,
        cosine_taper_ms=cosine_taper_ms,
        order_filter=order_filter,
        order_norm=order_norm,
        order_fft=order_fft,
        filter_wn=filter_wn,
        norm_x_excl_receivers=norm_x_excl_receivers,
        fft_size_eq_time=fft_size_eq_time,
        norm_each_time_domain=norm_each_time_domain,
    )

    model.eval()
    preds_norm = []
    for start in range(0, x_np.shape[0], batch_size):
        xb = torch.from_numpy(x_np[start:start + batch_size]).float().to(device)
        pred = model(xb).cpu().numpy()
        preds_norm.append(pred)

    preds_model = np.concatenate(preds_norm, axis=0)
    preds_mps = unnormalize_vs(preds_model, vs_min=vs_min, vs_max=vs_max, norm_vs=norm_vs).astype(np.float32)

    np.save(os.path.join(output_dir, f"{label}_predictions_model_units.npy"), preds_model.astype(np.float32))
    np.save(os.path.join(output_dir, f"{label}_predictions_mps.npy"), preds_mps)

    n_plot = min(max_plots, preds_mps.shape[0])
    for i in range(n_plot):
        plt.figure(figsize=(7, 4))
        im = plt.imshow(preds_mps[i], aspect="auto", origin="upper")
        plt.title(f"{label} predicted Vs, sample {i} (m/s)")
        plt.xlabel("Horizontal cell")
        plt.ylabel("Depth row")
        plt.colorbar(im, fraction=0.046, pad=0.04)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{label}_prediction_{i:03d}.png"), dpi=200)
        plt.close()

    if preds_mps.shape[0] > 1:
        mean_pred = np.mean(preds_mps, axis=0)
        plt.figure(figsize=(7, 4))
        im = plt.imshow(mean_pred, aspect="auto", origin="upper")
        plt.title(f"{label} mean predicted Vs (m/s)")
        plt.xlabel("Horizontal cell")
        plt.ylabel("Depth row")
        plt.colorbar(im, fraction=0.046, pad=0.04)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{label}_prediction_mean.png"), dpi=200)
        plt.close()

    return {
        "label": label,
        "path": npy_path,
        "status": "completed",
        "input_shape_original": list(raw.shape),
        "waveform_shape_standardized": list(waveforms.shape),
        "model_input_shape": list(x_np.shape),
        "prediction_shape": list(preds_mps.shape),
        "prediction_min_mps": _safe_float(np.min(preds_mps)),
        "prediction_max_mps": _safe_float(np.max(preds_mps)),
        "prediction_mean_mps": _safe_float(np.mean(preds_mps)),
        "prediction_std_mps": _safe_float(np.std(preds_mps)),
    }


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
        default="./vantassel_fwi_training_output",
    )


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
    parser.add_argument("--max_test_plots", type=int, default=12)
    parser.add_argument("--max_real_field_plots", type=int, default=20)

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-6)
    parser.add_argument(
        "--optimizer_name",
        type=str,
        default="Adam",
        choices=["Adam", "AdamW"],
        help="Optimizer to use. Default is Adam as requested.",
    )
    parser.add_argument(
        "--lr_reduce_factor",
        type=float,
        default=0.1,
        help="Factor for reducing LR when validation loss stops improving.",
    )
    parser.add_argument(
        "--lr_reduce_patience",
        type=int,
        default=10,
        help="Reduce LR after this many epochs with no validation-loss improvement.",
    )
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument(
        "--prefetch_factor",
        type=int,
        default=2,
        help="Number of batches prefetched by each DataLoader worker.",
    )
    parser.add_argument(
        "--print_every",
        type=int,
        default=100,
        help="Print batch progress every N batches. Use 0 to disable batch progress.",
    )
    parser.add_argument("--seed", type=int, default=7)

    parser.add_argument("--expected_time", type=int, default=500)

    parser.add_argument("--dc_correction", action="store_true")
    parser.add_argument("--no_dc_correction", action="store_true")

    parser.add_argument("--cosine_taper_ms", type=float, default=20.0)

    parser.add_argument("--use_filter", action="store_true")
    parser.add_argument("--filter_low", type=float, default=20.0)
    parser.add_argument("--filter_high", type=float, default=50.0)
    parser.add_argument(
        "--no_filter",
        action="store_true",
        help="Disable the original 20-50 Hz bandpass filter. By default, filtering is ON to match the TensorFlow model.",
    )
    parser.add_argument(
        "--fft_size_eq_time",
        action="store_true",
        help="Use n = 2*T - 1 for FFT. Default is False to match the TensorFlow model.",
    )
    parser.add_argument(
        "--normalize_vs",
        action="store_true",
        help="Normalize Vs targets. Default is False to match the TensorFlow model.",
    )
    parser.add_argument(
        "--normalize_fft",
        action="store_true",
        help="Normalize FFT channel after FFT. Default is False to match the TensorFlow model.",
    )
    parser.add_argument(
        "--norm_x_excl_receivers",
        type=int,
        nargs="*",
        default=[11, 12],
        help="Receivers excluded when computing time-domain normalization max_abs.",
    )
    parser.add_argument(
        "--norm_each_time_domain",
        action="store_true",
        help="Apply extra per-receiver time-domain normalization. Default is False to match the TensorFlow model.",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Try to make CUDA operations deterministic. Slower, but useful for debugging reproducibility.",
    )

    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--early_stop_patience", type=int, default=20)

    args = parser.parse_args()

    print("Python stdout is unbuffered if launched with python -u; batch progress also uses flush=True.", flush=True)

    set_seed(args.seed, deterministic=args.deterministic)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("============================================================")
    print("FWI TRAINING START")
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

    norm_x = {
        "norm": True,
        "max": "max_abs",
        "min": 0.0,
    }

    # Match the original TensorFlow VantasselAndBhochhibhoya2025 preprocessing:
    #   norm_x      = True, max_abs, min=0
    #   norm_x_fft  = False
    #   norm_vs     = False
    # CLI flags allow turning these back on only when intentionally desired.
    if args.normalize_fft:
        norm_x_fft = {
            "norm": True,
            "max": "max_abs",
            "min": 0.0,
        }
    else:
        norm_x_fft = {
            "norm": False,
        }

    if args.normalize_vs:
        norm_vs = {
            "norm": True,
            "max": vs_max,
            "min": vs_min,
        }
    else:
        norm_vs = {
            "norm": False,
        }

    if args.no_dc_correction:
        dc_correction = False
    else:
        dc_correction = True if args.dc_correction else True

    # Match original TensorFlow order:
    #   DC correction -> cosine taper -> filter -> normalize time waveform -> FFT
    if args.no_filter:
        order_filter = 0
        order_norm = 1
        order_fft = 2
        filter_wn = None
    else:
        order_filter = 1
        order_norm = 2
        order_fft = 3
        filter_wn = [args.filter_low, args.filter_high]

    fft_size_eq_time = bool(args.fft_size_eq_time)  # default False, matching TensorFlow

    config = vars(args)
    config.update(
        {
            "device": str(device),
            "train_files": train_files,
            "val_files": val_files,
            "test_files": test_files,
            "vs_min": vs_min,
            "vs_max": vs_max,
            "norm_x": norm_x,
            "norm_x_fft": norm_x_fft,
            "norm_vs": norm_vs,
            "order_filter": order_filter,
            "order_fft": order_fft,
            "order_norm": order_norm,
            "filter_wn": filter_wn,
            "norm_x_excl_receivers": args.norm_x_excl_receivers,
            "fft_size_eq_time": fft_size_eq_time,
            "norm_each_time_domain": args.norm_each_time_domain,
            "matches_original_tf_preprocessing": (
                dc_correction is True
                and args.cosine_taper_ms == 20
                and order_filter == 1
                and order_norm == 2
                and order_fft == 3
                and filter_wn == [20, 50]
                and norm_x == {"norm": True, "max": "max_abs", "min": 0.0}
                and norm_x_fft == {"norm": False}
                and norm_vs == {"norm": False}
                and args.norm_x_excl_receivers == [11, 12]
                and fft_size_eq_time is False
                and args.norm_each_time_domain is False
            ),
        }
    )

    print("============================================================")
    print("ORIGINAL-TF-MATCH PREPROCESSING")
    print("============================================================")
    print(f"norm_x                : {norm_x}")
    print(f"norm_x_fft            : {norm_x_fft}")
    print(f"norm_vs               : {norm_vs}")
    print(f"dc_correction          : {dc_correction}")
    print(f"cosine_taper_ms        : {args.cosine_taper_ms}")
    print(f"order_filter/norm/fft  : {order_filter}/{order_norm}/{order_fft}")
    print(f"filter_wn              : {filter_wn}")
    print(f"norm_x_excl_receivers  : {args.norm_x_excl_receivers}")
    print(f"fft_size_eq_time       : {fft_size_eq_time}")
    print(f"norm_each_time_domain  : {args.norm_each_time_domain}")
    print("============================================================")

    with open(output_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    train_dataset = FWIDataset(
        files=train_files,
        expected_time=args.expected_time,
        norm_x=norm_x,
        norm_x_fft=norm_x_fft,
        norm_vs=norm_vs,
        fft_option="time_abs",
        dc_correction=dc_correction,
        cosine_taper_ms=args.cosine_taper_ms,
        order_filter=order_filter,
        order_norm=order_norm,
        order_fft=order_fft,
        filter_wn=filter_wn,
        norm_x_excl_receivers=args.norm_x_excl_receivers,
        fft_size_eq_time=fft_size_eq_time,
        norm_each_time_domain=args.norm_each_time_domain,
    )

    val_dataset = FWIDataset(
        files=val_files,
        expected_time=args.expected_time,
        norm_x=norm_x,
        norm_x_fft=norm_x_fft,
        norm_vs=norm_vs,
        fft_option="time_abs",
        dc_correction=dc_correction,
        cosine_taper_ms=args.cosine_taper_ms,
        order_filter=order_filter,
        order_norm=order_norm,
        order_fft=order_fft,
        filter_wn=filter_wn,
        norm_x_excl_receivers=args.norm_x_excl_receivers,
        fft_size_eq_time=fft_size_eq_time,
        norm_each_time_domain=args.norm_each_time_domain,
    )

    test_dataset = FWIDataset(
        files=test_files,
        expected_time=args.expected_time,
        norm_x=norm_x,
        norm_x_fft=norm_x_fft,
        norm_vs=norm_vs,
        fft_option="time_abs",
        dc_correction=dc_correction,
        cosine_taper_ms=args.cosine_taper_ms,
        order_filter=order_filter,
        order_norm=order_norm,
        order_fft=order_fft,
        filter_wn=filter_wn,
        norm_x_excl_receivers=args.norm_x_excl_receivers,
        fft_size_eq_time=fft_size_eq_time,
        norm_each_time_domain=args.norm_each_time_domain,
    )

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples  : {len(val_dataset)}")
    print(f"Test samples : {len(test_dataset)}")

    loader_common = {
        "num_workers": args.num_workers,
        "pin_memory": torch.cuda.is_available(),
        "drop_last": False,
    }

    if args.num_workers > 0:
        loader_common.update(
            {
                "persistent_workers": True,
                "prefetch_factor": args.prefetch_factor,
            }
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        **loader_common,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        **loader_common,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        **loader_common,
    )

    model = VantasselAndBhochhibhoya2025Torch().to(device)

    criterion = nn.L1Loss()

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

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=args.lr_reduce_factor,
        patience=args.lr_reduce_patience,
    )

    print(f"Optimizer: {args.optimizer_name}")
    print(f"Initial learning rate: {args.lr}")
    print(
        "LR scheduler: ReduceLROnPlateau "
        f"factor={args.lr_reduce_factor}, patience={args.lr_reduce_patience} epochs"
    )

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
            epoch=epoch,
            print_every=args.print_every,
        )

        val_metrics = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            label="val",
            print_every=max(args.print_every, 0),
        )

        scheduler.step(val_metrics["loss"])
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
                "scheduler_state_dict": scheduler.state_dict(),
                "train_metrics": train_metrics,
                "val_metrics": val_metrics,
                "config": config,
            },
            output_dir / "last_model.pt",
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            patience_counter = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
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
                f"Early stopping triggered. Best epoch: {best_epoch}, "
                f"best val loss: {best_val_loss:.6e}"
            )
            break

    print("============================================================")
    print("Loading best model for testing")
    print("============================================================")

    checkpoint = torch.load(output_dir / "best_model.pt", map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_metrics, depthwise_metrics, y_true_model, y_pred_model = evaluate_detailed(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
        vs_min=vs_min,
        vs_max=vs_max,
        norm_vs=norm_vs,
    )

    print("============================================================")
    print("TEST RESULTS")
    print("============================================================")
    print(f"Test loss / MSE      : {test_metrics['loss']:.6e}")
    print(f"Test MAE model units : {test_metrics['mae_model_units']:.6e}")
    print(f"Test RMSE model units: {test_metrics['rmse_model_units']:.6e}")
    print(f"Test MAE m/s         : {test_metrics['mae_mps']:.6e}")
    print(f"Test RMSE m/s        : {test_metrics['rmse_mps']:.6e}")
    print(f"Test median AE m/s   : {test_metrics['median_absolute_error_mps']:.6e}")
    print(f"Test bias m/s        : {test_metrics['bias_mps_pred_minus_true']:.6e}")
    print(f"Test MAPE %          : {test_metrics['mape_percent']:.6e}")
    print(f"Test R2              : {test_metrics['r2']:.6e}")
    print(f"Test Pearson r       : {test_metrics['pearson_r']:.6e}")
    print(f"Shallow MAE m/s      : {test_metrics['shallow_mae_mps_rows_0_4']:.6e}")
    print(f"Middle MAE m/s       : {test_metrics['middle_mae_mps_rows_5_11']:.6e}")
    print(f"Deep MAE m/s         : {test_metrics['deep_mae_mps_rows_12_19']:.6e}")

    with open(output_dir / "test_metrics.json", "w") as f:
        json.dump(test_metrics, f, indent=2)

    save_depthwise_metrics_csv(
        depthwise_metrics,
        output_dir / "test_depthwise_metrics.csv",
    )
    plot_depthwise_metrics(
        depthwise_metrics,
        output_dir / "test_depthwise_error.png",
    )
    plot_history(str(history_path), str(output_dir))
    plot_test_predictions(
        y_true_model=y_true_model,
        y_pred_model=y_pred_model,
        vs_min=vs_min,
        vs_max=vs_max,
        norm_vs=norm_vs,
        output_dir=str(output_dir / "test_prediction_plots"),
        max_examples=args.max_test_plots,
    )

    save_test_examples(
        model=model,
        loader=test_loader,
        device=device,
        output_dir=str(output_dir),
        max_batches=2,
    )

    real_field_output_dir = output_dir / "real_field_predictions"
    real_field_reports = []

    real_field_reports.append(
        predict_real_field_file(
            model=model,
            npy_path=args.real_field_raw,
            device=device,
            output_dir=str(real_field_output_dir),
            label="drillfield_June28_raw",
            expected_time=args.expected_time,
            norm_x=norm_x,
            norm_x_fft=norm_x_fft,
            norm_vs=norm_vs,
            vs_min=vs_min,
            vs_max=vs_max,
            dc_correction=dc_correction,
            cosine_taper_ms=args.cosine_taper_ms,
            order_filter=order_filter,
            order_norm=order_norm,
            order_fft=order_fft,
            filter_wn=filter_wn,
            norm_x_excl_receivers=args.norm_x_excl_receivers,
            fft_size_eq_time=fft_size_eq_time,
            norm_each_time_domain=args.norm_each_time_domain,
            batch_size=args.batch_size,
            max_plots=args.max_real_field_plots,
        )
    )

    real_field_reports.append(
        predict_real_field_file(
            model=model,
            npy_path=args.real_field_lisousi,
            device=device,
            output_dir=str(real_field_output_dir),
            label="drillfield_June28_lisousi",
            expected_time=args.expected_time,
            norm_x=norm_x,
            norm_x_fft=norm_x_fft,
            norm_vs=norm_vs,
            vs_min=vs_min,
            vs_max=vs_max,
            dc_correction=dc_correction,
            cosine_taper_ms=args.cosine_taper_ms,
            order_filter=order_filter,
            order_norm=order_norm,
            order_fft=order_fft,
            filter_wn=filter_wn,
            norm_x_excl_receivers=args.norm_x_excl_receivers,
            fft_size_eq_time=fft_size_eq_time,
            norm_each_time_domain=args.norm_each_time_domain,
            batch_size=args.batch_size,
            max_plots=args.max_real_field_plots,
        )
    )

    with open(real_field_output_dir / "real_field_prediction_report.json", "w") as f:
        json.dump(real_field_reports, f, indent=2)

    print("============================================================")
    print("TRAINING COMPLETE")
    print(f"Best epoch: {best_epoch}")
    print(f"Best val loss: {best_val_loss:.6e}")
    print(f"Outputs saved in: {output_dir}")
    print("============================================================")


if __name__ == "__main__":
    main()