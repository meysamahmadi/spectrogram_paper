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

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed: int = 7):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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
        order_filter=0,
        order_norm=2,
        order_fft=1,
        filter_wn=None,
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
            fft_size_eq_time=True,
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

def train_one_epoch(model, loader, optimizer, criterion, device, use_amp=False):
    model.train()

    total_loss = 0.0
    total_mae = 0.0
    total_samples = 0

    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    for x, y in loader:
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

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        pred = model(x)
        loss = criterion(pred, y)

        batch_size = x.shape[0]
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

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-6)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7)

    parser.add_argument("--expected_time", type=int, default=500)

    parser.add_argument("--dc_correction", action="store_true")
    parser.add_argument("--no_dc_correction", action="store_true")

    parser.add_argument("--cosine_taper_ms", type=float, default=0.0)

    parser.add_argument("--use_filter", action="store_true")
    parser.add_argument("--filter_low", type=float, default=20.0)
    parser.add_argument("--filter_high", type=float, default=100.0)

    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--early_stop_patience", type=int, default=20)

    args = parser.parse_args()

    set_seed(args.seed)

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

    norm_x_fft = {
        "norm": True,
        "max": "max_abs",
        "min": 0.0,
    }

    norm_vs = {
        "norm": True,
        "max": vs_max,
        "min": vs_min,
    }

    if args.no_dc_correction:
        dc_correction = False
    else:
        dc_correction = True if args.dc_correction else True

    if args.use_filter:
        order_filter = 1
        order_fft = 2
        order_norm = 3
        filter_wn = [args.filter_low, args.filter_high]
    else:
        order_filter = 0
        order_fft = 1
        order_norm = 2
        filter_wn = None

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
        }
    )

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
    )

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples  : {len(val_dataset)}")
    print(f"Test samples : {len(test_dataset)}")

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

    model = VantasselAndBhochhibhoya2025Torch().to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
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
                f"Early stopping triggered. Best epoch: {best_epoch}, "
                f"best val loss: {best_val_loss:.6e}"
            )
            break

    print("============================================================")
    print("Loading best model for testing")
    print("============================================================")

    checkpoint = torch.load(output_dir / "best_model.pt", map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_metrics = evaluate(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
    )

    print("============================================================")
    print("TEST RESULTS")
    print("============================================================")
    print(f"Test loss: {test_metrics['loss']:.6e}")
    print(f"Test MAE : {test_metrics['mae']:.6e}")

    with open(output_dir / "test_metrics.json", "w") as f:
        json.dump(test_metrics, f, indent=2)

    save_test_examples(
        model=model,
        loader=test_loader,
        device=device,
        output_dir=str(output_dir),
        max_batches=2,
    )

    print("============================================================")
    print("TRAINING COMPLETE")
    print(f"Best epoch: {best_epoch}")
    print(f"Best val loss: {best_val_loss:.6e}")
    print(f"Outputs saved in: {output_dir}")
    print("============================================================")


if __name__ == "__main__":
    main()