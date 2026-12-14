#!/usr/bin/env python3
"""
Predict real-field arrays 1-7 using six trained AI models and build a 6 x 7 figure.

Rows:
  ai_14  Vantassel 2022, w/o preprocessing and augmentation
  ai_1   Vantassel 2025, w/o preprocessing and augmentation
  ai_16  Proposed,       w/o preprocessing and augmentation
  ai_21  Vantassel 2022, w/ preprocessing and augmentation with colored noise
  ai_20  Vantassel 2025, w/ preprocessing and augmentation with colored noise
  ai_19  Proposed,       w/ preprocessing and augmentation with colored noise

Columns:
  Array 1 ... Array 7

This script intentionally imports the original training scripts for each model so that
model architecture and preprocessing are taken from the scripts used to train them.
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch


# ============================================================
# Model registry
# ============================================================

MODEL_REGISTRY = [
    {
        "model_id": "ai_14",
        "row_label": "Vantassel 2022\nw/o preproc. and aug.",
        "script_rel": "ai_14/train_vantassel_2022_arch_same_data.py",
        "script_name": "train_vantassel_2022_arch_same_data.py",
        "class_name": "VantasselEtAl2022ArchitectureTorch",
        "preprocess": "noaug_time_abs",
        "uses_spec": False,
    },
    {
        "model_id": "ai_1",
        "row_label": "Vantassel 2025\nw/o preproc. and aug.",
        "script_rel": "ai_1/train_vantassel_fwi_original_match.py",
        "script_name": "train_vantassel_fwi_original_match.py",
        "class_name": "VantasselAndBhochhibhoya2025Torch",
        "preprocess": "noaug_time_abs",
        "uses_spec": False,
    },
    {
        "model_id": "ai_16",
        "row_label": "Proposed\nw/o preproc. and aug.",
        "script_rel": "ai_16/train_vantassel_spectrogram_2dcnn_no_preproc_noaug.py",
        "script_name": "train_vantassel_spectrogram_2dcnn_no_preproc_noaug.py",
        "class_name": "VantasselAndBhochhibhoya2025SpectrogramTorch",
        "preprocess": "noaug_time_abs",
        "uses_spec": True,
        "spec_source": "raw_norm",
    },
    {
        "model_id": "ai_21",
        "row_label": "Vantassel 2022\nw/ preproc. and aug.",
        "script_rel": "ai_21/train_vantassel_2022_arch_preaug_same_data_psd_snr_noise.py",
        "script_name": "train_vantassel_2022_arch_preaug_same_data_psd_snr_noise.py",
        "class_name": "Vantassel2022ArchitectureTorch",
        "preprocess": "robust_time_abs",
        "uses_spec": False,
    },
    {
        "model_id": "ai_20",
        "row_label": "Vantassel 2025\nw/ preproc. and aug.",
        "script_rel": "ai_20/train_vantassel_paper24_preaug_psd_snr_noise.py",
        "script_name": "train_vantassel_paper24_preaug_psd_snr_noise.py",
        "class_name": "VantasselAndBhochhibhoya2025Torch",
        "preprocess": "robust_time_abs",
        "uses_spec": False,
    },
    {
        "model_id": "ai_19",
        "row_label": "Proposed\nw/ preproc. and aug.",
        "script_rel": "ai_19/train_vantassel_spectrogram_2dcnn_noaux_psd_snr_noise.py",
        "script_name": "train_vantassel_spectrogram_2dcnn_noaux_psd_snr_noise.py",
        "class_name": "VantasselAndBhochhibhoya2025SpectrogramTorch",
        "preprocess": "robust_time_abs",
        "uses_spec": True,
        "spec_source": "preband",
    },
]


# ============================================================
# Generic helpers
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Predict one real array using five unstacked shots plus the stacked version "
            "with all six trained AI models."
        )
    )

    parser.add_argument(
        "--unstacked_npz",
        type=str,
        default="/projects/genfwiml/meysam/real_field_data_numpy/OCT18_A4_16_to_20_unstacked_prediction_waveforms.npz",
        help="NPZ containing the five unstacked shot waveforms.",
    )
    parser.add_argument(
        "--unstacked_key",
        type=str,
        default="auto",
        help=(
            "Waveform key inside the unstacked NPZ. Use auto to try common keys, "
            "including prediction_waveforms and lisousi_waveforms_unstacked_full."
        ),
    )
    parser.add_argument(
        "--unstacked_indices",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3, 4],
        help="Zero-based indices for the five unstacked shots inside the unstacked NPZ.",
    )
    parser.add_argument(
        "--stacked_npz",
        type=str,
        default="/projects/genfwiml/meysam/real_field_data_numpy/real_prediction_waveforms_model_independent.npz",
        help="NPZ containing the stacked array-level waveform.",
    )
    parser.add_argument(
        "--stacked_key",
        type=str,
        default="auto",
        help=(
            "Waveform key inside the stacked NPZ. Use auto to try common keys, "
            "including prediction_waveforms_raw_full and prediction_waveforms."
        ),
    )
    parser.add_argument(
        "--stacked_sample_index",
        type=int,
        default=3,
        help=(
            "Zero-based sample index for the stacked array. Default 3 corresponds to Array 4 "
            "when the stacked NPZ contains Arrays 1-7 in order. If the stacked NPZ contains "
            "only one sample, index 0 is used automatically."
        ),
    )
    parser.add_argument(
        "--column_labels",
        type=str,
        nargs="+",
        default=["Shot 1", "Shot 2", "Shot 3", "Shot 4", "Shot 5", "Stacked"],
        help="Column labels for the output figure. Must match 5 unstacked shots + 1 stacked waveform.",
    )
    parser.add_argument(
        "--final_runs_root",
        type=str,
        default="/projects/genfwiml/meysam/final_runs",
        help="Root containing ai_14, ai_1, ai_16, ai_21, ai_20, ai_19 checkpoint folders.",
    )
    parser.add_argument(
        "--script_root",
        type=str,
        default="/projects/genfwiml/meysam",
        help="Root where the ai_* training scripts are stored.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/projects/genfwiml/meysam/real_field_ai_predictions_OCT18_A4_unstacked_vs_stacked",
        help="Output folder for predictions, metadata, and figures.",
    )
    parser.add_argument("--vmin", type=float, default=0.0)
    parser.add_argument("--vmax", type=float, default=2000.0)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--strict_load", action="store_true", help="Use strict=True when loading checkpoints.")
    parser.add_argument("--no_strict_load", dest="strict_load", action="store_false")
    parser.set_defaults(strict_load=True)

    return parser.parse_args()


def choose_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def standardize_waveforms(waveforms: np.ndarray, source_name: str) -> np.ndarray:
    """Return waveforms as (N,24,T). Accepts (24,T), (T,24), (N,24,T), or (N,T,24)."""
    waveforms = np.asarray(waveforms, dtype=np.float32)
    waveforms = np.squeeze(waveforms)

    if waveforms.ndim == 2:
        if waveforms.shape[0] == 24:
            waveforms = waveforms[None, :, :]
        elif waveforms.shape[1] == 24:
            waveforms = waveforms.T[None, :, :]
        else:
            raise ValueError(
                f"{source_name}: 2D waveform must have one dimension equal to 24. Got {waveforms.shape}"
            )
    elif waveforms.ndim == 3:
        if waveforms.shape[1] == 24:
            pass
        elif waveforms.shape[2] == 24:
            waveforms = np.transpose(waveforms, (0, 2, 1))
        else:
            raise ValueError(
                f"{source_name}: 3D waveform must be (N,24,T) or (N,T,24). Got {waveforms.shape}"
            )
    else:
        raise ValueError(f"{source_name}: expected 2D or 3D waveform array. Got {waveforms.shape}")

    return waveforms.astype(np.float32)


def load_npz_waveforms(npz_path: Path, key: str, candidate_keys: Sequence[str], source_name: str) -> Tuple[np.ndarray, str, List[str]]:
    if not npz_path.is_file():
        raise FileNotFoundError(f"{source_name} NPZ not found:\n{npz_path}")

    data = np.load(npz_path, allow_pickle=True)
    available = list(data.keys())

    chosen_key = key
    if key == "auto":
        chosen_key = None
        for candidate in candidate_keys:
            if candidate in data:
                chosen_key = candidate
                break
        if chosen_key is None:
            raise KeyError(
                f"Could not automatically find a waveform key in {npz_path}.\n"
                f"Available keys: {available}\n"
                f"Tried: {list(candidate_keys)}"
            )

    if chosen_key not in data:
        raise KeyError(
            f"Key {chosen_key!r} not found in {npz_path}.\n"
            f"Available keys: {available}"
        )

    waveforms = standardize_waveforms(data[chosen_key], source_name=f"{source_name}:{chosen_key}")
    print(f"Loaded {source_name} waveforms from {npz_path}")
    print(f"  key   : {chosen_key}")
    print(f"  shape : {waveforms.shape}")
    return waveforms, str(chosen_key), available


def load_real_waveforms_for_unstacked_vs_stacked(args: argparse.Namespace) -> Tuple[np.ndarray, Dict[str, object]]:
    unstacked_candidates = [
        "prediction_waveforms",
        "lisousi_waveforms_unstacked_full",
        "lisousi_waveforms_unstacked_first500",
        "prediction_waveforms_first500",
        "prediction_waveforms_raw_full",
        "prediction_waveforms_raw_first500",
    ]
    stacked_candidates = [
        "prediction_waveforms_raw_full",
        "prediction_waveforms",
        "lisousi_waveforms_stacked_full",
        "lisousi_waveforms_stacked_first500",
        "prediction_waveforms_raw_first500",
        "prediction_waveforms_first500",
    ]

    unstacked_npz = Path(args.unstacked_npz)
    stacked_npz = Path(args.stacked_npz)

    unstacked_all, unstacked_key, unstacked_available = load_npz_waveforms(
        unstacked_npz,
        args.unstacked_key,
        unstacked_candidates,
        source_name="unstacked",
    )
    stacked_all, stacked_key, stacked_available = load_npz_waveforms(
        stacked_npz,
        args.stacked_key,
        stacked_candidates,
        source_name="stacked",
    )

    unstacked_indices = np.asarray(args.unstacked_indices, dtype=int)
    if np.any(unstacked_indices < 0) or np.any(unstacked_indices >= unstacked_all.shape[0]):
        raise IndexError(
            f"Unstacked indices {list(unstacked_indices)} are invalid for unstacked shape {unstacked_all.shape}."
        )

    unstacked = unstacked_all[unstacked_indices]

    stacked_index = int(args.stacked_sample_index)
    if stacked_index < 0 or stacked_index >= stacked_all.shape[0]:
        if stacked_all.shape[0] == 1:
            print(
                f"WARNING: requested stacked_sample_index={stacked_index}, "
                f"but stacked NPZ has only one sample. Using index 0."
            )
            stacked_index = 0
        else:
            raise IndexError(
                f"stacked_sample_index={stacked_index} is invalid for stacked shape {stacked_all.shape}. "
                f"Use --stacked_sample_index."
            )

    stacked = stacked_all[stacked_index: stacked_index + 1]

    # Make sure all six inputs can be sanitized later to 24 x 500.
    waveforms = np.concatenate([unstacked, stacked], axis=0).astype(np.float32)

    expected_cols = len(args.unstacked_indices) + 1
    if len(args.column_labels) != expected_cols:
        raise ValueError(
            f"Need {expected_cols} column labels, got {len(args.column_labels)}: {args.column_labels}"
        )

    metadata = {
        "unstacked_npz": str(unstacked_npz),
        "unstacked_key": unstacked_key,
        "unstacked_available_keys": unstacked_available,
        "unstacked_all_shape": list(unstacked_all.shape),
        "unstacked_indices": list(map(int, unstacked_indices)),
        "stacked_npz": str(stacked_npz),
        "stacked_key": stacked_key,
        "stacked_available_keys": stacked_available,
        "stacked_all_shape": list(stacked_all.shape),
        "stacked_sample_index_used": int(stacked_index),
        "combined_waveform_shape": list(waveforms.shape),
        "column_labels": list(args.column_labels),
    }

    print("Combined prediction input shape:", waveforms.shape)
    print("Columns:", args.column_labels)
    return waveforms, metadata


def resolve_checkpoint(final_runs_root: Path, model_id: str) -> Path:
    preferred = final_runs_root / model_id / "best_model.pt"
    if preferred.is_file():
        return preferred

    candidates = sorted((final_runs_root / model_id).glob("*.pt"), key=lambda p: p.stat().st_mtime)
    if candidates:
        return candidates[-1]

    raise FileNotFoundError(
        f"Could not find checkpoint for {model_id}. Checked {preferred} and *.pt in {final_runs_root / model_id}"
    )


def resolve_script(script_root: Path, final_runs_root: Path, cfg: Dict[str, object]) -> Path:
    candidates = [
        script_root / str(cfg["script_rel"]),
        final_runs_root / str(cfg["model_id"]) / str(cfg["script_name"]),
        final_runs_root / str(cfg["model_id"]) / "train.py",
    ]

    for path in candidates:
        if path.is_file():
            return path

    # Fallback: search for the exact file name under script_root.
    matches = list(script_root.rglob(str(cfg["script_name"])))
    if matches:
        matches = sorted(matches, key=lambda p: p.stat().st_mtime)
        return matches[-1]

    checked = "\n".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"Could not find training script for {cfg['model_id']} ({cfg['script_name']}).\n"
        f"Checked:\n{checked}\n"
        f"Also searched recursively under: {script_root}\n"
        f"Put the training script in {script_root / str(cfg['script_rel'])} or edit MODEL_REGISTRY."
    )


def import_module_from_path(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def instantiate_model(module, cfg: Dict[str, object]) -> torch.nn.Module:
    class_name = str(cfg["class_name"])
    if not hasattr(module, class_name):
        available = [name for name in dir(module) if name.endswith("Torch")]
        raise AttributeError(
            f"Class {class_name} not found in imported script for {cfg['model_id']}. "
            f"Torch classes found: {available}"
        )

    ModelClass = getattr(module, class_name)

    # Most classes accept no arguments. Spectrogram versions sometimes accept
    # spec_n_freq/spec_n_frames and optional feature flags.
    kwargs = {}
    try:
        sig = inspect.signature(ModelClass)
        for name, param in sig.parameters.items():
            if name == "self":
                continue
            lname = name.lower()
            if lname in {"spec_n_freq", "n_freq", "n_freq_bins"}:
                kwargs[name] = 19
            elif lname in {"spec_n_frames", "n_frames", "n_time_frames"}:
                kwargs[name] = 12
            elif lname == "use_branch_gates":
                kwargs[name] = True
            elif lname in {"use_aux_heads", "aux_heads"}:
                kwargs[name] = False
            elif lname in {"branch_dropout_p", "dropout_p"}:
                kwargs[name] = 0.0
            elif param.default is inspect._empty:
                # Required unknown argument; try no-argument construction below.
                kwargs = {}
                break
    except Exception:
        kwargs = {}

    try:
        return ModelClass(**kwargs)
    except TypeError as exc:
        if kwargs:
            print(f"Warning: failed to instantiate {class_name} with kwargs={kwargs}: {exc}")
        return ModelClass()


def clean_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    # Remove DataParallel prefix if present.
    if any(k.startswith("module.") for k in state_dict.keys()):
        state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
    return state_dict


def load_model(module, cfg: Dict[str, object], checkpoint_path: Path, device: torch.device, strict: bool) -> torch.nn.Module:
    model = instantiate_model(module, cfg)

    try:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    elif isinstance(ckpt, dict):
        state_dict = ckpt
    else:
        raise TypeError(f"Unexpected checkpoint type for {checkpoint_path}: {type(ckpt)}")

    state_dict = clean_state_dict(state_dict)
    missing, unexpected = model.load_state_dict(state_dict, strict=strict)
    if not strict:
        print(f"Non-strict load for {cfg['model_id']}: missing={missing}, unexpected={unexpected}")

    model.to(device)
    model.eval()
    return model


# ============================================================
# Local preprocessing helpers for spectrogram-source waveform
# These mirror the training-script behavior and use module functions when present.
# ============================================================

def call_or_local(module, name: str):
    return getattr(module, name, None)



# ============================================================
# Self-contained preprocessing fallbacks
# These are used when an imported training script does not expose the exact helper name.
# ============================================================

def local_sanitize_waveform_shape(waveform, expected_receivers: int = 24, expected_time: int = 500) -> np.ndarray:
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


def local_get_dc_corrected(data_np: np.ndarray) -> np.ndarray:
    data_np = np.asarray(data_np, dtype=np.float32)
    if data_np.ndim != 3:
        raise ValueError(f"Expected waveform batch shape (N,24,T), got {data_np.shape}")
    mean = np.mean(data_np, axis=2, keepdims=True)
    return (data_np - mean).astype(np.float32)


def local_cosine_taper(n: int, p: float) -> np.ndarray:
    if p <= 0:
        return np.ones(n, dtype=np.float32)
    if p >= 0.5:
        raise ValueError("Proportion p must be between 0 and 0.5.")
    taper_length = int(p * n)
    taper = 0.5 * (1 - np.cos(np.linspace(0, np.pi, taper_length)))
    window = np.ones(n, dtype=np.float32)
    window[:taper_length] = taper
    window[-taper_length:] = taper[::-1]
    return window


def local_apply_taper_repo_style(waveforms: np.ndarray, cosine_taper_ms: float) -> np.ndarray:
    if cosine_taper_ms <= 0:
        return waveforms.astype(np.float32)
    t = waveforms.shape[-1]
    # Matches the public fwiprepostai behavior used in the training scripts.
    window = local_cosine_taper(t, cosine_taper_ms * 2 / t)
    return (waveforms * window[np.newaxis, np.newaxis, :]).astype(np.float32)


def local_butter_bandpass_sos(
    waveforms: np.ndarray,
    low_hz: float,
    high_hz: float,
    fs: float = 1000.0,
    order: int = 5,
) -> np.ndarray:
    import scipy.signal

    sos = scipy.signal.butter(
        N=order,
        Wn=[low_hz, high_hz],
        btype="bandpass",
        fs=fs,
        output="sos",
    )
    return scipy.signal.sosfiltfilt(sos, waveforms, axis=-1).astype(np.float32)


def local_max_abs_normalize_waveform(waveform_batch: np.ndarray, exclude_receivers=None, eps: float = 1e-12) -> np.ndarray:
    waveform_batch = np.asarray(waveform_batch, dtype=np.float32)
    if exclude_receivers is None:
        exclude_receivers = []

    if len(exclude_receivers) > 0:
        include = [i for i in range(waveform_batch.shape[1]) if i not in exclude_receivers]
        ref = waveform_batch[:, include, :]
    else:
        ref = waveform_batch

    scale = np.max(np.abs(ref), axis=(1, 2), keepdims=True)
    return (waveform_batch / (scale + eps)).astype(np.float32)


def local_rfft_scaled(amplitude: np.ndarray, n: Optional[int] = None) -> np.ndarray:
    if n is None:
        n = amplitude.shape[-1]
    fft = np.fft.rfft(amplitude, n=n, axis=-1)
    fft *= 2.0 / min(amplitude.shape[-1], n)
    return fft


def local_make_time_abs_input_from_processed(waveform_batch: np.ndarray, fft_size_eq_time: bool = False) -> np.ndarray:
    """Return (N,2,24,500) from a processed waveform batch (N,24,500)."""
    waveform_batch = np.asarray(waveform_batch, dtype=np.float32)
    if waveform_batch.ndim != 3:
        raise ValueError(f"Expected waveform batch shape (N,24,T), got {waveform_batch.shape}")

    t = waveform_batch.shape[-1]
    n_fft = (t * 2 - 1) if fft_size_eq_time else t
    fft_abs = np.abs(local_rfft_scaled(waveform_batch, n=n_fft)).astype(np.float32)

    out = np.zeros(waveform_batch.shape + (2,), dtype=np.float32)
    out[..., 0] = waveform_batch.astype(np.float32)
    out[..., :fft_abs.shape[-1], 1] = fft_abs

    if out.shape[1:] != (24, 500, 2):
        raise ValueError(f"Expected preprocessed input shape (N,24,500,2), got {out.shape}")

    return np.transpose(out, (0, 3, 1, 2)).astype(np.float32)


def local_make_time_abs_input(
    waveform_24xt: np.ndarray,
    normalize_x: bool = True,
    norm_x_excl_receivers: Sequence[int] = (11, 12),
    fft_size_eq_time: bool = False,
) -> np.ndarray:
    """No-augmentation/no-robust-preprocessing input: (2,24,500)."""
    waveform = np.asarray(waveform_24xt, dtype=np.float32)[None, :, :]

    if normalize_x:
        waveform = local_max_abs_normalize_waveform(
            waveform,
            exclude_receivers=list(norm_x_excl_receivers),
        )

    x = local_make_time_abs_input_from_processed(waveform, fft_size_eq_time=fft_size_eq_time)
    return x[0].astype(np.float32)


def local_robust_preprocess_waveform_only(
    waveform_24xt: np.ndarray,
    *,
    dc_correction: bool = True,
    cosine_taper_ms: float = 20.0,
    filter_low: float = 20.0,
    filter_high: float = 50.0,
    norm_x_excl_receivers: Sequence[int] = (11, 12),
) -> np.ndarray:
    """Robust preprocessing only; return a processed waveform as (24,500)."""
    waveform = np.asarray(waveform_24xt, dtype=np.float32)[None, :, :]

    if dc_correction:
        waveform = local_get_dc_corrected(waveform)

    waveform = local_apply_taper_repo_style(waveform, cosine_taper_ms)
    waveform = local_butter_bandpass_sos(
        waveform,
        low_hz=filter_low,
        high_hz=filter_high,
        fs=1000.0,
        order=5,
    )
    waveform = local_max_abs_normalize_waveform(
        waveform,
        exclude_receivers=list(norm_x_excl_receivers),
    )
    return waveform[0].astype(np.float32)


def local_robust_preprocess_to_model_input(
    waveform_24xt: np.ndarray,
    *,
    dc_correction: bool = True,
    cosine_taper_ms: float = 20.0,
    filter_low: float = 20.0,
    filter_high: float = 50.0,
    norm_x_excl_receivers: Sequence[int] = (11, 12),
    fft_size_eq_time: bool = False,
) -> np.ndarray:
    """Robust preprocessing + time_abs input; return (2,24,500)."""
    waveform = local_robust_preprocess_waveform_only(
        waveform_24xt,
        dc_correction=dc_correction,
        cosine_taper_ms=cosine_taper_ms,
        filter_low=filter_low,
        filter_high=filter_high,
        norm_x_excl_receivers=norm_x_excl_receivers,
    )
    x = local_make_time_abs_input_from_processed(
        waveform[None, :, :],
        fft_size_eq_time=fft_size_eq_time,
    )
    return x[0].astype(np.float32)


def local_make_spectrogram_input_from_processed(
    waveform_batch: np.ndarray,
    *,
    fs: float = 1000.0,
    nperseg: int = 128,
    noverlap: int = 96,
    nfft: int = 128,
    freq_min: Optional[float] = 5.0,
    freq_max: Optional[float] = 150.0,
    log_scale: float = 50.0,
    normalize: bool = True,
) -> np.ndarray:
    """Return true 2D spectrogram input as (N,24,F,STFT_time)."""
    import scipy.signal

    waveform_batch = np.asarray(waveform_batch, dtype=np.float32)
    if waveform_batch.ndim != 3:
        raise ValueError(f"Expected waveform batch shape (N,24,T), got {waveform_batch.shape}")

    freqs, times, zxx = scipy.signal.stft(
        waveform_batch,
        fs=fs,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        axis=-1,
        boundary=None,
        padded=False,
    )
    spec = np.abs(zxx).astype(np.float32)

    mask = np.ones_like(freqs, dtype=bool)
    if freq_min is not None:
        mask &= freqs >= float(freq_min)
    if freq_max is not None:
        mask &= freqs <= float(freq_max)
    spec = spec[:, :, mask, :]

    if log_scale > 0:
        spec = np.log1p(float(log_scale) * spec).astype(np.float32)

    if normalize:
        denom = np.max(np.abs(spec), axis=(1, 2, 3), keepdims=True)
        spec = spec / (denom + 1e-12)

    return spec.astype(np.float32)


def local_prepare_spec_waveform(module, waveform_24x500: np.ndarray, spec_source: str) -> np.ndarray:
    """Return waveform for the spectrogram branch as (24,500)."""
    spec_source = str(spec_source).lower()

    # Some training scripts may define this helper. Use it if available.
    for func_name in [
        "prepare_spectrogram_waveform",
        "preprocess_waveform_for_spectrogram",
        "make_spectrogram_source_waveform",
        "select_spectrogram_source_waveform",
        "get_spectrogram_source_waveform",
    ]:
        func = getattr(module, func_name, None)
        if callable(func):
            try:
                return func(
                    waveform_24x500,
                    spec_source=spec_source,
                    dc_correction=True,
                    cosine_taper_ms=20.0,
                    filter_low=20.0,
                    filter_high=50.0,
                    norm_x_excl_receivers=(11, 12),
                    spec_filter_low=5.0,
                    spec_filter_high=120.0,
                ).astype(np.float32)
            except TypeError:
                pass

    waveform = waveform_24x500[None, :, :].astype(np.float32)

    if spec_source == "processed":
        # DC + taper + 20-50 Hz bandpass + norm.
        robust_waveform_only = call_or_local(module, "robust_preprocess_waveform_only")
        if robust_waveform_only is not None:
            return robust_waveform_only(
                waveform_24x500,
                dc_correction=True,
                cosine_taper_ms=20.0,
                filter_low=20.0,
                filter_high=50.0,
                norm_x_excl_receivers=(11, 12),
            ).astype(np.float32)
        return local_robust_preprocess_waveform_only(
            waveform_24x500,
            dc_correction=True,
            cosine_taper_ms=20.0,
            filter_low=20.0,
            filter_high=50.0,
            norm_x_excl_receivers=(11, 12),
        ).astype(np.float32)

    if spec_source in {"preband", "wideband"}:
        get_dc_corrected = call_or_local(module, "get_dc_corrected") or local_get_dc_corrected
        apply_taper_repo_style = call_or_local(module, "apply_taper_repo_style") or local_apply_taper_repo_style
        butter_bandpass_sos = call_or_local(module, "butter_bandpass_sos") or local_butter_bandpass_sos
        max_abs_normalize_waveform = call_or_local(module, "max_abs_normalize_waveform") or local_max_abs_normalize_waveform

        waveform = get_dc_corrected(waveform)
        waveform = apply_taper_repo_style(waveform, 20.0)

        if spec_source == "wideband":
            waveform = butter_bandpass_sos(waveform, low_hz=5.0, high_hz=120.0, fs=1000.0, order=5)

        waveform = max_abs_normalize_waveform(waveform, exclude_receivers=[11, 12])
        return waveform[0].astype(np.float32)

    if spec_source == "raw_norm":
        max_abs_normalize_waveform = call_or_local(module, "max_abs_normalize_waveform") or local_max_abs_normalize_waveform
        waveform = max_abs_normalize_waveform(waveform, exclude_receivers=[11, 12])
        return waveform[0].astype(np.float32)

    raise ValueError(f"Unknown spec_source={spec_source!r}")


def build_model_inputs(module, cfg: Dict[str, object], waveforms: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Build x2 and optional x_spec for one model from raw real waveforms.

    The imported training scripts are still used when their helper functions exist.
    If an older script does not expose the helper name, this function falls back to
    local implementations that match the preprocessing used in your training scripts.
    """
    x2_list = []
    xspec_list = []

    preprocess = str(cfg["preprocess"])
    uses_spec = bool(cfg.get("uses_spec", False))

    for i in range(waveforms.shape[0]):
        raw = waveforms[i]

        sanitize = call_or_local(module, "sanitize_waveform_shape") or local_sanitize_waveform_shape
        w = sanitize(raw, expected_receivers=24, expected_time=500)

        if preprocess == "noaug_time_abs":
            # ai_1's training script on ARC may not define make_time_abs_input.
            # Use the module function when present; otherwise use the local equivalent.
            make_time_abs_input = call_or_local(module, "make_time_abs_input")

            if make_time_abs_input is not None:
                x2 = make_time_abs_input(
                    w,
                    normalize_x=True,
                    norm_x_excl_receivers=(11, 12),
                    fft_size_eq_time=False,
                )
            else:
                # Some spectrogram scripts expose make_time_abs_input_from_processed instead.
                max_abs_normalize_waveform = call_or_local(module, "max_abs_normalize_waveform") or local_max_abs_normalize_waveform
                make_time_abs_input_from_processed = (
                    call_or_local(module, "make_time_abs_input_from_processed")
                    or local_make_time_abs_input_from_processed
                )
                w_norm = max_abs_normalize_waveform(
                    w[None, :, :].astype(np.float32),
                    exclude_receivers=[11, 12],
                )
                x2 = make_time_abs_input_from_processed(
                    w_norm,
                    fft_size_eq_time=False,
                )[0]

        elif preprocess == "robust_time_abs":
            robust_preprocess_to_model_input = (
                call_or_local(module, "robust_preprocess_to_model_input")
                or local_robust_preprocess_to_model_input
            )
            x2 = robust_preprocess_to_model_input(
                w,
                dc_correction=True,
                cosine_taper_ms=20.0,
                filter_low=20.0,
                filter_high=50.0,
                norm_x_excl_receivers=(11, 12),
                fft_size_eq_time=False,
            )
        else:
            raise ValueError(f"Unknown preprocess mode: {preprocess}")

        x2_list.append(np.asarray(x2, dtype=np.float32))

        if uses_spec:
            spec_source = str(cfg.get("spec_source", "preband"))
            spec_waveform = local_prepare_spec_waveform(module, w, spec_source=spec_source)

            make_spectrogram_input_from_processed = (
                call_or_local(module, "make_spectrogram_input_from_processed")
                or local_make_spectrogram_input_from_processed
            )
            xspec = make_spectrogram_input_from_processed(
                spec_waveform[None, :, :],
                fs=1000.0,
                nperseg=128,
                noverlap=96,
                nfft=128,
                freq_min=5.0,
                freq_max=150.0,
                log_scale=50.0,
                normalize=True,
            )
            xspec_list.append(np.asarray(xspec[0], dtype=np.float32))

    x2_np = np.stack(x2_list, axis=0).astype(np.float32)
    xspec_np = np.stack(xspec_list, axis=0).astype(np.float32) if uses_spec else None

    return x2_np, xspec_np


@torch.no_grad()
def predict_model(model: torch.nn.Module, cfg: Dict[str, object], x2_np: np.ndarray, xspec_np: Optional[np.ndarray], device: torch.device) -> np.ndarray:
    x2 = torch.from_numpy(x2_np).float().to(device)

    if bool(cfg.get("uses_spec", False)):
        if xspec_np is None:
            raise ValueError(f"Model {cfg['model_id']} uses spectrogram input, but xspec_np is None")
        xspec = torch.from_numpy(xspec_np).float().to(device)

        try:
            pred = model(x2, xspec)
        except TypeError:
            try:
                pred = model(x2=x2, x_spec=xspec)
            except TypeError:
                pred = model(x2, x_spec=xspec)
    else:
        pred = model(x2)

    if isinstance(pred, tuple):
        pred = pred[0]
    if isinstance(pred, dict):
        # Some forward methods may return dicts in debugging modes.
        if "out" in pred:
            pred = pred["out"]
        elif "prediction" in pred:
            pred = pred["prediction"]
        else:
            raise TypeError(f"Model returned dict with keys {list(pred.keys())}")

    pred_np = pred.detach().cpu().numpy().astype(np.float32)
    if pred_np.shape[1:] != (20, 50):
        raise ValueError(f"Expected predictions shape (N,20,50), got {pred_np.shape}")
    return pred_np


# ============================================================
# HVSR helpers
# ============================================================

def find_column(df: pd.DataFrame, candidates: Sequence[str]) -> Optional[str]:
    normalized = {c.lower().strip().replace(" ", "_"): c for c in df.columns}
    for cand in candidates:
        key = cand.lower().strip().replace(" ", "_")
        if key in normalized:
            return normalized[key]
    return None


def load_hvsr_profile(hvsr_pattern: str, array_number: int) -> Optional[Tuple[np.ndarray, np.ndarray, Path]]:
    if not hvsr_pattern:
        return None

    path = Path(hvsr_pattern.format(array=array_number))
    if not path.is_file():
        return None

    df = pd.read_csv(path)

    depth_col = find_column(
        df,
        ["depth_m", "depth", "z_m", "z", "Depth (m)", "Depth"],
    )
    vs_col = find_column(
        df,
        ["vs_mps", "vs", "v_s", "v_s_mps", "Vs", "Vs_m/s", "shear_wave_velocity", "shear_wave_velocity_mps"],
    )

    if depth_col is None or vs_col is None:
        print(
            f"Warning: could not identify depth/Vs columns in {path}. "
            f"Columns: {list(df.columns)}. No HVSR overlay for Array {array_number}."
        )
        return None

    depth = pd.to_numeric(df[depth_col], errors="coerce").to_numpy(dtype=float)
    vs = pd.to_numeric(df[vs_col], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(depth) & np.isfinite(vs)
    depth = depth[valid]
    vs = vs[valid]

    if depth.size == 0:
        print(f"Warning: no finite HVSR depth/Vs data in {path}")
        return None

    order = np.argsort(depth)
    return depth[order], vs[order], path


# ============================================================
# Plotting
# ============================================================

def build_comparison_figure(
    predictions: Dict[str, np.ndarray],
    row_labels: List[str],
    model_ids: List[str],
    column_labels: List[str],
    out_path: Path,
    *,
    vmin: float,
    vmax: float,
) -> None:
    """Build a 6 row x 6 column figure: models as rows, five shots + stacked as columns."""
    n_models = len(model_ids)
    n_cols = len(column_labels)

    fig, axes = plt.subplots(
        nrows=n_models,
        ncols=n_cols,
        figsize=(2.55 * n_cols, 1.65 * n_models),
        sharex=True,
        sharey=True,
    )

    if n_models == 1:
        axes = axes[None, :]
    if n_cols == 1:
        axes = axes[:, None]

    extent = [5.0, 55.0, 20.0, 0.0]
    cmap = plt.get_cmap("gist_earth_r")
    last_im = None

    for r, model_id in enumerate(model_ids):
        pred = predictions[model_id]
        if pred.shape[0] != n_cols:
            raise ValueError(f"{model_id}: expected {n_cols} predictions, got {pred.shape}")

        for c in range(n_cols):
            ax = axes[r, c]
            last_im = ax.imshow(
                pred[c],
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                extent=extent,
                aspect="equal",
                origin="upper",
                interpolation="nearest",
            )

            if r == 0:
                ax.set_title(column_labels[c], fontsize=11, pad=6)

            if c == 0:
                ax.set_ylabel(
                    row_labels[r],
                    fontsize=9,
                    rotation=0,
                    ha="right",
                    va="center",
                    labelpad=52,
                )

            if r == n_models - 1:
                ax.set_xlabel("Distance (m)", fontsize=9)

            ax.set_xlim(extent[0], extent[1])
            ax.set_ylim(extent[2], extent[3])
            ax.set_xticks([5, 30, 55])
            ax.set_yticks([0, 10, 20])
            ax.tick_params(labelsize=7)

    fig.subplots_adjust(
        left=0.155,
        right=0.895,
        top=0.925,
        bottom=0.085,
        wspace=0.055,
        hspace=0.075,
    )

    if last_im is not None:
        cbar_ax = fig.add_axes([0.915, 0.17, 0.015, 0.66])
        cbar = fig.colorbar(last_im, cax=cbar_ax)
        cbar.set_label("Shear Wave Velocity\n(m/s)", fontsize=10)
        cbar.ax.tick_params(labelsize=8)
        cbar.ax.invert_yaxis()

    fig.suptitle(
        "Real-field predictions: individual shots vs stacked waveform",
        fontsize=14,
        y=0.985,
    )

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {out_path}")
    print(f"Saved PDF   : {out_path.with_suffix('.pdf')}")


# ============================================================
# Main
# ============================================================

def main() -> None:
    args = parse_args()

    final_runs_root = Path(args.final_runs_root)
    script_root = Path(args.script_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = choose_device(args.device)
    print(f"Using device: {device}")

    waveforms, input_metadata = load_real_waveforms_for_unstacked_vs_stacked(args)

    predictions: Dict[str, np.ndarray] = {}
    row_labels: List[str] = []
    model_ids: List[str] = []
    metadata_rows = []

    for cfg in MODEL_REGISTRY:
        model_id = str(cfg["model_id"])
        checkpoint_path = resolve_checkpoint(final_runs_root, model_id)
        script_path = resolve_script(script_root, final_runs_root, cfg)

        print("============================================================")
        print(f"Model: {model_id}")
        print(f"Script: {script_path}")
        print(f"Checkpoint: {checkpoint_path}")

        module_name = f"real_pred_unstacked_stacked_{model_id}"
        module = import_module_from_path(script_path, module_name=module_name)
        model = load_model(module, cfg, checkpoint_path, device=device, strict=args.strict_load)

        x2_np, xspec_np = build_model_inputs(module, cfg, waveforms)
        print(f"x2 shape for {model_id}: {x2_np.shape}")
        if xspec_np is not None:
            print(f"x_spec shape for {model_id}: {xspec_np.shape}")

        pred_np = predict_model(model, cfg, x2_np, xspec_np, device=device)
        predictions[model_id] = pred_np

        row_labels.append(str(cfg["row_label"]))
        model_ids.append(model_id)

        np.save(output_dir / f"predictions_{model_id}.npy", pred_np)

        metadata_rows.append(
            {
                "model_id": model_id,
                "row_label": str(cfg["row_label"]).replace("\n", " "),
                "checkpoint": str(checkpoint_path),
                "script": str(script_path),
                "preprocess": str(cfg["preprocess"]),
                "uses_spec": bool(cfg.get("uses_spec", False)),
                "spec_source": str(cfg.get("spec_source", "")),
                "x2_shape": list(x2_np.shape),
                "xspec_shape": list(xspec_np.shape) if xspec_np is not None else None,
                "prediction_shape": list(pred_np.shape),
            }
        )

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    combined_npz = output_dir / "predictions_5_unstacked_shots_plus_stacked_all_models.npz"
    np.savez_compressed(
        combined_npz,
        **{f"pred_{model_id}": predictions[model_id] for model_id in model_ids},
        column_labels=np.asarray(args.column_labels),
        unstacked_indices=np.asarray(args.unstacked_indices, dtype=int),
        stacked_sample_index=np.asarray(input_metadata["stacked_sample_index_used"], dtype=int),
    )

    pd.DataFrame(metadata_rows).to_csv(output_dir / "prediction_run_metadata.csv", index=False)

    with open(output_dir / "prediction_run_metadata.json", "w") as f:
        json.dump(metadata_rows, f, indent=2)

    with open(output_dir / "input_metadata.json", "w") as f:
        json.dump(input_metadata, f, indent=2)

    fig_path = output_dir / "predictions_5_unstacked_shots_plus_stacked_6models.png"
    build_comparison_figure(
        predictions=predictions,
        row_labels=row_labels,
        model_ids=model_ids,
        column_labels=list(args.column_labels),
        out_path=fig_path,
        vmin=args.vmin,
        vmax=args.vmax,
    )

    print("============================================================")
    print(f"Done. Outputs saved in: {output_dir}")
    print("Main files:")
    print(f"  {combined_npz}")
    print(f"  {output_dir / 'prediction_run_metadata.csv'}")
    print(f"  {output_dir / 'input_metadata.json'}")
    print(f"  {fig_path}")
    print(f"  {fig_path.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
