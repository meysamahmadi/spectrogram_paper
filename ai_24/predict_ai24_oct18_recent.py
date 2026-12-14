#!/usr/bin/env python3

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch


# ============================================================
# Basic helpers
# ============================================================

def load_json(path: Path) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def write_json(path: Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def safe_name(s: str) -> str:
    return (
        str(s)
        .replace("/", "_")
        .replace("\\", "_")
        .replace(" ", "_")
        .replace(";", "_")
        .replace(":", "_")
    )


def sanitize_waveforms(arr, expected_receivers=24, expected_time=500, name="waveforms"):
    arr = np.asarray(arr)
    arr = np.squeeze(arr)

    if np.iscomplexobj(arr):
        print(f"WARNING: complex data in {name}; using real part.")
        arr = np.real(arr)

    if arr.ndim == 2:
        arr = arr[None, :, :]

    if arr.ndim != 3:
        raise ValueError(f"{name}: expected 2D or 3D array, got shape {arr.shape}")

    # Final shape: (N, 24, T)
    if arr.shape[1] == expected_receivers:
        out = arr
    elif arr.shape[2] == expected_receivers:
        out = np.transpose(arr, (0, 2, 1))
    elif arr.shape[0] == expected_receivers:
        # Possible shape: (24, T, N)
        out = np.transpose(arr, (2, 0, 1))
    else:
        raise ValueError(f"{name}: cannot identify receiver axis in shape {arr.shape}")

    out = out.astype(np.float32)

    if out.shape[-1] > expected_time:
        out = out[:, :, :expected_time]
    elif out.shape[-1] < expected_time:
        pad = expected_time - out.shape[-1]
        out = np.pad(out, ((0, 0), (0, 0), (0, pad)), mode="constant")

    return out.astype(np.float32)


def import_training_module(train_script: Path):
    train_script = Path(train_script)

    if not train_script.is_file():
        raise FileNotFoundError(f"Training script not found: {train_script}")

    spec = importlib.util.spec_from_file_location("ai24_train_module", str(train_script))
    module = importlib.util.module_from_spec(spec)
    sys.modules["ai24_train_module"] = module
    spec.loader.exec_module(module)

    return module


def config_bool(config: dict, yes_key: str, no_key: str, default_yes: bool) -> bool:
    return bool(config.get(yes_key, default_yes)) and not bool(config.get(no_key, False))


# ============================================================
# Load field NPZ
# ============================================================

def load_field_npz(npz_path: Path, lisousi_key: str, expected_time: int):
    npz_path = Path(npz_path)

    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing NPZ: {npz_path}")

    data = np.load(npz_path, allow_pickle=True)

    print("\n" + "=" * 100)
    print(f"Loading: {npz_path}")
    print("=" * 100)
    print("Keys:")
    for k in data.files:
        arr = data[k]
        print(f"  {k:35s} shape={getattr(arr, 'shape', None)} dtype={getattr(arr, 'dtype', None)}")

    if lisousi_key not in data.files:
        raise KeyError(f"Key {lisousi_key!r} not found in {npz_path}. Available keys: {list(data.files)}")

    waveforms = sanitize_waveforms(
        data[lisousi_key],
        expected_receivers=24,
        expected_time=expected_time,
        name=f"{npz_path.name}:{lisousi_key}",
    )

    n = waveforms.shape[0]

    def get_str_array(key, fallback):
        if key in data.files:
            return np.asarray(data[key]).astype(str)
        return np.asarray(fallback).astype(str)

    group_names = get_str_array("group_names", [f"sample_group" for _ in range(n)])
    stacking_status = get_str_array("stacking_status", ["unknown" for _ in range(n)])
    source_file_ids = get_str_array("source_file_ids", [f"sample_{i}" for i in range(n)])
    headings = get_str_array("prediction_headings", [f"sample_{i}" for i in range(n)])

    if not (len(group_names) == len(stacking_status) == len(source_file_ids) == len(headings) == n):
        raise ValueError(
            f"Metadata length mismatch for {npz_path}: "
            f"N={n}, group={len(group_names)}, status={len(stacking_status)}, "
            f"source={len(source_file_ids)}, headings={len(headings)}"
        )

    sample_table = pd.DataFrame({
        "sample_index": np.arange(n, dtype=int),
        "heading": headings,
        "group": group_names,
        "stacking_status": stacking_status,
        "source_file_ids": source_file_ids,
    })

    return waveforms, sample_table


# ============================================================
# Preprocessing for ai_24
# ============================================================

def preprocess_for_ai24(module, waveforms: np.ndarray, config: dict):
    expected_time = int(config.get("expected_time", 500))

    dc_correction = False if bool(config.get("no_dc_correction", False)) else True
    fft_size_eq_time = bool(config.get("fft_size_eq_time", False))

    norm_x_excl_receivers = config.get("norm_x_excl_receivers", [11, 12])
    if norm_x_excl_receivers is None:
        norm_x_excl_receivers = []

    spec_source = str(config.get("spec_source", "preband"))
    spec_normalize = not bool(config.get("no_spec_normalize", False))

    x_list = []
    x_spec_list = []

    for i, wf in enumerate(waveforms):
        wf = sanitize_waveforms(
            wf,
            expected_receivers=24,
            expected_time=expected_time,
            name=f"sample_{i}",
        )[0]

        # Time + FFT branch preprocessing
        processed_waveform = module.robust_preprocess_waveform_only(
            wf,
            dc_correction=dc_correction,
            cosine_taper_ms=float(config.get("cosine_taper_ms", 20.0)),
            filter_low=float(config.get("filter_low", 20.0)),
            filter_high=float(config.get("filter_high", 50.0)),
            norm_x_excl_receivers=norm_x_excl_receivers,
        )

        x_np = module.make_time_abs_input_from_processed(
            processed_waveform[None, :, :],
            fft_size_eq_time=fft_size_eq_time,
        )[0]

        # Spectrogram branch preprocessing
        spec_waveform = module.preprocess_waveform_for_spectrogram(
            wf,
            spec_source=spec_source,
            dc_correction=dc_correction,
            cosine_taper_ms=float(config.get("cosine_taper_ms", 20.0)),
            filter_low=float(config.get("filter_low", 20.0)),
            filter_high=float(config.get("filter_high", 50.0)),
            norm_x_excl_receivers=norm_x_excl_receivers,
            spec_filter_low=float(config.get("spec_filter_low", 5.0)),
            spec_filter_high=float(config.get("spec_filter_high", 120.0)),
        )

        x_spec_np = module.make_spectrogram_input_from_processed(
            spec_waveform[None, :, :],
            fs=float(config.get("spec_fs", 1000.0)),
            nperseg=int(config.get("spec_nperseg", 128)),
            noverlap=int(config.get("spec_noverlap", 96)),
            nfft=int(config.get("spec_nfft", 128)),
            freq_min=config.get("spec_freq_min", 5),
            freq_max=config.get("spec_freq_max", 150),
            log_scale=float(config.get("spec_log_scale", 50.0)),
            normalize=spec_normalize,
        )[0]

        x_list.append(x_np.astype(np.float32))
        x_spec_list.append(x_spec_np.astype(np.float32))

    x = np.stack(x_list, axis=0).astype(np.float32)
    x_spec = np.stack(x_spec_list, axis=0).astype(np.float32)

    return x, x_spec


# ============================================================
# Load model and predict
# ============================================================

def load_ai24_model(module, run_dir: Path, config: dict, device):
    run_dir = Path(run_dir)
    best_model = run_dir / "best_model.pt"

    if not best_model.is_file():
        raise FileNotFoundError(f"Missing model checkpoint: {best_model}")

    expected_time = int(config.get("expected_time", 500))

    n_spec_freq, n_spec_frames, _ = module.spectrogram_shape(
        expected_time=expected_time,
        fs=float(config.get("spec_fs", 1000.0)),
        nperseg=int(config.get("spec_nperseg", 128)),
        noverlap=int(config.get("spec_noverlap", 96)),
        nfft=int(config.get("spec_nfft", 128)),
        freq_min=config.get("spec_freq_min", 5),
        freq_max=config.get("spec_freq_max", 150),
    )

    use_branch_gates = config_bool(config, "use_branch_gates", "no_branch_gates", True)
    use_aux_heads = config_bool(config, "use_aux_heads", "no_aux_heads", False)

    model = module.VantasselAndBhochhibhoya2025SpectrogramTorch(
        spec_n_freq=n_spec_freq,
        spec_n_frames=n_spec_frames,
        use_branch_gates=use_branch_gates,
        use_aux_heads=use_aux_heads,
    ).to(device)

    checkpoint = torch.load(best_model, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("\n" + "=" * 100)
    print("Loaded ai_24 model")
    print("=" * 100)
    print("Checkpoint:", best_model)
    print("Spec shape:", n_spec_freq, n_spec_frames)
    print("use_branch_gates:", use_branch_gates)
    print("use_aux_heads:", use_aux_heads)

    if hasattr(model, "get_branch_gates"):
        gates = model.get_branch_gates().detach().cpu().numpy().tolist()
        print("Learned branch gates [time, fft, spectrogram]:", gates)

    return model


@torch.no_grad()
def predict_batches(model, x_np, x_spec_np, device, batch_size=32):
    preds = []

    n = x_np.shape[0]

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)

        x = torch.from_numpy(x_np[start:end]).float().to(device)
        x_spec = torch.from_numpy(x_spec_np[start:end]).float().to(device)

        out = model(x, x_spec)

        if isinstance(out, (tuple, list)):
            out = out[0]

        preds.append(out.detach().cpu().numpy().astype(np.float32))

    return np.concatenate(preds, axis=0).astype(np.float32)


# ============================================================
# Plotting
# ============================================================

def plot_prediction_grid(
    preds,
    titles,
    out_path: Path,
    *,
    suptitle: str,
    vmin: float,
    vmax: float,
    cmap: str,
    x_min: float,
    x_max: float,
):
    preds = np.asarray(preds)
    n = preds.shape[0]

    fig_w = max(5.0, min(30.0, 2.7 * n))
    fig_h = 3.2

    fig, axes = plt.subplots(1, n, figsize=(fig_w, fig_h), sharey=True)

    if n == 1:
        axes = [axes]

    im = None

    for i, ax in enumerate(axes):
        im = ax.imshow(
            preds[i],
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            extent=[x_min, x_max, 20, 0],
            aspect="auto",
        )

        ax.set_title(str(titles[i]), fontsize=9)
        ax.set_xlabel("Distance (m)", fontsize=9)
        ax.set_xticks([x_min, 0.5 * (x_min + x_max), x_max])
        ax.tick_params(labelsize=8)

        if i == 0:
            ax.set_ylabel("Depth (m)", fontsize=9)

    cbar = fig.colorbar(im, ax=axes, location="right", fraction=0.025, pad=0.015)
    cbar.set_label("Shear Wave Velocity\n(m/s)", fontsize=9)

    fig.suptitle(suptitle, fontsize=12)
    fig.tight_layout(rect=[0, 0, 0.985, 0.90])

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_single_prediction(pred, out_path: Path, title: str, *, vmin, vmax, cmap, x_min, x_max):
    fig, ax = plt.subplots(figsize=(6.0, 3.3))

    im = ax.imshow(
        pred,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        extent=[x_min, x_max, 20, 0],
        aspect="auto",
    )

    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Distance (m)")
    ax.set_ylabel("Depth (m)")
    ax.set_xticks([x_min, 0.5 * (x_min + x_max), x_max])

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Shear Wave Velocity\n(m/s)")

    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def ordered_group_df(sample_table: pd.DataFrame, group: str) -> pd.DataFrame:
    df = sample_table[sample_table["group"].astype(str) == str(group)].copy()

    before = df[df["stacking_status"].astype(str) == "before_stacking"]
    after = df[df["stacking_status"].astype(str) == "after_stacking"]
    other = df[~df["stacking_status"].astype(str).isin(["before_stacking", "after_stacking"])]

    return pd.concat([before, other, after], axis=0)


def plot_group_figures(dataset_name, preds, sample_table, fig_dir, *, vmin, vmax, cmap, x_min, x_max):
    groups = list(dict.fromkeys(sample_table["group"].astype(str).tolist()))

    for group in groups:
        df = ordered_group_df(sample_table, group)

        idxs = df["sample_index"].to_numpy(dtype=int)
        group_preds = preds[idxs]

        titles = []
        for _, row in df.iterrows():
            src = str(row["source_file_ids"])
            status = str(row["stacking_status"])

            if status == "before_stacking":
                titles.append(f"{src}\nnot stacked")
            elif status == "after_stacking":
                titles.append(f"{src}\nstacked")
            else:
                titles.append(f"{src}\n{status}")

        out_path = fig_dir / f"{dataset_name}_{safe_name(group)}_ai24_not_stacked_then_stacked.png"

        plot_prediction_grid(
            group_preds,
            titles,
            out_path,
            suptitle=f"{dataset_name} — {group} — ai_24 learned-depth-loss prediction",
            vmin=vmin,
            vmax=vmax,
            cmap=cmap,
            x_min=x_min,
            x_max=x_max,
        )

        print("Saved group figure:", out_path)


def plot_oct_special_figures(oct_preds, oct_table, fig_dir, *, vmin, vmax, cmap, x_min, x_max):
    # Seven stacked arrays
    stacked = oct_table[oct_table["stacking_status"].astype(str) == "after_stacking"].copy()

    def array_num(g):
        s = str(g)
        try:
            return int(s.split("_")[-1])
        except Exception:
            return 999

    stacked["array_order"] = stacked["group"].map(array_num)
    stacked = stacked.sort_values("array_order")

    idxs = stacked["sample_index"].to_numpy(dtype=int)
    titles = [str(g).replace("array_", "Array ") for g in stacked["group"]]

    plot_prediction_grid(
        oct_preds[idxs],
        titles,
        fig_dir / "oct18_ai24_seven_stacked_arrays.png",
        suptitle="OCT18 — seven stacked arrays — ai_24 learned-depth-loss model",
        vmin=vmin,
        vmax=vmax,
        cmap=cmap,
        x_min=x_min,
        x_max=x_max,
    )

    # Array 4: five shots + stacked
    arr4 = ordered_group_df(oct_table, "array_4")

    idxs = arr4["sample_index"].to_numpy(dtype=int)

    titles = []
    for _, row in arr4.iterrows():
        src = str(row["source_file_ids"])
        status = str(row["stacking_status"])
        if status == "before_stacking":
            titles.append(f"{src}\nnot stacked")
        elif status == "after_stacking":
            titles.append(f"{src}\nstacked")
        else:
            titles.append(f"{src}\n{status}")

    plot_prediction_grid(
        oct_preds[idxs],
        titles,
        fig_dir / "oct18_ai24_array4_five_shots_plus_stacked.png",
        suptitle="OCT18 Array 4 — five not-stacked shots then stacked — ai_24",
        vmin=vmin,
        vmax=vmax,
        cmap=cmap,
        x_min=x_min,
        x_max=x_max,
    )

    # Simple Array 4 stacked only
    after = oct_table[
        (oct_table["group"].astype(str) == "array_4")
        & (oct_table["stacking_status"].astype(str) == "after_stacking")
    ]

    if len(after) > 0:
        idx = int(after.iloc[0]["sample_index"])

        plot_single_prediction(
            oct_preds[idx],
            fig_dir / "oct18_ai24_array4_simple_stacked_prediction.png",
            title="OCT18 Array 4 stacked — ai_24 learned-depth-loss model",
            vmin=vmin,
            vmax=vmax,
            cmap=cmap,
            x_min=x_min,
            x_max=x_max,
        )


def plot_oct_vs_recent_stacked(
    oct_preds,
    oct_table,
    recent_preds,
    recent_table,
    fig_dir,
    *,
    vmin,
    vmax,
    cmap,
    x_min,
    x_max,
):
    oct_arr4_after = oct_table[
        (oct_table["group"].astype(str) == "array_4")
        & (oct_table["stacking_status"].astype(str) == "after_stacking")
    ]

    if len(oct_arr4_after) == 0:
        print("WARNING: OCT array_4 after_stacking not found. Skipping OCT vs recent difference plots.")
        return

    oct_idx = int(oct_arr4_after.iloc[0]["sample_index"])
    oct_pred = oct_preds[oct_idx]

    recent_groups = list(dict.fromkeys(recent_table["group"].astype(str).tolist()))

    for group in recent_groups:
        after = recent_table[
            (recent_table["group"].astype(str) == str(group))
            & (recent_table["stacking_status"].astype(str) == "after_stacking")
        ]

        if len(after) == 0:
            continue

        recent_idx = int(after.iloc[0]["sample_index"])
        recent_pred = recent_preds[recent_idx]
        diff = recent_pred - oct_pred

        fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.4), sharey=True)

        im0 = axes[0].imshow(
            oct_pred,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            extent=[x_min, x_max, 20, 0],
            aspect="auto",
        )
        axes[0].set_title("OCT18 array_4\nstacked")
        axes[0].set_ylabel("Depth (m)")

        im1 = axes[1].imshow(
            recent_pred,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            extent=[x_min, x_max, 20, 0],
            aspect="auto",
        )
        axes[1].set_title(f"Recent {group}\nstacked")

        lim = float(np.nanmax(np.abs(diff)))
        if not np.isfinite(lim) or lim <= 0:
            lim = 1.0

        im2 = axes[2].imshow(
            diff,
            cmap="coolwarm",
            vmin=-lim,
            vmax=lim,
            extent=[x_min, x_max, 20, 0],
            aspect="auto",
        )
        axes[2].set_title("Recent - OCT\nVs difference")

        for ax in axes:
            ax.set_xlabel("Distance (m)")
            ax.set_xticks([x_min, 0.5 * (x_min + x_max), x_max])

        cbar1 = fig.colorbar(im1, ax=axes[:2], location="right", fraction=0.035, pad=0.025)
        cbar1.set_label("Vs (m/s)")

        cbar2 = fig.colorbar(im2, ax=axes[2], location="right", fraction=0.045, pad=0.025)
        cbar2.set_label("ΔVs (m/s)")

        fig.suptitle(f"ai_24 stacked comparison: OCT18 array_4 vs recent {group}", fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.90])

        out_path = fig_dir / f"ai24_oct18_array4_vs_recent_{safe_name(group)}_stacked_difference.png"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        fig.savefig(out_path.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
        plt.close(fig)

        print("Saved difference figure:", out_path)


# ============================================================
# Main
# ============================================================

def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--run_dir",
        type=Path,
        default=Path("/projects/genfwiml/meysam/ai_24/runs/vb2025_spec2d_psd_snr_noise_learned_depthloss_20260820_165533"),
    )
    p.add_argument(
        "--train_script",
        type=Path,
        default=Path("/projects/genfwiml/meysam/ai_24/train_vb2025_spec2d_psdnoise_learned_depthloss.py"),
    )

    p.add_argument(
        "--oct_npz",
        type=Path,
        default=Path("/projects/genfwiml/meysam/OCT_18_data/real_field_data_numpy/OCT18_7arrays_before_after_stacking_model_independent.npz"),
    )
    p.add_argument(
        "--recent_npz",
        type=Path,
        default=Path("/projects/genfwiml/meysam/drillfield_noisy_test_2026_08_19/real_field_data_numpy/drillfield_noisy_before_after_stacking_model_independent.npz"),
    )

    p.add_argument("--lisousi_key", type=str, default="lisousi_waveforms_full")
    p.add_argument("--out_dir", type=Path, default=None)

    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--vmin", type=float, default=0.0)
    p.add_argument("--vmax", type=float, default=1000.0)
    p.add_argument("--cmap", type=str, default="gist_earth_r")
    p.add_argument("--x_min", type=float, default=0.0)
    p.add_argument("--x_max", type=float, default=50.0)

    return p.parse_args()


def main():
    args = parse_args()

    run_dir = Path(args.run_dir)

    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    config_path = run_dir / "config.json"
    best_model_path = run_dir / "best_model.pt"

    if not config_path.is_file():
        raise FileNotFoundError(f"Missing config.json: {config_path}")

    if not best_model_path.is_file():
        raise FileNotFoundError(f"Missing best_model.pt: {best_model_path}")

    config = load_json(config_path)
    expected_time = int(config.get("expected_time", 500))

    if args.out_dir is None:
        out_dir = run_dir / "predictions_oct18_recent_lisousi"
    else:
        out_dir = Path(args.out_dir)

    fig_dir = out_dir / "figures"
    npz_dir = out_dir / "npz"
    csv_dir = out_dir / "csv"

    fig_dir.mkdir(parents=True, exist_ok=True)
    npz_dir.mkdir(parents=True, exist_ok=True)
    csv_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 100)
    print("AI_24 learned-depth-loss predictions on OCT18 + recent drillfield")
    print("=" * 100)
    print("Run dir       :", run_dir)
    print("Config        :", config_path)
    print("Checkpoint    :", best_model_path)
    print("Training script:", args.train_script)
    print("OCT NPZ       :", args.oct_npz)
    print("Recent NPZ    :", args.recent_npz)
    print("Output        :", out_dir)
    print("Li/Sousi key  :", args.lisousi_key)
    print("Expected time :", expected_time)
    print("=" * 100)

    module = import_training_module(args.train_script)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    model = load_ai24_model(module, run_dir, config, device)

    # Load datasets
    oct_wf, oct_table = load_field_npz(args.oct_npz, args.lisousi_key, expected_time)
    recent_wf, recent_table = load_field_npz(args.recent_npz, args.lisousi_key, expected_time)

    print("\nOCT waveforms:", oct_wf.shape)
    print("Recent waveforms:", recent_wf.shape)

    # Preprocess
    print("\nPreprocessing OCT...")
    oct_x, oct_x_spec = preprocess_for_ai24(module, oct_wf, config)
    print("OCT x:", oct_x.shape)
    print("OCT x_spec:", oct_x_spec.shape)

    print("\nPreprocessing recent...")
    recent_x, recent_x_spec = preprocess_for_ai24(module, recent_wf, config)
    print("Recent x:", recent_x.shape)
    print("Recent x_spec:", recent_x_spec.shape)

    # Predict
    print("\nPredicting OCT...")
    oct_preds = predict_batches(model, oct_x, oct_x_spec, device, batch_size=args.batch_size)
    print("OCT predictions:", oct_preds.shape)

    print("\nPredicting recent...")
    recent_preds = predict_batches(model, recent_x, recent_x_spec, device, batch_size=args.batch_size)
    print("Recent predictions:", recent_preds.shape)

    # Save tables
    oct_table_out = oct_table.copy()
    oct_table_out.insert(0, "dataset", "oct18")

    recent_table_out = recent_table.copy()
    recent_table_out.insert(0, "dataset", "recent_drillfield")

    oct_table_csv = csv_dir / "oct18_ai24_sample_table.csv"
    recent_table_csv = csv_dir / "recent_drillfield_ai24_sample_table.csv"

    oct_table_out.to_csv(oct_table_csv, index=False)
    recent_table_out.to_csv(recent_table_csv, index=False)

    # Save predictions
    oct_npz_out = npz_dir / "oct18_ai24_lisousi_predictions.npz"
    recent_npz_out = npz_dir / "recent_drillfield_ai24_lisousi_predictions.npz"
    combined_npz_out = out_dir / "ai24_oct18_recent_lisousi_predictions_combined.npz"

    np.savez_compressed(
        oct_npz_out,
        predictions=oct_preds,
        waveforms_lisousi_first500=oct_wf,
        sample_index=oct_table["sample_index"].to_numpy(),
        group_names=oct_table["group"].astype(str).to_numpy(),
        stacking_status=oct_table["stacking_status"].astype(str).to_numpy(),
        source_file_ids=oct_table["source_file_ids"].astype(str).to_numpy(),
    )

    np.savez_compressed(
        recent_npz_out,
        predictions=recent_preds,
        waveforms_lisousi_first500=recent_wf,
        sample_index=recent_table["sample_index"].to_numpy(),
        group_names=recent_table["group"].astype(str).to_numpy(),
        stacking_status=recent_table["stacking_status"].astype(str).to_numpy(),
        source_file_ids=recent_table["source_file_ids"].astype(str).to_numpy(),
    )

    np.savez_compressed(
        combined_npz_out,
        oct18_predictions=oct_preds,
        recent_predictions=recent_preds,
        oct18_waveforms_lisousi_first500=oct_wf,
        recent_waveforms_lisousi_first500=recent_wf,
        oct18_group_names=oct_table["group"].astype(str).to_numpy(),
        recent_group_names=recent_table["group"].astype(str).to_numpy(),
        oct18_stacking_status=oct_table["stacking_status"].astype(str).to_numpy(),
        recent_stacking_status=recent_table["stacking_status"].astype(str).to_numpy(),
        oct18_source_file_ids=oct_table["source_file_ids"].astype(str).to_numpy(),
        recent_source_file_ids=recent_table["source_file_ids"].astype(str).to_numpy(),
    )

    print("\nSaved prediction NPZ files:")
    print(oct_npz_out)
    print(recent_npz_out)
    print(combined_npz_out)

    # Figures
    print("\nMaking OCT special figures...")
    plot_oct_special_figures(
        oct_preds,
        oct_table,
        fig_dir,
        vmin=args.vmin,
        vmax=args.vmax,
        cmap=args.cmap,
        x_min=args.x_min,
        x_max=args.x_max,
    )

    print("\nMaking OCT group figures...")
    plot_group_figures(
        "oct18",
        oct_preds,
        oct_table,
        fig_dir,
        vmin=args.vmin,
        vmax=args.vmax,
        cmap=args.cmap,
        x_min=args.x_min,
        x_max=args.x_max,
    )

    print("\nMaking recent drillfield group figures...")
    plot_group_figures(
        "recent_drillfield",
        recent_preds,
        recent_table,
        fig_dir,
        vmin=args.vmin,
        vmax=args.vmax,
        cmap=args.cmap,
        x_min=args.x_min,
        x_max=args.x_max,
    )

    print("\nMaking OCT array_4 vs recent stacked difference figures...")
    plot_oct_vs_recent_stacked(
        oct_preds,
        oct_table,
        recent_preds,
        recent_table,
        fig_dir,
        vmin=args.vmin,
        vmax=args.vmax,
        cmap=args.cmap,
        x_min=args.x_min,
        x_max=args.x_max,
    )

    metadata = {
        "run_dir": str(run_dir),
        "train_script": str(args.train_script),
        "config_path": str(config_path),
        "best_model_path": str(best_model_path),
        "oct_npz": str(args.oct_npz),
        "recent_npz": str(args.recent_npz),
        "lisousi_key": args.lisousi_key,
        "out_dir": str(out_dir),
        "device": str(device),
        "expected_time": expected_time,
        "oct_predictions_shape": list(oct_preds.shape),
        "recent_predictions_shape": list(recent_preds.shape),
        "oct_table_csv": str(oct_table_csv),
        "recent_table_csv": str(recent_table_csv),
        "oct_npz_out": str(oct_npz_out),
        "recent_npz_out": str(recent_npz_out),
        "combined_npz_out": str(combined_npz_out),
        "vmin": args.vmin,
        "vmax": args.vmax,
        "cmap": args.cmap,
        "x_min": args.x_min,
        "x_max": args.x_max,
    }

    write_json(out_dir / "ai24_oct18_recent_prediction_metadata.json", metadata)

    print("\n" + "=" * 100)
    print("DONE")
    print("=" * 100)
    print("Output folder:", out_dir)
    print("Figures:", fig_dir)
    print("NPZ:", npz_dir)
    print("CSV:", csv_dir)


if __name__ == "__main__":
    main()
