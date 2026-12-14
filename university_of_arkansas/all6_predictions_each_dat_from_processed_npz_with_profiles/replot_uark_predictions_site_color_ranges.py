#!/usr/bin/env python3
"""
Replot University of Arkansas all-six-model prediction results using site-specific Vs color ranges.

This script DOES NOT rerun the AI models. It only reads the saved prediction NPZ files from:
  /projects/genfwiml/meysam/university_of_arkansas/all6_predictions_each_dat_from_processed_npz_with_profiles

Expected site NPZ files:
  cerec/cerec_all6_predictions_all_dat_files.npz
  gregg/gregg_all6_predictions_all_dat_files.npz
  osceola/osceola_all6_predictions_all_dat_files.npz

For every saved DAT-derived sample, it creates a new 3x2 figure. Each model panel contains:
  left  = 2D predicted Vs image
  right = Vs-depth profile computed as mean ± 1 std across distance
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


# ============================================================
# Defaults
# ============================================================

INPUT_ROOT_DEFAULT = Path(
    "/projects/genfwiml/meysam/university_of_arkansas/all6_predictions_each_dat_from_processed_npz_with_profiles"
)

OUTPUT_ROOT_DEFAULT = Path(
    "/projects/genfwiml/meysam/university_of_arkansas/all6_predictions_each_dat_from_processed_npz_with_profiles_site_ranges"
)

SITE_NAMES = ["cerec", "gregg", "osceola"]
SITE_DISPLAY_NAMES = {
    "cerec": "CEREC",
    "gregg": "Gregg",
    "osceola": "Osceola",
}

# User-requested site-specific color ranges.
SITE_COLOR_RANGES = {
    "gregg": (80.0, 600.0),
    "cerec": (100.0, 800.0),
    "osceola": (100.0, 150.0),
}

DEPTH_MIN = 0.0
DEPTH_MAX = 20.0
DISTANCE_MIN = 0.0
DISTANCE_MAX = 50.0

# Same reference-like colormap used in the previous plotting code.
vs_cmap = LinearSegmentedColormap.from_list(
    "vs_reference_like",
    [
        (0.00, "#fff1e8"),
        (0.25, "#d6bd68"),
        (0.50, "#4e9a43"),
        (0.75, "#1f6f7a"),
        (1.00, "#05004d"),
    ],
    N=256,
)

COL_TITLES = [
    "w/o preprocessing\nand augmentation",
    "w/ preprocessing\nand augmentation",
]

MODEL_NAME_MAP = {
    "ai_14": "Vantassel 2022",
    "ai_1": "Vantassel 2025",
    "ai_16": "Proposed model",
    "ai_21": "Vantassel 2022",
    "ai_20": "Vantassel 2025",
    "ai_19": "Proposed model",
    "ai_3": "Vantassel 2025",
    "ai_9": "Proposed model",
}

PLOT_LAYOUT_AI20_AI19 = [
    ["ai_14", "ai_21"],
    ["ai_1", "ai_20"],
    ["ai_16", "ai_19"],
]

PLOT_LAYOUT_AI3_AI9 = [
    ["ai_14", "ai_21"],
    ["ai_1", "ai_3"],
    ["ai_16", "ai_9"],
]


# ============================================================
# Small helpers
# ============================================================

def mkdir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def safe_name(text: Any) -> str:
    s = str(text).strip()
    s = s.replace("\\", "/").split("/")[-1]
    s = s.replace(".dat", "_dat")
    out = []
    for ch in s:
        if ch.isalnum() or ch in {"_", "-"}:
            out.append(ch)
        elif ch in {".", " ", ":", "|"}:
            out.append("_")
        else:
            out.append("_")
    cleaned = "".join(out).strip("_")
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned or "sample"


def npz_str_list(data: Dict[str, np.ndarray], key: str, n: int, default_prefix: str) -> List[str]:
    if key not in data:
        return [f"{default_prefix}_{i:04d}" for i in range(n)]
    arr = np.asarray(data[key]).ravel()
    vals = [str(x) for x in arr.tolist()]
    if len(vals) < n:
        vals += [f"{default_prefix}_{i:04d}" for i in range(len(vals), n)]
    return vals[:n]


def write_json(path: Path, data: Dict[str, Any]) -> None:
    def convert(obj: Any) -> Any:
        if isinstance(obj, Path):
            return str(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, dict):
            return {str(k): convert(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [convert(v) for v in obj]
        return obj

    path.write_text(json.dumps(convert(data), indent=2))


def choose_plot_layout(model_ids: Sequence[str]) -> List[List[str]]:
    model_set = set(str(m) for m in model_ids)

    if all(m in model_set for m in ["ai_14", "ai_21", "ai_1", "ai_20", "ai_16", "ai_19"]):
        return PLOT_LAYOUT_AI20_AI19

    if all(m in model_set for m in ["ai_14", "ai_21", "ai_1", "ai_3", "ai_16", "ai_9"]):
        return PLOT_LAYOUT_AI3_AI9

    # Generic fallback: first 6 models in the order saved in the NPZ.
    if len(model_ids) < 6:
        raise ValueError(f"Need at least 6 model ids for a 3x2 layout. Got: {model_ids}")
    mids = [str(m) for m in model_ids[:6]]
    return [[mids[0], mids[3]], [mids[1], mids[4]], [mids[2], mids[5]]]


# ============================================================
# Plotting helpers
# ============================================================

def compute_mean_std_vs_profile(pred_vs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pred_vs = np.asarray(pred_vs, dtype=float)
    if pred_vs.ndim != 2:
        raise ValueError(f"Prediction must be 2D (depth, distance). Got shape {pred_vs.shape}")

    n_depth = pred_vs.shape[0]
    depth_edges = np.linspace(DEPTH_MIN, DEPTH_MAX, n_depth + 1)
    depth_centers = 0.5 * (depth_edges[:-1] + depth_edges[1:])

    mean_vs = np.nanmean(pred_vs, axis=1)
    std_vs = np.nanstd(pred_vs, axis=1)
    return depth_centers, mean_vs, std_vs


def plot_one_sample_six_predictions(
    *,
    preds_by_model: Dict[str, np.ndarray],
    model_ids: Sequence[str],
    site_name: str,
    site_title: str,
    sample_title: str,
    out_png: Path,
    vmin: float,
    vmax: float,
    dpi: int,
    save_pdf: bool,
) -> None:
    layout = choose_plot_layout(model_ids)

    fig = plt.figure(figsize=(16.0, 9.2), constrained_layout=False)
    gs = fig.add_gridspec(
        nrows=3,
        ncols=4,
        width_ratios=[4.8, 1.55, 4.8, 1.55],
        left=0.06,
        right=0.885,
        top=0.90,
        bottom=0.09,
        wspace=0.12,
        hspace=0.22,
    )

    im = None
    legend_handles = None
    legend_labels = None

    for r in range(3):
        for c in range(2):
            model_id = layout[r][c]
            if model_id not in preds_by_model:
                raise KeyError(f"Model {model_id} not found in predictions. Available: {list(preds_by_model)}")

            pred = np.asarray(preds_by_model[model_id], dtype=float)

            map_ax = fig.add_subplot(gs[r, 2 * c])
            prof_ax = fig.add_subplot(gs[r, 2 * c + 1], sharey=map_ax)

            im = map_ax.imshow(
                pred,
                extent=[DISTANCE_MIN, DISTANCE_MAX, DEPTH_MAX, DEPTH_MIN],
                origin="upper",
                aspect="auto",
                cmap=vs_cmap,
                vmin=vmin,
                vmax=vmax,
                interpolation="nearest",
            )

            map_ax.set_xlim(DISTANCE_MIN, DISTANCE_MAX)
            map_ax.set_ylim(DEPTH_MAX, DEPTH_MIN)
            map_ax.set_xticks([0, 25, 50])
            map_ax.set_yticks([0, 10, 20])
            map_ax.tick_params(labelsize=10, length=4, width=1.0)

            title = f"{MODEL_NAME_MAP.get(model_id, model_id)} ({model_id})"
            if r == 0:
                title = f"{COL_TITLES[c]}\n{title}"
            map_ax.set_title(title, fontsize=12, pad=8, linespacing=0.95)

            if c == 0:
                map_ax.set_ylabel("Depth (m)", fontsize=12)
            else:
                map_ax.tick_params(labelleft=False)

            if r == 2:
                map_ax.set_xlabel("Distance (m)", fontsize=12)
            else:
                map_ax.tick_params(labelbottom=False)

            for spine in map_ax.spines.values():
                spine.set_linewidth(1.0)

            depth_centers, mean_vs, std_vs = compute_mean_std_vs_profile(pred)
            lower = np.clip(mean_vs - std_vs, vmin, vmax)
            upper = np.clip(mean_vs + std_vs, vmin, vmax)

            prof_ax.fill_betweenx(
                depth_centers,
                lower,
                upper,
                color="red",
                alpha=0.18,
                linewidth=0.0,
            )
            mean_line = prof_ax.step(
                mean_vs,
                depth_centers,
                where="mid",
                color="red",
                linewidth=1.8,
            )[0]

            if legend_handles is None:
                legend_handles = [mean_line, plt.Rectangle((0, 0), 1, 1, color="red", alpha=0.18)]
                legend_labels = ["ML mean profile", "±1 std across distance"]

            prof_ax.set_xlim(vmin, vmax)
            prof_ax.set_xticks([vmin, (vmin + vmax) / 2.0, vmax])
            prof_ax.set_ylim(DEPTH_MAX, DEPTH_MIN)
            prof_ax.tick_params(labelsize=9, length=4, width=1.0)
            prof_ax.tick_params(labelleft=False)
            prof_ax.grid(True, axis="both", alpha=0.28, linewidth=0.6)
            prof_ax.set_title("Vs-depth", fontsize=10, pad=6)

            if r == 2:
                prof_ax.set_xlabel("Vs (m/s)", fontsize=11)
            else:
                prof_ax.tick_params(labelbottom=False)

            for spine in prof_ax.spines.values():
                spine.set_linewidth(1.0)

    fig.suptitle(
        f"{site_title} — {sample_title} — color range {vmin:g}–{vmax:g} m/s",
        fontsize=16,
        y=0.975,
    )

    if legend_handles is not None and legend_labels is not None:
        fig.legend(
            handles=legend_handles,
            labels=legend_labels,
            loc="upper right",
            bbox_to_anchor=(0.885, 0.965),
            frameon=True,
            fontsize=10,
        )

    cax = fig.add_axes([0.905, 0.20, 0.018, 0.58])
    cbar = fig.colorbar(im, cax=cax, ticks=[vmin, (vmin + vmax) / 2.0, vmax])
    cbar.set_label("Shear Wave Velocity\n(m/s)", fontsize=12)
    cbar.ax.invert_yaxis()
    cbar.ax.tick_params(labelsize=10)

    fig.savefig(out_png, dpi=dpi, bbox_inches="tight")
    if save_pdf:
        fig.savefig(out_png.with_suffix(".pdf"), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# Main replot function
# ============================================================

def load_site_prediction_npz(input_root: Path, site: str) -> Tuple[Dict[str, np.ndarray], Path]:
    site_npz = input_root / site / f"{site}_all6_predictions_all_dat_files.npz"
    if not site_npz.is_file():
        raise FileNotFoundError(f"Missing site prediction NPZ:\n{site_npz}")

    raw = np.load(site_npz, allow_pickle=True)
    data = {k: raw[k] for k in raw.files}

    required = ["predictions", "model_ids"]
    for key in required:
        if key not in data:
            raise KeyError(f"Required key {key!r} missing from {site_npz}. Available: {list(data)}")

    predictions = np.asarray(data["predictions"])
    if predictions.ndim != 4 or predictions.shape[-2:] != (20, 50):
        raise ValueError(
            f"Expected predictions shape (n_models,n_samples,20,50), got {predictions.shape} in {site_npz}"
        )

    return data, site_npz


def replot_site(
    *,
    site: str,
    input_root: Path,
    output_root: Path,
    max_samples: int,
    dpi: int,
    save_pdf: bool,
) -> Dict[str, Any]:
    data, site_npz = load_site_prediction_npz(input_root, site)

    predictions = np.asarray(data["predictions"], dtype=np.float32)
    model_ids = [str(x) for x in np.asarray(data["model_ids"]).ravel().tolist()]

    n_models, n_samples_total, _, _ = predictions.shape
    if len(model_ids) != n_models:
        raise ValueError(f"model_ids length {len(model_ids)} does not match predictions first axis {n_models}")

    n_use = n_samples_total if max_samples <= 0 else min(n_samples_total, int(max_samples))

    file_ids = npz_str_list(data, "file_ids", n_samples_total, "sample")[:n_use]
    trace_group_labels = npz_str_list(data, "trace_group_labels", n_samples_total, "trace_group")[:n_use]
    source_dat_files = npz_str_list(data, "source_dat_files", n_samples_total, "source_dat")[:n_use]

    vmin, vmax = SITE_COLOR_RANGES[site]

    site_out = mkdir(output_root / site)
    fig_dir = mkdir(site_out / "figures")

    rows: List[Dict[str, Any]] = []

    print("=" * 80, flush=True)
    print(f"Site: {site}", flush=True)
    print(f"Input NPZ: {site_npz}", flush=True)
    print(f"Predictions shape: {predictions.shape}", flush=True)
    print(f"Model IDs: {model_ids}", flush=True)
    print(f"Using samples: {n_use} / {n_samples_total}", flush=True)
    print(f"Color range: {vmin:g} to {vmax:g} m/s", flush=True)

    for si in range(n_use):
        file_id = file_ids[si]
        group_label = trace_group_labels[si]
        source_dat = source_dat_files[si]

        preds_by_model = {
            model_id: predictions[mi, si]
            for mi, model_id in enumerate(model_ids)
        }

        sample_name = safe_name(f"{si:04d}_{file_id}_{group_label}")
        sample_title = f"{file_id} | {group_label}"
        out_png = fig_dir / f"{site}_{sample_name}_all6_predictions_site_range.png"

        plot_one_sample_six_predictions(
            preds_by_model=preds_by_model,
            model_ids=model_ids,
            site_name=site,
            site_title=SITE_DISPLAY_NAMES.get(site, site),
            sample_title=sample_title,
            out_png=out_png,
            vmin=vmin,
            vmax=vmax,
            dpi=dpi,
            save_pdf=save_pdf,
        )

        rows.append({
            "site": site,
            "sample_index": si,
            "file_id": file_id,
            "trace_group_label": group_label,
            "source_dat_file": source_dat,
            "vmin": vmin,
            "vmax": vmax,
            "figure_png": str(out_png),
            "figure_pdf": str(out_png.with_suffix(".pdf")) if save_pdf else "",
        })

        print(f"{site}: saved {si + 1}/{n_use}: {out_png.name}", flush=True)

    index_csv = site_out / f"{site}_site_range_replot_index.csv"
    with open(index_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "site",
                "sample_index",
                "file_id",
                "trace_group_label",
                "source_dat_file",
                "vmin",
                "vmax",
                "figure_png",
                "figure_pdf",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    return {
        "site": site,
        "input_npz": site_npz,
        "output_dir": site_out,
        "figure_dir": fig_dir,
        "index_csv": index_csv,
        "n_samples_total": n_samples_total,
        "n_samples_replotted": n_use,
        "model_ids": model_ids,
        "vmin": vmin,
        "vmax": vmax,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replot saved UArk prediction NPZ files using site-specific Vs color ranges."
    )
    parser.add_argument("--input_root", type=Path, default=INPUT_ROOT_DEFAULT)
    parser.add_argument("--output_root", type=Path, default=OUTPUT_ROOT_DEFAULT)
    parser.add_argument("--sites", nargs="+", default=SITE_NAMES, choices=SITE_NAMES)
    parser.add_argument("--max_samples_per_site", type=int, default=0, help="0 means all samples.")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--save_pdf", action="store_true", help="Also save PDF copies of every figure.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    input_root = Path(args.input_root)
    output_root = mkdir(Path(args.output_root))

    if not input_root.is_dir():
        raise NotADirectoryError(f"Missing input root:\n{input_root}")

    print("Input root :", input_root, flush=True)
    print("Output root:", output_root, flush=True)
    print("Sites      :", args.sites, flush=True)
    print("Ranges     :", SITE_COLOR_RANGES, flush=True)

    summaries = []
    for site in args.sites:
        summaries.append(
            replot_site(
                site=site,
                input_root=input_root,
                output_root=output_root,
                max_samples=int(args.max_samples_per_site),
                dpi=int(args.dpi),
                save_pdf=bool(args.save_pdf),
            )
        )

    summary_json = output_root / "uark_site_range_replot_summary.json"
    write_json(summary_json, {"summaries": summaries, "site_color_ranges": SITE_COLOR_RANGES})

    summary_csv = output_root / "uark_site_range_replot_summary.csv"
    with open(summary_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "site",
                "input_npz",
                "output_dir",
                "figure_dir",
                "index_csv",
                "n_samples_total",
                "n_samples_replotted",
                "vmin",
                "vmax",
            ],
        )
        writer.writeheader()
        for s in summaries:
            writer.writerow({
                "site": s["site"],
                "input_npz": str(s["input_npz"]),
                "output_dir": str(s["output_dir"]),
                "figure_dir": str(s["figure_dir"]),
                "index_csv": str(s["index_csv"]),
                "n_samples_total": s["n_samples_total"],
                "n_samples_replotted": s["n_samples_replotted"],
                "vmin": s["vmin"],
                "vmax": s["vmax"],
            })

    print("=" * 80, flush=True)
    print("Done.", flush=True)
    print("Summary JSON:", summary_json, flush=True)
    print("Summary CSV :", summary_csv, flush=True)


if __name__ == "__main__":
    main()
