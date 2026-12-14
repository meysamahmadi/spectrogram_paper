#!/usr/bin/env python3

# ============================================================
# SELECTED DRILLFIELD Li/Sousi PREDICTIONS
#
# ONLY LAST THREE MODELS:
#
#   ai_21 : Vantassel 2022
#           w/ preprocessing and augmentation
#
#   ai_20 : Vantassel 2025
#           w/ preprocessing and augmentation
#
#   ai_19 : Proposed
#           w/ preprocessing and augmentation
#
# Exact records selected from waterfall comparison:
#
# Clean:
#   5, 12, 20, 21, 28
#
# Walking:
#   3, 4, 6, 7, 8
#
# Dragging box parallel:
#   13, 17, 18, 19, 25
#
# Hammer noise:
#   30, 32, 33, 34, 35
#
# For each group:
#
#   columns:
#       Shot 1
#       Shot 2
#       Shot 3
#       Shot 4
#       Shot 5
#       Stacked
#
#   rows:
#       ai_21
#       ai_20
#       ai_19
#
# The stacked waveform is calculated ONLY from the five
# selected Li/Sousi-corrected individual records.
#
# Output prediction shape per group:
#   (3 models, 6 records, 20, 50)
#
# Combined output shape:
#   (3 models, 4 groups, 6 records, 20, 50)
# ============================================================


from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

import torch


# ============================================================
# IMPORT EXISTING MODEL DEFINITIONS + PREPROCESSING
# ============================================================

import run_all6_drillfield_noisy_lisousi_group_predictions as base


# ============================================================
# ONLY LAST THREE MODELS
# ============================================================

MODEL_ORDER = [
    "ai_21",
    "ai_20",
    "ai_19",
]


MODEL_TITLES = {

    "ai_21": (
        "Vantassel 2022\n"
        "w/ preprocessing\n"
        "and augmentation"
    ),

    "ai_20": (
        "Vantassel 2025\n"
        "w/ preprocessing\n"
        "and augmentation"
    ),

    "ai_19": (
        "Proposed\n"
        "w/ preprocessing\n"
        "and augmentation"
    ),
}


# ============================================================
# EXACT SELECTED FILES
# ============================================================

SELECTED_GROUPS = {

    "Clean data": [
        5,
        12,
        20,
        21,
        28,
    ],

    "Walking": [
        3,
        4,
        6,
        7,
        8,
    ],

    "Dragging box parallel": [
        13,
        17,
        18,
        19,
        25,
    ],

    "Hammer noise": [
        30,
        32,
        33,
        34,
        35,
    ],
}


GROUP_ORDER = [
    "Clean data",
    "Walking",
    "Dragging box parallel",
    "Hammer noise",
]


GROUP_SAFE_NAMES = {

    "Clean data":
        "clean",

    "Walking":
        "walking",

    "Dragging box parallel":
        "dragging_box_parallel",

    "Hammer noise":
        "hammer_noise",
}


# ============================================================
# PLOT SETTINGS
# ============================================================

DISTANCE_MIN = base.DISTANCE_MIN
DISTANCE_MAX = base.DISTANCE_MAX

DEPTH_MIN = base.DEPTH_MIN
DEPTH_MAX = base.DEPTH_MAX

IMAGE_EXTENT = [
    DISTANCE_MIN,
    DISTANCE_MAX,
    DEPTH_MAX,
    DEPTH_MIN,
]


# ============================================================
# EXTRACT FILE NUMBER FROM SOURCE LABEL
# ============================================================

def extract_file_number(
    source: str,
):
    """
    Examples:

        5.dat
        05.dat
        /path/to/5.dat
        file_5.dat
        5
    """

    s = str(source).strip()


    matches = re.findall(
        r"(?<!\d)(\d+)\.dat\b",
        s,
        flags=re.IGNORECASE,
    )


    if len(matches) == 1:

        return int(
            matches[0]
        )


    if s.isdigit():

        return int(s)


    return None


# ============================================================
# BUILD LOOKUP OF INDIVIDUAL / BEFORE-STACKING RECORDS
# ============================================================

def build_before_stacking_lookup(
    waveforms: np.ndarray,
    arrays: Dict[str, np.ndarray],
) -> Dict[int, Tuple[int, np.ndarray]]:

    lookup = {}


    for i in range(
        waveforms.shape[0]
    ):

        status = str(
            arrays[
                "stacking_status"
            ][i]
        ).strip().lower()


        if status != "before_stacking":
            continue


        source = str(
            arrays[
                "source_file_ids"
            ][i]
        )


        file_number = (
            extract_file_number(
                source
            )
        )


        if file_number is None:
            continue


        if file_number in lookup:

            raise RuntimeError(
                f"Duplicate before_stacking record "
                f"for {file_number}.dat.\n"
                f"Existing index: "
                f"{lookup[file_number][0]}\n"
                f"New index: {i}"
            )


        lookup[
            file_number
        ] = (
            i,
            waveforms[i].astype(
                np.float32
            ),
        )


    return lookup


# ============================================================
# GET FIVE SELECTED RECORDS
# ============================================================

def get_selected_group_waveforms(
    group_name: str,
    selected_files: List[int],
    lookup: Dict[
        int,
        Tuple[int, np.ndarray]
    ],
):

    waveforms = []
    indices = []
    missing = []


    for file_number in selected_files:

        if file_number not in lookup:

            missing.append(
                file_number
            )

            continue


        sample_index, waveform = (
            lookup[
                file_number
            ]
        )


        waveforms.append(
            waveform
        )


        indices.append(
            sample_index
        )


    if missing:

        raise RuntimeError(
            f"\nMissing selected files for "
            f"{group_name}:\n"
            f"{missing}\n\n"
            f"These were not found as "
            f"before_stacking records."
        )


    waveforms = np.stack(
        waveforms,
        axis=0,
    ).astype(
        np.float32
    )


    expected_shape = (
        5,
        base.EXPECTED_RECEIVERS,
        base.EXPECTED_TIME,
    )


    if waveforms.shape != expected_shape:

        raise ValueError(
            f"{group_name}: expected "
            f"{expected_shape}, "
            f"got {waveforms.shape}"
        )


    return (
        waveforms,
        np.asarray(
            indices,
            dtype=int,
        ),
    )


# ============================================================
# STACK THE FIVE SELECTED WAVEFORMS
# ============================================================

def make_selected_stack(
    waveforms_5: np.ndarray,
) -> np.ndarray:

    if waveforms_5.shape[0] != 5:

        raise ValueError(
            f"Expected five waveforms, "
            f"got {waveforms_5.shape}"
        )


    stacked = np.mean(
        waveforms_5,
        axis=0,
    )


    return stacked.astype(
        np.float32
    )


# ============================================================
# PLOT PREDICTION GRID
#
# ROWS:
#   ai_21
#   ai_20
#   ai_19
#
# COLUMNS:
#   Shot 1 ... Shot 5 ... Stacked
# ============================================================

def plot_prediction_grid(
    predictions: np.ndarray,
    column_labels: List[str],
    out_png: Path,
    title: str,
    vmin: float,
    vmax: float,
):

    predictions = np.asarray(
        predictions,
        dtype=np.float32,
    )


    # Expected:
    # (3, 6, 20, 50)

    if predictions.ndim != 4:

        raise ValueError(
            f"Expected prediction shape "
            f"(model,column,20,50), "
            f"got {predictions.shape}"
        )


    n_models = predictions.shape[0]
    n_cols = predictions.shape[1]


    if n_models != len(
        MODEL_ORDER
    ):

        raise ValueError(
            f"Expected {len(MODEL_ORDER)} "
            f"models, got {n_models}"
        )


    if n_cols != len(
        column_labels
    ):

        raise ValueError(
            f"Prediction columns = {n_cols}, "
            f"labels = {len(column_labels)}"
        )


    # ========================================================
    # FIGURE
    # ========================================================

    fig, axes = plt.subplots(
        nrows=n_models,
        ncols=n_cols,

        figsize=(
            18.0,
            5.4,
        ),

        sharex=True,
        sharey=True,

        squeeze=False,
    )


    last_im = None


    # ========================================================
    # PANELS
    # ========================================================

    for r, model_id in enumerate(
        MODEL_ORDER
    ):

        for c in range(
            n_cols
        ):

            ax = axes[
                r,
                c,
            ]


            last_im = ax.imshow(

                predictions[
                    r,
                    c,
                ],

                extent=IMAGE_EXTENT,

                origin="upper",

                aspect="equal",

                cmap=base.vs_cmap,

                vmin=vmin,
                vmax=vmax,

                interpolation="nearest",
            )


            # =================================================
            # COLUMN LABELS
            # =================================================

            if r == 0:

                ax.set_title(
                    column_labels[c],
                    fontsize=12,
                    pad=5,
                )


            # =================================================
            # ROW LABELS
            # =================================================

            if c == 0:

                ax.text(
                    -0.34,
                    0.5,

                    MODEL_TITLES[
                        model_id
                    ],

                    transform=ax.transAxes,

                    ha="right",
                    va="center",

                    fontsize=10.5,
                    linespacing=0.95,
                )


                ax.set_ylabel(
                    "Depth (m)",
                    fontsize=10.5,
                )


            # =================================================
            # X LABEL
            # =================================================

            if r == n_models - 1:

                ax.set_xlabel(
                    "Distance (m)",
                    fontsize=10.5,
                )


            # =================================================
            # AXES
            # =================================================

            ax.set_xlim(
                DISTANCE_MIN,
                DISTANCE_MAX,
            )

            ax.set_ylim(
                DEPTH_MAX,
                DEPTH_MIN,
            )


            ax.set_xticks(
                [
                    5,
                    30,
                    55,
                ]
            )


            ax.set_yticks(
                [
                    0,
                    10,
                    20,
                ]
            )


            ax.tick_params(
                labelsize=8.5,
                length=2.5,
                width=0.7,
            )


            for spine in (
                ax.spines.values()
            ):

                spine.set_linewidth(
                    0.7
                )


    # ========================================================
    # MAIN TITLE
    # ========================================================

    fig.suptitle(
        title,
        fontsize=16,
        y=0.985,
    )


    # ========================================================
    # SPACING
    # ========================================================

    fig.subplots_adjust(
        left=0.145,
        right=0.885,
        top=0.88,
        bottom=0.13,

        wspace=0.055,
        hspace=0.10,
    )


    # ========================================================
    # COLORBAR
    # ========================================================

    fig.canvas.draw()


    top_y = (
        axes[0, -1]
        .get_position()
        .y1
    )

    bottom_y = (
        axes[-1, -1]
        .get_position()
        .y0
    )


    cax = fig.add_axes(
        [
            0.905,
            bottom_y,
            0.014,
            top_y - bottom_y,
        ]
    )


    cbar = fig.colorbar(
        last_im,
        cax=cax,

        ticks=[
            vmin,
            250,
            500,
            750,
            vmax,
        ],
    )


    cbar.set_label(
        "Shear Wave Velocity\n(m/s)",
        fontsize=11,
    )


    cbar.ax.invert_yaxis()


    cbar.ax.tick_params(
        labelsize=9,
        length=2.5,
    )


    # ========================================================
    # SAVE
    # ========================================================

    out_png.parent.mkdir(
        parents=True,
        exist_ok=True,
    )


    fig.savefig(
        out_png,
        dpi=300,
        bbox_inches="tight",
    )


    fig.savefig(
        out_png.with_suffix(
            ".pdf"
        ),
        dpi=300,
        bbox_inches="tight",
    )


    plt.close(
        fig
    )


# ============================================================
# ARGUMENTS
# ============================================================

def parse_args():

    p = argparse.ArgumentParser(
        description=(
            "Run ai_21, ai_20, and ai_19 "
            "on selected drillfield "
            "Li/Sousi waveforms."
        )
    )


    p.add_argument(
        "--input_npz",
        type=Path,
        required=True,
    )


    p.add_argument(
        "--lisousi_key",
        type=str,
        default="lisousi_waveforms_full",
    )


    p.add_argument(
        "--out_dir",
        type=Path,
        required=True,
    )


    # ========================================================
    # ONLY THREE CHECKPOINTS
    # ========================================================

    p.add_argument(
        "--checkpoint_ai21",
        type=Path,
        default=(
            base.DEFAULT_CHECKPOINTS[
                "ai_21"
            ]
        ),
    )


    p.add_argument(
        "--checkpoint_ai20",
        type=Path,
        default=(
            base.DEFAULT_CHECKPOINTS[
                "ai_20"
            ]
        ),
    )


    p.add_argument(
        "--checkpoint_ai19",
        type=Path,
        default=(
            base.DEFAULT_CHECKPOINTS[
                "ai_19"
            ]
        ),
    )


    p.add_argument(
        "--batch_size",
        type=int,
        default=32,
    )


    p.add_argument(
        "--seed",
        type=int,
        default=7,
    )


    p.add_argument(
        "--vmin",
        type=float,
        default=0.0,
    )


    p.add_argument(
        "--vmax",
        type=float,
        default=1000.0,
    )


    p.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=[
            "auto",
            "cuda",
            "cpu",
        ],
    )


    return p.parse_args()


# ============================================================
# MAIN
# ============================================================

def main():

    args = parse_args()


    base.set_seed(
        args.seed
    )


    # ========================================================
    # DEVICE
    # ========================================================

    if args.device == "auto":

        device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

    else:

        device = torch.device(
            args.device
        )


    # ========================================================
    # OUTPUT DIRECTORIES
    # ========================================================

    out_root = base.mkdir(
        args.out_dir
    )


    figure_dir = base.mkdir(
        out_root
        / "group_figures"
    )


    group_npz_dir = base.mkdir(
        out_root
        / "group_npz"
    )


    # ========================================================
    # LOG
    # ========================================================

    print("=" * 70)

    print(
        "SELECTED FIVE DRILLFIELD "
        "Li/Sousi PREDICTIONS"
    )

    print(
        "ONLY LAST THREE MODELS"
    )

    print("=" * 70)


    print(
        "Models:",
        MODEL_ORDER,
    )


    print(
        "Input:",
        args.input_npz,
    )


    print(
        "Li/Sousi key:",
        args.lisousi_key,
    )


    print(
        "Output:",
        out_root,
    )


    print(
        "Device:",
        device,
    )


    print()


    # ========================================================
    # SELECTED RECORDS
    # ========================================================

    print(
        "Selected records:"
    )


    for group_name in GROUP_ORDER:

        print(
            f"{group_name}: "
            + ", ".join(
                f"{x}.dat"
                for x
                in SELECTED_GROUPS[
                    group_name
                ]
            )
        )


    # ========================================================
    # LOAD Li/Sousi DATA
    # ========================================================

    (
        all_waveforms,
        used_key,
        arrays,
        data_meta,

    ) = (
        base.load_grouped_lisousi_dataset(

            args.input_npz,

            key=args.lisousi_key,
        )
    )


    print(
        "\nLoaded waveform shape:",
        all_waveforms.shape,
    )


    print(
        "Used key:",
        used_key,
    )


    # ========================================================
    # LOOKUP INDIVIDUAL FILES
    # ========================================================

    lookup = (
        build_before_stacking_lookup(
            all_waveforms,
            arrays,
        )
    )


    print(
        "\nBefore-stacking files found:"
    )


    print(
        sorted(
            lookup.keys()
        )
    )


    # ========================================================
    # VERIFY FILES
    # ========================================================

    required_files = sorted(
        set(
            file_number

            for group_name
            in GROUP_ORDER

            for file_number
            in SELECTED_GROUPS[
                group_name
            ]
        )
    )


    missing = [
        file_number

        for file_number
        in required_files

        if file_number
        not in lookup
    ]


    if missing:

        raise RuntimeError(
            "\nMissing selected files:\n"
            f"{missing}"
        )


    print(
        "\nAll selected records found."
    )


    # ========================================================
    # BUILD 5 SHOTS + STACK
    # ========================================================

    group_waveforms = {}

    group_original_indices = {}

    group_column_labels = {}


    for group_name in GROUP_ORDER:

        selected_files = (
            SELECTED_GROUPS[
                group_name
            ]
        )


        (
            waveforms_5,
            indices_5,

        ) = (
            get_selected_group_waveforms(

                group_name,

                selected_files,

                lookup,
            )
        )


        # ====================================================
        # STACK SELECTED FIVE
        # ====================================================

        stacked = (
            make_selected_stack(
                waveforms_5
            )
        )


        # ====================================================
        # 5 INDIVIDUAL + STACKED
        # ====================================================

        waveforms_6 = np.concatenate(
            [
                waveforms_5,

                stacked[
                    None,
                    :,
                    :,
                ],
            ],

            axis=0,
        ).astype(
            np.float32
        )


        group_waveforms[
            group_name
        ] = waveforms_6


        group_original_indices[
            group_name
        ] = indices_5


        # ====================================================
        # SHOT NAMES
        # ====================================================

        group_column_labels[
            group_name
        ] = [
            "Shot 1",
            "Shot 2",
            "Shot 3",
            "Shot 4",
            "Shot 5",
            "Stacked",
        ]


        print()
        print(
            group_name
        )


        print(
            "Files:",
            selected_files,
        )


        print(
            "NPZ indices:",
            indices_5.tolist(),
        )


        print(
            "Waveforms:",
            waveforms_6.shape,
        )


    # ========================================================
    # CHECKPOINTS
    # ========================================================

    checkpoints = {

        "ai_21":
            args.checkpoint_ai21,

        "ai_20":
            args.checkpoint_ai20,

        "ai_19":
            args.checkpoint_ai19,
    }


    # ========================================================
    # LOAD ONLY THREE MODELS
    # ========================================================

    print(
        "\nLoading models..."
    )


    models = {}


    for model_id in MODEL_ORDER:

        print(
            model_id,
            checkpoints[
                model_id
            ],
        )


        models[
            model_id
        ] = base.load_model(

            model_id,

            checkpoints[
                model_id
            ],

            device,
        )


    # ========================================================
    # PREDICT EACH GROUP
    # ========================================================

    group_predictions = {}


    for group_name in GROUP_ORDER:

        print()
        print("=" * 70)

        print(
            f"PREDICTING: {group_name}"
        )

        print("=" * 70)


        waveforms_6 = (
            group_waveforms[
                group_name
            ]
        )


        preds_by_model = []


        # ====================================================
        # ONLY THREE MODELS
        # ====================================================

        for model_id in MODEL_ORDER:

            print(
                f"Running {model_id}..."
            )


            preds = (
                base.predict_waveforms(

                    model_id,

                    models[
                        model_id
                    ],

                    waveforms_6,

                    device,

                    batch_size=(
                        args.batch_size
                    ),
                )
            )


            print(
                "Prediction shape:",
                preds.shape,
            )


            preds_by_model.append(
                preds
            )


        # ====================================================
        # SHAPE:
        #
        # (3, 6, 20, 50)
        # ====================================================

        predictions = np.stack(
            preds_by_model,
            axis=0,
        ).astype(
            np.float32
        )


        group_predictions[
            group_name
        ] = predictions


        print(
            "Group output:",
            predictions.shape,
        )


        # ====================================================
        # SAVE GROUP NPZ
        # ====================================================

        safe_group = (
            GROUP_SAFE_NAMES[
                group_name
            ]
        )


        group_npz = (

            group_npz_dir

            / (
                f"{safe_group}_"
                f"last3_selected5_"
                f"plus_stacked_predictions.npz"
            )
        )


        np.savez_compressed(

            group_npz,

            predictions=(
                predictions
            ),

            model_ids=np.asarray(
                MODEL_ORDER
            ),

            model_titles=np.asarray(
                [
                    MODEL_TITLES[m]

                    for m
                    in MODEL_ORDER
                ]
            ),

            source_waveforms=(
                group_waveforms[
                    group_name
                ]
            ),

            selected_file_numbers=(
                np.asarray(

                    SELECTED_GROUPS[
                        group_name
                    ],

                    dtype=int,
                )
            ),

            original_npz_indices=(
                group_original_indices[
                    group_name
                ]
            ),

            column_labels=np.asarray(
                group_column_labels[
                    group_name
                ]
            ),

            group_name=np.asarray(
                [group_name]
            ),

            source_key=np.asarray(
                [used_key]
            ),
        )


        print(
            "Saved NPZ:",
            group_npz,
        )


        # ====================================================
        # PLOT 3 x 6
        # ====================================================

        out_png = (

            figure_dir

            / (
                f"{safe_group}_"
                f"last3_selected5_"
                f"plus_stacked_predictions.png"
            )
        )


        title = (
            f"{group_name}: "
            f"individual shots vs stacked waveform"
        )


        plot_prediction_grid(

            predictions,

            group_column_labels[
                group_name
            ],

            out_png,

            title=title,

            vmin=args.vmin,

            vmax=args.vmax,
        )


        print(
            "Saved figure:",
            out_png,
        )


    # ========================================================
    # COMBINED OUTPUT
    #
    # predictions:
    #
    # (3 models,
    #  4 groups,
    #  6 shot/stack,
    #  20 depth,
    #  50 distance)
    #
    # = (3, 4, 6, 20, 50)
    # ========================================================

    combined_predictions = (
        np.stack(
            [
                group_predictions[g]

                for g
                in GROUP_ORDER
            ],

            axis=1,
        )
        .astype(
            np.float32
        )
    )


    combined_waveforms = (
        np.stack(
            [
                group_waveforms[g]

                for g
                in GROUP_ORDER
            ],

            axis=0,
        )
        .astype(
            np.float32
        )
    )


    selected_file_matrix = (
        np.asarray(
            [
                SELECTED_GROUPS[g]

                for g
                in GROUP_ORDER
            ],

            dtype=int,
        )
    )


    combined_npz = (

        out_root

        / (
            "last3_selected5_plus_stacked_"
            "lisousi_predictions.npz"
        )
    )


    np.savez_compressed(

        combined_npz,

        predictions=(
            combined_predictions
        ),

        model_ids=np.asarray(
            MODEL_ORDER
        ),

        model_titles=np.asarray(
            [
                MODEL_TITLES[m]

                for m
                in MODEL_ORDER
            ]
        ),

        group_names=np.asarray(
            GROUP_ORDER
        ),

        selected_file_numbers=(
            selected_file_matrix
        ),

        source_waveforms=(
            combined_waveforms
        ),

        source_key=np.asarray(
            [used_key]
        ),
    )


    print()
    print("=" * 70)

    print(
        "COMBINED OUTPUT"
    )

    print("=" * 70)


    print(
        "Prediction shape:",
        combined_predictions.shape,
    )


    print(
        "Waveform shape:",
        combined_waveforms.shape,
    )


    print(
        "Saved:",
        combined_npz,
    )


    # ========================================================
    # CSV
    # ========================================================

    csv_path = (

        out_root

        / (
            "last3_selected5_plus_"
            "stacked_sample_table.csv"
        )
    )


    with open(
        csv_path,
        "w",
        newline="",
    ) as f:

        writer = csv.writer(
            f
        )


        writer.writerow(
            [
                "group",
                "shot",
                "file_number",
                "type",
            ]
        )


        for group_name in GROUP_ORDER:

            selected = (
                SELECTED_GROUPS[
                    group_name
                ]
            )


            for i, file_number in enumerate(
                selected,
                start=1,
            ):

                writer.writerow(
                    [
                        group_name,
                        f"Shot {i}",
                        file_number,
                        "individual",
                    ]
                )


            writer.writerow(
                [
                    group_name,
                    "Stacked",
                    "",
                    "stacked_selected_five",
                ]
            )


    print(
        "Saved:",
        csv_path,
    )


    # ========================================================
    # METADATA
    # ========================================================

    metadata = {

        "task":
            "last3_selected_five_plus_stack_predictions",

        "models":
            MODEL_ORDER,

        "groups":
            SELECTED_GROUPS,

        "input_npz":
            str(
                args.input_npz
            ),

        "lisousi_key":
            used_key,

        "stacking":
            (
                "arithmetic mean of five selected "
                "Li/Sousi-corrected waveforms"
            ),

        "prediction_shape":
            list(
                combined_predictions.shape
            ),

        "source_waveform_shape":
            list(
                combined_waveforms.shape
            ),
    }


    json_path = (

        out_root

        / (
            "last3_selected5_plus_"
            "stacked_metadata.json"
        )
    )


    with open(
        json_path,
        "w",
    ) as f:

        json.dump(
            metadata,
            f,
            indent=2,
        )


    print(
        "Saved:",
        json_path,
    )


    print()
    print("=" * 70)

    print(
        "LAST THREE MODEL "
        "PREDICTIONS COMPLETE"
    )

    print("=" * 70)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()