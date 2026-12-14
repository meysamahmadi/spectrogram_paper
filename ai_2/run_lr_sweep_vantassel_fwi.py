#!/usr/bin/env python3
import os
import sys
import json
import argparse
import subprocess
from pathlib import Path
from datetime import datetime


def lr_to_tag(lr: float) -> str:
    """
    Convert LR to a safe folder-name tag.
    Example:
        0.001 -> 1e-03
        0.0003 -> 3e-04
    """
    return f"{lr:.0e}" if lr in [1e-5, 1e-4, 1e-3] else f"{lr:.1e}".replace(".", "p")


def parse_lr_list(lr_list_str: str):
    return [float(x.strip()) for x in lr_list_str.split(",") if x.strip()]


def main():
    parser = argparse.ArgumentParser()

    # ------------------------------------------------------------
    # Main paths
    # ------------------------------------------------------------
    parser.add_argument(
        "--training_script",
        type=str,
        default="train_vantassel_fwi_spectrogram_s3_p001_10_r0p1.py",
        help="Path to the main training script.",
    )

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
        "--base_output_dir",
        type=str,
        default="/projects/genfwiml/fwi_training_runs/lr_sweep_spectrogram",
    )

    # ------------------------------------------------------------
    # Heavy LR sweep
    # ------------------------------------------------------------
    parser.add_argument(
        "--lr_list",
        type=str,
        default=(
            "1e-5,2e-5,3e-5,5e-5,"
            "1e-4,2e-4,3e-4,5e-4,7e-4,"
            "1e-3,2e-3,3e-3,5e-3"
        ),
        help="Comma-separated learning rates to test.",
    )

    parser.add_argument(
        "--array_id",
        type=int,
        default=None,
        help="Index of LR to run. If omitted, uses SLURM_ARRAY_TASK_ID.",
    )

    # ------------------------------------------------------------
    # Fixed training settings
    # ------------------------------------------------------------
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--optimizer_name", type=str, default="Adam", choices=["Adam", "AdamW"])
    parser.add_argument("--weight_decay", type=float, default=1e-6)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7)

    # Keep these as requested
    parser.add_argument("--lr_reduce_patience", type=int, default=5)
    parser.add_argument("--lr_reduce_factor", type=float, default=0.1)
    parser.add_argument("--early_stop_patience", type=int, default=10)

    # Spectrogram settings fixed from your current run
    parser.add_argument("--expected_time", type=int, default=500)
    parser.add_argument("--fs", type=float, default=1000.0)
    parser.add_argument("--nperseg", type=int, default=64)
    parser.add_argument("--noverlap", type=int, default=56)
    parser.add_argument("--nfft", type=int, default=128)

    parser.add_argument("--amp", action="store_true")

    args = parser.parse_args()

    lr_values = parse_lr_list(args.lr_list)

    if args.array_id is not None:
        array_id = args.array_id
    else:
        slurm_array_id = os.environ.get("SLURM_ARRAY_TASK_ID", None)
        if slurm_array_id is None:
            raise RuntimeError(
                "No --array_id provided and SLURM_ARRAY_TASK_ID is not set."
            )
        array_id = int(slurm_array_id)

    if array_id < 0 or array_id >= len(lr_values):
        raise ValueError(
            f"array_id={array_id} is outside LR list range 0 to {len(lr_values)-1}"
        )

    lr = lr_values[array_id]
    lr_tag = lr_to_tag(lr)

    job_id = os.environ.get("SLURM_JOB_ID", "nojob")
    array_job_id = os.environ.get("SLURM_ARRAY_JOB_ID", "noarray")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    run_name = (
        f"vantassel_fwi_spec_lr_sweep_"
        f"idx{array_id:02d}_lr{lr_tag}_"
        f"pat5_es10_{timestamp}_job{array_job_id}_{job_id}"
    )

    output_dir = Path(args.base_output_dir) / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    print("============================================================")
    print("FWI SPECTROGRAM LR SWEEP RUN")
    print("============================================================")
    print(f"Array ID              : {array_id}")
    print(f"Selected LR           : {lr}")
    print(f"LR reduce patience    : {args.lr_reduce_patience}")
    print(f"LR reduce factor      : {args.lr_reduce_factor}")
    print(f"Early stop patience   : {args.early_stop_patience}")
    print(f"Optimizer             : {args.optimizer_name}")
    print(f"Batch size            : {args.batch_size}")
    print(f"Weight decay          : {args.weight_decay}")
    print(f"Output dir            : {output_dir}")
    print("============================================================")

    sweep_config = vars(args).copy()
    sweep_config.update(
        {
            "selected_array_id": array_id,
            "selected_lr": lr,
            "all_lr_values": lr_values,
            "output_dir": str(output_dir),
            "slurm_job_id": job_id,
            "slurm_array_job_id": array_job_id,
        }
    )

    with open(output_dir / "sweep_config.json", "w") as f:
        json.dump(sweep_config, f, indent=2)

    training_script = Path(args.training_script)
    if not training_script.exists():
        raise FileNotFoundError(f"Training script not found: {training_script}")

    cmd = [
        sys.executable,
        str(training_script),

        "--train_dir", args.train_dir,
        "--val_dir", args.val_dir,
        "--test_dir", args.test_dir,
        "--output_dir", str(output_dir),

        "--epochs", str(args.epochs),
        "--batch_size", str(args.batch_size),
        "--optimizer_name", args.optimizer_name,
        "--lr", str(lr),
        "--weight_decay", str(args.weight_decay),

        "--lr_reduce_patience", str(args.lr_reduce_patience),
        "--lr_reduce_factor", str(args.lr_reduce_factor),
        "--early_stop_patience", str(args.early_stop_patience),

        "--num_workers", str(args.num_workers),
        "--seed", str(args.seed),

        "--expected_time", str(args.expected_time),
        "--fs", str(args.fs),
        "--nperseg", str(args.nperseg),
        "--noverlap", str(args.noverlap),
        "--nfft", str(args.nfft),
    ]

    if args.amp:
        cmd.append("--amp")

    print("Running command:")
    print(" ".join(cmd))
    print("============================================================")

    return_code = subprocess.call(cmd)

    summary = {
        "array_id": array_id,
        "lr": lr,
        "return_code": return_code,
        "output_dir": str(output_dir),
    }

    metrics_path = output_dir / "test_metrics.json"
    if metrics_path.exists():
        with open(metrics_path, "r") as f:
            test_metrics = json.load(f)
        summary["test_metrics"] = test_metrics

        print("============================================================")
        print("TEST SUMMARY")
        print("============================================================")
        print(f"LR              : {lr}")
        print(f"Test loss       : {test_metrics.get('loss')}")
        print(f"Test MAE norm   : {test_metrics.get('mae_norm')}")
        print(f"Test MAE m/s    : {test_metrics.get('mae_mps')}")
        print(f"Test RMSE m/s   : {test_metrics.get('rmse_mps')}")
        print(f"Test R2         : {test_metrics.get('r2')}")
        print("============================================================")
    else:
        print("Warning: test_metrics.json not found. Training may have failed or stopped early.")

    with open(output_dir / "single_lr_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    if return_code != 0:
        raise RuntimeError(f"Training failed with return code {return_code}")


if __name__ == "__main__":
    main()