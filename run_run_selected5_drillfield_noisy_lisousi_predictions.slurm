#!/bin/bash
#SBATCH -J selected5_drillfield_lisousi
#SBATCH --partition=normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --qos=owl_normal_short
#SBATCH --time=00:05:00
#SBATCH --account=miss
#SBATCH --mail-type=ALL
#SBATCH --mail-user=ahmadimh1998@vt.edu
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

set -euo pipefail


# ============================================================
# DIRECTORIES
# ============================================================

mkdir -p logs


# ============================================================
# ENVIRONMENT SETTINGS
# ============================================================

export PYTHONUNBUFFERED=1

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

export HDF5_USE_FILE_LOCKING=FALSE
export PYTHONWARNINGS="default"

export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/matplotlib-${USER}-${SLURM_JOB_ID:-manual}"

mkdir -p "${MPLCONFIGDIR}"


# ============================================================
# PYTHON ENVIRONMENT
# ============================================================

module purge
module load python3

source /home/ahmadimh1998/.venvs/irfeat/bin/activate


# ============================================================
# USER SETTINGS
# ============================================================

PY_SCRIPT="/projects/genfwiml/meysam/run_selected5_drillfield_noisy_lisousi_predictions.py"

INPUT_NPZ="/projects/genfwiml/meysam/drillfield_noisy_test_2026_08_19/real_field_data_numpy/drillfield_noisy_before_after_stacking_model_independent.npz"

LISOUSI_KEY="lisousi_waveforms_full"

OUT_DIR="/projects/genfwiml/meysam/drillfield_noisy_test_2026_08_19/selected5_lisousi_predictions"


# ============================================================
# ONLY LAST THREE MODEL CHECKPOINTS
# ============================================================

CHECKPOINT_AI21="/projects/genfwiml/meysam/final_runs/ai_21/best_model.pt"

CHECKPOINT_AI20="/projects/genfwiml/meysam/final_runs/ai_20/best_model.pt"

CHECKPOINT_AI19="/projects/genfwiml/meysam/final_runs/ai_19/best_model.pt"


# ============================================================
# PREDICTION SETTINGS
# ============================================================

BATCH_SIZE=32

VMIN=0
VMAX=2000

DEVICE="auto"


# ============================================================
# LOG JOB INFORMATION
# ============================================================

echo "============================================================"
echo "Selected five drillfield Li/Sousi predictions"
echo "ONLY LAST THREE MODELS"
echo "============================================================"

echo "Job ID      : ${SLURM_JOB_ID:-NA}"
echo "Job name    : ${SLURM_JOB_NAME:-NA}"
echo "Node        : ${SLURMD_NODENAME:-NA}"
echo "Working dir : ${PWD}"
echo "Start time  : $(date)"
echo "Python      : $(which python)"

python --version

echo "============================================================"


# ============================================================
# MODELS
# ============================================================

echo "Models:"
echo "  ai_21 = Vantassel 2022 w/ preprocessing and augmentation"
echo "  ai_20 = Vantassel 2025 w/ preprocessing and augmentation"
echo "  ai_19 = Proposed w/ preprocessing and augmentation"

echo "============================================================"


# ============================================================
# SELECTED RECORDS
# ============================================================

echo "Selected records:"
echo

echo "Clean data:"
echo "  Shot 1 = 5.dat"
echo "  Shot 2 = 12.dat"
echo "  Shot 3 = 20.dat"
echo "  Shot 4 = 21.dat"
echo "  Shot 5 = 28.dat"

echo

echo "Walking:"
echo "  Shot 1 = 3.dat"
echo "  Shot 2 = 4.dat"
echo "  Shot 3 = 6.dat"
echo "  Shot 4 = 7.dat"
echo "  Shot 5 = 8.dat"

echo

echo "Dragging box parallel:"
echo "  Shot 1 = 13.dat"
echo "  Shot 2 = 17.dat"
echo "  Shot 3 = 18.dat"
echo "  Shot 4 = 19.dat"
echo "  Shot 5 = 25.dat"

echo

echo "Hammer noise:"
echo "  Shot 1 = 30.dat"
echo "  Shot 2 = 32.dat"
echo "  Shot 3 = 33.dat"
echo "  Shot 4 = 34.dat"
echo "  Shot 5 = 35.dat"

echo

echo "Each group:"
echo "  Shot 1-5 + Stacked"

echo "============================================================"


# ============================================================
# PACKAGE / DEVICE CHECK
# ============================================================

python - <<'PY'

import numpy
import scipy
import torch
import matplotlib

print("Packages OK")

print("torch:", torch.__version__)

print(
    "CUDA available:",
    torch.cuda.is_available()
)

if torch.cuda.is_available():

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

else:

    print(
        "No CUDA GPU available. "
        "Inference will run on CPU."
    )

PY


# ============================================================
# NVIDIA-SMI ONLY IF AVAILABLE
# ============================================================

if command -v nvidia-smi >/dev/null 2>&1
then

    echo "nvidia-smi found:"
    nvidia-smi

else

    echo "nvidia-smi not available on this node."

fi


# ============================================================
# INPUT INFORMATION
# ============================================================

echo "============================================================"
echo "Inputs"
echo "============================================================"

echo "Python script : ${PY_SCRIPT}"
echo "Input NPZ     : ${INPUT_NPZ}"
echo "Li/Sousi key  : ${LISOUSI_KEY}"
echo "Output dir    : ${OUT_DIR}"

echo "============================================================"


# ============================================================
# FILE CHECKS
# ============================================================

test -f "${PY_SCRIPT}"

test -f "${INPUT_NPZ}"

test -f "${CHECKPOINT_AI21}"
test -f "${CHECKPOINT_AI20}"
test -f "${CHECKPOINT_AI19}"


# ============================================================
# CHECK NPZ CONTENT
# ============================================================

python - <<PY

import numpy as np

path = "${INPUT_NPZ}"
key = "${LISOUSI_KEY}"

data = np.load(
    path,
    allow_pickle=True
)

print("NPZ keys:")

for k in data.files:

    arr = data[k]

    print(
        " ",
        k,
        getattr(arr, "shape", None),
        getattr(arr, "dtype", None),
    )


if key not in data.files:

    raise KeyError(
        f"Requested key {key!r} not found.\n"
        f"Available keys: {data.files}"
    )


print()

print(
    "Using Li/Sousi key:",
    key
)

PY


# ============================================================
# RUN PREDICTIONS
#
# IMPORTANT:
# ONLY ai_21, ai_20, ai_19 ARE PASSED
# ============================================================

python -u "${PY_SCRIPT}" \
    --input_npz "${INPUT_NPZ}" \
    --lisousi_key "${LISOUSI_KEY}" \
    --out_dir "${OUT_DIR}" \
    --checkpoint_ai21 "${CHECKPOINT_AI21}" \
    --checkpoint_ai20 "${CHECKPOINT_AI20}" \
    --checkpoint_ai19 "${CHECKPOINT_AI19}" \
    --batch_size "${BATCH_SIZE}" \
    --vmin "${VMIN}" \
    --vmax "${VMAX}" \
    --device "${DEVICE}"


# ============================================================
# FINISH
# ============================================================

echo "============================================================"
echo "Selected-five Li/Sousi predictions complete"
echo "Models: ai_21, ai_20, ai_19"
echo "End time: $(date)"
echo "Results: ${OUT_DIR}"
echo "============================================================"