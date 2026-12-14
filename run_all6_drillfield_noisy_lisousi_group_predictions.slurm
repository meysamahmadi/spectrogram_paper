#!/bin/bash
#SBATCH -J all6_drillfield_noisy_lisousi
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

mkdir -p logs

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE
export PYTHONWARNINGS="default"
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/matplotlib-${USER}-${SLURM_JOB_ID:-manual}"

module purge
module load python3
source /home/ahmadimh1998/.venvs/irfeat/bin/activate

# ============================================================
# User settings
# ============================================================

PY_SCRIPT="/projects/genfwiml/meysam/run_all6_drillfield_noisy_lisousi_group_predictions.py"

INPUT_NPZ="/projects/genfwiml/meysam/drillfield_noisy_test_2026_08_19/real_field_data_numpy/drillfield_noisy_before_after_stacking_model_independent.npz"
LISOUSI_KEY="lisousi_waveforms_full"

OUT_DIR="/projects/genfwiml/meysam/drillfield_noisy_test_2026_08_19/all6_lisousi_group_predictions"

# Model checkpoints
CHECKPOINT_AI14="/projects/genfwiml/meysam/final_runs/ai_14/best_model.pt"
CHECKPOINT_AI1="/projects/genfwiml/meysam/final_runs/ai_1/best_model.pt"
CHECKPOINT_AI16="/projects/genfwiml/meysam/final_runs/ai_16/best_model.pt"
CHECKPOINT_AI21="/projects/genfwiml/meysam/final_runs/ai_21/best_model.pt"
CHECKPOINT_AI20="/projects/genfwiml/meysam/final_runs/ai_20/best_model.pt"
CHECKPOINT_AI19="/projects/genfwiml/meysam/final_runs/ai_19/best_model.pt"

BATCH_SIZE=32
VMIN=0
VMAX=1000
DEVICE="auto"

# ============================================================
# Log settings
# ============================================================

echo "============================================================"
echo "All six AI models — drillfield noisy Li/Sousi group predictions"
echo "Job ID       : ${SLURM_JOB_ID:-NA}"
echo "Job name     : ${SLURM_JOB_NAME:-NA}"
echo "Node         : ${SLURMD_NODENAME:-NA}"
echo "Working dir  : $PWD"
echo "Start time   : $(date)"
echo "Python       : $(which python)"
python --version
echo "============================================================"

echo "Checking packages and GPU"
python - <<'PY'
import numpy, scipy, torch, matplotlib
print("packages OK")
print("torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY

nvidia-smi || true

echo "============================================================"
echo "Inputs"
echo "Script       : ${PY_SCRIPT}"
echo "Input NPZ    : ${INPUT_NPZ}"
echo "Li/Sousi key : ${LISOUSI_KEY}"
echo "Output dir   : ${OUT_DIR}"
echo "============================================================"

# Basic checks
test -f "${PY_SCRIPT}"
test -f "${INPUT_NPZ}"

test -f "${CHECKPOINT_AI14}"
test -f "${CHECKPOINT_AI1}"
test -f "${CHECKPOINT_AI16}"
test -f "${CHECKPOINT_AI21}"
test -f "${CHECKPOINT_AI20}"
test -f "${CHECKPOINT_AI19}"

# Optional: show NPZ keys before prediction
python - <<PY
import numpy as np
path = "${INPUT_NPZ}"
key = "${LISOUSI_KEY}"
data = np.load(path, allow_pickle=True)
print("NPZ keys:")
for k in data.files:
    arr = data[k]
    print(" ", k, getattr(arr, "shape", None), getattr(arr, "dtype", None))
if key not in data.files:
    raise KeyError(f"Requested key {key!r} not found in {path}. Available keys: {data.files}")
print("Using Li/Sousi key:", key)
PY

python -u "${PY_SCRIPT}" \
    --input_npz "${INPUT_NPZ}" \
    --lisousi_key "${LISOUSI_KEY}" \
    --out_dir "${OUT_DIR}" \
    --checkpoint_ai14 "${CHECKPOINT_AI14}" \
    --checkpoint_ai1 "${CHECKPOINT_AI1}" \
    --checkpoint_ai16 "${CHECKPOINT_AI16}" \
    --checkpoint_ai21 "${CHECKPOINT_AI21}" \
    --checkpoint_ai20 "${CHECKPOINT_AI20}" \
    --checkpoint_ai19 "${CHECKPOINT_AI19}" \
    --batch_size "${BATCH_SIZE}" \
    --vmin "${VMIN}" \
    --vmax "${VMAX}" \
    --device "${DEVICE}"

echo "============================================================"
echo "All six drillfield noisy Li/Sousi group predictions complete"
echo "End time: $(date)"
echo "Results saved under: ${OUT_DIR}"
echo "============================================================"
