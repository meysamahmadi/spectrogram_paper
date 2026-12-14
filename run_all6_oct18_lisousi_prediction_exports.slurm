#!/bin/bash
#SBATCH -J all6_oct18_lisousi
#SBATCH --partition=normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --qos=owl_normal_short
#SBATCH --time=00:10:00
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

module purge
module load python3
source /home/ahmadimh1998/.venvs/irfeat/bin/activate

# ============================================================
# User settings
# ============================================================
PY_SCRIPT="/projects/genfwiml/meysam/run_all6_oct18_lisousi_prediction_exports.py"

INPUT_NPZ="/projects/genfwiml/meysam/OCT_18_data/real_field_data_numpy/OCT18_7arrays_before_after_stacking_model_independent.npz"
LISOUSI_KEY="lisousi_waveforms_full"
OUT_DIR="/projects/genfwiml/meysam/OCT_18_data/all6_lisousi_oct18_predictions"
HVSR_CSV="/projects/genfwiml/meysam/array_4_depth_profile.csv"
ARRAY4_GROUP="array_4"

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

# ============================================================
# Log settings
# ============================================================
echo "============================================================"
echo "All six AI models — OCT18 seven arrays Li/Sousi predictions"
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
echo "HVSR CSV     : ${HVSR_CSV}"
echo "Array 4 group: ${ARRAY4_GROUP}"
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

if [[ ! -f "${HVSR_CSV}" ]]; then
    echo "WARNING: HVSR CSV not found. Array 4 figures will be saved without HVSR overlay."
fi

python - <<PY
import numpy as np
p = "${INPUT_NPZ}"
d = np.load(p, allow_pickle=True)
print("NPZ keys:")
for k in d.files:
    arr = d[k]
    print(" ", k, getattr(arr, "shape", None), getattr(arr, "dtype", None))
PY

python -u "${PY_SCRIPT}" \
    --input_npz "${INPUT_NPZ}" \
    --lisousi_key "${LISOUSI_KEY}" \
    --out_dir "${OUT_DIR}" \
    --hvsr_csv "${HVSR_CSV}" \
    --array4_group "${ARRAY4_GROUP}" \
    --checkpoint_ai14 "${CHECKPOINT_AI14}" \
    --checkpoint_ai1 "${CHECKPOINT_AI1}" \
    --checkpoint_ai16 "${CHECKPOINT_AI16}" \
    --checkpoint_ai21 "${CHECKPOINT_AI21}" \
    --checkpoint_ai20 "${CHECKPOINT_AI20}" \
    --checkpoint_ai19 "${CHECKPOINT_AI19}" \
    --batch_size "${BATCH_SIZE}" \
    --vmin "${VMIN}" \
    --vmax "${VMAX}"

echo "============================================================"
echo "All six OCT18 Li/Sousi prediction exports complete"
echo "End time: $(date)"
echo "Results saved under: ${OUT_DIR}"
echo "============================================================"
