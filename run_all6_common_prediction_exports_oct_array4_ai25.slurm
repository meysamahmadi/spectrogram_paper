#!/bin/bash
#SBATCH -J all6_oct_ai25
#SBATCH --partition=l40s_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --qos=fal_l40s_normal_short
#SBATCH --gres=gpu:1
#SBATCH --time=00:03:00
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
PY_SCRIPT="/projects/genfwiml/meysam/run_all6_common_prediction_exports_oct_array4_ai25.py"

COMMON_OUT_DIR="/projects/genfwiml/meysam/common_ai_prediction_outputs_ai25"

# OCT stacked seven-array file. Array 4 is zero-based index 3.
OCT_ARRAYS_NPZ="/projects/genfwiml/meysam/real_field_data_numpy/real_prediction_waveforms_model_independent.npz"
OCT_ARRAYS_KEY=""          # Empty = auto-detect. Set explicit key after checking keys if desired.
ROBUSTNESS_NPZ="${OCT_ARRAYS_NPZ}"
ROBUSTNESS_KEY=""          # Empty = auto-detect.
ROBUSTNESS_ARRAY4_INDEX=3

# OCT Array 4 individual shots 16.dat to 20.dat.
UNSTACKED_NPZ="/projects/genfwiml/meysam/real_field_data_numpy/OCT18_A4_16_to_20_unstacked_prediction_waveforms.npz"
UNSTACKED_KEY=""           # Empty = auto-detect. Usually prediction_waveforms.
UNSTACKED_INDICES="0 1 2 3 4"

# Stacked Array 4 comes from the seven-array file by default.
STACKED_NPZ="${OCT_ARRAYS_NPZ}"
STACKED_KEY=""             # Empty = auto-detect.
STACKED_INDEX=3

HVSR_CSV="/projects/genfwiml/meysam/array_4_depth_profile.csv"

# Model checkpoints (AI19 replaced by AI25 Section-3 learnable STFT)
CHECKPOINT_AI14="/projects/genfwiml/meysam/final_runs/ai_14/best_model.pt"
CHECKPOINT_AI1="/projects/genfwiml/meysam/final_runs/ai_1/best_model.pt"
CHECKPOINT_AI16="/projects/genfwiml/meysam/final_runs/ai_16/best_model.pt"
CHECKPOINT_AI21="/projects/genfwiml/meysam/final_runs/ai_21/best_model.pt"
CHECKPOINT_AI20="/projects/genfwiml/meysam/final_runs/ai_20/best_model.pt"
CHECKPOINT_AI25="/projects/genfwiml/meysam/final_runs/ai_25/best_model.pt"

BATCH_SIZE=32
VMIN=0
VMAX=1000

# ============================================================
# Log settings
# ============================================================
echo "============================================================"
echo "All six AI models (AI25 replacing AI19) — OCT common prediction exports"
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
echo "Script                  : ${PY_SCRIPT}"
echo "Common output directory : ${COMMON_OUT_DIR}"
echo "OCT arrays NPZ          : ${OCT_ARRAYS_NPZ}"
echo "Robustness Array 4 index: ${ROBUSTNESS_ARRAY4_INDEX}"
echo "Unstacked NPZ           : ${UNSTACKED_NPZ}"
echo "Stacked NPZ             : ${STACKED_NPZ}"
echo "Stacked index           : ${STACKED_INDEX}"
echo "HVSR CSV                : ${HVSR_CSV}"
echo "============================================================"

# Basic checks
test -f "${PY_SCRIPT}"
test -f "${OCT_ARRAYS_NPZ}"
test -f "${UNSTACKED_NPZ}"
test -f "${CHECKPOINT_AI14}"
test -f "${CHECKPOINT_AI1}"
test -f "${CHECKPOINT_AI16}"
test -f "${CHECKPOINT_AI21}"
test -f "${CHECKPOINT_AI20}"
test -f "${CHECKPOINT_AI25}"

# HVSR is optional for prediction, but warn if absent.
if [[ ! -f "${HVSR_CSV}" ]]; then
    echo "WARNING: HVSR CSV not found. Figures will be saved without HVSR overlay."
fi

python -u "${PY_SCRIPT}" \
    --common_out_dir "${COMMON_OUT_DIR}" \
    --oct_arrays_npz "${OCT_ARRAYS_NPZ}" \
    --oct_arrays_key "${OCT_ARRAYS_KEY}" \
    --robustness_npz "${ROBUSTNESS_NPZ}" \
    --robustness_key "${ROBUSTNESS_KEY}" \
    --robustness_array4_index "${ROBUSTNESS_ARRAY4_INDEX}" \
    --unstacked_npz "${UNSTACKED_NPZ}" \
    --unstacked_key "${UNSTACKED_KEY}" \
    --unstacked_indices ${UNSTACKED_INDICES} \
    --stacked_npz "${STACKED_NPZ}" \
    --stacked_key "${STACKED_KEY}" \
    --stacked_index "${STACKED_INDEX}" \
    --hvsr_csv "${HVSR_CSV}" \
    --checkpoint_ai14 "${CHECKPOINT_AI14}" \
    --checkpoint_ai1 "${CHECKPOINT_AI1}" \
    --checkpoint_ai16 "${CHECKPOINT_AI16}" \
    --checkpoint_ai21 "${CHECKPOINT_AI21}" \
    --checkpoint_ai20 "${CHECKPOINT_AI20}" \
    --checkpoint_ai25 "${CHECKPOINT_AI25}" \
    --batch_size "${BATCH_SIZE}" \
    --vmin "${VMIN}" \
    --vmax "${VMAX}"

echo "============================================================"
echo "All six OCT prediction exports complete (AI25 replacing AI19)"
echo "End time: $(date)"
echo "Results saved under: ${COMMON_OUT_DIR}"
echo "============================================================"
