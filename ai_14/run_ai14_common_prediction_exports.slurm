#!/bin/bash
#SBATCH -J ai14_real_exports
#SBATCH --partition=l40s_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --qos=fal_l40s_normal_short
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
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
# USER SETTINGS
# ============================================================

PY_SCRIPT="/projects/genfwiml/meysam/ai_14/run_ai14_common_prediction_exports.py"

CHECKPOINT="/projects/genfwiml/meysam/final_runs/ai_14/best_model.pt"
COMMON_OUT_DIR="/projects/genfwiml/meysam/common_ai_prediction_outputs"

ROBUST_RAW_PATH="/projects/genfwiml/meysam/real_field_data_numpy/drillfield_June28_raw.npy"
ROBUST_LISOUSI_PATH="/projects/genfwiml/meysam/real_field_data_numpy/drillfield_June28_lisousi.npy"
ROBUST_SAMPLE_INDEX=0

SEVEN_ARRAYS_NPZ="/projects/genfwiml/meysam/real_field_data_numpy/real_prediction_waveforms_model_independent.npz"

UNSTACKED_NPZ="/projects/genfwiml/meysam/real_field_data_numpy/OCT18_A4_16_to_20_unstacked_prediction_waveforms.npz"
STACKED_NPZ="/projects/genfwiml/meysam/real_field_data_numpy/real_prediction_waveforms_model_independent.npz"
STACKED_INDEX=3   # Array 4 is zero-based index 3 in the 7-array stacked NPZ.

BATCH_SIZE=32
VMIN=0
VMAX=1000

# Optional key overrides. Leave empty to auto-detect.
SEVEN_ARRAYS_KEY=""
UNSTACKED_KEY=""
STACKED_KEY=""

# ============================================================
# Diagnostics
# ============================================================

echo "============================================================"
echo "ai_14 common real-field prediction exports"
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
import numpy, torch, matplotlib
print("packages OK")
print("torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY

nvidia-smi || true

echo "============================================================"
echo "Run settings"
echo "Script             : ${PY_SCRIPT}"
echo "Checkpoint         : ${CHECKPOINT}"
echo "Common out dir     : ${COMMON_OUT_DIR}"
echo "Robust raw         : ${ROBUST_RAW_PATH}"
echo "Robust Lisousi     : ${ROBUST_LISOUSI_PATH}"
echo "Seven arrays NPZ   : ${SEVEN_ARRAYS_NPZ}"
echo "Unstacked NPZ      : ${UNSTACKED_NPZ}"
echo "Stacked NPZ        : ${STACKED_NPZ}"
echo "Stacked index      : ${STACKED_INDEX}"
echo "Vs range           : ${VMIN} to ${VMAX} m/s"
echo "============================================================"

[[ -f "${PY_SCRIPT}" ]] || { echo "Missing PY_SCRIPT: ${PY_SCRIPT}"; exit 1; }
[[ -f "${CHECKPOINT}" ]] || { echo "Missing CHECKPOINT: ${CHECKPOINT}"; exit 1; }
[[ -f "${SEVEN_ARRAYS_NPZ}" ]] || { echo "Missing SEVEN_ARRAYS_NPZ: ${SEVEN_ARRAYS_NPZ}"; exit 1; }
[[ -f "${UNSTACKED_NPZ}" ]] || { echo "Missing UNSTACKED_NPZ: ${UNSTACKED_NPZ}"; exit 1; }
[[ -f "${STACKED_NPZ}" ]] || { echo "Missing STACKED_NPZ: ${STACKED_NPZ}"; exit 1; }

ARGS=(
  --checkpoint "${CHECKPOINT}"
  --common_out_dir "${COMMON_OUT_DIR}"
  --robust_raw_path "${ROBUST_RAW_PATH}"
  --robust_lisousi_path "${ROBUST_LISOUSI_PATH}"
  --robust_sample_index "${ROBUST_SAMPLE_INDEX}"
  --seven_arrays_npz "${SEVEN_ARRAYS_NPZ}"
  --unstacked_npz "${UNSTACKED_NPZ}"
  --stacked_npz "${STACKED_NPZ}"
  --stacked_index "${STACKED_INDEX}"
  --batch_size "${BATCH_SIZE}"
  --vmin "${VMIN}"
  --vmax "${VMAX}"
)

if [[ -n "${SEVEN_ARRAYS_KEY}" ]]; then
  ARGS+=(--seven_arrays_key "${SEVEN_ARRAYS_KEY}")
fi

if [[ -n "${UNSTACKED_KEY}" ]]; then
  ARGS+=(--unstacked_key "${UNSTACKED_KEY}")
fi

if [[ -n "${STACKED_KEY}" ]]; then
  ARGS+=(--stacked_key "${STACKED_KEY}")
fi

python -u "${PY_SCRIPT}" "${ARGS[@]}"

echo "============================================================"
echo "ai_14 export complete"
echo "End time: $(date)"
echo "Results saved under: ${COMMON_OUT_DIR}"
echo "============================================================"
