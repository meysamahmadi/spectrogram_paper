#!/bin/bash
#SBATCH -J all6_uark_eachdat
#SBATCH --partition=l40s_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --qos=fal_l40s_normal_short
#SBATCH --gres=gpu:1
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

PY_SCRIPT="/projects/genfwiml/meysam/run_all6_predictions_each_uark_dat_from_processed_npz.py"

PROCESSED_ROOT="/projects/genfwiml/meysam/university_of_arkansas/processed_npz_from_dat"
OUTPUT_DIR="/projects/genfwiml/meysam/university_of_arkansas/all6_predictions_each_dat_from_processed_npz"

CEREC_NPZ="${PROCESSED_ROOT}/cerec/real_prediction_waveforms_model_independent.npz"
GREGG_NPZ="${PROCESSED_ROOT}/gregg/real_prediction_waveforms_model_independent.npz"
OSCEOLA_NPZ="${PROCESSED_ROOT}/osceola/real_prediction_waveforms_model_independent.npz"

# This is the key saved by your DAT-to-NPZ conversion cell.
WAVEFORM_KEY="prediction_waveforms"

# 0 = all DAT-derived samples. For debugging, use e.g. 2.
MAX_SAMPLES_PER_SITE=0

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
echo "All six AI models — each DAT-derived processed NPZ sample"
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
echo "Script          : ${PY_SCRIPT}"
echo "Processed root  : ${PROCESSED_ROOT}"
echo "Output dir      : ${OUTPUT_DIR}"
echo "CEREC NPZ       : ${CEREC_NPZ}"
echo "Gregg NPZ       : ${GREGG_NPZ}"
echo "Osceola NPZ     : ${OSCEOLA_NPZ}"
echo "Waveform key    : ${WAVEFORM_KEY}"
echo "Max samples/site: ${MAX_SAMPLES_PER_SITE}"
echo "============================================================"

check_file () {
  if [[ ! -f "$1" ]]; then
    echo "ERROR: missing file: $1"
    exit 1
  fi
}

check_dir () {
  if [[ ! -d "$1" ]]; then
    echo "ERROR: missing directory: $1"
    exit 1
  fi
}

check_file "${PY_SCRIPT}"
check_dir "${PROCESSED_ROOT}"
check_file "${CEREC_NPZ}"
check_file "${GREGG_NPZ}"
check_file "${OSCEOLA_NPZ}"

check_file "${CHECKPOINT_AI14}"
check_file "${CHECKPOINT_AI1}"
check_file "${CHECKPOINT_AI16}"
check_file "${CHECKPOINT_AI21}"
check_file "${CHECKPOINT_AI20}"
check_file "${CHECKPOINT_AI19}"

python -u "${PY_SCRIPT}" \
  --processed_root "${PROCESSED_ROOT}" \
  --output_dir "${OUTPUT_DIR}" \
  --cerec_npz "${CEREC_NPZ}" \
  --gregg_npz "${GREGG_NPZ}" \
  --osceola_npz "${OSCEOLA_NPZ}" \
  --waveform_key "${WAVEFORM_KEY}" \
  --max_samples_per_site "${MAX_SAMPLES_PER_SITE}" \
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
echo "University of Arkansas each-DAT predictions complete"
echo "End time: $(date)"
echo "Results saved under: ${OUTPUT_DIR}"
echo "============================================================"
