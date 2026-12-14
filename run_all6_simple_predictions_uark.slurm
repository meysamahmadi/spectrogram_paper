#!/bin/bash
#SBATCH -J all6_uark_pred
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

PY_SCRIPT="/projects/genfwiml/meysam/run_all6_simple_predictions_uark.py"

OUTPUT_DIR="/projects/genfwiml/meysam/university_of_arkansas/all6_simple_predictions"

CEREC_DIR="/projects/genfwiml/meysam/university_of_arkansas/cerec"
GREGG_DIR="/projects/genfwiml/meysam/university_of_arkansas/gregg"
OSCEOLA_DIR="/projects/genfwiml/meysam/university_of_arkansas/osceola"

# Empty = auto-detect waveform key inside the chosen .npz/.npy file.
# Set this explicitly if needed, e.g. "prediction_waveforms" or "prediction_waveforms_raw_full".
WAVEFORM_KEY=""

# Each directory is expected to provide one prediction waveform file.
# If a loaded file has multiple waveform samples, this selects which one to predict.
SAMPLE_INDEX=0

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
echo "All six AI models — University of Arkansas simple predictions"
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
echo "Script     : ${PY_SCRIPT}"
echo "Output dir : ${OUTPUT_DIR}"
echo "CEREC dir  : ${CEREC_DIR}"
echo "Gregg dir  : ${GREGG_DIR}"
echo "Osceola dir: ${OSCEOLA_DIR}"
echo "Sample idx : ${SAMPLE_INDEX}"
echo "============================================================"

test -f "${PY_SCRIPT}"
test -d "${CEREC_DIR}"
test -d "${GREGG_DIR}"
test -d "${OSCEOLA_DIR}"

test -f "${CHECKPOINT_AI14}"
test -f "${CHECKPOINT_AI1}"
test -f "${CHECKPOINT_AI16}"
test -f "${CHECKPOINT_AI21}"
test -f "${CHECKPOINT_AI20}"
test -f "${CHECKPOINT_AI19}"

python -u "${PY_SCRIPT}" \
  --output_dir "${OUTPUT_DIR}" \
  --cerec_dir "${CEREC_DIR}" \
  --gregg_dir "${GREGG_DIR}" \
  --osceola_dir "${OSCEOLA_DIR}" \
  --waveform_key "${WAVEFORM_KEY}" \
  --sample_index "${SAMPLE_INDEX}" \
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
echo "University of Arkansas simple predictions complete"
echo "End time: $(date)"
echo "Results saved under: ${OUTPUT_DIR}"
echo "============================================================"
