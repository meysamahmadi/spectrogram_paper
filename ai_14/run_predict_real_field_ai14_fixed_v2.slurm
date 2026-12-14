#!/bin/bash
#SBATCH -J real_ai14_field
#SBATCH --partition=l40s_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --qos=fal_l40s_normal_short
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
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

JOB_DIR="/projects/genfwiml/meysam/final_runs/ai_14"
PY_SCRIPT="/projects/genfwiml/meysam/ai_14/predict_real_field_ai14_fixed_v2.py"

REAL_FIELD_RAW="/projects/genfwiml/meysam/real_field_data_numpy/drillfield_June28_raw.npy"
REAL_FIELD_LISOUSI="/projects/genfwiml/meysam/real_field_data_numpy/drillfield_June28_lisousi.npy"

OUTPUT_DIR="${JOB_DIR}/real_field_predictions"

if [[ -f "${JOB_DIR}/best_model.pt" ]]; then
    CHECKPOINT="${JOB_DIR}/best_model.pt"
elif [[ -f "${JOB_DIR}/best_model.pth" ]]; then
    CHECKPOINT="${JOB_DIR}/best_model.pth"
elif [[ -f "${JOB_DIR}/model_best.pt" ]]; then
    CHECKPOINT="${JOB_DIR}/model_best.pt"
elif [[ -f "${JOB_DIR}/checkpoint_best.pt" ]]; then
    CHECKPOINT="${JOB_DIR}/checkpoint_best.pt"
elif [[ -f "${JOB_DIR}/last_model.pt" ]]; then
    CHECKPOINT="${JOB_DIR}/last_model.pt"
elif [[ -f "${JOB_DIR}/last_model.pth" ]]; then
    CHECKPOINT="${JOB_DIR}/last_model.pth"
else
    echo "ERROR: Could not find checkpoint in ${JOB_DIR}"
    exit 1
fi

echo "============================================================"
echo "AI-14 real-field prediction"
echo "Job ID       : ${SLURM_JOB_ID:-NA}"
echo "Job name     : ${SLURM_JOB_NAME:-NA}"
echo "Node         : ${SLURMD_NODENAME:-NA}"
echo "Python       : $(which python)"
python --version
echo "Job dir      : ${JOB_DIR}"
echo "Script       : ${PY_SCRIPT}"
echo "Checkpoint   : ${CHECKPOINT}"
echo "Raw field    : ${REAL_FIELD_RAW}"
echo "Lisousi field: ${REAL_FIELD_LISOUSI}"
echo "Output dir   : ${OUTPUT_DIR}"
echo "============================================================"

python - <<'PY'
import numpy, torch, matplotlib
print("packages OK")
print("torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY

nvidia-smi || true

[[ -d "${JOB_DIR}" ]] || { echo "Missing JOB_DIR: ${JOB_DIR}"; exit 1; }
[[ -f "${PY_SCRIPT}" ]] || { echo "Missing PY_SCRIPT: ${PY_SCRIPT}"; exit 1; }
[[ -f "${CHECKPOINT}" ]] || { echo "Missing CHECKPOINT: ${CHECKPOINT}"; exit 1; }
[[ -f "${REAL_FIELD_RAW}" ]] || { echo "Missing REAL_FIELD_RAW: ${REAL_FIELD_RAW}"; exit 1; }
[[ -f "${REAL_FIELD_LISOUSI}" ]] || { echo "Missing REAL_FIELD_LISOUSI: ${REAL_FIELD_LISOUSI}"; exit 1; }

cd "${JOB_DIR}"

python -u "${PY_SCRIPT}" \
    --job_dir "${JOB_DIR}" \
    --checkpoint "${CHECKPOINT}" \
    --output_dir "${OUTPUT_DIR}" \
    --real_field_raw "${REAL_FIELD_RAW}" \
    --real_field_lisousi "${REAL_FIELD_LISOUSI}" \
    --expected_time 500 \
    --normalize_x \
    --norm_x_excl_receivers 11 12 \
    --batch_size 64 \
    --num_workers 0 \
    --max_plots 20 \
    --device auto

echo "============================================================"
echo "AI-14 real-field prediction complete"
echo "End time: $(date)"
echo "Output saved in: ${OUTPUT_DIR}"
echo "============================================================"
