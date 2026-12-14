#!/bin/bash
#SBATCH -J infer_vb2025_field
#SBATCH --partition=l40s_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --qos=fal_l40s_normal_short
#SBATCH --mem=16G
#SBATCH --time=01:00:00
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

echo "============================================================"
echo "VB2025 NO-AUG PROPOSED MODEL - REAL FIELD INFERENCE"
echo "Job ID      : ${SLURM_JOB_ID:-NA}"
echo "Node        : ${SLURMD_NODENAME:-NA}"
echo "Working dir : $PWD"
echo "Start time  : $(date)"
echo "============================================================"

module purge
module load python3
source /home/ahmadimh1998/.venvs/irfeat/bin/activate

python - <<'PY'
import torch, numpy
print('torch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
PY

RUN_DIR="/projects/genfwiml/fwi_training_runs/vb2025_proposed_noaug_paper19_20260612_112732"
PY_SCRIPT="infer_vb2025_noaug_real_field.py"

REAL_FIELD_LISOUSI="/projects/genfwiml/meysam/real_field_data_numpy/drillfield_June28_lisousi.npy"
REAL_FIELD_RAW="/projects/genfwiml/meysam/real_field_data_numpy/drillfield_June28_raw.npy"

OUTPUT_DIR="${RUN_DIR}/real_field_predictions_from_best"

echo "Run dir       : ${RUN_DIR}"
echo "Python script : ${PY_SCRIPT}"
echo "Output dir    : ${OUTPUT_DIR}"
echo "Lisousi file  : ${REAL_FIELD_LISOUSI}"
echo "Raw file      : ${REAL_FIELD_RAW}"

test -d "${RUN_DIR}"
test -f "${RUN_DIR}/best_model.pt"
test -f "${PY_SCRIPT}"
test -f "${REAL_FIELD_LISOUSI}"
test -f "${REAL_FIELD_RAW}"

python -u "${PY_SCRIPT}" \
    --run_dir "${RUN_DIR}" \
    --checkpoint "${RUN_DIR}/best_model.pt" \
    --output_dir "${OUTPUT_DIR}" \
    --real_field_files "${REAL_FIELD_LISOUSI}" "${REAL_FIELD_RAW}" \
    --expected_time 500 \
    --fs 1000 \
    --pad_time_ms 20 \
    --max_plots 20 \
    --vmin 0 \
    --vmax 2000

echo "============================================================"
echo "REAL FIELD INFERENCE COMPLETE"
echo "End time: $(date)"
echo "Output saved in: ${OUTPUT_DIR}"
echo "============================================================"
