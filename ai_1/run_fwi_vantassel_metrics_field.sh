#!/bin/bash
#SBATCH -J fwi_vantassel_metrics_field
#SBATCH --partition=l40s_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --qos=fal_l40s_normal_short
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --account=miss
#SBATCH --mail-type=ALL
#SBATCH --mail-user=ahmadimh1998@vt.edu
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

set -euo pipefail

mkdir -p logs

echo "============================================================"
echo "FWI TRAINING + METRICS + REAL FIELD TEST START"
echo "Job ID       : ${SLURM_JOB_ID:-NA}"
echo "Job name     : ${SLURM_JOB_NAME:-NA}"
echo "Node         : ${SLURMD_NODENAME:-NA}"
echo "Working dir  : $PWD"
echo "Start time   : $(date)"
echo "============================================================"

module purge
module load python3

source /home/ahmadimh1998/.venvs/irfeat/bin/activate

echo "Python path:"
which python
python --version

echo "Checking packages:"
python -c "import h5py, numpy, scipy, torch, matplotlib; print('packages OK'); print('torch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"

echo "Checking GPU:"
nvidia-smi || true

TRAIN_DIR="/projects/genfwiml/models_with_waveforms/training"
VAL_DIR="/projects/genfwiml/models_with_waveforms/validation"
TEST_DIR="/projects/genfwiml/models_with_waveforms/testing"

REAL_FIELD_RAW="/projects/genfwiml/meysam/real_field_data_numpy/drillfield_June28_raw.npy"
REAL_FIELD_LISOUSI="/projects/genfwiml/meysam/real_field_data_numpy/drillfield_June28_lisousi.npy"

RUN_NAME="vantassel_fwi_metrics_field_$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="/projects/genfwiml/fwi_training_runs/${RUN_NAME}"

mkdir -p "${OUTPUT_DIR}"

echo "Train dir          : ${TRAIN_DIR}"
echo "Val dir            : ${VAL_DIR}"
echo "Test dir           : ${TEST_DIR}"
echo "Real field raw     : ${REAL_FIELD_RAW}"
echo "Real field lisousi : ${REAL_FIELD_LISOUSI}"
echo "Output dir         : ${OUTPUT_DIR}"

echo "Checking input paths:"
test -d "${TRAIN_DIR}"
test -d "${VAL_DIR}"
test -d "${TEST_DIR}"
test -f "${REAL_FIELD_RAW}"
test -f "${REAL_FIELD_LISOUSI}"

python train_vantassel_fwi_metrics_field.py \
    --train_dir "${TRAIN_DIR}" \
    --val_dir "${VAL_DIR}" \
    --test_dir "${TEST_DIR}" \
    --output_dir "${OUTPUT_DIR}" \
    --real_field_raw "${REAL_FIELD_RAW}" \
    --real_field_lisousi "${REAL_FIELD_LISOUSI}" \
    --epochs 100 \
    --batch_size 32 \
    --lr 1e-4 \
    --weight_decay 1e-6 \
    --num_workers 4 \
    --expected_time 500 \
    --dc_correction \
    --early_stop_patience 20 \
    --amp

echo "============================================================"
echo "FWI TRAINING + METRICS + REAL FIELD TEST COMPLETE"
echo "End time: $(date)"
echo "Output saved in: ${OUTPUT_DIR}"
echo "============================================================"