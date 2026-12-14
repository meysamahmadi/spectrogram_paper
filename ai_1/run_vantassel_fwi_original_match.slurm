#!/bin/bash
#SBATCH -J fwi_vantassel_tfmatch
#SBATCH --partition=l40s_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --qos=fal_l40s_normal_short
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=15:00:00
#SBATCH --account=miss
#SBATCH --mail-type=ALL
#SBATCH --mail-user=ahmadimh1998@vt.edu
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

set -euo pipefail

mkdir -p logs

# Make Python output appear immediately in the SLURM .out file.
export PYTHONUNBUFFERED=1

# Avoid CPU oversubscription when DataLoader workers call NumPy/SciPy routines.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# Often helps with read-only HDF5 access on shared cluster filesystems.
export HDF5_USE_FILE_LOCKING=FALSE

# Safer multiprocessing behavior with CUDA + HDF5.
export PYTHONWARNINGS="default"

echo "============================================================"
echo "FWI TRAINING + METRICS + REAL FIELD TEST START"
echo "TensorFlow-original preprocessing match"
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
python - <<'PY'
import h5py, numpy, scipy, torch, matplotlib
print('packages OK')
print('torch:', torch.__version__)
print('CUDA:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
PY

echo "Checking GPU:"
nvidia-smi || true

TRAIN_DIR="/projects/genfwiml/models_with_waveforms/training"
VAL_DIR="/projects/genfwiml/models_with_waveforms/validation"
TEST_DIR="/projects/genfwiml/models_with_waveforms/testing"

REAL_FIELD_RAW="/projects/genfwiml/meysam/real_field_data_numpy/drillfield_June28_raw.npy"
REAL_FIELD_LISOUSI="/projects/genfwiml/meysam/real_field_data_numpy/drillfield_June28_lisousi.npy"

PY_SCRIPT="train_vantassel_fwi_original_match.py"

RUN_NAME="vantassel_fwi_tfmatch_adam_lr001_$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="/projects/genfwiml/fwi_training_runs/${RUN_NAME}"

mkdir -p "${OUTPUT_DIR}"

echo "Train dir          : ${TRAIN_DIR}"
echo "Val dir            : ${VAL_DIR}"
echo "Test dir           : ${TEST_DIR}"
echo "Real field raw     : ${REAL_FIELD_RAW}"
echo "Real field lisousi : ${REAL_FIELD_LISOUSI}"
echo "Python script      : ${PY_SCRIPT}"
echo "Output dir         : ${OUTPUT_DIR}"
echo "Initial LR         : 0.001"
echo "LR scheduler       : reduce by 0.1 after 10 epochs without val-loss improvement"
echo "Batch size         : 32"
echo "Optimizer          : Adam"
echo "Num workers        : 8"
echo "Print every        : 100 batches"
echo
echo "Original TF preprocessing settings:"
echo "  dc_correction         = True"
echo "  cosine_taper_ms       = 20"
echo "  filter_wn             = [20, 50]"
echo "  order                 = filter -> norm -> fft"
echo "  norm_x                = True, max_abs, min=0"
echo "  norm_x_fft            = False"
echo "  norm_vs               = False"
echo "  norm_x_excl_receivers = [11, 12]"
echo "  fft_size_eq_time      = False"

echo "Checking input paths:"
test -d "${TRAIN_DIR}"
test -d "${VAL_DIR}"
test -d "${TEST_DIR}"
test -f "${REAL_FIELD_RAW}"
test -f "${REAL_FIELD_LISOUSI}"
test -f "${PY_SCRIPT}"

python -u "${PY_SCRIPT}" \
    --train_dir "${TRAIN_DIR}" \
    --val_dir "${VAL_DIR}" \
    --test_dir "${TEST_DIR}" \
    --output_dir "${OUTPUT_DIR}" \
    --real_field_raw "${REAL_FIELD_RAW}" \
    --real_field_lisousi "${REAL_FIELD_LISOUSI}" \
    --epochs 60 \
    --batch_size 32 \
    --optimizer_name Adam \
    --lr 0.001 \
    --lr_reduce_factor 0.1 \
    --lr_reduce_patience 10 \
    --weight_decay 1e-6 \
    --num_workers 8 \
    --prefetch_factor 2 \
    --print_every 100 \
    --expected_time 500 \
    --dc_correction \
    --cosine_taper_ms 20 \
    --filter_low 20 \
    --filter_high 50 \
    --early_stop_patience 100 \
    --amp

echo "============================================================"
echo "FWI TRAINING + METRICS + REAL FIELD TEST COMPLETE"
echo "End time: $(date)"
echo "Output saved in: ${OUTPUT_DIR}"
echo "============================================================"
