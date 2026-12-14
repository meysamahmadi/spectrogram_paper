#!/bin/bash
#SBATCH -J fwi_spec2d_noaug
#SBATCH --partition=l40s_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --qos=fal_l40s_normal_short
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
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
export PYTHONWARNINGS="default"

# ABLATION TEST:
# Same VB2025 time + FFT + true 2D-CNN spectrogram architecture as the no-aux/no-dropout run,
# but WITHOUT the robust preprocessing package and WITHOUT data augmentation.
#
# Disabled:
#   - DC correction
#   - 20 ms cosine taper
#   - 20-50 Hz Butterworth bandpass filter
#   - horizontal flip augmentation
#   - waveform negation augmentation
#   - random time shift augmentation
#   - jitter/noise augmentation
#
# Retained because they are part of the input representation/model:
#   - optional max-abs input scaling for numerical stability
#   - FFT amplitude channel
#   - true 2D STFT spectrogram branch
#   - branch gates ON
#   - auxiliary heads OFF
#   - branch dropout OFF

module purge
module load python3
source /home/ahmadimh1998/.venvs/irfeat/bin/activate

TRAIN_DIR="/projects/genfwiml/models_with_waveforms/training"
VAL_DIR="/projects/genfwiml/models_with_waveforms/validation"
TEST_DIR="/projects/genfwiml/models_with_waveforms/testing"

REAL_FIELD_RAW="/projects/genfwiml/meysam/real_field_data_numpy/drillfield_June28_raw.npy"
REAL_FIELD_LISOUSI="/projects/genfwiml/meysam/real_field_data_numpy/drillfield_June28_lisousi.npy"

PY_SCRIPT="train_vantassel_spectrogram_2dcnn_no_preproc_noaug.py"
RUN_NAME="vb2025_spec2d_no_preproc_noaug_$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="/projects/genfwiml/fwi_training_runs/${RUN_NAME}"

mkdir -p "${OUTPUT_DIR}"

echo "============================================================"
echo "VB2025 time+FFT+true 2D spectrogram: NO preprocessing / NO augmentation"
echo "Job ID       : ${SLURM_JOB_ID:-NA}"
echo "Job name     : ${SLURM_JOB_NAME:-NA}"
echo "Node         : ${SLURMD_NODENAME:-NA}"
echo "Working dir  : $PWD"
echo "Start time   : $(date)"
echo "Python       : $(which python)"
python --version

echo "Checking packages and GPU"
python - <<'PY'
import h5py, numpy, scipy, torch, matplotlib
print('packages OK')
print('torch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
PY
nvidia-smi || true

echo "Train dir          : ${TRAIN_DIR}"
echo "Val dir            : ${VAL_DIR}"
echo "Test dir           : ${TEST_DIR}"
echo "Real field raw     : ${REAL_FIELD_RAW}"
echo "Real field lisousi : ${REAL_FIELD_LISOUSI}"
echo "Script             : ${PY_SCRIPT}"
echo "Output             : ${OUTPUT_DIR}"
echo "============================================================"

test -d "${TRAIN_DIR}"
test -d "${VAL_DIR}"
test -d "${TEST_DIR}"
test -f "${PY_SCRIPT}"
test -f "${REAL_FIELD_RAW}"
test -f "${REAL_FIELD_LISOUSI}"

python -u "${PY_SCRIPT}" \
    --train_dir "${TRAIN_DIR}" \
    --val_dir "${VAL_DIR}" \
    --test_dir "${TEST_DIR}" \
    --output_dir "${OUTPUT_DIR}" \
    --real_field_raw "${REAL_FIELD_RAW}" \
    --real_field_lisousi "${REAL_FIELD_LISOUSI}" \
    --epochs 100 \
    --batch_size 32 \
    --lr 0.0003 \
    --weight_decay 0.0 \
    --adam_eps 1e-7 \
    --lr_step_epochs 20 \
    --lr_gamma 0.1 \
    --num_workers 8 \
    --prefetch_factor 2 \
    --print_every 100 \
    --expected_time 500 \
    --seed 7 \
    --max_test_plots 12 \
    --max_real_field_plots 20 \
    --normalize_x \
    --norm_x_excl_receivers 11 12 \
    --spec_fs 1000 \
    --spec_nperseg 128 \
    --spec_noverlap 96 \
    --spec_nfft 128 \
    --spec_freq_min 5 \
    --spec_freq_max 150 \
    --spec_log_scale 50 \
    --use_branch_gates \
    --no_aux_heads \
    --aux_time_weight 0.00 \
    --aux_fft_weight 0.00 \
    --aux_spec_weight 0.00 \
    --p_drop_time_branch 0.00 \
    --p_drop_fft_branch 0.00 \
    --p_drop_spec_branch 0.00 \
    --save_branch_example \
    --branch_example_index 0 \
    --branch_example_receiver 10 \
    --run_branch_permutation \
    --perm_repeats 5

echo "============================================================"
echo "VB2025 true 2D-CNN spectrogram no-preproc/no-augmentation run complete"
echo "End time: $(date)"
echo "Output saved in: ${OUTPUT_DIR}"
echo "============================================================"
