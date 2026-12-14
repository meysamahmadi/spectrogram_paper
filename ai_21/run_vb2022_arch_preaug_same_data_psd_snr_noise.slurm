#!/bin/bash
#SBATCH -J fwi_vb2022_preaug_psdnoise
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

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE
export PYTHONWARNINGS="default"

# SAME DATA + SAME PREPROCESSING/AUGMENTATION AS THE VB2025 PREAUG RUN.
# ONLY THE ARCHITECTURE IS CHANGED:
#   - from: VB2025 proposed time+FFT two-branch CNN
#   - to  : Vantassel et al. 2022 single time-wavefield CNN architecture
#
# Difference from the previous 2022-preaug run:
#   - original white-noise jitter is OFF
#   - PSD-shaped, receiver-distance-scaled colored noise is ON
#
# Other augmentations are unchanged:
#   horizontal flip p=0.5, waveform negation p=0.5,
#   random time shift in [-50, 50] ms.
#
# PSD/SNR noise is applied to TRAINING samples only, on the fly,
# after flip/negate/time-shift and before robust preprocessing.

module purge
module load python3
source /home/ahmadimh1998/.venvs/irfeat/bin/activate

TRAIN_DIR="/projects/genfwiml/models_with_waveforms/training"
VAL_DIR="/projects/genfwiml/models_with_waveforms/validation"
TEST_DIR="/projects/genfwiml/models_with_waveforms/testing"

REAL_FIELD_RAW="/projects/genfwiml/meysam/real_field_data_numpy/drillfield_June28_raw.npy"
REAL_FIELD_LISOUSI="/projects/genfwiml/meysam/real_field_data_numpy/drillfield_June28_lisousi.npy"

PSD_CSV="/projects/genfwiml/meysam/global_representative_psd_comparison.csv"
SNR_CSV="/projects/genfwiml/meysam/snr_stats_by_distance.csv"

PY_SCRIPT="train_vantassel_2022_arch_preaug_same_data_psd_snr_noise.py"
RUN_NAME="vb2022_arch_preaug_same_data_psd_snr_noise_$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="/projects/genfwiml/fwi_training_runs/${RUN_NAME}"

mkdir -p "${OUTPUT_DIR}"

echo "============================================================"
echo "Vantassel et al. 2022 architecture with VB2025 preaug data + PSD/SNR colored noise"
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
echo "PSD CSV            : ${PSD_CSV}"
echo "SNR CSV            : ${SNR_CSV}"
echo "Script             : ${PY_SCRIPT}"
echo "Output             : ${OUTPUT_DIR}"
echo "============================================================"

test -d "${TRAIN_DIR}"
test -d "${VAL_DIR}"
test -d "${TEST_DIR}"
test -f "${PY_SCRIPT}"
test -f "${REAL_FIELD_RAW}"
test -f "${REAL_FIELD_LISOUSI}"
test -f "${PSD_CSV}"
test -f "${SNR_CSV}"

python -u "${PY_SCRIPT}" \
    --train_dir "${TRAIN_DIR}" \
    --val_dir "${VAL_DIR}" \
    --test_dir "${TEST_DIR}" \
    --output_dir "${OUTPUT_DIR}" \
    --real_field_raw "${REAL_FIELD_RAW}" \
    --real_field_lisousi "${REAL_FIELD_LISOUSI}" \
    --epochs 60 \
    --batch_size 32 \
    --lr 0.001 \
    --weight_decay 0.0 \
    --adam_eps 1e-7 \
    --lr_step_epochs 10 \
    --lr_gamma 0.1 \
    --num_workers 8 \
    --prefetch_factor 2 \
    --print_every 100 \
    --expected_time 500 \
    --seed 7 \
    --max_test_plots 12 \
    --max_real_field_plots 20 \
    --dc_correction \
    --cosine_taper_ms 20 \
    --filter_low 20 \
    --filter_high 50 \
    --norm_x_excl_receivers 11 12 \
    --augment \
    --p_flip 0.5 \
    --p_negate 0.5 \
    --max_time_shift_ms 50 \
    --no_jitter \
    --psd_snr_noise \
    --psd_csv "${PSD_CSV}" \
    --snr_csv "${SNR_CSV}" \
    --receiver_distances_m 23 21 19 17 15 13 11 9 7 5 3 1 1 3 5 7 9 11 13 15 17 19 21 23 \
    --snr_definition signal_over_noise_linear \
    --psd_outside zero \
    --noise_multiplier 1.0

echo "============================================================"
echo "Vantassel 2022 architecture + VB2025 preaug data + PSD/SNR colored-noise run complete"
echo "End time: $(date)"
echo "Output saved in: ${OUTPUT_DIR}"
echo "============================================================"
