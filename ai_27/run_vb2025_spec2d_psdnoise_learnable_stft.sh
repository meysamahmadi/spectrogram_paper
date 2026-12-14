#!/bin/bash
#SBATCH -J fwi_vb2025_spec2d_psdnoise_lstft
#SBATCH --partition=l40s_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --qos=fal_l40s_normal_short
#SBATCH --gres=gpu:1
#SBATCH --time=2:00:00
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

# VB2025 robust time+FFT model with true 2D-CNN spectrogram branch.
# LEARNABLE-STFT run (Leiber et al. 2022, Section 3, fixed-size differentiable STFT):
#   - the spectrogram is computed inside the model; its Hann window length theta
#     (samples) is trained with the network. Frames are 256 samples (support N)
#     around the same centres as before; same 19 frequencies x 12 frames.
#   - theta starts at 128 = the previous fixed scipy spectrogram and can shrink or
#     grow inside [16, 256].
#   - everything else (data, preprocessing, augmentation, model, optimiser) is unchanged.
#
# Difference from the previous noaux/nodrop run:
#   - original white-noise jitter augmentation is OFF
#   - PSD-shaped, receiver-distance-scaled colored noise augmentation is ON
#
# The PSD/SNR noise is applied on the fly to TRAINING samples only,
# after flip/negate/time-shift and before robust preprocessing.
# Validation/test/real-field are preprocessing only.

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

PY_SCRIPT="train_vantassel_spectrogram_2dcnn_noaux_psd_snr_noise_learnable_stft.py"
RUN_NAME="vb2025_spec2d_noaux_psd_snr_noise_learnable_stft_$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="/projects/genfwiml/fwi_training_runs/${RUN_NAME}"

mkdir -p "${OUTPUT_DIR}"

echo "============================================================"
echo "VB2025 true 2D-CNN spectrogram branch: PSD/SNR noise augmentation + LEARNABLE STFT"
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
    --epochs 40 \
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
    --noise_multiplier 1.0 \
    --spec_source preband \
    --spec_fs 1000 \
    --spec_nperseg 128 \
    --spec_noverlap 96 \
    --spec_nfft 128 \
    --spec_freq_min 5 \
    --spec_freq_max 150 \
    --spec_log_scale 50 \
    --spec_filter_low 5 \
    --spec_filter_high 120 \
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
    --perm_repeats 5 \
    --stft_support 256 \
    --stft_theta_init 200 \
    --stft_theta_min 16 \
    --stft_theta_max 256 \
    --stft_theta_lr 0.01

echo "============================================================"
echo "VB2025 true 2D-CNN spectrogram PSD/SNR-noise LEARNABLE-STFT run complete"
echo "End time: $(date)"
echo "Output saved in: ${OUTPUT_DIR}"
echo "============================================================"
