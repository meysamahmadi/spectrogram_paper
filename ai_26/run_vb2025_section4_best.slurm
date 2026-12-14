#!/bin/bash
#SBATCH -J fwi_vb2025_s4_best
#SBATCH --partition=l40s_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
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

# Section-4 learnable STFT (Leiber et al. 2022, Eq. 8), improved recipe:
#  - N=384 (theta can move both below AND above the old 256 window), theta0=256,
#    alpha=1/8 -> initial hop 32 = same as the fixed-window baseline.
#  - Spectrogram resampled to a fixed 24 frames (stable CNN input geometry).
#  - loss = (1-SSIM) + 0.5*MAE/1000 from epoch 1 (no MAE warm-up needed).
#  - theta frozen for 3 epochs, then own lr (2e-3) + slow cosine schedule.
#  - CNN: 2-epoch warm-up + cosine; EMA(0.998) weights used for val/test.
#  - Time-budget guard: training stops at 100 min so TEST always runs.
#
# OPTIONAL: warm-start from your best fixed-theta run (recommended once you
# have one). Leave empty to train from scratch.
INIT_CKPT=""
# INIT_CKPT="/projects/genfwiml/fwi_training_runs/<your_fixed_theta_run>/best_model.pt"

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

BASE_SCRIPT="train_vantassel_spectrogram_2dcnn_learnable_stft_section4_optimize_ssim.py"
PY_SCRIPT="train_vantassel_spectrogram_2dcnn_learnable_stft_section4_best.py"
RUN_NAME="vb2025_spec2d_section4_BEST_psd_snr_noise_$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="/projects/genfwiml/fwi_training_runs/${RUN_NAME}"
mkdir -p "${OUTPUT_DIR}"

echo "============================================================"
echo "VB2025 Section-4 learnable STFT | improved recipe"
echo "Job ID    : ${SLURM_JOB_ID:-NA}"
echo "Node      : ${SLURMD_NODENAME:-NA}"
echo "Start     : $(date)"
echo "Python    : $(which python)"
python --version
python - <<'PYGPU'
import h5py, numpy, scipy, torch, matplotlib
print('packages OK | torch', torch.__version__, '| CUDA', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
PYGPU
nvidia-smi || true
echo "Output    : ${OUTPUT_DIR}"
echo "============================================================"

test -d "${TRAIN_DIR}"
test -d "${VAL_DIR}"
test -d "${TEST_DIR}"
test -f "${BASE_SCRIPT}"   # required: the new script imports it
test -f "${PY_SCRIPT}"
test -f "${REAL_FIELD_RAW}"
test -f "${REAL_FIELD_LISOUSI}"
test -f "${PSD_CSV}"
test -f "${SNR_CSV}"

EXTRA_ARGS=()
if [[ -n "${INIT_CKPT}" ]]; then
    test -f "${INIT_CKPT}"
    EXTRA_ARGS+=(--init_checkpoint "${INIT_CKPT}")
fi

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
    --spec_nperseg 384 \
    --spec_noverlap 352 \
    --spec_nfft 384 \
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
    --alpha 0.125 \
    --theta_initial 96 \
    --theta_min 64 \
    --theta_lr 0.01 \
    --theta_freeze_epochs 1 \
    --fixed_frames 24 \
    --lambda_mae 0.5 \
    --ema_decay 0.998 \
    --grad_clip 5.0 \
    --warmup_epochs 2 \
    --min_lr_frac 0.02 \
    --theta_min_lr_frac 1 \
    --time_budget_minutes 100 \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

echo "============================================================"
echo "Section-4 improved run complete: $(date)"
echo "Output: ${OUTPUT_DIR}"
echo "============================================================"
