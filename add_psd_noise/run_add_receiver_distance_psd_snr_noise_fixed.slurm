#!/bin/bash
#SBATCH -J add_psd_snr_noise
#SBATCH --partition=normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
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
# Add PSD-shaped, receiver-distance-scaled colored noise.
#
# H5 structure preserved:
#   input_root/training/*.hdf5
#   input_root/validation/*.hdf5
#   input_root/testing/*.hdf5
#
# Output has the same structure and filenames, only:
#   data_after_utils/waveforms_r30
# is replaced with noisy waveforms.
#
# Receiver geometry from the paper:
#   24 receivers, 12 on each side of the hit/source,
#   2 m spacing, offsets 1 to 23 m from the hit location.
#
# SNR definition used here:
#   --snr_definition signal_over_noise_linear
#
# This treats the CSV median column as SNR = signal_rms/noise_rms.
# Therefore: noise_rms = signal_rms / median.
# If your CSV median is SNR in dB, change it to:
#   --snr_definition signal_over_noise_db
# ============================================================

PY_SCRIPT="add_receiver_distance_psd_snr_noise_to_hdf5_fixed.py"

INPUT_ROOT="/projects/genfwiml/models_with_waveforms"
OUTPUT_ROOT="/projects/genfwiml/models_with_waveforms_psd_snr_noise_no_stacking"

PSD_CSV="/projects/genfwiml/meysam/global_representative_psd_comparison.csv"
SNR_CSV="/projects/genfwiml/meysam/snr_stats_by_distance.csv"

echo "============================================================"
echo "Add receiver-distance PSD/SNR colored noise to HDF5 waveform data"
echo "Job ID       : ${SLURM_JOB_ID:-NA}"
echo "Job name     : ${SLURM_JOB_NAME:-NA}"
echo "Node         : ${SLURMD_NODENAME:-NA}"
echo "Working dir  : $PWD"
echo "Start time   : $(date)"
echo "Python       : $(which python)"
python --version
echo "============================================================"

echo "Checking packages"
python - <<'PY'
import h5py, numpy, matplotlib
print("packages OK")
PY

echo "Input root  : ${INPUT_ROOT}"
echo "Output root : ${OUTPUT_ROOT}"
echo "PSD CSV     : ${PSD_CSV}"
echo "SNR CSV     : ${SNR_CSV}"
echo "Script      : ${PY_SCRIPT}"
echo "============================================================"

test -f "${PY_SCRIPT}"
test -d "${INPUT_ROOT}"
test -f "${PSD_CSV}"
test -f "${SNR_CSV}"

python -u "${PY_SCRIPT}" \
    --input_root "${INPUT_ROOT}" \
    --output_root "${OUTPUT_ROOT}" \
    --splits training validation testing \
    --psd_csv "${PSD_CSV}" \
    --snr_csv "${SNR_CSV}" \
    --waveform_dataset "data_after_utils/waveforms_r30" \
    --fs 1000 \
    --expected_receivers 24 \
    --expected_time 1000 \
    --receiver_distances_m 23 21 19 17 15 13 11 9 7 5 3 1 1 3 5 7 9 11 13 15 17 19 21 23 \
    --snr_definition signal_over_noise_linear \
    --psd_outside zero \
    --num_example_samples 4 \
    --example_receivers 0 10 11 12 13 23 \
    --freq_plot_max_hz 150 \
    --seed 7 \
    --overwrite

echo "============================================================"
echo "Noise generation complete"
echo "End time: $(date)"
echo "Noisy data saved in:"
echo "${OUTPUT_ROOT}"
echo "Diagnostics saved in:"
echo "${OUTPUT_ROOT}/diagnostics"
echo "============================================================"
