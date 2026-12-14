#!/bin/bash
#SBATCH --job-name=real_ai_6models_v2
#SBATCH --account=miss
#SBATCH --partition=l40s_normal_q
#SBATCH --qos=fal_l40s_normal_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=/projects/genfwiml/meysam/real_field_ai_predictions_arrays_1_to_7/slurm_%j.out
#SBATCH --error=/projects/genfwiml/meysam/real_field_ai_predictions_arrays_1_to_7/slurm_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=ahmadimh1998@vt.edu

set -euo pipefail

mkdir -p /projects/genfwiml/meysam/real_field_ai_predictions_arrays_1_to_7

source /home/ahmadimh1998/.venvs/irfeat/bin/activate

PY_SCRIPT=/projects/genfwiml/meysam/predict_real_arrays_6models_v2.py

if [[ ! -f "${PY_SCRIPT}" ]]; then
  echo "Missing Python script: ${PY_SCRIPT}"
  echo "Copy predict_real_arrays_6models_v2.py to /projects/genfwiml/meysam/ first."
  exit 1
fi

python "${PY_SCRIPT}" \
  --input_npz /projects/genfwiml/meysam/real_field_data_numpy/real_prediction_waveforms_model_independent.npz \
  --final_runs_root /projects/genfwiml/meysam/final_runs \
  --script_root /projects/genfwiml/meysam \
  --output_dir /projects/genfwiml/meysam/real_field_ai_predictions_arrays_1_to_7 \
  --sample_indices 0 1 2 3 4 5 6 \
  --array_labels "Array 1" "Array 2" "Array 3" "Array 4" "Array 5" "Array 6" "Array 7" \
  --hvsr_pattern "/projects/genfwiml/meysam/array_{array}_depth_profile.csv" \
  --overlay_hvsr \
  --device auto \
  --strict_load
