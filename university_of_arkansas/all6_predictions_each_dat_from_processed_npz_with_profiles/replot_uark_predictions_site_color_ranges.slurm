#!/bin/bash
#SBATCH -J replot_uark_ranges
#SBATCH --partition=normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:10:00
#SBATCH --account=miss
#SBATCH --mail-type=END,FAIL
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
export PYTHONWARNINGS="default"

module purge
module load python3
source /home/ahmadimh1998/.venvs/irfeat/bin/activate

PY_SCRIPT="/projects/genfwiml/meysam/university_of_arkansas/all6_predictions_each_dat_from_processed_npz_with_profiles/replot_uark_predictions_site_color_ranges.py"

INPUT_ROOT="/projects/genfwiml/meysam/university_of_arkansas/all6_predictions_each_dat_from_processed_npz_with_profiles"
OUTPUT_ROOT="/projects/genfwiml/meysam/university_of_arkansas/all6_predictions_each_dat_from_processed_npz_with_profiles_site_ranges"

# 0 = all samples. Use 2 for a quick test.
MAX_SAMPLES_PER_SITE=0

SAVE_PDF=1
DPI=300

check_file () {
  if [[ ! -f "$1" ]]; then
    echo "ERROR: missing file: $1"
    exit 1
  fi
}

check_dir () {
  if [[ ! -d "$1" ]]; then
    echo "ERROR: missing directory: $1"
    exit 1
  fi
}

echo "============================================================"
echo "Replot UArk predictions with site-specific color ranges"
echo "Job ID      : ${SLURM_JOB_ID:-NA}"
echo "Job name    : ${SLURM_JOB_NAME:-NA}"
echo "Node        : ${SLURMD_NODENAME:-NA}"
echo "Working dir : $PWD"
echo "Start time  : $(date)"
echo "Python      : $(which python)"
python --version
echo "============================================================"

echo "Input root  : ${INPUT_ROOT}"
echo "Output root : ${OUTPUT_ROOT}"
echo "Ranges:"
echo "  cerec   : 100 to 800 m/s"
echo "  gregg   : 80 to 600 m/s"
echo "  osceola : 100 to 150 m/s"
echo "============================================================"

check_file "${PY_SCRIPT}"
check_dir "${INPUT_ROOT}"
check_file "${INPUT_ROOT}/cerec/cerec_all6_predictions_all_dat_files.npz"
check_file "${INPUT_ROOT}/gregg/gregg_all6_predictions_all_dat_files.npz"
check_file "${INPUT_ROOT}/osceola/osceola_all6_predictions_all_dat_files.npz"

if [[ "${SAVE_PDF}" == "1" ]]; then
  PDF_FLAG="--save_pdf"
else
  PDF_FLAG=""
fi

python -u "${PY_SCRIPT}" \
  --input_root "${INPUT_ROOT}" \
  --output_root "${OUTPUT_ROOT}" \
  --sites cerec gregg osceola \
  --max_samples_per_site "${MAX_SAMPLES_PER_SITE}" \
  --dpi "${DPI}" \
  ${PDF_FLAG}

echo "============================================================"
echo "Replot complete"
echo "End time: $(date)"
echo "Results saved under: ${OUTPUT_ROOT}"
echo "============================================================"
