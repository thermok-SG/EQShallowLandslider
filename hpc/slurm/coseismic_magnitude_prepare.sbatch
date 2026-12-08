#!/bin/bash
#SBATCH --job-name=coseismic-prepare
#SBATCH --partition=cpu_shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=01:00:00

set -euo pipefail

PROJECT_DIR="${EQSL_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-}}"
RESEARCH_DIR="${SHALLOW_LANDSLIDER_RESEARCH_ROOT:-}"
CONDA_ENV="${CONDA_ENV:-landlab_dev}"
if [[ -z "${PROJECT_DIR}" || ! -f "${PROJECT_DIR}/hpc/prepare_coseismic_kde.py" ]]; then
  echo "Submit from the EQShallowLandslider root or export EQSL_PROJECT_DIR." >&2
  exit 1
fi
PROJECT_DIR="$(cd -- "${PROJECT_DIR}" && pwd)"
if [[ -z "${RESEARCH_DIR}" ]]; then
  RESEARCH_DIR="$(cd -- "${PROJECT_DIR}/.." && pwd)/ShallowLandslider-research"
fi
WORKSPACE="${EQSL_WORKSPACE:-${PROJECT_DIR}/hpc/workspace}"
REGION_CONFIG="${REGION_CONFIG:-${PROJECT_DIR}/hpc/configs/coseismic_magnitude_regions.json}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${WORKSPACE}/runs/coseismic_magnitude/factorial}"

module load conda
conda activate "${CONDA_ENV}"

export SHALLOW_LANDSLIDER_ROOT="${PROJECT_DIR}"
export EQSL_WORKSPACE="${WORKSPACE}"
export PYTHONPATH="${PROJECT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python -u "${PROJECT_DIR}/hpc/prepare_coseismic_kde.py" \
  --project-root "${PROJECT_DIR}" \
  --inventory "${WORKSPACE}/input_data/nepal/measuredLandslides_all.csv" \
  --zonal-stats "${WORKSPACE}/input_data/nepal/measuredLandslides_all_ZonalStats.csv" \
  --bundle "${WORKSPACE}/input_data/nepal/measured_data.pkl"

python -u "${RESEARCH_DIR}/experiments/coseismic-magnitude/scripts/run_coseismic_magnitude_experiment.py" \
  --output-root "${OUTPUT_ROOT}" \
  --region-config "${REGION_CONFIG}" \
  --dry-run
