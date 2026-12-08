#!/bin/bash
#SBATCH --job-name=coseismic-collate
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
if [[ -z "${PROJECT_DIR}" || ! -d "${PROJECT_DIR}/components" ]]; then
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

python -u "${RESEARCH_DIR}/experiments/coseismic-magnitude/scripts/run_coseismic_magnitude_experiment.py" \
  --output-root "${OUTPUT_ROOT}" \
  --region-config "${REGION_CONFIG}" \
  --collate-only
