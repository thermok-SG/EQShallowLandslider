#!/bin/bash
#SBATCH --job-name=coseismic-factorial
#SBATCH --partition=cpu_shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=128G
#SBATCH --time=72:00:00

set -euo pipefail

PROJECT_DIR="${EQSL_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-}}"
CONDA_ENV="${CONDA_ENV:-landlab_dev}"
if [[ -z "${PROJECT_DIR}" || ! -d "${PROJECT_DIR}/components" ]]; then
  echo "Submit from the EQShallowLandslider root or export EQSL_PROJECT_DIR." >&2
  exit 1
fi
PROJECT_DIR="$(cd -- "${PROJECT_DIR}" && pwd)"
WORKSPACE="${EQSL_WORKSPACE:-${PROJECT_DIR}/hpc/workspace}"
REGION_CONFIG="${REGION_CONFIG:-${PROJECT_DIR}/hpc/configs/coseismic_magnitude_regions.json}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${WORKSPACE}/runs/coseismic_magnitude/factorial}"
POST_MONSOONS="${POST_MONSOONS:-4}"
FORCE="${FORCE:-0}"

# Do not let an interactive shell's active Conda markers confuse the module's
# batch-shell initialization.
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_PROMPT_MODIFIER CONDA_SHLVL
module load conda
conda activate "${CONDA_ENV}"

export SHALLOW_LANDSLIDER_ROOT="${PROJECT_DIR}"
export EQSL_PROJECT_DIR="${PROJECT_DIR}"
export EQSL_WORKSPACE="${WORKSPACE}"
export PYTHONPATH="${PROJECT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

mkdir -p "${OUTPUT_ROOT}"
LAUNCHER="${PROJECT_DIR}/hpc/coseismic_magnitude/run_coseismic_magnitude_experiment.py"
REGION_ID=$(python -c \
  'import json,sys; print(list(json.load(open(sys.argv[1])))[int(sys.argv[2])])' \
  "${REGION_CONFIG}" "${SLURM_ARRAY_TASK_ID}")
BRANCH_COUNT=$(python "${LAUNCHER}" \
  --region-config "${REGION_CONFIG}" \
  --regions "${REGION_ID}" \
  --print-branch-count)

echo "Running ${BRANCH_COUNT} sequential branches for ${REGION_ID}"
for ((branch_index = 0; branch_index < BRANCH_COUNT; branch_index++)); do
  command=(python -u "${LAUNCHER}" \
    --output-root "${OUTPUT_ROOT}" \
    --region-config "${REGION_CONFIG}" \
    --regions "${REGION_ID}" \
    --post-monsoons "${POST_MONSOONS}" \
    --branch-index "${branch_index}")
  if [[ "${FORCE}" == "1" ]]; then
    command+=(--force)
  fi
  "${command[@]}"
done
