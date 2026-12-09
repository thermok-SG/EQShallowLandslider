#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${EQSL_PROJECT_DIR:-$(cd -- "${SCRIPT_DIR}/.." && pwd)}"
WORKSPACE="${EQSL_WORKSPACE:-${PROJECT_DIR}/hpc/workspace}"
REGION_CONFIG="${REGION_CONFIG:-${PROJECT_DIR}/hpc/configs/coseismic_magnitude_regions.json}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${WORKSPACE}/runs/coseismic_magnitude/factorial}"
LOG_DIR="${WORKSPACE}/logs/coseismic_magnitude"
LAUNCHER="${PROJECT_DIR}/hpc/coseismic_magnitude/run_coseismic_magnitude_experiment.py"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MAX_CONCURRENT="${MAX_CONCURRENT:-4}"
POST_MONSOONS="${POST_MONSOONS:-4}"
FORCE="${FORCE:-0}"

for required in "${LAUNCHER}" "${REGION_CONFIG}"; do
  if [[ ! -f "${required}" ]]; then
    echo "Missing required file: ${required}" >&2
    exit 1
  fi
done
if [[ ! -e "${WORKSPACE}" ]]; then
  echo "Missing hpc/workspace; run hpc/setup_workspace.sh first." >&2
  exit 1
fi

mkdir -p "${LOG_DIR}" "${OUTPUT_ROOT}"
export EQSL_PROJECT_DIR="${PROJECT_DIR}"
export EQSL_WORKSPACE="${WORKSPACE}"
export REGION_CONFIG OUTPUT_ROOT POST_MONSOONS FORCE

# Resolve and validate every configured production DEM before creating a Slurm
# dependency chain. Suppress the launcher command listing on a successful check.
"${PYTHON_BIN}" "${LAUNCHER}" \
  --output-root "${OUTPUT_ROOT}" \
  --region-config "${REGION_CONFIG}" \
  --dry-run >/dev/null

if [[ -z "${ARRAY_RANGE:-}" ]]; then
  region_count=$("${PYTHON_BIN}" -c \
    'import json,sys; print(len(json.load(open(sys.argv[1]))))' \
    "${REGION_CONFIG}")
  if [[ ! "${region_count}" =~ ^[1-9][0-9]*$ ]]; then
    echo "Could not determine a positive region count: ${region_count}" >&2
    exit 2
  fi
  ARRAY_RANGE="0-$((region_count - 1))%${MAX_CONCURRENT}"
fi

cd "${PROJECT_DIR}"
prepare_submission=$(sbatch --parsable \
  --output="${LOG_DIR}/%x-%j.out" \
  --error="${LOG_DIR}/%x-%j.err" \
  hpc/slurm/coseismic_magnitude_prepare.sbatch)
prepare_job_id="${prepare_submission%%;*}"

array_submission=$(sbatch --parsable \
  --dependency="afterok:${prepare_job_id}" \
  --array="${ARRAY_RANGE}" \
  --output="${LOG_DIR}/%x-%A_%a.out" \
  --error="${LOG_DIR}/%x-%A_%a.err" \
  hpc/slurm/coseismic_magnitude_array.sbatch)
array_job_id="${array_submission%%;*}"

collate_submission=$(sbatch --parsable \
  --dependency="afterok:${array_job_id}" \
  --output="${LOG_DIR}/%x-%j.out" \
  --error="${LOG_DIR}/%x-%j.err" \
  hpc/slurm/coseismic_magnitude_collate.sbatch)
collate_job_id="${collate_submission%%;*}"

echo "KDE preparation job: ${prepare_job_id}"
echo "Factorial array job: ${array_job_id} (${ARRAY_RANGE})"
echo "Collation job: ${collate_job_id}"
echo "Output directory: ${OUTPUT_ROOT}"
echo "Log directory: ${LOG_DIR}"
