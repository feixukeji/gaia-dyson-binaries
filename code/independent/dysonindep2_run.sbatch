#!/bin/bash
#SBATCH -J tsg_dysonindep2
#SBATCH -p day
#SBATCH -A pi_cmu2
#SBATCH -c 2
#SBATCH --mem=5G
#SBATCH -t 02:00:00
#SBATCH -o /path/to/out/tmp/logs/%x_%j.out

# Run one paper-derived stage on the supplied Parquets and write under exec_dysonindep2.
set -euo pipefail
cd /path/to/project
unset PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMBA_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
python=python
case "$1" in
    photosphere|sample) exec "$python" -u scripts/dysonindep2_catalogue.py "$1" ;;
    evaluate) exec "$python" -u scripts/dysonindep2_evaluate.py ;;
    gaussian|real_fixed|real_allowed) exec "$python" -u scripts/dysonindep2_injections.py "$1" ;;
    report) exec "$python" -u scripts/dysonindep2_report.py ;;
    *) echo "Unknown stage: $1" >&2; exit 2 ;;
esac
