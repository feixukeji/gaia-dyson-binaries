#!/bin/bash
#SBATCH -J tsg_dv2_vphot
#SBATCH -p day
#SBATCH -c 1
#SBATCH --mem=8G
#SBATCH -t 6:00:00
#SBATCH --array=0-15
#SBATCH -o /path/to/out/tmp/logs/%x_%j.out
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /tmp
python -I -u /path/to/project/scripts/dysonv2vet_phot.py $SLURM_ARRAY_TASK_ID 16
