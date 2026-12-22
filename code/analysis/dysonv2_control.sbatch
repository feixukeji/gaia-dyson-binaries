#!/bin/bash
#SBATCH -J tsg_dv2_ctrl2
#SBATCH -p day
#SBATCH -c 1
#SBATCH --mem=32G
#SBATCH -t 2:00:00
#SBATCH -o /path/to/out/tmp/logs/%x_%j.out
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /tmp
python -I -u /path/to/project/scripts/dysonv2_control.py dr4
