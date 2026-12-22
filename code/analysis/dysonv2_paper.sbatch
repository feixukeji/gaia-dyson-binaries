#!/bin/bash
#SBATCH -J tsg_dv2_paper2
#SBATCH -p day
#SBATCH -c 1
#SBATCH --mem=24G
#SBATCH -t 1:00:00
#SBATCH -o /path/to/out/tmp/logs/%x_%j.out
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
bash /path/to/project/paper/dyson/run_all.sh
