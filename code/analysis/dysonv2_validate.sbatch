#!/bin/bash
#SBATCH -J tsg_dv2_val
#SBATCH -p day
#SBATCH -c 1
#SBATCH --mem=16G
#SBATCH -t 03:00:00
#SBATCH -o /path/to/out/tmp/logs/%x_%j.out
cd /tmp
python -I -u /path/to/project/scripts/dysonv2_validate.py 1
