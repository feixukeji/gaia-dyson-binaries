#!/bin/bash
#SBATCH -J tsg_dv2_merge
#SBATCH -p day,scavenge
#SBATCH -c 2
#SBATCH --mem=24G
#SBATCH -t 03:00:00
#SBATCH -o /path/to/out/tmp/logs/%x_%j.out
# dysonv2: assemble the downloaded tiles into stars_noorbit.parquet, stars_noorbit_info.json, STARS_READY (exit 1 if the download is not complete)
O=/path/to/out/sonnet/dysonv2
cd /tmp
[ -f $O/STARS_READY ] && { echo "STARS_READY exists"; exit 0; }
[ -f $O/STARS_DOWNLOADED ] || { echo "download not complete"; exit 1; }
python -I -u /path/to/project/scripts/dysonv2_fetch_stars.py merge
[ -f $O/STARS_READY ]
