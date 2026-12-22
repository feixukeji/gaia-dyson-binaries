#!/bin/bash
#SBATCH -J tsg_dv2_dl
#SBATCH -p day
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -t 12:00:00
#SBATCH -o /path/to/out/tmp/logs/%x_%j.out
# dysonv2: archive downloads (one sequential stream). Idempotent: resumes from dl_stars/part; ends at once when everything is done.
# usage: sbatch dysonv2_fetch.sbatch [extra,download]
O=/path/to/out/sonnet/dysonv2
cd /tmp
if [ -f $O/STARS_DOWNLOADED ] && [ -f $O/extra_dr4.parquet ] && [ -f $O/extra_dr3.parquet ]; then echo "nothing to do"; exit 0; fi
nice -n 19 python -I -u /path/to/project/scripts/dysonv2_fetch_stars.py ${1:-extra,download}
