#!/bin/bash
# dysonv2: submitted by dysonv2_fetch_stars.py when STARS_DOWNLOADED is written; assembles stars_noorbit.parquet (the merge job of the download chain does the same and exits if STARS_READY exists).
sbatch --parsable -p day,scavenge --requeue -J tsg_dv2_merge2 -c 2 --mem=24G -t 03:00:00 -o /path/to/out/tmp/logs/%x_%j.out /path/to/project/scripts/dysonv2_merge.sbatch
