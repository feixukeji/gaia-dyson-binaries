#!/bin/bash
# dysonv2: stages b and c (one solution per source, masses). Submitted once by dysonv2_fetch_stars.py when extra_dr4.parquet and extra_dr3.parquet exist.
# Writes out/sonnet/dysonv2/jobs_bc.txt (job ids).  All jobs: python -I from /tmp.
O=/path/to/out/sonnet/dysonv2
LOG=/path/to/out/tmp/logs
PY="python -I -u"; SC=/path/to/project/scripts
sb() { sbatch --parsable -p day,scavenge --requeue -o $LOG/%x_%j.out "$@"; }
p4=$(sb -J tsg_dv2_prep4 -c 1 --mem=16G -t 02:00:00 --wrap "cd /tmp; $PY $SC/dysonv2_prep.py dr4")
p3=$(sb -J tsg_dv2_prep3 -c 1 --mem=8G -t 01:00:00 --wrap "cd /tmp; $PY $SC/dysonv2_prep.py dr3")
c4=$(sb -J tsg_dv2_core4 -c 1 --mem=6G -t 01:30:00 --array=0-7 --dependency=afterok:$p4 --wrap "cd /tmp; $PY $SC/dysonv2_core.py dr4 shards \$SLURM_ARRAY_TASK_ID 8")
c3=$(sb -J tsg_dv2_core3 -c 1 --mem=6G -t 01:00:00 --array=0-1 --dependency=afterok:$p3 --wrap "cd /tmp; $PY $SC/dysonv2_core.py dr3 shards \$SLURM_ARRAY_TASK_ID 2")
m4=$(sb -J tsg_dv2_cmerge4 -c 2 --mem=40G -t 02:00:00 --dependency=afterok:$c4 --wrap "cd /tmp; $PY $SC/dysonv2_core.py dr4 merge")
m3=$(sb -J tsg_dv2_cmerge3 -c 1 --mem=16G -t 01:00:00 --dependency=afterok:$c3 --wrap "cd /tmp; $PY $SC/dysonv2_core.py dr3 merge")
echo "prep4 $p4 prep3 $p3 core4 $c4 core3 $c3 merge4 $m4 merge3 $m3" | tee $O/jobs_bc.txt
echo "$m4 $m3" > $O/jobs_bc_merge_ids.txt
