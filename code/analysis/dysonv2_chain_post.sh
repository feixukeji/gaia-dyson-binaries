#!/bin/bash
# dysonv2: stages a, d, e, f (photosphere relations from the stars without orbits, analysis, injections, control sample, robustness, shuffle) for DR4 and DR3.
# Submitted once by dysonv2_fetch_stars.py merge() after STARS_READY is written.  Depends on the core merges of dysonv2_chain_bc.sh (afterok).  Writes jobs_post.txt.
O=/path/to/out/sonnet/dysonv2
LOG=/path/to/out/tmp/logs
PY="python -I -u"; SC=/path/to/project/scripts
sb() { sbatch --parsable -p day,scavenge --requeue -o $LOG/%x_%j.out "$@"; }
if [ -f $O/jobs_bc_merge_ids.txt ]; then ids=$(cat $O/jobs_bc_merge_ids.txt | tr ' ' ':'); DEP="--dependency=afterok:$ids"; else DEP=""; fi
ph=$(sb -J tsg_dv2_phot -c 1 --mem=16G -t 01:00:00 $DEP --wrap "cd /tmp; $PY $SC/dysonv2_phot.py")
a4=$(sb -J tsg_dv2_ana4 -c 2 --mem=32G -t 04:00:00 --dependency=afterok:$ph --wrap "cd /tmp; $PY $SC/dysonv2_analyze.py dr4")
a3=$(sb -J tsg_dv2_ana3 -c 1 --mem=12G -t 01:30:00 --dependency=afterok:$ph --wrap "cd /tmp; $PY $SC/dysonv2_analyze.py dr3")
i4=$(sb -J tsg_dv2_inj4 -c 2 --mem=32G -t 08:00:00 --dependency=afterok:$a4 --wrap "cd /tmp; $PY $SC/dysonv2_inject.py dr4 all")
i3=$(sb -J tsg_dv2_inj3 -c 1 --mem=12G -t 03:00:00 --dependency=afterok:$a3 --wrap "cd /tmp; $PY $SC/dysonv2_inject.py dr3 all")
ct=$(sb -J tsg_dv2_ctrl -c 2 --mem=40G -t 06:00:00 --dependency=afterok:$a4 --wrap "cd /tmp; $PY $SC/dysonv2_control.py dr4")
ro=$(sb -J tsg_dv2_robust -c 1 --mem=32G -t 04:00:00 --array=0-14 --dependency=afterok:$a4 --wrap "cd /tmp; $PY $SC/dysonv2_robust.py dr4 \$SLURM_ARRAY_TASK_ID")
sh=$(sb -J tsg_dv2_shuf -c 1 --mem=32G -t 06:00:00 --dependency=afterok:$a4 --wrap "cd /tmp; $PY $SC/dysonv2_shuffle.py dr4")
vl=$(sb -J tsg_dv2_vetlist -c 1 --mem=16G -t 01:00:00 --dependency=afterok:$a4 --wrap "cd /tmp; $PY $SC/dysonv2_vetlist.py")
l4=$(sb -J tsg_dv2_lim4 -c 1 --mem=4G -t 00:30:00 --dependency=afterok:$i4:$vl --wrap "cd /tmp; $PY $SC/dysonv2_limits.py dr4")
l3=$(sb -J tsg_dv2_lim3 -c 1 --mem=4G -t 00:30:00 --dependency=afterok:$i3 --wrap "cd /tmp; $PY $SC/dysonv2_limits.py dr3")
sm=$(sb -J tsg_dv2_summary -c 1 --mem=4G -t 00:30:00 --dependency=afterany:$ct:$ro:$sh:$l4:$l3 --wrap "cd /tmp; $PY $SC/dysonv2_summary.py")
pp=$(sb -J tsg_dv2_paper -c 1 --mem=24G -t 01:00:00 --dependency=afterany:$sm --wrap "bash /path/to/project/paper/dyson/run_all.sh")
sm2=$(sb -J tsg_dv2_summary2 -c 1 --mem=4G -t 00:30:00 --dependency=afterany:$pp --wrap "cd /tmp; $PY $SC/dysonv2_summary.py")
echo "phot $ph ana4 $a4 ana3 $a3 inj4 $i4 inj3 $i3 control $ct robust $ro shuffle $sh vetlist $vl lim4 $l4 lim3 $l3 summary $sm paper $pp summary2 $sm2" | tee $O/jobs_post.txt
