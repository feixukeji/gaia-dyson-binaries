#!/bin/bash
# dysonv2 vetting chain after the downloads (called by dysonv2vet_download.sh; can be rerun by hand, every step is resumable):
# forced photometry (SLURM array, waited for with sbatch --wait) -> classes -> limits -> diagnostics -> chance blends -> SIMBAD (only if the service answers) ->
# classes / diagnostics again -> paper layer (SLURM).  Log: vet/dl/driver.log.  Marker at the end: vet/CHAIN_DONE.
PY=python
S=/path/to/project/scripts
W=/path/to/out/sonnet/dysonv2
V=$W/vet
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /tmp
rm -f $V/CHAIN_DONE
run() { echo "== $(date) $*"; nice -n 10 $PY -I -u $S/"$@" || echo "STEP FAILED: $*"; }
echo "== $(date) phot"; sbatch --wait $S/dysonv2vet_phot.sbatch || echo "STEP FAILED: phot"
run dysonv2vet_report.py
run dysonv2_limits.py dr4
run dysonv2_diag.py fetch
run dysonv2_diag.py calc
run dysonv2vet_blend.py prep
run dysonv2vet_blend.py fetch
run dysonv2vet_blend.py calc
if curl -s -L -m 40 -A tap-client/1.0 https://simbad.cfa.harvard.edu/simbad/sim-tap/sync --data-urlencode REQUEST=doQuery --data-urlencode LANG=ADQL --data-urlencode FORMAT=csv \
     --data-urlencode "QUERY=SELECT TOP 1 main_id FROM basic" | grep -q '^main_id'; then
  run dysonv2vet_fetch_simbad.py; run dysonv2vet_report.py; run dysonv2_diag.py calc
else echo "SIMBAD not answering: skipped"; fi
echo "== $(date) paper"; sbatch --wait $S/dysonv2_paper.sbatch || echo "STEP FAILED: paper"
run dysonv2_summary.py
touch $V/CHAIN_DONE
echo "== $(date) chain done"
