#!/bin/bash
# dysonv2 vetting downloads (nohup, compute node; one stream per archive): positions (ESA TAP) -> Gaia DR3 cones (VizieR from the start of the list, ESA from its end),
# Legacy Surveys cones (NOIRLab Data Lab), unWISE cutouts (unwise.me), CatWISE2020 cones (IRSA).  Each script is resumable; a second pass retries failures.
# When all streams have ended: marker vet/DOWNLOADED, then scripts/dysonv2vet_chain.sh is called (submits the SLURM photometry / report chain).
PY=python
S=/path/to/project/scripts
V=/path/to/out/sonnet/dysonv2/vet
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /tmp
run() { nice -n 10 ionice -c3 $PY -I -u $S/dysonv2vet_$1.py >> $V/dl/$1.log 2>&1; }
for pass in 1 2; do
  run fetch_pos
  ( run fetch_gaia; ) &
  ( run fetch_gaia_esa; ) &
  ( run fetch_ls; ) &
  ( run fetch_unwise; ) &
  ( run fetch_catwise; ) &
  wait
  echo "pass $pass done $(date)" >> $V/dl/driver.log
done
touch $V/DOWNLOADED
bash $S/dysonv2vet_chain.sh >> $V/dl/driver.log 2>&1
