#!/bin/bash
# Rebuilds every number, figure and table of the paper from the v2 analysis outputs (out/sonnet/dysonv2/; produced by scripts/dysonv2_*.py through the SLURM chain of
# scripts/dysonv2_chain_*.sh).  Light work (reads result tables; about 1 min): run on a compute node.
# Order: prep (reduced quality-sample tables) -> numbers (numbers.tex, numbers_list.csv, macros_missing.md, text_claims.md) -> figures and tables.
set -e
PY=python
cd /tmp
D=/path/to/project/paper/dyson
$PY -I $D/prep.py all
$PY -I $D/numbers.py
$PY -I $D/numbers_lead.py
for f in fig_sample fig_excl_T fig_sed fig_inject fig_shuffle fig_limits tab_excl tab_onstar tab_release tab_robust tab_control tab_classIII; do $PY -I $D/$f.py; done
echo "paper layer regenerated"
