"""dysonv2 stage g (selection part): which v2 candidates have v1 vetting results and which need new vetting.

Candidates = clean-excess systems consistent with a complete or partial sphere at an allowed temperature (E_dr4.parquet, cons = full | partial).
Reuse    : the v1 verdicts (out/sonnet/dysondr4vet/verdicts_dr4.csv: unWISE forced photometry, Legacy Surveys Tractor verdict, 50 own-scene injections per neighbour verdict) are reused for every
           candidate with a v1 photometric verdict (deciding_source LS or unWISE), matched on the Gaia DR4 source_id.
New rule : closed as 'excess from neighbours' only if the unWISE verdict is 'excess from neighbours' AND the Legacy Surveys verdict is not 'excess on the star' AND none of the 50 own-scene injections
           was misattributed (inj_false_calls == 0 with inj_n >= 50).  Other classes as in v1: open: excess on the star / undeterminable / neighbours, not calibrated.
           The Roche step of v1 is part of the candidate selection in v2 (consistency only at allowed temperatures), so no separate Roche closure appears here.
Output   : vet_classes_dr4.csv (source_id, dr3_source_id, cls, ..., class, reason) with class in {closed (neighbours, calibrated), open: excess on the star, open: undeterminable,
           open: neighbours, not calibrated, pending (new vetting needed), pending (injections needed)}; vet_new_dr4.csv (the pending systems: columns of out/sonnet/dysondr4vet/targets.csv);
           counts_vetlist.json, vet/targets.csv (the new targets in the format of the v1 vetting scripts).   Usage: python -I dysonv2_vetlist.py"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, '/path/to/project/scripts')
import dysonv2_ana as A

R = '/path/to/out'
WORK = A.WORK
E = pd.read_parquet(f'{WORK}/E_dr4.parquet')
C = E[(E.full | E.partial).values].reset_index(drop=True)
C['cls'] = np.where(C.full, 'full', 'partial')
V = pd.read_csv(f'{R}/sonnet/dysondr4vet/verdicts_dr4.csv')
phot = V[V.deciding_source.isin(['LS', 'unWISE'])].drop_duplicates('source_id')
M = C.merge(phot[['source_id', 'ls_verdict', 'unwise_verdict', 'deciding_source', 'deciding_verdict', 'inj_false_calls', 'inj_n', 'w1mw3', 'e_w1mw3', 'simbad_main_id', 'simbad_otype']],
            on='source_id', how='left')
has = M.deciding_source.notna().values
cls = np.full(len(M), 'pending (new vetting needed)', dtype=object); why = np.full(len(M), 'no v1 photometric verdict', dtype=object)
dv = M.deciding_verdict.values; uw = M.unwise_verdict.values; ls = M.ls_verdict.values
inj_ok = (M.inj_n.fillna(0).values >= 50)
nb_unwise = (uw == 'excess from neighbours')
closed = has & nb_unwise & (ls != 'excess on the star') & inj_ok & (M.inj_false_calls.fillna(1).values == 0)
cls[has & (dv == 'excess on the star')] = 'open: excess on the star'; why[has & (dv == 'excess on the star')] = 'deciding verdict: on the star'
cls[has & (dv == 'unclear')] = 'open: undeterminable'; why[has & (dv == 'unclear')] = 'deciding verdict: unclear'
m_nb = has & ((dv == 'excess from neighbours') | nb_unwise) & (dv != 'excess on the star')
cls[m_nb] = 'open: neighbours, not calibrated'; why[m_nb] = 'neighbour verdict, closure rule not met'
cls[m_nb & ~inj_ok & (ls != 'excess on the star')] = 'pending (injections needed)'; why[m_nb & ~inj_ok & (ls != 'excess on the star')] = 'neighbour verdict without 50 own-scene injections'
cls[closed] = 'closed (neighbours, calibrated)'; why[closed] = 'unWISE neighbours, LS not on star, 0 of 50 injections misattributed'
# 'on the star' by LS while unWISE says neighbours: open on the star (the deciding verdict)
M['class'] = cls; M['reason'] = why
M.drop(columns=[c for c in M.columns if c.startswith(('f95_',))]).to_csv(f'{WORK}/vet_classes_dr4.csv', index=False)
new = M[M['class'].str.startswith('pending')]
tcols = ['source_id', 'dr3_source_id', 'cls', 'ra', 'dec', 'b', 'pmra', 'pmdec', 'w1mpro', 'w1mpro_error', 'w3mpro', 'w3mpro_error']
new[[c for c in tcols if c in new.columns]].rename(columns={'dr3_source_id': 'key'}).to_csv(f'{WORK}/vet_new_dr4.csv', index=False)
cnt = dict(n_candidates=int(len(M)), n_full=int((M.cls == 'full').sum()), n_partial=int((M.cls == 'partial').sum()), n_with_v1_verdict=int(has.sum()),
           classes={k: int(v) for k, v in M['class'].value_counts().items()}, n_new_to_vet=int(len(new)), n_new_with_dr3_id=int(new.dr3_source_id.notna().sum()),
           n_new_highb=int((new.b.abs() > 10).sum()),
           n_old_closed_roche_in_v1=int(V[V.final_class == 'closed (Roche)'].source_id.isin(M.source_id).sum()), n_v1_candidates=int(len(V)))
os.makedirs(f'{WORK}/vet', exist_ok=True)
T = new[[c for c in tcols if c in new.columns]].rename(columns={'dr3_source_id': 'key'}).rename(columns={'ra': 'ra0', 'dec': 'dec0'})
T = T[T.key.notna()].drop_duplicates('key'); T['key'] = T.key.astype('int64'); T['tags'] = 'dr4'
T.to_csv(f'{WORK}/vet/targets.csv', index=False)          # format of out/sonnet/dysondr4vet/targets.csv, for the copied scripts scripts/dysonv2vet_*.py (OUT = out/sonnet/dysonv2/vet)
json.dump(cnt, open(f'{WORK}/counts_vetlist.json', 'w'), indent=1); print(json.dumps(cnt, indent=1))
