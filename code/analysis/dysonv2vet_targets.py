"""dysonv2 vetting, target list.  Adds to vet/targets.csv (written by dysonv2_vetlist.py: candidates without a v1 photometric verdict) every candidate with a v1
neighbour verdict (Legacy Surveys or unWISE 'excess from neighbours') that has fewer than 50 v1 own-scene injections, and links the v1 downloads of these keys
(out/sonnet/dysondr4vet/dl) into vet/dl so that they are not fetched again.  Usage: python -I dysonv2vet_targets.py"""
import os, glob, json
import pandas as pd

R = '/path/to/out/sonnet'
W = f'{R}/dysonv2'
V1 = f'{R}/dysondr4vet'
NB = 'excess from neighbours'
T = pd.read_csv(f'{W}/vet/targets.csv')
V = pd.read_csv(f'{W}/vet_classes_dr4.csv', low_memory=False)
inj = [json.loads(l) for f in glob.glob(f'{V1}/phot/inj_[0-9]*.jsonl') for l in open(f) if l.strip()]
n50 = pd.DataFrame(inj).query("status == 'ok'").groupby('key').size()
m = V.deciding_source.notna() & ((V.ls_verdict == NB) | (V.unwise_verdict == NB))
add = V[m & (V.dr3_source_id.map(n50).fillna(0) < 50)]
A = add[['source_id', 'dr3_source_id', 'cls', 'ra', 'dec', 'b', 'pmra', 'pmdec', 'w1mpro', 'w1mpro_error', 'w3mpro', 'w3mpro_error']].rename(
    columns={'dr3_source_id': 'key', 'ra': 'ra0', 'dec': 'dec0'})
A['key'] = A.key.astype('int64'); A['tags'] = 'dr4'
A = A[~A.key.isin(T.key)]
T = pd.concat([T, A], ignore_index=True)
assert T.key.is_unique
T.to_csv(f'{W}/vet/targets.csv', index=False)
n = 0
for k, ra_dec in zip(T.key, T.key):
    for d, e in (('gaia', 'tsv.gz'), ('gaia_dl', 'csv.gz'), ('gaia_esa', 'csv.gz'), ('ls', None), ('catwise', None)):
        files = [f'{k}_dr10.csv', f'{k}_dr9.csv'] if d == 'ls' else [f'{k}.csv' if d == 'catwise' else f'{k}.{e}']
        for f in files:
            s, t = f'{V1}/dl/{d}/{f}', f'{W}/vet/dl/{d}/{f}'
            if os.path.exists(s) and not os.path.exists(t):
                os.makedirs(os.path.dirname(t), exist_ok=True); os.symlink(s, t); n += 1
P = pd.read_csv(f'{V1}/positions.csv').drop_duplicates('key')
P = P[P.key.isin(T.key)]
fo = f'{W}/vet/positions.csv'
if os.path.exists(fo):
    P = pd.concat([pd.read_csv(fo), P]).drop_duplicates('key')
P.to_csv(fo, index=False)
os.makedirs(f'{W}/vet/dl/unwise_cut', exist_ok=True)
for r in P[P.key.isin(T.key)].itertuples():
    for b in (1, 3):
        d = f'{r.ra:.5f}_{r.dec:+.5f}_w{b}'
        s, t = f'{V1}/dl/unwise_cut/{d}', f'{W}/vet/dl/unwise_cut/{d}'
        if os.path.isdir(s) and not os.path.exists(t):
            os.symlink(s, t); n += 1
print(f'targets {len(T)} (added {len(A)} v1 neighbour-verdict systems without 50 injections: {A.source_id.tolist()}); linked v1 downloads {n}; positions reused {len(P)}')
