"""dysondr4vet download 0: DR3 positions and proper motions of the targets (targets.csv key = Gaia DR3 source_id).
Gaia archive TAP sync (gaiadr3.gaia_source, source_id IN (...), 200 per request) with a hard timeout; ids not answered are
retried through the CDS VizieR mirror (I/355/gaiadr3, Source = id).  Output out/sonnet/dysondr4vet/positions.csv
(key, ra, dec, pmra, pmdec, parallax, src) and dl/pos_failed.log.  Resumable (positions.csv is rewritten after every request)."""
import sys, os, io
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dysonv2vet_lib as L
import dysonv2vet_net as N

FO = f'{L.OUT}/positions.csv'
T = pd.read_csv(f'{L.OUT}/targets.csv')
P = pd.read_csv(FO) if os.path.exists(FO) else pd.DataFrame(columns=['key', 'ra', 'dec', 'pmra', 'pmdec', 'parallax', 'src'])
todo = [int(k) for k in T.key if k not in set(P.key)]
print(len(todo), 'to fetch', flush=True)
for i in range(0, len(todo), 100):
    ids = todo[i:i + 100]
    q = ('SELECT source_id, ra, dec, pmra, pmdec, parallax FROM gaiadr3.gaia_source WHERE source_id IN (' + ','.join(map(str, ids)) + ')')
    code, body = N.get_retry('https://gea.esac.esa.int/tap-server/tap/sync', rounds=3, pause=20, timeout=180, method='POST',
                             params=[('REQUEST', 'doQuery'), ('LANG', 'ADQL'), ('FORMAT', 'csv'), ('QUERY', q)])
    got = pd.DataFrame()
    if code == 200 and body.startswith(b'source_id'):
        got = pd.read_csv(io.BytesIO(body)).rename(columns={'source_id': 'key'}); got['src'] = 'gaia_archive'
    print(i, len(ids), 'got', len(got), flush=True)
    P = pd.concat([P, got], ignore_index=True)
    P.to_csv(FO, index=False)
miss = [int(k) for k in T.key if k not in set(P.key)]
for k in miss:
    code, body = N.get_retry('https://vizier.cfa.harvard.edu/viz-bin/asu-tsv', rounds=2, pause=10, timeout=60,
                             params=[('-source', 'I/355/gaiadr3'), ('Source', str(k)), ('-out', 'Source,RA_ICRS,DE_ICRS,pmRA,pmDE,Plx'), ('-out.max', '5'), ('-out.form', '|')])
    if code == 200:
        rows = [l for l in body.decode().splitlines() if l and not l.startswith('#')]
        for l in rows[3:]:
            f = [x.strip() for x in l.split('|')]
            if f[0] == str(k):
                P = pd.concat([P, pd.DataFrame([dict(key=k, ra=float(f[1]), dec=float(f[2]), pmra=float(f[3]) if f[3] else np.nan, pmdec=float(f[4]) if f[4] else np.nan,
                                                     parallax=float(f[5]) if f[5] else np.nan, src='vizier')])], ignore_index=True)
    P.to_csv(FO, index=False)
miss = [int(k) for k in T.key if k not in set(P.key)]
open(f'{L.OUT}/dl/pos_failed.log', 'w').write('\n'.join(map(str, miss)) + ('\n' if miss else ''))
print('positions', len(P), 'of', len(T), '; missing', len(miss))
