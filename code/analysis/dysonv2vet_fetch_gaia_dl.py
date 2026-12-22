"""dysondr4vet download 1c: the same Gaia DR3 cones as dysonv2vet_fetch_gaia.py from NOIRLab Data Lab (gaia_dr3.gaia_source: source_id, ra, dec,
pmra, pmdec, phot_g_mean_mag), 12 positions per request (q3c_radial_query ... OR ...), rows assigned to each position by great-circle distance <= 95";
hard timeout 300 s (curl -m), retries; started after the Legacy Surveys stream (same archive) has finished and run from the END of the target list
(dr4-only systems, descending key) while the VizieR stream runs from the start; keys cached by any stream are skipped.  Cache dl/gaia_dl/<key>.csv.gz.
A cone with the star missing is not cached.  dl/gaia_dl_failed.log."""
import sys, os, gzip, io, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dysonv2vet_lib as L
import dysonv2vet_net as N
from dysonv2vet_fetch_ls import sep_arcsec, H, URL

D = f'{L.OUT}/dl/gaia_dl'; os.makedirs(D, exist_ok=True)
B = 12
RAD = 95.0
COLS = 'source_id, ra, dec, pmra, pmdec, phot_g_mean_mag'


def cached(k):
    return any(os.path.exists(f'{L.OUT}/dl/{d}/{k}.{e}') for d, e in (('gaia', 'tsv.gz'), ('gaia_esa', 'csv.gz'), ('gaia_dl', 'csv.gz')))


if __name__ == '__main__':
    T = pd.read_csv(f'{L.OUT}/targets.csv'); P = pd.read_csv(f'{L.OUT}/positions.csv').drop_duplicates('key').set_index('key')
    T = T.assign(p=T.tags.str.contains('repro30|dr3_').map({True: 0, False: 1})).sort_values(['p', 'key'], ascending=[False, False])
    todo = [k for k in T.key if k in P.index and not cached(k)]
    print(len(todo), 'to fetch', flush=True)
    fail = []
    for i in range(0, len(todo), B):
        ks = [k for k in todo[i:i + B] if not cached(k)]
        if not ks:
            continue
        pos = [(float(P.loc[k].ra), float(P.loc[k].dec)) for k in ks]
        where = ' OR '.join(f'q3c_radial_query(ra, dec, {ra!r}, {dec!r}, {RAD / 3600.0!r})' for ra, dec in pos)
        t0 = time.time()
        code, body = N.get_retry(URL, rounds=3, pause=30, timeout=300, headers=H, ok=lambda c, b: c == 200 and b.startswith(b'source_id,'),
                                 params=[('sql', f'SELECT {COLS} FROM gaia_dr3.gaia_source WHERE {where}'), ('ofmt', 'csv'), ('out', ''), ('async', 'false')])
        if code != 200:
            fail += ks; print('FAILED batch', i, flush=True); continue
        R = pd.read_csv(io.BytesIO(body))
        for k, (ra0, dec0) in zip(ks, pos):
            G = R[sep_arcsec(R.ra.values, R.dec.values, ra0, dec0) <= RAD]
            if k not in set(G.source_id):
                fail.append(k); print('STAR NOT IN CONE', k, flush=True); continue
            with gzip.open(f'{D}/{k}.csv.gz', 'wt') as fh:
                G.to_csv(fh, index=False)
        print(i + len(ks), 'of', len(todo), 'rows', len(R), f'{time.time() - t0:.0f}s', time.strftime('%H:%M:%S'), flush=True)
        time.sleep(1)
    open(f'{L.OUT}/dl/gaia_dl_failed.log', 'w').write('\n'.join(map(str, fail)) + ('\n' if fail else ''))
    print('finished; failed', len(fail))
