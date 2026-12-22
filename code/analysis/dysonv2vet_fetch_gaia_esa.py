"""dysondr4vet download 1b: the same Gaia DR3 cones as dysonv2vet_fetch_gaia.py (VizieR) from the ESA Gaia archive (gaiadr3.gaia_source, the ADQL cone of
dark_unwise_check.gaia(): CIRCLE of 95" around the exact DR3 position; TAP sync, curl hard timeout 120 s), run from the END of the target list while the VizieR
stream runs from the start; keys already cached by either stream are skipped.  Cache dl/gaia_esa/<key>.csv.gz.  A response with >= 2000 rows (possible row limit)
is not cached (left to VizieR).  Stops when the archive fails 5 times in a row (maintenance).  dl/gaia_esa_failed.log."""
import sys, os, gzip, time, io
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dysonv2vet_lib as L
import dysonv2vet_net as N

D = f'{L.OUT}/dl/gaia_esa'; os.makedirs(D, exist_ok=True)
DV = f'{L.OUT}/dl/gaia'
if __name__ == '__main__':
    T = pd.read_csv(f'{L.OUT}/targets.csv'); P = pd.read_csv(f'{L.OUT}/positions.csv').drop_duplicates('key').set_index('key')
    T = T.assign(p=T.tags.str.contains('repro30|dr3_').map({True: 0, False: 1})).sort_values(['p', 'key'], ascending=[False, False])      # dr4-only first, descending key
    fails = 0; n = 0; fail = []
    for k in T.key:
        if os.path.exists(f'{D}/{k}.csv.gz') or os.path.exists(f'{DV}/{k}.tsv.gz') or k not in P.index:
            continue
        r = P.loc[k]
        q = (f"SELECT source_id, ra, dec, pmra, pmdec, phot_g_mean_mag FROM gaiadr3.gaia_source WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), "
             f"CIRCLE('ICRS', {float(r.ra)!r}, {float(r.dec)!r}, {95.0 / 3600.0!r}))")
        code, body = N.get('https://gea.esac.esa.int/tap-server/tap/sync', timeout=120, method='POST',
                           params=[('REQUEST', 'doQuery'), ('LANG', 'ADQL'), ('FORMAT', 'csv'), ('QUERY', q)])
        if code != 200 or not body.startswith(b'source_id'):
            fails += 1; fail.append(k); print('FAILED', k, code, flush=True)
            if fails >= 8:
                print('archive failing: stop', flush=True); break
            time.sleep(60); continue
        fails = 0
        G = pd.read_csv(io.BytesIO(body))
        if len(G) >= 2000 or k not in set(G.source_id):
            print('not cached (rows %d, star present %s)' % (len(G), k in set(G.source_id)), k, flush=True); continue
        with gzip.open(f'{D}/{k}.csv.gz', 'wb') as fh:
            fh.write(body)
        n += 1
        if n % 100 == 0:
            print(n, 'done', time.strftime('%H:%M:%S'), flush=True)
        time.sleep(0.3)
    open(f'{L.OUT}/dl/gaia_esa_failed.log', 'w').write('\n'.join(map(str, fail)) + ('\n' if fail else ''))
    print('finished', n, 'cached; failed', len(fail))
