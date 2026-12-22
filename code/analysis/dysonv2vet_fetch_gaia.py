"""dysondr4vet download 1: Gaia DR3 sources within 95" of every target's DR3 position (the cone of dark_unwise_check.gaia(): source_id, ra, dec,
pmra, pmdec, phot_g_mean_mag).  Service: CDS VizieR (CfA mirror, I/355/gaiadr3 = gaia_source of DR3), so the run does not depend on the ESA archive.
VizieR is asked for 96" around the (6-decimal rounded) centre and the rows are cut to 95" around the exact DR3 position at analysis time.
Every request has a hard timeout (curl -m); a failed request is retried and never stored as an empty cone.
Cache: dl/gaia/<key>.tsv.gz (raw response).  Resumable.  dl/gaia_failed.log lists keys without a response."""
import sys, os, gzip, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dysonv2vet_lib as L
import dysonv2vet_net as N

D = f'{L.OUT}/dl/gaia'; os.makedirs(D, exist_ok=True)
URL = 'https://vizier.cfa.harvard.edu/viz-bin/asu-tsv'


def cone(ra, dec, rad):
    return N.get_retry(URL, rounds=3, pause=10, timeout=90,
                       ok=lambda c, b: c == 200 and b'Source|RA_ICRS' in b,
                       params=[('-source', 'I/355/gaiadr3'), ('-c', f'{ra:.6f} {dec:.6f}'), ('-c.rs', f'{rad}'), ('-c.u', 'arcsec'),
                               ('-out', 'Source,RA_ICRS,DE_ICRS,pmRA,pmDE,Gmag'), ('-out.max', 'unlimited'), ('-out.form', '|')])


def parse(body):
    rows = [l for l in body.decode().splitlines() if l and not l.startswith('#')]
    hdr = [x.strip() for x in rows[0].split('|')]
    data = [[x.strip() for x in l.split('|')] for l in rows[2:] if not l.startswith('-')]
    G = pd.DataFrame(data, columns=hdr)
    G = G[G.Source.str.len() > 0].copy()
    G['source_id'] = G.Source.astype('int64')
    for a, b in (('ra', 'RA_ICRS'), ('dec', 'DE_ICRS'), ('pmra', 'pmRA'), ('pmdec', 'pmDE'), ('phot_g_mean_mag', 'Gmag')):
        G[a] = pd.to_numeric(G[b].replace('', np.nan))
    return G[['source_id', 'ra', 'dec', 'pmra', 'pmdec', 'phot_g_mean_mag']]


if __name__ == '__main__':
    T = pd.read_csv(f'{L.OUT}/targets.csv'); P = pd.read_csv(f'{L.OUT}/positions.csv').drop_duplicates('key').set_index('key')
    T = T.assign(p=T.tags.str.contains('repro30|dr3_').map({True: 0, False: 1})).sort_values(['p', 'key'])
    fail = []
    n = 0
    for k in T.key:
        f = f'{D}/{k}.tsv.gz'
        if os.path.exists(f) or os.path.exists(f'{L.OUT}/dl/gaia_dl/{k}.csv.gz') or os.path.exists(f'{L.OUT}/dl/gaia_esa/{k}.csv.gz') or k not in P.index:
            continue
        r = P.loc[k]
        code, body = cone(r.ra, r.dec, 96)
        if code != 200:
            fail.append(k); print('FAILED', k, flush=True); continue
        G = parse(body)
        if k not in set(G.source_id):
            fail.append(k); print('STAR NOT IN CONE', k, len(G), flush=True); continue
        with gzip.open(f, 'wb') as fh:
            fh.write(body)
        n += 1
        if n % 100 == 0:
            print(n, 'done', time.strftime('%H:%M:%S'), flush=True)
        time.sleep(0.3)
    open(f'{L.OUT}/dl/gaia_failed.log', 'w').write('\n'.join(map(str, fail)) + ('\n' if fail else ''))
    print('finished; failed', len(fail), '; cached', len(os.listdir(D)))
