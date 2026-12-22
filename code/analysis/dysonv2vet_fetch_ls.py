"""dysondr4vet download 3: Legacy Surveys Tractor sources (ra, dec, type, flux_r, flux_w1, flux_ivar_w1, flux_w3, flux_ivar_w3) within 15" of every
target's DR3 position, the cone of dark_ls_check.q(): ls_dr10.tractor first, ls_dr9.tractor for the systems whose DR10 cone is empty
(NOIRLab Data Lab, anonymous).  Transport only: 25 positions per request (q3c_radial_query ... OR ...), rows assigned to each position by
great-circle distance <= 15"; the criteria are applied in dysonv2vet_phot.py with dysonvet_ls.check() unchanged.  Hard timeout per request
(curl -m 180) and retries; a failed request is never stored as an empty cone.  Cache: dl/ls/<key>_dr10.csv, <key>_dr9.csv (header-only = the
query succeeded and the cone is empty).  Resumable; dl/ls_failed.log lists (key, table) without a response."""
import sys, os, io, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dysonv2vet_lib as L
import dysonv2vet_net as N

D = f'{L.OUT}/dl/ls'; os.makedirs(D, exist_ok=True)
URL = 'https://datalab.noirlab.edu/query/query'
H = {'X-DL-AuthToken': 'anonymous.0.0.anon_access'}
COLS = 'ra, dec, type, flux_r, flux_w1, flux_ivar_w1, flux_w3, flux_ivar_w3'
B = 25
RAD = 15.0


def sep_arcsec(ra, dec, ra0, dec0):
    ra, dec = np.radians(ra), np.radians(dec); ra0, dec0 = np.radians(ra0), np.radians(dec0)
    a = np.sin((dec - dec0) / 2) ** 2 + np.cos(dec) * np.cos(dec0) * np.sin((ra - ra0) / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))) * 3600


def batch(table, pos):
    where = ' OR '.join(f'q3c_radial_query(ra, dec, {ra:.9f}, {dec:.9f}, {RAD / 3600.0:.9f})' for ra, dec in pos)
    sql = f'SELECT {COLS} FROM {table} WHERE {where}'
    code, body = N.get_retry(URL, rounds=4, pause=30, timeout=240, headers=H, ok=lambda c, b: c == 200 and b.startswith(b'ra,'),
                             params=[('sql', sql), ('ofmt', 'csv'), ('out', ''), ('async', 'false')])
    return pd.read_csv(io.BytesIO(body)) if code == 200 else None


def run(keys, P, table, tag):
    fail = []
    for i in range(0, len(keys), B):
        ks = keys[i:i + B]
        pos = [(P.loc[k].ra, P.loc[k].dec) for k in ks]
        R = batch(table, pos)
        if R is None:
            fail += ks; print('FAILED batch', table, i, flush=True); continue
        for k, (ra0, dec0) in zip(ks, pos):
            m = sep_arcsec(R.ra.values, R.dec.values, ra0, dec0) <= RAD if len(R) else np.zeros(0, bool)
            R[m].to_csv(f'{D}/{k}_{tag}.csv', index=False)
        print(table, i + len(ks), 'of', len(keys), 'rows', len(R), time.strftime('%H:%M:%S'), flush=True)
        time.sleep(1)
    return fail


if __name__ == '__main__':
    T = pd.read_csv(f'{L.OUT}/targets.csv'); P = pd.read_csv(f'{L.OUT}/positions.csv').drop_duplicates('key').set_index('key')
    T = T.assign(p=T.tags.str.contains('repro30|dr3_').map({True: 0, False: 1})).sort_values(['p', 'key'])
    fail = []
    k10 = [k for k in T.key if k in P.index and not os.path.exists(f'{D}/{k}_dr10.csv')]
    print(len(k10), 'DR10 cones to fetch', flush=True)
    fail += [(k, 'dr10') for k in run(k10, P, 'ls_dr10.tractor', 'dr10')]
    k9 = [k for k in T.key if k in P.index and os.path.exists(f'{D}/{k}_dr10.csv') and not os.path.exists(f'{D}/{k}_dr9.csv')
          and len(pd.read_csv(f'{D}/{k}_dr10.csv')) == 0]
    print(len(k9), 'DR9 cones to fetch (DR10 cone empty)', flush=True)
    fail += [(k, 'dr9') for k in run(k9, P, 'ls_dr9.tractor', 'dr9')]
    open(f'{L.OUT}/dl/ls_failed.log', 'w').write('\n'.join(f'{k} {t}' for k, t in fail) + ('\n' if fail else ''))
    print('finished; failed', len(fail), '; cached', len(os.listdir(D)))
