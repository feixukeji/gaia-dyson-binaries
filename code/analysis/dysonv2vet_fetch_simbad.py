"""dysondr4vet download 5 (Rule 7, information only): SIMBAD main_id / otype of the object nearest to every OPEN system, within 3".
Position sent: the star's Gaia DR3 position propagated to the SIMBAD epoch J2000.0 with its DR3 proper motion (SIMBAD coordinates are
epoch-2000 positions; without the propagation a proper motion of 190 mas/yr already moves a star by 3" between 2016.0 and 2000.0).
Only (id, ra, dec) are sent (TAP upload, batches of 400, SIMBAD CfA mirror, hard timeout 300 s).  Input: out/sonnet/dysondr4vet/open_for_simbad.csv
(key = DR3 source_id), positions.csv.  Output: dl/simbad.csv (key, main_id, otype, sep_arcsec; one row per answered key, empty main_id = no object within 3");
resumable; dl/simbad_failed.log."""
import sys, os, io
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dysonv2vet_lib as L
import dysonv2vet_net as N

FO = f'{L.OUT}/dl/simbad.csv'
URL = 'https://simbad.cfa.harvard.edu/simbad/sim-tap/sync'
Q = ("SELECT u.kid, b.main_id, b.otype, DISTANCE(POINT('ICRS', b.ra, b.dec), POINT('ICRS', u.ra, u.dec)) AS d FROM TAP_UPLOAD.t AS u "
     "JOIN basic AS b ON 1 = CONTAINS(POINT('ICRS', b.ra, b.dec), CIRCLE('ICRS', u.ra, u.dec, 3.0 / 3600.))")
if __name__ == '__main__':
    O = pd.read_csv(f'{L.OUT}/open_for_simbad.csv'); P = pd.read_csv(f'{L.OUT}/positions.csv').drop_duplicates('key').set_index('key')
    done = pd.read_csv(FO) if os.path.exists(FO) else pd.DataFrame(columns=['key', 'main_id', 'otype', 'sep_arcsec'])
    todo = [int(k) for k in O.key.unique() if k not in set(done.key)]
    fail = []
    for i in range(0, len(todo), 400):
        ks = todo[i:i + 400]
        r = P.loc[ks]
        dt = 2000.0 - 2016.0
        pmra = r.pmra.fillna(0.0).values; pmdec = r.pmdec.fillna(0.0).values
        ra = r.ra.values + pmra * dt / 3.6e6 / np.cos(np.radians(r.dec.values)); dec = r.dec.values + pmdec * dt / 3.6e6
        tf = f'{L.OUT}/dl/simbad_upload.csv'
        pd.DataFrame(dict(kid=np.arange(len(ks)), ra=ra, dec=dec)).to_csv(tf, index=False, float_format='%.10f')
        code, body = N.get_retry(URL, rounds=3, pause=30, timeout=300, ok=lambda c, b: c == 200 and b.startswith(b'kid'),
                                 form=[('REQUEST', 'doQuery'), ('LANG', 'ADQL'), ('FORMAT', 'csv'), ('QUERY', Q), ('UPLOAD', 't,param:t'), ('t', f'@{tf}')])
        if code != 200:
            fail += ks; print('FAILED batch', i, flush=True); continue
        R = pd.read_csv(io.BytesIO(body)).sort_values('d').drop_duplicates('kid')
        rows = []
        for j, k in enumerate(ks):
            m = R[R.kid == j]
            rows.append(dict(key=k, main_id=m.main_id.iloc[0] if len(m) else '', otype=m.otype.iloc[0] if len(m) else '', sep_arcsec=m.d.iloc[0] * 3600 if len(m) else np.nan))
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True); done.to_csv(FO, index=False)
        print(i + len(ks), 'of', len(todo), flush=True)
    open(f'{L.OUT}/dl/simbad_failed.log', 'w').write('\n'.join(map(str, fail)) + ('\n' if fail else ''))
    print('finished; failed', len(fail))
