"""dysonvet step 1a: Legacy Surveys deblended W1 - W3 test (criteria of dark_ls_check.py, unchanged) on the 206 systems with
withdrawn closures (dysonvet_lib.targets()).  Per system: Tractor sources within 15" (DR10 south via NOIRLab Data Lab, DR9 north if
DR10 has none), star = nearest source within 1.5" (brightest in r), star W1 - W3 (Vega) against AllWISE, neighbours' W3 flux within 8"
against the star's AllWISE W3 excess over a W1 - W3 = 0.15 photosphere; verdicts 'excess from neighbours' / 'excess on the star' /
'unclear' / 'not covered' (no LS source within 15" in DR10 and DR9) / 'no LS match' (none within 1.5").
Differences from dark_ls_check.py (no change of any criterion): q() / mag() are imported from it; a Data Lab query that fails after
retries (None) is not recorded as 'not covered' but retried (up to 5 rounds with growing delays; a system still failing is logged in
ls_failed.log and has no row); results are written after every system; resumable.
Usage: dysonvet_ls.py -> out/sonnet/dysonvet/ls_check_206.csv"""
import os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dark_ls_check as LSC
import dysonvet_lib as V

FO = f'{V.OUT}/ls_check_206.csv'


def qr(table, ra, dec, rad, rounds=5):
    for i in range(rounds):
        r = LSC.q(table, ra, dec, rad)
        if r is not None:
            return r
        time.sleep(20 * (i + 1))
    return None


def check(c):
    L = qr('ls_dr10.tractor', c.ra, c.dec, 15.0); tab = 'dr10'
    if L is None:
        return None
    if not len(L):
        L = qr('ls_dr9.tractor', c.ra, c.dec, 15.0); tab = 'dr9'
        if L is None:
            return None
    o = dict(source_id=c.source_id, cls=c.cls, ra=c.ra, dec=c.dec, w1mw3_allwise=c.w1mpro - c.w3mpro,
             e_allwise=float(np.hypot(c.w1mpro_error, c.w3mpro_error)) if np.isfinite(c.w3mpro_error) else np.nan, ls=tab)
    if not len(L):
        o['verdict'] = 'not covered'; return o
    dra = (L.ra - c.ra) * np.cos(np.radians(c.dec)) * 3600; ddec = (L.dec - c.dec) * 3600; L['sep'] = np.hypot(dra, ddec)
    S = L[L.sep <= 1.5]
    if not len(S):
        o['verdict'] = 'no LS match'; return o
    s = S.loc[S.flux_r.idxmax()]
    m1, e1 = LSC.mag(s.flux_w1, s.flux_ivar_w1, 2.699); m3, e3 = LSC.mag(s.flux_w3, s.flux_ivar_w3, 5.174)
    N = L[(L.sep > 1.5) & (L.sep <= 8.0)]
    f3n = float(N.flux_w3.clip(lower=0).sum())
    f3_all = 10 ** ((22.5 - (c.w3mpro + 5.174)) / 2.5); f3_ph = 10 ** ((22.5 - (c.w1mpro - 0.15 + 5.174)) / 2.5)
    exc = f3_all - f3_ph
    o.update(sep=float(s.sep), type=s.type, w1mw3_ls=float(m1 - m3), e_ls=float(np.hypot(e1, e3)), snr_w3_ls=float(s.flux_w3 * np.sqrt(s.flux_ivar_w3)),
             n_nb8=len(N), f3_nb=f3n, f3_star_ls=float(s.flux_w3), f3_excess_allwise=float(exc), nb_frac_of_excess=f3n / exc if exc > 0 else np.nan)
    if o['w1mw3_allwise'] >= 0.5 and o['w1mw3_ls'] + 3 * o['e_ls'] <= 0.3 and exc > 0 and f3n >= 0.5 * exc:
        v = 'excess from neighbours'
    elif o['w1mw3_ls'] - 3 * o['e_ls'] >= 0.5:
        v = 'excess on the star'
    else:
        v = 'unclear'
    o['verdict'] = v
    return o


def main():
    T = V.targets()
    rows = pd.read_csv(FO).to_dict('records') if os.path.exists(FO) else []
    done = {r['source_id'] for r in rows}
    fail = []
    for c in T.itertuples():
        if c.source_id in done:
            continue
        try:
            o = check(c)
        except Exception as ex:
            o = None; print('EXC', c.source_id, repr(ex)[:200], flush=True)
        if o is None:
            fail.append(c.source_id); print('FAILED', c.source_id, flush=True); continue
        rows.append(o); pd.DataFrame(rows).to_csv(FO, index=False)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in o.items() if k in ('source_id', 'w1mw3_allwise', 'w1mw3_ls', 'e_ls', 'n_nb8', 'nb_frac_of_excess', 'verdict')}, flush=True)
    open(f'{V.OUT}/ls_failed.log', 'w').write('\n'.join(str(s) for s in fail) + ('\n' if fail else ''))
    X = pd.DataFrame(rows)
    print(len(X), 'of', len(T), 'done; failed', len(fail)); print(X.verdict.value_counts().to_string())


if __name__ == '__main__':
    main()
