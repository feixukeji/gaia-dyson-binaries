"""Deblended mid-IR test of the open dynamical Dyson-sphere candidates (dark/consistent_check.csv, 'open (point-like,
allowed T)'): AllWISE W3 (6.5" beam) can carry flux from neighbours. The Legacy Surveys Tractor catalogue (DR10 south,
DR9 north; NOIRLab Data Lab, anonymous) fits unWISE W1-W4 at the position of every optical source with its optical
shape, so the star's own W3 is separated from its neighbours'.
Per candidate: LS sources within 15"; the star = the nearest source within 1.5" (brightest in r if several); its W1 - W3
(Vega; LS fluxes are AB nanomaggies, W1 / W3 Vega-to-AB offsets 2.699 / 5.174) against AllWISE w1mpro - w3mpro; the
neighbours' summed W3 flux within 8" as a fraction of the star's.
Verdicts:
  'excess from neighbours'    AllWISE W1 - W3 shows the excess (>= 0.5 mag) but the star's deblended W1 - W3 + 3 sigma
                              <= 0.3 (a photosphere: FGK ~0, M dwarfs <= 0.3) and the neighbours carry >= half of
                              the star's AllWISE W3 excess flux;
  'excess on the star'        deblended W1 - W3 - 3 sigma >= 0.5;
  'not covered' / 'no LS match' / 'unclear'.
Usage: dark_ls_check.py -> dark/ls_check.csv, printed
"""
import io, time
import numpy as np, pandas as pd, requests

D = '/path/to/out/dark'
URL = 'https://datalab.noirlab.edu/query/query'
H = {'X-DL-AuthToken': 'anonymous.0.0.anon_access'}


def q(table, ra, dec, rad):
    sql = (f"SELECT ra, dec, type, flux_r, flux_w1, flux_ivar_w1, flux_w3, flux_ivar_w3 FROM {table} "
           f"WHERE q3c_radial_query(ra, dec, {ra}, {dec}, {rad / 3600.0})")
    for k in range(3):
        try:
            r = requests.get(URL, params=dict(sql=sql, ofmt='csv', out='', **{'async': 'false'}), headers=H, timeout=180)
            if r.ok and r.text.startswith('ra,'):
                return pd.read_csv(io.StringIO(r.text))
        except Exception:
            pass
        time.sleep(5)
    return None


def mag(f, ivar, off):
    f = np.asarray(f, float); e = 1 / np.sqrt(np.asarray(ivar, float))
    m = 22.5 - 2.5 * np.log10(np.clip(f, 1e-6, None)) - off
    return m, 1.0857 * e / np.clip(f, 1e-6, None)


def main():
    C = pd.read_csv(f'{D}/consistent_check.csv')
    C = C[C.verdict.str.startswith('open')]
    W = pd.read_parquet(f'{D}/nss_wise.parquet', columns=['source_id', 'ra', 'dec', 'w1mpro', 'w1mpro_error', 'w3mpro', 'w3mpro_error'])
    C = C.merge(W, on='source_id', how='left')
    rows = []
    for c in C.itertuples():
        L = q('ls_dr10.tractor', c.ra, c.dec, 15.0)
        tab = 'dr10'
        if L is None or not len(L):
            L = q('ls_dr9.tractor', c.ra, c.dec, 15.0); tab = 'dr9'
        o = dict(source_id=c.source_id, cls=c.cls, ra=c.ra, dec=c.dec, w1mw3_allwise=c.w1mpro - c.w3mpro,
                 e_allwise=float(np.hypot(c.w1mpro_error, c.w3mpro_error)) if np.isfinite(c.w3mpro_error) else np.nan, ls=tab)
        if L is None or not len(L):
            o['verdict'] = 'not covered'; rows.append(o); print(o, flush=True); continue
        dra = (L.ra - c.ra) * np.cos(np.radians(c.dec)) * 3600; ddec = (L.dec - c.dec) * 3600; L['sep'] = np.hypot(dra, ddec)
        S = L[L.sep <= 1.5]
        if not len(S):
            o['verdict'] = 'no LS match'; rows.append(o); print(o, flush=True); continue
        s = S.loc[S.flux_r.idxmax()]
        m1, e1 = mag(s.flux_w1, s.flux_ivar_w1, 2.699); m3, e3 = mag(s.flux_w3, s.flux_ivar_w3, 5.174)
        N = L[(L.sep > 1.5) & (L.sep <= 8.0)]
        f3n = float(N.flux_w3.clip(lower=0).sum())
        # the star's AllWISE W3 excess flux over a W1 - W3 = 0.15 photosphere, in LS AB nanomaggies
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
        o['verdict'] = v; rows.append(o); print({k: o[k] for k in ('source_id', 'w1mw3_allwise', 'w1mw3_ls', 'e_ls', 'n_nb8', 'nb_frac_of_excess', 'verdict')}, flush=True)
    X = pd.DataFrame(rows); X.to_csv(f'{D}/ls_check.csv', index=False)
    print(X.verdict.value_counts().to_string())


if __name__ == '__main__':
    main()
