"""Deblended mid-IR test of the dynamical Dyson-sphere candidates outside the Legacy Surveys footprint (dark/ls_check.csv
'not covered', near the Galactic plane), and of the covered ones as a cross-check. AllWISE W3 (6.5" beam) can carry
flux from neighbours. Here the star's own W1 and W3 are measured by simultaneous forced PSF photometry on the unWISE
AllWISE-epoch coadds (unwise.me cutouts, 2.75" pixels, Vega zero point 22.5; PSF: legacysurvey/unwise_psf
psf_model_w1/w3, sub-pixel shifted): every Gaia DR3 source (positions propagated to 2010.5) and every CatWISE2020 source
without a Gaia counterpart within 2.5" (mid-IR sources invisible to Gaia) inside the 168" cutout gets a free flux, plus
a background plane; weighted least squares with the coadd inverse variance, errors x max(1, sqrt(chi2_nu)) of the pixels
within 30" of the star.
Per candidate: the star = the Gaia source of the candidate (source_id); q = f3 / f1 (Vega fluxes), W1 - W3 = 2.5 log q;
the neighbours' summed W3 flux within 8" against the star's AllWISE W3 excess flux over a W1 - W3 = 0.15 photosphere.
Verdicts (as dark_ls_check.py):
  'excess from neighbours'  AllWISE W1 - W3 >= 0.5, the star's deblended 2.5 log(q + 3 sigma_q) <= 0.3 (a photosphere)
                            and the neighbours within 8" carry >= half the AllWISE excess flux;
  'excess on the star'      2.5 log(q - 3 sigma_q) >= 0.5;
  'unclear' otherwise.
Usage: dark_unwise_check.py -> dark/unwise_check.csv, printed
"""
import os, io, tarfile, time, subprocess, warnings
import numpy as np, pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import shift as ndshift
warnings.filterwarnings('ignore')

D = '/path/to/out/dark'
CUT = f'{D}/unwise_cut'; os.makedirs(CUT, exist_ok=True)
PSF = {b: fits.getdata(f'{D}/unwise_psf/psf_model_w{b}.fits').astype(float) for b in (1, 3)}
HALF = 40                                                     # PSF stamp half-size (pixels, 110")
for b in PSF:
    p = PSF[b]; c = p.shape[0] // 2
    PSF[b] = p[c - HALF:c + HALF + 1, c - HALF:c + HALF + 1] / p.sum()


def cutout(ra, dec, band, size=61):
    d = f'{CUT}/{ra:.5f}_{dec:+.5f}_w{band}'
    if not os.path.isdir(d) or not any(f.endswith('-img-m.fits') for f in os.listdir(d)):
        os.makedirs(d, exist_ok=True)
        tf = f'{d}/c.tgz'
        for _ in range(4):
            subprocess.run(['curl', '-s', '-L', '-m', '300', '-o', tf,
                            f'https://unwise.me/cutout_fits?version=allwise&ra={ra}&dec={dec}&size={size}&bands={band}'])
            try:
                with tarfile.open(tf) as t:
                    t.extractall(d)
                break
            except Exception:
                time.sleep(10)
        if os.path.exists(tf):
            os.remove(tf)
    fs = sorted(os.listdir(d))
    img = [f for f in fs if f.endswith('-img-m.fits')]; iv = [f for f in fs if '-invvar-m' in f]
    if not img or not iv:
        return None
    # several unWISE tiles can overlap the position: take the one where the star is farthest from the edge
    best = None
    for fi in img:
        h = fits.open(f'{d}/{fi}'); w = WCS(h[0].header); im = h[0].data.astype(float)
        fv = [f for f in iv if f.startswith(fi.split('-img-m')[0])]
        if not fv:
            continue
        ivar = fits.getdata(f'{d}/{fv[0]}').astype(float)
        x, y = w.world_to_pixel_values(ra, dec)
        edge = min(x, y, im.shape[1] - 1 - x, im.shape[0] - 1 - y)
        if best is None or edge > best[0]:
            best = (edge, im, ivar, w)
    return best


def gaia(ra, dec, rad):
    from astroquery.gaia import Gaia
    q = (f"SELECT source_id, ra, dec, pmra, pmdec, phot_g_mean_mag FROM gaiadr3.gaia_source WHERE "
         f"1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {rad / 3600.0}))")
    for _ in range(4):
        try:
            return Gaia.launch_job(q).get_results().to_pandas()
        except Exception:
            time.sleep(15)
    return None


def catwise(ra, dec, rad):
    from astroquery.ipac.irsa import Irsa
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    for _ in range(4):
        try:
            T = Irsa.query_region(SkyCoord(ra, dec, unit='deg'), catalog='catwise_2020', spatial='Cone', radius=rad * u.arcsec,
                                  columns='ra,dec,w1mpro,w2mpro')
            return T.to_pandas()
        except Exception:
            time.sleep(15)
    return None


def forced(im, ivar, w, src, band):
    """simultaneous PSF fluxes of src (DataFrame ra, dec) + background plane; -> fluxes, errors, chi2_nu near target"""
    ny, nx = im.shape
    xs, ys = w.world_to_pixel_values(src.ra.values, src.dec.values)
    keep = (xs > -10) & (xs < nx + 9) & (ys > -10) & (ys < ny + 9)
    xs, ys = xs[keep], ys[keep]; idx = np.nonzero(keep)[0]
    P = PSF[band]
    cols = []
    for x, y in zip(xs, ys):
        ix, iy = int(np.round(x)), int(np.round(y))
        st = ndshift(P, (y - iy, x - ix), order=3, mode='constant')
        pad = HALF + 12
        m = np.zeros((ny + 2 * pad, nx + 2 * pad))
        y0, x0 = iy + pad - HALF, ix + pad - HALF
        m[y0:y0 + 2 * HALF + 1, x0:x0 + 2 * HALF + 1] = st
        cols.append(m[pad:pad + ny, pad:pad + nx].ravel())
    yy, xx = np.mgrid[:ny, :nx]
    cols += [np.ones(ny * nx), (xx.ravel() - nx / 2) / nx, (yy.ravel() - ny / 2) / ny]
    A = np.array(cols).T
    good = (ivar.ravel() > 0) & np.isfinite(im.ravel())
    wt = ivar.ravel()[good]
    Aw = A[good] * np.sqrt(wt)[:, None]; bw = im.ravel()[good] * np.sqrt(wt)
    sol, *_ = np.linalg.lstsq(Aw, bw, rcond=None)
    cov = np.linalg.pinv(Aw.T @ Aw)
    res = (im.ravel() - A @ sol)
    return sol[:len(xs)], np.sqrt(np.clip(np.diag(cov)[:len(xs)], 0, None)), idx, res.reshape(ny, nx), xs, ys


def main():
    L = pd.read_csv(f'{D}/ls_check.csv')
    W = pd.read_parquet(f'{D}/nss_wise.parquet', columns=['source_id', 'ra', 'dec', 'w1mpro', 'w1mpro_error', 'w3mpro', 'w3mpro_error'])
    L = L.drop(columns=['ra', 'dec']).merge(W, on='source_id', how='left')
    fo = f'{D}/unwise_check.csv'
    O = pd.read_csv(fo).to_dict('records') if os.path.exists(fo) else []
    done = {r['source_id'] for r in O}
    for c in L.itertuples():
        if c.source_id in done:
            continue
        o = dict(source_id=c.source_id, ls_verdict=c.verdict, ra=c.ra, dec=c.dec, w1mw3_allwise=c.w1mpro - c.w3mpro,
                 e_allwise=float(np.hypot(c.w1mpro_error, c.w3mpro_error)) if np.isfinite(c.w3mpro_error) else np.nan)
        G = gaia(c.ra, c.dec, 95.0); Cw = catwise(c.ra, c.dec, 95.0)
        if G is None or not len(G):
            o['verdict'] = 'no Gaia sources'; O.append(o); continue
        dt = 2010.5 - 2016.0
        G['pmra'] = G.pmra.fillna(0.0); G['pmdec'] = G.pmdec.fillna(0.0)
        G['ra'] = G.ra + G.pmra * dt / 3.6e6 / np.cos(np.radians(G.dec)); G['dec'] = G.dec + G.pmdec * dt / 3.6e6
        src = G[['source_id', 'ra', 'dec']].copy(); src['kind'] = 'gaia'
        if Cw is not None and len(Cw):
            dd = np.array([np.min(np.hypot((G.ra - r.ra) * np.cos(np.radians(r.dec)), G.dec - r.dec)) * 3600 for r in Cw.itertuples()])
            extra = Cw[dd > 2.5][['ra', 'dec']].copy(); extra['source_id'] = -1; extra['kind'] = 'catwise'
            src = pd.concat([src, extra], ignore_index=True)
        it = np.nonzero(src.source_id.values == c.source_id)[0]
        if not len(it):
            o['verdict'] = 'star not in Gaia query'; O.append(o); continue
        it = int(it[0])
        sep = np.hypot((src.ra - src.ra[it]) * np.cos(np.radians(c.dec)), src.dec - src.dec[it]) * 3600
        res = {}
        for band in (1, 3):
            cu = cutout(c.ra, c.dec, band)
            if cu is None:
                break
            _, im, ivar, w = cu
            f, e, idx, R, xs, ys = forced(im, ivar, w, src, band)
            j = np.nonzero(idx == it)[0]
            if not len(j):
                break
            j = int(j[0])
            yy, xx = np.mgrid[:im.shape[0], :im.shape[1]]
            near = (np.hypot(xx - xs[j], yy - ys[j]) * 2.75 <= 30) & (ivar > 0)
            chi = float(np.sum(R[near] ** 2 * ivar[near]) / max(near.sum() - 1, 1))
            sc = max(1.0, np.sqrt(chi))
            nb = np.isin(np.arange(len(src)), idx) & (sep > 1.0) & (sep <= 8.0)
            fnb = float(np.clip(f[np.isin(idx, np.nonzero(nb)[0])], 0, None).sum())
            res[band] = dict(f=f[j], e=e[j] * sc, chi=chi, fnb=fnb, nnb=int(nb.sum()))
        if len(res) < 2:
            o['verdict'] = 'no unWISE cutout'; O.append(o); print(o, flush=True); continue
        f1, e1, f3, e3 = res[1]['f'], res[1]['e'], res[3]['f'], res[3]['e']
        q = f3 / f1; eq = abs(q) * np.hypot(e1 / f1, e3 / f3) if f3 != 0 else e3 / f1
        lg = lambda v: 2.5 * np.log10(v) if v > 0 else -np.inf
        f3_all = 10 ** ((22.5 - c.w3mpro) / 2.5); f3_ph = 10 ** ((22.5 - (c.w1mpro - 0.15)) / 2.5); exc = f3_all - f3_ph
        o.update(n_src=len(src), n_catwise_only=int((src.kind == 'catwise').sum()), f1=f1, e1=e1, f3=f3, e3=e3, chi1=res[1]['chi'], chi3=res[3]['chi'],
                 w1mw3_unwise=lg(q), w1mw3_hi=lg(q + 3 * eq), w1mw3_lo=lg(q - 3 * eq), snr_w3=f3 / e3, n_nb8=res[3]['nnb'],
                 f3_nb8=res[3]['fnb'], f3_excess_allwise=exc, nb_frac_of_excess=res[3]['fnb'] / exc if exc > 0 else np.nan)
        if o['w1mw3_allwise'] >= 0.5 and o['w1mw3_hi'] <= 0.3 and exc > 0 and res[3]['fnb'] >= 0.5 * exc:
            v = 'excess from neighbours'
        elif o['w1mw3_lo'] >= 0.5:
            v = 'excess on the star'
        else:
            v = 'unclear'
        o['verdict'] = v; O.append(o)
        pd.DataFrame(O).to_csv(fo, index=False)
        print({k: (round(v_, 3) if isinstance(v_, float) else v_) for k, v_ in o.items() if k in ('source_id', 'ls_verdict', 'w1mw3_allwise', 'w1mw3_unwise', 'w1mw3_lo', 'w1mw3_hi', 'snr_w3', 'n_nb8', 'nb_frac_of_excess', 'chi3', 'verdict')}, flush=True)
    X = pd.DataFrame(O); X.to_csv(fo, index=False)
    print(pd.crosstab(X.ls_verdict, X.verdict).to_string())


if __name__ == '__main__':
    main()
