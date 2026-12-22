"""dysonvet step 1b: unWISE forced-PSF deblended W1 - W3 test (criteria of dark_unwise_check.py, unchanged) on the 206 systems with
withdrawn closures (dysonvet_lib.targets()), all of them (also those inside the Legacy Surveys footprint, for the LS / unWISE agreement
table).  Per system: unWISE AllWISE-epoch coadd cutouts (W1, W3), simultaneous forced PSF photometry of every Gaia DR3 source (propagated
to 2010.5) and every CatWISE2020 source without a Gaia counterpart within 2.5" inside 95", plus a background plane; star = Gaia source
of the system; q = f3 / f1, W1 - W3 = 2.5 log q; neighbours' W3 flux within 8"; verdicts 'excess from neighbours' / 'excess on the star' /
'unclear' as in dark_unwise_check.py.
cutout(), gaia(), catwise(), forced() are imported from dark_unwise_check.py (its PSF models out/dark/unwise_psf are read, not written);
only the cutout directory is redirected to out/sonnet/dysonvet/unwise_cut.  A system whose archive query failed ('no Gaia sources',
'no unWISE cutout', 'star not in Gaia query') gets no row and is retried (3 passes); still failing systems are logged in unwise_failed.log.
Column ls_verdict is filled from ls_check_206.csv when present (dysonvet_report.py rewrites it).  Resumable (row per system after each).
The Gaia / CatWISE queries run one system ahead in two threads (one stream per archive).  At the end, when ls_check_206.csv is
complete, dysonvet_report.py is run (-> verdicts_679.csv, limits_cons.csv, SUMMARY.md).
Usage: dysonvet_unwise.py -> out/sonnet/dysonvet/unwise_check_206.csv"""
import os, sys, subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dark_unwise_check as U
import dysonvet_lib as V

U.CUT = f'{V.OUT}/unwise_cut'; os.makedirs(U.CUT, exist_ok=True)
FO = f'{V.OUT}/unwise_check_206.csv'
AHEAD = 4
FAILV = ('no Gaia sources', 'no unWISE cutout', 'star not in Gaia query')


def check(c, G, Cw):
    o = dict(source_id=c.source_id, ls_verdict=c.ls_verdict, ra=c.ra, dec=c.dec, w1mw3_allwise=c.w1mpro - c.w3mpro,
             e_allwise=float(np.hypot(c.w1mpro_error, c.w3mpro_error)) if np.isfinite(c.w3mpro_error) else np.nan)
    if G is None or not len(G):
        o['verdict'] = 'no Gaia sources'; return o
    dt = 2010.5 - 2016.0
    G['pmra'] = G.pmra.fillna(0.0); G['pmdec'] = G.pmdec.fillna(0.0)
    G['ra'] = G.ra + G.pmra * dt / 3.6e6 / np.cos(np.radians(G.dec)); G['dec'] = G.dec + G.pmdec * dt / 3.6e6
    src = G[['source_id', 'ra', 'dec']].copy(); src['kind'] = 'gaia'
    o['catwise_query_ok'] = Cw is not None
    if Cw is not None and len(Cw):
        dd = np.array([np.min(np.hypot((G.ra - r.ra) * np.cos(np.radians(r.dec)), G.dec - r.dec)) * 3600 for r in Cw.itertuples()])
        extra = Cw[dd > 2.5][['ra', 'dec']].copy(); extra['source_id'] = -1; extra['kind'] = 'catwise'
        src = pd.concat([src, extra], ignore_index=True)
    it = np.nonzero(src.source_id.values == c.source_id)[0]
    if not len(it):
        o['verdict'] = 'star not in Gaia query'; return o
    it = int(it[0])
    sep = np.hypot((src.ra - src.ra[it]) * np.cos(np.radians(c.dec)), src.dec - src.dec[it]) * 3600
    res = {}
    for band in (1, 3):
        cu = U.cutout(c.ra, c.dec, band)
        if cu is None:
            break
        _, im, ivar, w = cu
        f, e, idx, R, xs, ys = U.forced(im, ivar, w, src, band)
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
        o['verdict'] = 'no unWISE cutout'; return o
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
    o['verdict'] = v
    return o


def main():
    T = V.targets()
    fl = f'{V.OUT}/ls_check_206.csv'
    lsv = pd.read_csv(fl).drop_duplicates('source_id').set_index('source_id').verdict if os.path.exists(fl) else pd.Series(dtype=str)
    T['ls_verdict'] = T.source_id.map(lsv).fillna('')
    rows = pd.read_csv(FO).to_dict('records') if os.path.exists(FO) else []
    done = {r['source_id'] for r in rows}
    fail = []
    for p in range(3):
        fail = []
        todo = [c for c in T.itertuples() if c.source_id not in done]
        # the Gaia (ESA) and CatWISE (IRSA) queries of the next systems run one step ahead, one stream per archive (one thread each)
        exG, exC = ThreadPoolExecutor(1), ThreadPoolExecutor(1); fut = {}
        def sub(i):
            if i < len(todo) and i not in fut:
                c = todo[i]; fut[i] = (exG.submit(U.gaia, c.ra, c.dec, 95.0), exC.submit(U.catwise, c.ra, c.dec, 95.0))
        for i in range(AHEAD):
            sub(i)
        for i, c in enumerate(todo):
            sub(i + AHEAD)
            fg, fc = fut.pop(i)
            try:
                o = check(c, fg.result(), fc.result())
            except Exception as ex:
                o = dict(verdict='no unWISE cutout'); print('EXC', c.source_id, repr(ex)[:200], flush=True)
            if o['verdict'] in FAILV:
                fail.append((c.source_id, o['verdict'])); print('FAILED', c.source_id, o['verdict'], flush=True); continue
            rows.append(o); done.add(c.source_id); pd.DataFrame(rows).to_csv(FO, index=False)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in o.items() if k in ('source_id', 'ls_verdict', 'w1mw3_allwise', 'w1mw3_unwise', 'w1mw3_lo', 'w1mw3_hi', 'snr_w3', 'n_nb8', 'nb_frac_of_excess', 'chi3', 'verdict')}, flush=True)
        exG.shutdown(); exC.shutdown()
        if not fail:
            break
    open(f'{V.OUT}/unwise_failed.log', 'w').write('\n'.join(f'{a} {b}' for a, b in fail) + ('\n' if fail else ''))
    X = pd.DataFrame(rows)
    print(len(X), 'of', len(T), 'done; failed', len(fail)); print(X.verdict.value_counts().to_string())
    if os.path.exists(fl) and len(pd.read_csv(fl).drop_duplicates('source_id')) == len(T):
        subprocess.run([sys.executable, '-I', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dysonvet_report.py')], stdout=open(f'{V.OUT}/report_run.log', 'w'), stderr=subprocess.STDOUT)


if __name__ == '__main__':
    main()
