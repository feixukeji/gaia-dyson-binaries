"""dysonv2 stage f1: control sample (paper Method 'Control sample', definition of 2026-12-21).

Binaries : systems of the binary sample (qs_dr4.parquet) with an AllWISE match (wise_sep < 1") that lie in the sky tiles of the stars without orbits
           (tile = source_id >> 50; the first n_tiles of the seeded permutation of dysonv2_fetch_stars.tiles()).
Pool     : stars of stars_noorbit.parquet with an AllWISE match closer than 1" and not a giant (cut of the Data section); A_G = 0, E(BP-RP) = 0 where GSP-Phot gives none.
Matching : inside the binary's own tile, N_PER = 10 stars per binary closest in ((BP-RP)_0, G, distance = 1000 / parallax, A_G), each divided by its standard deviation
           among the binaries above; each star used once.  Ten passes, one star per binary per pass (so that a shortage is shared evenly); within a pass each binary proposes
           its nearest unused star, a star proposed by several goes to the closest binary, the others propose again.
Controls : keep their own photometry, distance, extinction and AllWISE data; receive the binary's M1, M2, M2_lo, period and solution kind; same excess selection and
           consistency test (dysonv2_ana.analyse).  A binary with n controls gives each of them the weight 1 / n (binaries without any control are left out of both samples).
Numbers  : per subset (all, |b| > 10, |b| > 20 deg of the BINARY, astrometric, spectroscopic, and |b| <= 5 as information): clean excess, full, partial, consistent at
           100 ... 1000 K (full window, T >= T_min), excluded at every allowed T; binaries: count and sqrt(count); controls: sum of weights of the flagged controls (= count per
           binary) with error sqrt(sum w^2).  W1 / W2 excess: E_b / sigma_b of the systems with a detection (quality A, B, C) in the band: median and fraction above 3
           (controls weighted); standard errors 1.2533 * 1.4826 MAD / sqrt(N) of the median and binomial of the fraction.
Outputs  : control_<tag>.json, control_counts_<tag>.csv, control_w12_<tag>.csv, control_match_<tag>.parquet (one row per control), control_binaries_<tag>.parquet.
Usage    : python -I dysonv2_control.py <tag>"""
import os, sys, json, time
import numpy as np, pandas as pd
sys.path.insert(0, '/path/to/project/scripts')
import dysonv2_lib as L, dysonv2_ana as A
import dysonv2_fetch_stars as F

N_PER = 10
WORK = A.WORK
tag = sys.argv[1]
t0 = time.time()
info = json.load(open(f'{WORK}/stars_noorbit_info.json'))
tiles = np.array([lo >> 50 for lo, hi in F.tiles()[:info['n_tiles']]], np.int64)
Q = pd.read_parquet(f'{WORK}/qs_{tag}.parquet')
cfg = A.Cfg(); o = cfg.o()
Qw = Q[(Q.wise_sep < 1).values]
n_wise = len(Qw)
Qw = Qw[np.isin(Qw.source_id.values >> 50, tiles)].reset_index(drop=True)
del Q
cols = ['source_id', 'ra', 'dec', 'l', 'b', 'parallax', 'parallax_error', 'gmag', 'bp_rp', 'phot_variable_flag', 'ag_gspphot', 'ag_gspphot_lower', 'ag_gspphot_upper', 'ebpminrp_gspphot',
        'ebpminrp_gspphot_lower', 'ebpminrp_gspphot_upper', 'logg_gspphot', 'ew_ha', 'wise_sep', 'w1mpro', 'w1mpro_error', 'w2mpro', 'w2mpro_error', 'w3mpro', 'w3mpro_error', 'w4mpro',
        'w4mpro_error', 'cc_flags', 'ext_flag', 'ph_qual']
St = pd.read_parquet(f'{WORK}/stars_noorbit.parquet', columns=cols)
assert np.isin(St.source_id.values >> 50, tiles).all()
n_stars = len(St)
St = St[St.wise_sep.values < 1].reset_index(drop=True)
A_s, E_s, sA_s, hs = L.intrinsic(St)
mg0 = St.gmag.values + 5 * np.log10(St.parallax.values / 100) - A_s
giant = ((mg0 < 3.5) & (St.bp_rp.values > 0.95)) | (St.logg_gspphot.values.astype(float) < 3.6)
Xs = np.c_[St.bp_rp.values - E_s, St.gmag.values, 1000 / St.parallax.values, A_s].astype(float)
keep = ~giant & np.all(np.isfinite(Xs), 1)
n_nonfin = int((~giant & ~np.all(np.isfinite(Xs), 1)).sum())
P = St[keep].reset_index(drop=True); Xs = Xs[keep]; h_p = hs[keep]
del St
order = np.argsort(P.source_id.values, kind='stable'); P = P.iloc[order].reset_index(drop=True); Xs = Xs[order]; h_p = h_p[order]
Ab, Eb, sAb, hb = L.intrinsic(Qw)
Xb = np.c_[Qw.bp_rp.values - Eb, Qw.gmag.values, 1000 / Qw.plx.values, Ab].astype(float)
ok_b = np.all(np.isfinite(Xb), 1)
sd = np.std(Xb[ok_b], 0)
Xb_ = Xb / sd; Xs_ = Xs / sd
ptile = P.source_id.values >> 50
btile = Qw.source_id.values >> 50
nb = len(Qw)
M = np.full((nb, N_PER), -1, np.int64); Dm = np.full((nb, N_PER), np.nan)
print(f'binaries with AllWISE match {n_wise:,}, in the tiles {nb:,}; pool {len(P):,} of {n_stars:,} stars; sd {sd}; {time.time() - t0:.0f} s', flush=True)
for t in np.unique(btile):
    ib = np.where((btile == t) & ok_b)[0]
    lo, hi = np.searchsorted(ptile, [t, t + 1])
    if not len(ib) or hi <= lo:
        continue
    d2 = np.zeros((len(ib), hi - lo))
    for q in range(Xs_.shape[1]):
        d2 += (Xb_[ib, q][:, None] - Xs_[lo:hi, q][None, :]) ** 2
    d = np.sqrt(d2); del d2
    for k in range(N_PER):
        todo = np.arange(len(ib))
        while len(todo):
            j = np.argmin(d[todo], 1); dj = d[todo, j]
            fin = np.isfinite(dj)
            todo, j, dj = todo[fin], j[fin], dj[fin]
            if not len(todo):
                break
            s = np.lexsort((dj, j)); first = np.r_[True, j[s][1:] != j[s][:-1]]; win = s[first]
            M[ib[todo[win]], k] = lo + j[win]; Dm[ib[todo[win]], k] = dj[win]
            d[:, j[win]] = np.inf
            lose = np.ones(len(todo), bool); lose[win] = False
            todo = todo[lose]
nctl = (M >= 0).sum(1)
print(f'matching done; controls per binary: {np.bincount(nctl, minlength=N_PER + 1).tolist()}; {time.time() - t0:.0f} s', flush=True)
has = nctl > 0
Bm = Qw[has].reset_index(drop=True); M = M[has]; Dm = Dm[has]; nctl_b = nctl[has]
ii, kk = np.nonzero(M >= 0)                      # binary index, pass
jj = M[ii, kk]
assert len(np.unique(jj)) == len(jj)
Cd = P.iloc[jj].reset_index(drop=True)
Cd['plx'] = Cd.parallax.values.astype(float); Cd['eplx'] = Cd.parallax_error.values.astype(float)
for c in ('M1', 'M2', 'M2_lo', 'period', 'kind'):
    Cd[c] = Bm[c].values[ii]
w = 1.0 / nctl_b[ii]
Sb = A.build_S(Bm, cfg); Sc = A.build_S(Cd, cfg)
Rb = A.analyse(Sb, o); Rc = A.analyse(Sc, o)
print(f'analysis done; {time.time() - t0:.0f} s', flush=True)
absb = np.abs(Bm.b.values); astro = (Bm.kind == 'astro').values
SUB = [('all', np.ones(len(Bm), bool)), ('b10', absb > 10), ('b20', absb > 20), ('astro', astro), ('sb', ~astro), ('b05', absb <= 5),
       ('astro_b10', astro & (absb > 10)), ('sb_b10', ~astro & (absb > 10))]
FLAGS = ['clean', 'full', 'partial', 'cons'] + [f'cons_T{T}' for T in A.TLIST] + ['exc', 'closed_roche']
rows = []
for sub, m in SUB:
    mc = m[ii]
    for f in FLAGS:
        fb = Rb[f] & m; fc = Rc[f] & mc
        nbin = int(fb.sum()); ctl = float(w[fc].sum()); ectl = float(np.sqrt((w[fc] ** 2).sum()))
        rows.append(dict(subset=sub, quantity=f, N_binaries=int(m.sum()), N_controls=int(mc.sum()), binary=nbin, binary_err=float(np.sqrt(nbin)), control_per_binary=ctl, control_err=ectl,
                         control_raw=int(fc.sum()), ratio=nbin / ctl if ctl > 0 else np.nan, diff=nbin - ctl, diff_err=float(np.sqrt(nbin + ectl ** 2))))
pd.DataFrame(rows).to_csv(f'{WORK}/control_counts_{tag}.csv', index=False)


def wstat(z, ww):
    s = np.argsort(z); z, ww = z[s], ww[s]
    cw = np.cumsum(ww) - ww / 2
    med = float(np.interp(0.5 * ww.sum(), cw, z))
    d = np.abs(z - med); s2 = np.argsort(d); d, w2 = d[s2], ww[s2]
    mad = float(np.interp(0.5 * w2.sum(), np.cumsum(w2) - w2 / 2, d))
    neff = ww.sum() ** 2 / (ww ** 2).sum()
    fr = float(ww[z > 3].sum() / ww.sum())
    return med, float(1.2533 * 1.4826 * mad / np.sqrt(neff)), fr, float(np.sqrt(fr * (1 - fr) / neff))


wr = []
for b in ('w1', 'w2'):
    zz = {}
    for lab, S_ in (('binary', Sb), ('control', Sc)):
        with np.errstate(all='ignore'):
            z = S_[f'E_{b}'] / S_[f'sE_{b}']
        zz[lab] = (z, np.isin(S_[f'q_{b}'], ['A', 'B', 'C']) & S_[f'valid_{b}'] & np.isfinite(z))
    for sub, m in SUB:
        for lab, mm, ww in (('binary', m, np.ones(len(Bm))), ('control', m[ii], w)):
            z, v = zz[lab]; s = v & mm
            if not s.any():
                continue
            med, emed, fr, efr = wstat(z[s], ww[s])
            wr.append(dict(band=b, subset=sub, sample=lab, N=int(s.sum()), median_z=med, median_z_err=emed, frac_gt3=fr, frac_gt3_err=efr))
pd.DataFrame(wr).to_csv(f'{WORK}/control_w12_{tag}.csv', index=False)
pd.DataFrame(dict(binary_source_id=Bm.source_id.values[ii], control_source_id=Cd.source_id.values, npass=kk + 1, dist=Dm[ii, kk], weight=w, clean=Rc['clean'], full=Rc['full'],
                  partial=Rc['partial'])).to_parquet(f'{WORK}/control_match_{tag}.parquet')
pd.DataFrame(dict(source_id=Bm.source_id.values, b=Bm.b.values, kind=Bm.kind.values, n_controls=nctl_b, clean=Rb['clean'], full=Rb['full'], partial=Rb['partial'])).to_parquet(f'{WORK}/control_binaries_{tag}.parquet')
dm = {}
for q, nm in enumerate(['bprp0', 'G', 'dist_pc', 'AG']):
    dd = Xs[jj, q] - Xb[has][ii, q]
    dm[nm] = dict(median_diff=float(np.median(dd)), p16_84=[float(np.percentile(dd, 16)), float(np.percentile(dd, 84))], median_binary=float(np.median(Xb[has][:, q])),
                  median_control_weighted=float(wstat(Xs[jj, q], w)[0]), sd=float(sd[q]))
C = dict(tag=tag, n_per=N_PER, n_tiles=int(info['n_tiles']), sky_fraction=info['sky_fraction'], n_binary_wise=int(n_wise), n_binary_in_tiles=int(nb), n_binary_nonfinite=int((~ok_b).sum()),
         n_binary_used=int(len(Bm)), n_binary_without_control=int((~has).sum()), n_controls=int(len(jj)), controls_per_binary_hist=np.bincount(nctl, minlength=N_PER + 1).tolist(),
         n_binary_short=int(((nctl < N_PER) & has).sum()), n_pool=int(len(P)), n_stars=int(n_stars), n_pool_nonfinite_dropped=n_nonfin, n_binary_no_ag=int((~hb[has]).sum()),
         n_control_no_ag=int((~h_p[jj]).sum()), match_quality=dm, match_dist_standardised=dict(median=float(np.median(Dm[ii, kk])), p90=float(np.percentile(Dm[ii, kk], 90)),
         max=float(Dm[ii, kk].max())), seconds=round(time.time() - t0))
json.dump(C, open(f'{WORK}/control_{tag}.json', 'w'), indent=1)
print(json.dumps(C, indent=1))
print(pd.DataFrame(rows).query("subset in ['all','b10','b20','astro','sb']").to_string(index=False))
print(pd.DataFrame(wr).to_string(index=False))
