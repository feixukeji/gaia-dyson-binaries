"""dysonv2 stage f2: robustness variants (one SLURM array task per variant; paper Discussion 'Assumptions and their direction').

Variants (name: change): baseline; lms07 / lms05: L_MS x 0.7 / x 0.5 (injected spheres and the exclusion use the scaled luminosity); mann: Mann et al. (2019) M_Ks-mass relation for M < 0.7 Msun;
kappa3: f_max term max(E,0) + 3 sigma; thr05 / thr10: 'excluded' = f_max < 0.5 / 1.0; ul_half: upper-limit band sigma = limit / 2; v1phot: the v1 photosphere (G - W against observed
BP-RP of the binary sample, no extinction); tmin_med: T_min from M2 (and L_MS(M2)) instead of the 16th percentile; clean3 / clean7: clean excess above 3 / 7 sigma; merr05 / merr30: model error 5 / 30 per cent;
chi2_78: chi2 < 7.8.
Per variant: n_exc (excluded at every allowed T), NcleanExc, NconsFull, NconsPartial, NconsAny, n_cons_T (300, 1000 K, full window, T >= T_min), N_T, eps(T) at 300 and 1000 K (own injection with the variant),
F95(T) = mu95(n_cons_T) / (eps N_T) with every consistent system counted as a possible sphere (no deblending or Roche checks beyond T >= T_min), all systems and |b| > 10 deg.
Output: robust_<tag>_<name>.json.   Usage: python -I dysonv2_robust.py <tag> <variant index | name | list>"""
import os, sys, json, time
import numpy as np, pandas as pd
sys.path.insert(0, '/path/to/project/scripts')
import dysonv2_lib as L, dysonv2_ana as A
from scipy.stats import chi2 as _chi2

VAR = [('baseline', {}), ('lms07', dict(lscale=0.7)), ('lms05', dict(lscale=0.5)), ('mann', dict(lfun='mann')), ('kappa3', dict(opts=dict(kappa=3.0))),
       ('thr05', dict(opts=dict(thr=0.5))), ('thr10', dict(opts=dict(thr=1.0))), ('ul_half', dict(opts=dict(ul='half'))), ('v1phot', dict(ph='v1')),
       ('tmin_med', dict(tmin_from='med')), ('clean3', dict(opts=dict(zcl=3.0))), ('clean7', dict(opts=dict(zcl=7.0))), ('merr05', dict(opts=dict(merr=0.05))),
       ('merr30', dict(opts=dict(merr=0.30))), ('chi2_78', dict(opts=dict(chi2max=7.8)))]
tag = sys.argv[1]; sel = sys.argv[2]
if sel == 'list':
    print(' '.join(f'{i}:{n}' for i, (n, _) in enumerate(VAR))); sys.exit()
name, kw = VAR[int(sel)] if sel.isdigit() else [v for v in VAR if v[0] == sel][0]
WORK = A.WORK; t0 = time.time()
Q = pd.read_parquet(f'{WORK}/qs_{tag}.parquet')
if os.environ.get('DYSONV2_NROWS'):
    Q = Q.iloc[:int(os.environ['DYSONV2_NROWS'])].reset_index(drop=True)
cfg = A.Cfg(name=name, **kw); o = cfg.o()
S = A.build_S(Q, cfg); n = S['n']
R = A.analyse(S, o, tlist=[300, 1000])
hib = np.abs(S['b']) > 10; tm = S['tmin']
out = dict(variant=name, config={k: v for k, v in kw.items()}, n_qs=int(n), n_wise=int(S['ok'].sum()), n_exc=int(R['exc'].sum()), n_exc_highb=int((R['exc'] & hib).sum()),
           NcleanExc=int(R['clean'].sum()), NconsFull=int(R['full'].sum()), NconsPartial=int(R['partial'].sum()), NconsAny=int(R['cons'].sum()), NrocheClosed=int(R['closed_roche'].sum()),
           n_exc_300=int(((tm <= 300) & (R['f_grid'][:, [int(t) for t in L.TGRID].index(300)] < o.thr)).sum()),
           n_exc_1000=int(((tm <= 1000) & (R['f_grid'][:, [int(t) for t in L.TGRID].index(1000)] < o.thr)).sum()))
for T in (300, 1000):
    idx, rec = A.eps_at(S, T, o, seed=7)
    h = hib[idx]
    for lab, m_ in (('all', np.ones(len(idx), bool)), ('highb', h)):
        NT = int(m_.sum()); eps = float((rec & m_).sum() / max(NT, 1))
        nc = int((R[f'cons_T{T}'] & (np.ones(n, bool) if lab == 'all' else hib)).sum())
        mu = float(_chi2.ppf(0.95, 2 * (nc + 1)) / 2)
        out[f'T{T}_{lab}'] = dict(N_T=NT, eps=eps, n_cons=nc, mu95=mu, F95=mu / (eps * NT) if eps > 0 and NT > 0 else None)
out['seconds'] = round(time.time() - t0)
json.dump(out, open(f'{WORK}/robust_{tag}_{name}.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
