"""dysonv2 stage d: exclusion and consistency of the binary sample (paper Method 'Testing each system', 'Where a sphere can sit', 'Systems with an infrared excess').

Inputs : out/sonnet/dysonv2/qs_<tag>.parquet (dysonv2_core.py merge), phot_relations.json (dysonv2_phot.py).
Method : dysonv2_lib / dysonv2_ana: f_max(T) on the 49-temperature grid and at T_min itself; excluded at every allowed temperature (T_min <= T <= 1500 K; the point T_min and grid T >= T_min);
         clean excess (W3 or W4 > 5 sigma, quality A/B, cc_flags 0, AllWISE match < 1", point source); consistency at allowed T >= 70 K (chi2 < 16 and 1/3 < L_fit/L_MS(M2) < 3, partial 0.03-1/3);
         'consistent only below T_min' = consistent at some T >= 70 K ignoring T_min but not at an allowed one; fine-grid check (600 temperatures, 50-1500 K).
Outputs: res_<tag>.parquet (per quality-sample system: source_id, tmin, L2, L2_lo, M2, M2_lo, b, kind, wise ok, exc, f_tmin, clean, full, partial, any70, closed_roche, T_best, ratio_best, chi2_best,
         cons_T<T> for T in 100,150,200,300,500,700,1000, f95_<T> for the 49 grid temperatures as float32), E_<tag>.parquet (rows of the clean-excess systems with all qs columns + results),
         counts_analyze_<tag>.json (every count of the Results text with its denominator; see the keys), table_excl_<tag>.csv (allowed / excluded by mass bin and T).
Usage  : python -I dysonv2_analyze.py <tag> [name]   name = output suffix for test runs (default none)"""
import os, sys, json, time
import numpy as np, pandas as pd
sys.path.insert(0, '/path/to/project/scripts')
import dysonv2_lib as L, dysonv2_ana as A

WORK = A.WORK
tag = sys.argv[1]
t0 = time.time()
Q = pd.read_parquet(f'{WORK}/qs_{tag}.parquet')
if os.environ.get('DYSONV2_NROWS'):
    Q = Q.iloc[:int(os.environ['DYSONV2_NROWS'])].reset_index(drop=True)
if tag == 'dr4':
    A.locus_v1()                       # v1 photosphere locus for the robustness variant (built once here)
cfg = A.Cfg(ph=os.environ.get('DYSONV2_PH', 'v2'))
o = cfg.o()
S = A.build_S(Q, cfg)
n = S['n']
print(f'{n:,} systems; S built in {time.time() - t0:.0f} s', flush=True)
R = A.analyse(S, o)
print(f'analysed in {time.time() - t0:.0f} s', flush=True)
astro = (Q.kind == 'astro').values; wise = S['ok']; base = wise & S['ext0']
absb = np.abs(S['b']); hib = absb > 10
tm = S['tmin']
C = dict(tag=tag, n_qs=int(n), n_wise=int(wise.sum()), n_base=int(base.sum()), n_astro=int(astro.sum()), n_sb=int((~astro).sum()), n_highb=int(hib.sum()))
C['tmin'] = dict(median=float(np.median(tm)), p10=float(np.percentile(tm, 10)), p90=float(np.percentile(tm, 90)), n_lt70=int((tm < 70).sum()), n_gt1500=int((tm > 1500).sum()),
                 median_astro=float(np.median(tm[astro])), median_sb=float(np.median(tm[~astro])))
C['M2'] = dict(median=float(np.median(S['M2'])), p10=float(np.percentile(S['M2'], 10)), p90=float(np.percentile(S['M2'], 90)), L2_median=float(np.median(S['L2'])))
C['photometry'] = dict(n_have_ag=int(S['have_ag'].sum()), n_no_ag=int((~S['have_ag']).sum()), n_no_ag_wise=int((~S['have_ag'] & wise).sum()),
                       n_ag_error=int((Q.ag_gspphot_upper.values > Q.ag_gspphot_lower.values).sum()))
# bands: number of systems with at least one valid band
anyv = np.zeros(n, bool)
for b in L.BANDS:
    anyv |= S[f'valid_{b}']
    C['photometry'][f'n_valid_{b}'] = int(S[f'valid_{b}'].sum()); C['photometry'][f'n_ul_{b}'] = int((S[f'up_{b}'] & S[f'valid_{b}']).sum())
C['photometry']['n_any_valid_band'] = int(anyv.sum())
# exclusion
ex = R['exc']
C['exc'] = dict(n=int(ex.sum()), astro=int((ex & astro).sum()), sb=int((ex & ~astro).sum()), frac_wise=float(ex.sum() / wise.sum()), frac_all=float(ex.sum() / n),
                n_highb=int((ex & hib).sum()), n_wise_highb=int((wise & hib).sum()))
# old rule (grid T >= T_min only, no point T_min)
fg = R['f_grid']; alw = L.allowed_grid(S)
old = np.all((fg < o.thr) | ~alw, 1) & (tm <= 1500)
C['exc']['n_old_rule'] = int(old.sum()); C['exc']['n_old_not_new'] = int((old & ~ex).sum()); C['exc']['n_new_not_old'] = int((ex & ~old).sum())
C['exc']['n_f_tmin_ge_thr_among_old'] = int((old & (R['f_tmin'] >= o.thr)).sum())
# per temperature
TF = [int(t) for t in L.TGRID]
rows = []
f_med = {}
for j, T in enumerate(TF):
    al = (tm <= T) & (tm <= 1500)
    e = al & (fg[:, j] < o.thr)
    fin = al & np.isfinite(fg[:, j]) & wise & np.isfinite(fg[:, j]) & (fg[:, j] < np.inf)
    rows.append(dict(T=T, allowed=int(al.sum()), excluded=int(e.sum()), allowed_highb=int((al & hib).sum()), excluded_highb=int((e & hib).sum()), n_wise_allowed=int((al & wise).sum()),
                     n_finite_f=int(fin.sum()), median_f=float(np.median(fg[fin, j])) if fin.any() else np.nan))
C['per_T'] = rows
# median f_max (300 K, 1000 K) among all systems with an AllWISE match and finite f (all systems, not only the Roche-allowed: the text of the paper)
for T in (300, 1000):
    j = TF.index(T)
    fin = wise & np.isfinite(fg[:, j]) & (fg[:, j] < np.inf)
    C[f'median_f_{T}_wise'] = dict(n=int(fin.sum()), median=float(np.median(fg[fin, j])))
# mass-bin table (median M2)
tab = []
for i in range(5):
    m = (S['M2'] >= A.MBINS[i]) & (S['M2'] < A.MBINS[i + 1])
    r = dict(bin=A.MBIN_LAB[i], N=int(m.sum()))
    for T in (100, 200, 300, 500, 1000):
        j = TF.index(T); al = m & (tm <= T)
        r[f'allowed_{T}'] = int(al.sum()); r[f'excluded_{T}'] = int((al & (fg[:, j] < o.thr)).sum())
    r['excluded_all_allowed'] = int((m & ex).sum())
    tab.append(r)
tot = dict(bin='all', N=int(n))
for k in tab[0]:
    if k not in ('bin', 'N'):
        tot[k] = int(sum(r[k] for r in tab))
tab.append(tot)
pd.DataFrame(tab).to_csv(f'{WORK}/table_excl_{tag}.csv', index=False)
C['table_excl'] = tab
assert tab[-1]['N'] == sum(r['N'] for r in tab[:5]), 'mass bins do not cover the sample'
# class III
c3 = Q.classIII.values.astype(bool)
cb = c3 & base & astro
C['classIII'] = dict(n=int(c3.sum()), n_base=int(cb.sum()), n_base_exc=int((cb & ex).sum()), n_exc=int((c3 & ex).sum()), n_wise=int((c3 & wise).sum()))
# flow
cl = R['clean']
C['flow'] = dict(NcleanExc=int(cl.sum()), NconsFull=int(R['full'].sum()), NconsPartial=int(R['partial'].sum()), NconsAny=int(R['cons'].sum()), NrocheClosed=int(R['closed_roche'].sum()),
                 NrocheClosedFull=int((R['any_full'] & ~R['cons']).sum()), NrocheClosedPartial=int((R['any_part'] & ~R['cons'] & ~R['any_full']).sum()),
                 NrocheClosed_tmin_gt1500=int((R['closed_roche'] & (tm > 1500)).sum()), n_any70=int(R['any70'].sum()),
                 NcleanExc_highb=int((cl & hib).sum()), NconsAny_highb=int((R['cons'] & hib).sum()), NcleanExc_astro=int((cl & astro).sum()),
                 NrocheRemaining=int(R['cons'].sum()))
C['flow']['n_cons_by_T'] = {str(T): int(R[f'cons_T{T}'].sum()) for T in A.TLIST}
C['flow']['n_cons_by_T_highb'] = {str(T): int((R[f'cons_T{T}'] & hib).sum()) for T in A.TLIST}
C['flow']['n_allowed_by_T'] = {str(T): int(((tm <= T)).sum()) for T in A.TLIST}
C['flow']['n_allowed_by_T_highb'] = {str(T): int(((tm <= T) & hib).sum()) for T in A.TLIST}
# fine grid check (excluded systems)
fgc = A.fine_grid_check(S, ex, o)
C['fine_grid'] = fgc; C['fine_grid']['pct_reach_thr'] = 100 * fgc['n_reach_thr'] / max(fgc['n_excluded'], 1)
print('fine grid', fgc, f'{time.time() - t0:.0f} s', flush=True)
# stored results
res = pd.DataFrame(dict(source_id=Q.source_id.values, kind=Q.kind.values, b=S['b'], M2=S['M2'], M2_lo=S['M2lo'], L2=S['L2'], L2_lo=S['L2lo'], tmin=tm, ok=wise, ext0=S['ext0'],
                        exc=ex, f_tmin=R['f_tmin'], clean=cl, full=R['full'], partial=R['partial'], any70=R['any70'], closed_roche=R['closed_roche'], T_best=R['T_best'],
                        ratio_best=R['ratio_best'], chi2_best=R['chi2_best'], classIII=c3))
for T in A.TLIST:
    res[f'cons_T{T}'] = R[f'cons_T{T}']
for j, T in enumerate(TF):
    res[f'f95_{T}'] = fg[:, j].astype(np.float32)
res.to_parquet(f'{WORK}/res_{tag}.parquet')
Ei = np.where(cl)[0]
E = pd.concat([Q.iloc[Ei].reset_index(drop=True), res.iloc[Ei].drop(columns=['source_id', 'kind', 'b', 'M2', 'M2_lo', 'classIII']).reset_index(drop=True)], axis=1)
for b in ('w3', 'w4'):
    E[f'z_{b}'] = S[f'z_{b}'][Ei]
for b in L.BANDS:
    E[f'E_{b}'] = S[f'E_{b}'][Ei]; E[f'sE_{b}'] = S[f'sE_{b}'][Ei]; E[f'Fph_{b}'] = S[f'Fph_{b}'][Ei]; E[f'F_{b}'] = S[f'F_{b}'][Ei]; E[f'sph_{b}'] = S[f'sph_{b}'][Ei]
E.to_parquet(f'{WORK}/E_{tag}.parquet')
C['seconds'] = round(time.time() - t0)
json.dump(C, open(f'{WORK}/counts_analyze_{tag}.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in C.items() if k not in ('per_T', 'table_excl')}, indent=1)[:3500])
