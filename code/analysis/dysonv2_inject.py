"""dysonv2 stage e: injection tests (paper Method 'Injection tests', 'Population limit').

Inputs : out/sonnet/dysonv2/qs_<tag>.parquet, res_<tag>.parquet (dysonv2_analyze.py), phot_relations.json.
Tests  :
 1. Gaussian injections of 18 shell types (single 120, 250, 600 K; two components 100+300, 150+400, 200+600, 300+1000 K with 25 / 50 / 75 per cent of the luminosity in the colder one;
    dL/dlnT ~ T^p between 100 and 1000 K, p = -1, 0, 1) into NinjPerType = 10,000 randomly chosen systems of the binary sample with an AllWISE match per type (independent draw per type),
    luminosity L_MS(M2_lo) (f = 1); detected bands: shell flux added, catalogue error kept; upper-limit bands: photosphere + shell + N(0, UL/2), detected when above the limit.
    Recorded per type: N; N_roche (T_min <= coldest temperature of the shell); false exclusion at every grid T in 70-1000 K (all N); excluded at every allowed temperature (excluded_all) among the
    Roche-allowed; clean excess; clean and consistent with a complete sphere (full) and with a complete or partial sphere, among all and among the Roche-allowed.
 2. Own-residual injections: the flux of the shell (f = 1) added to every system's own measured excess E_b (valid bands, upper-limit bands at their limit) and f_max recomputed:
    (a) single-temperature sphere at each of the 49 grid temperatures T >= T_min and at T = T_min (trials = all quality-sample systems x allowed temperatures; the injected sphere is
        'judged excluded at its own temperature' when f_max(T) < 0.8); (b) of those, trials in which the injected sphere is excluded at EVERY allowed temperature; systems with at least one;
        the fraction of the systems that are excluded in the real data and have at least one such trial; (c) the 18 shell types injected into the systems whose Roche lobe allows the coldest
        temperature, excluded at every allowed temperature.
 3. eps(T): a single-temperature sphere at T = 100, 150, 200, 300, 500, 700, 1000 K injected once (Gaussian) into every system with T >= T_min; recovered = clean W3 / W4 excess and consistent at T
    (chi2 < 16, 1/3 < L_fit/L_MS(M2) < 3); systems without an AllWISE match count as not recovered; all systems and |b| > 10 deg.
Outputs: inject_<tag>.json, gauss_table_<tag>.csv, eps_<tag>.csv, own_<tag>.json.
Usage  : python -I dysonv2_inject.py <tag> [gauss|own|eps|all]"""
import os, sys, json, time
import numpy as np, pandas as pd
sys.path.insert(0, '/path/to/project/scripts')
import dysonv2_lib as L, dysonv2_ana as A

WORK = A.WORK
tag = sys.argv[1]; what = sys.argv[2] if len(sys.argv) > 2 else 'all'
NINJ = int(os.environ.get('DYSONV2_NINJ', 10000))
t0 = time.time()
Q = pd.read_parquet(f'{WORK}/qs_{tag}.parquet')
if os.environ.get('DYSONV2_NROWS'):
    Q = Q.iloc[:int(os.environ['DYSONV2_NROWS'])].reset_index(drop=True)
cfg = A.Cfg(); o = cfg.o()
S = A.build_S(Q, cfg); n = S['n']
res = pd.read_parquet(f'{WORK}/res_{tag}.parquet', columns=['source_id', 'exc'])[:n]
assert (res.source_id.values == Q.source_id.values).all()
EXC = res.exc.values
TF = [int(t) for t in L.TGRID]
print(f'{n:,} systems; S built {time.time() - t0:.0f} s', flush=True)
TYPES = L.shell_types()


def full_pass(Sx, o):
    """exclusion / selection results of an (injected) arrays dict"""
    ex, ft, fg = L.excluded_all(Sx, o)
    F70 = fg[:, [j for j, T in enumerate(TF) if 70 <= T <= 1000]]
    cl = L.clean_excess(Sx, o); ci = np.where(cl)[0]
    full = np.zeros(Sx['n'], bool); cons = np.zeros(Sx['n'], bool)
    if len(ci):
        C = L.consistency(Sx, ci, o); full[ci] = C['full']; cons[ci] = C['cons']
    return dict(exc=ex, exc7010=np.all(F70 < o.thr, 1), clean=cl, full=full, cons=cons)


def gauss():
    rows = []
    wise_idx = np.where(S['ok'])[0]
    for k, (name, spec) in enumerate(TYPES.items()):
        rng = np.random.default_rng(np.random.SeedSequence([20261216, k]))
        ii = np.sort(rng.choice(wise_idx, size=min(NINJ, len(wise_idx)), replace=False))
        Si = L.take(S, ii)
        Sj = L.inject_gauss(Si, spec, rng)
        r = full_pass(Sj, o)
        tc = L.spec_tcold(spec)
        roche = (Si['tmin'] <= tc) & (Si['tmin'] <= 1500)
        before = full_pass(Si, o)
        rows.append(dict(shell=name, kind=spec[0], T_cold=tc, N=len(ii), N_roche=int(roche.sum()),
                         false_exc7010_all=int(r['exc7010'].sum()), false_exc7010_roche=int((r['exc7010'] & roche).sum()), false_exc_allowed_roche=int((r['exc'] & roche).sum()),
                         clean_all=int(r['clean'].sum()), clean_roche=int((r['clean'] & roche).sum()), full_all=int(r['full'].sum()), full_roche=int((r['full'] & roche).sum()),
                         cons_all=int(r['cons'].sum()), cons_roche=int((r['cons'] & roche).sum()),
                         exc_before_all=int(before['exc'].sum()), exc_before_roche=int((before['exc'] & roche).sum()), full_before_all=int(before['full'].sum())))
        print(f'gauss {name}: {rows[-1]}  {time.time() - t0:.0f} s', flush=True)
    G = pd.DataFrame(rows)
    G.to_csv(f'{WORK}/gauss_table_{tag}.csv', index=False)
    return G


def own():
    o_ = o
    out = dict(trials=0, trials_valid=0, trials_tmin=0, false=0, false_tmin=0, full=0, full_tmin=0)
    sys_full = np.zeros(n, bool); per_T = []
    Fb = S['Fbol_lo']
    inr = S['tmin'] <= 1500
    for step in range(len(TF) + 1):
        if step < len(TF):
            T = TF[step]; al = (S['tmin'] <= T) & inr; Tv = np.full(n, float(T))
        else:
            al = inr; Tv = np.where(inr, S['tmin'], 1000.0)
        ii = np.where(al)[0]
        if len(ii) == 0:
            continue
        Si = L.take(S, ii); Fbi = Fb[ii]
        K = {b: L.K_at(b, Tv[ii]) for b in L.BANDS}
        extra = {b: K[b] * Fbi for b in L.BANDS}
        f = L.fmax_sys(Si, Tv[ii], o_, extra=extra)
        valid = np.zeros(len(ii), bool)
        for b in L.BANDS:
            valid |= Si[f'valid_{b}']
        fl = f < o_.thr
        # full claim: the injected sphere is also excluded at every other allowed temperature
        jj = np.where(fl)[0]
        fulls = np.zeros(len(ii), bool)
        if len(jj):
            Sf = L.take(Si, jj)
            for b in L.BANDS:
                Sf[f'E_{b}'] = Sf[f'E_{b}'] + extra[b][jj]
            ex, ft, fg = L.excluded_all(Sf, o_)
            fulls[jj] = ex
        sys_full[ii] |= fulls
        out['trials'] += len(ii); out['trials_valid'] += int(valid.sum()); out['false'] += int(fl.sum()); out['full'] += int(fulls.sum())
        if step == len(TF):
            out['trials_tmin'] += len(ii); out['false_tmin'] += int(fl.sum()); out['full_tmin'] += int(fulls.sum())
        per_T.append(dict(T=('tmin' if step == len(TF) else TF[step]), trials=int(len(ii)), trials_valid=int(valid.sum()), false=int(fl.sum()), full=int(fulls.sum())))
        print(f'own step {step}: {per_T[-1]}  {time.time() - t0:.0f} s', flush=True)
    out['systems_with_false_full'] = int(sys_full.sum())
    np.save(f'{WORK}/own_false_ids_{tag}.npy', res.source_id.values[sys_full & EXC])   # excluded systems in which an injected sphere is still excluded (flux below the predicted photosphere)
    out['systems_exc_real'] = int(EXC.sum()); out['systems_exc_real_with_false_full'] = int((sys_full & EXC).sum())
    out['frac_exc_real_with_false_full'] = float((sys_full & EXC).sum() / max(EXC.sum(), 1))
    out['per_T'] = per_T
    # shell types injected into every Roche-allowed system (own residuals)
    st = []
    for name, spec in TYPES.items():
        tc = L.spec_tcold(spec)
        ii = np.where((S['tmin'] <= tc) & (S['tmin'] <= 1500))[0]
        Si = L.take(S, ii)
        sph = L.shell_flux(Si, spec)
        for b in L.BANDS:
            Si[f'E_{b}'] = Si[f'E_{b}'] + sph[b]
        ex, ft, fg = L.excluded_all(Si, o_)
        st.append(dict(shell=name, N_roche=int(len(ii)), false_full=int(ex.sum()), systems_exc_real=int((EXC[ii]).sum()), false_full_among_exc_real=int((ex & EXC[ii]).sum())))
        print('own type', st[-1], f'{time.time() - t0:.0f} s', flush=True)
    out['types'] = st
    json.dump(out, open(f'{WORK}/own_{tag}.json', 'w'), indent=1)
    return out


def eps():
    rows = []
    hib = np.abs(S['b']) > 10
    for T in A.TLIST:
        idx, rec = A.eps_at(S, T, o, seed=1)
        h = hib[idx]
        rows.append(dict(T=T, N_T=int(len(idx)), n_rec=int(rec.sum()), eps=float(rec.mean()), N_T_highb=int(h.sum()), n_rec_highb=int((rec & h).sum()),
                         eps_highb=float((rec & h).sum() / max(h.sum(), 1)), N_T_wise=int(S['ok'][idx].sum())))
        print('eps', rows[-1], f'{time.time() - t0:.0f} s', flush=True)
    E = pd.DataFrame(rows); E.to_csv(f'{WORK}/eps_{tag}.csv', index=False)
    return E


if __name__ == '__main__':
    if what in ('gauss', 'all'):
        gauss()
    if what in ('own', 'all'):
        own()
    if what in ('eps', 'all'):
        eps()
    print('done', f'{time.time() - t0:.0f} s')
