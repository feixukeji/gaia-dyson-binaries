"""dysonv2 stage f3: mass-shuffle test and its sensitivity (paper Method 'Population limit', last paragraph).

Test   : among the clean-excess systems (E_<tag>.parquet) the companion masses (M2, M2_lo with L_MS) are shuffled within cells of primary mass (bins of 0.1 Msun from 0.4 to 2.4) and
         distance (log10 d in bins of 0.15 dex from 1.0 to 3.4), as in dysondr4_eval.py; for every shuffle T_min is recomputed for the new companion (Eggleton lobe, own period and M1) and
         the number of systems consistent with a complete sphere at an allowed temperature (consistency() with the v2 rule) is counted.  NDRAW = 2000 shuffles, seeds
         SeedSequence([2, 0]) (all systems) and SeedSequence([2, 1]) (|b| > 10 deg, shuffled within that subset).
Power  : k = 0, 50, 100, 200, 400 injected spheres are added to the real sample: k systems of the quality sample that are not in E, with an AllWISE match, receive a single-temperature sphere
         (f = 1; T drawn from 150, 200, 300, 500, 700, 1000 K among those that fit in the Roche lobe) and join E when they pass the selection (clean excess and consistent at T); the test is
         repeated (500 shuffles each).  shift per sphere = slope of (real - shuffled mean) against k; k(1.645) = 1.645 sd(k = 0) / slope = spheres needed for a one-sided 5 per cent significance.
Output : shuffle_<tag>.json, shuffle_draws_<tag>.npz.   Usage: python -I dysonv2_shuffle.py <tag>"""
import os, sys, json, time
import numpy as np, pandas as pd
sys.path.insert(0, '/path/to/project/scripts')
import dysonv2_lib as L, dysonv2_ana as A

WORK = A.WORK; tag = sys.argv[1]; t0 = time.time()
NDRAW = int(os.environ.get('DYSONV2_NDRAW', 2000))
Q = pd.read_parquet(f'{WORK}/qs_{tag}.parquet')
if os.environ.get('DYSONV2_NROWS'):
    Q = Q.iloc[:int(os.environ['DYSONV2_NROWS'])].reset_index(drop=True)
cfg = A.Cfg(); o = cfg.o()
S = A.build_S(Q, cfg); n = S['n']
res = pd.read_parquet(f'{WORK}/res_{tag}.parquet', columns=['source_id', 'clean', 'full'])[:n]
assert (res.source_id.values == Q.source_id.values).all()
Ei = np.where(res.clean.values)[0]


def cat_S(a, b):
    out = {}
    for k, v in a.items():
        out[k] = np.concatenate([v, b[k]]) if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == a['n'] else v
    out['n'] = a['n'] + b['n']
    return out


def cells(SE):
    d = np.log10(SE['dist'])
    return np.digitize(SE['M1'], np.arange(0.4, 2.5, 0.1)) * 100 + np.digitize(d, np.arange(1.0, 3.5, 0.15))


def count(SE, perm):
    """SE: arrays of the excess systems; perm: index array (shuffled companions)"""
    T = dict(SE)
    for k in ('M2', 'M2lo', 'L2', 'L2lo'):
        T[k] = SE[k][perm]
    T['tmin'] = L.tmin_fn(SE['M1'], T['M2lo'], SE['period'], T['L2lo'])
    C = L.consistency(T, np.arange(SE['n']), o)
    return C['full']


def run(SE, mask, ndraw, seed_id):
    sub = np.where(mask)[0]
    S1 = L.take(SE, sub)
    real = int(count(S1, np.arange(S1['n'])).sum())
    cl = cells(S1); cell_idx = [np.where(cl == c)[0] for c in np.unique(cl)]
    rng = np.random.default_rng(np.random.SeedSequence([2, seed_id]))
    draws = np.empty(ndraw)
    for d in range(ndraw):
        perm = np.arange(S1['n'])
        for ci in cell_idx:
            if len(ci) > 1:
                perm[ci] = rng.permutation(ci)
        draws[d] = count(S1, perm).sum()
    return real, draws


SE = L.take(S, Ei)
hibE = np.abs(SE['b']) > 10
real, dr = run(SE, np.ones(SE['n'], bool), NDRAW, 0)
print(f'all: n {SE["n"]}, real {real}, shuffled {dr.mean():.1f} +- {dr.std():.1f}; {time.time() - t0:.0f} s', flush=True)
real_b, dr_b = run(SE, hibE, NDRAW, 1)
print(f'|b|>10: n {int(hibE.sum())}, real {real_b}, shuffled {dr_b.mean():.1f} +- {dr_b.std():.1f}; {time.time() - t0:.0f} s', flush=True)
out = dict(tag=tag, n_excess=int(SE['n']), real=real, mean=float(dr.mean()), sd=float(dr.std()), p=float((dr >= real).mean()), ndraw=NDRAW,
           n_excess_highb=int(hibE.sum()), real_highb=real_b, mean_highb=float(dr_b.mean()), sd_highb=float(dr_b.std()), p_highb=float((dr_b >= real_b).mean()))
np.savez(f'{WORK}/shuffle_draws_{tag}.npz', all=dr, highb=dr_b, real=real, real_highb=real_b)
# power
rng = np.random.default_rng(np.random.SeedSequence([2, 99]))
Tpool = np.array([150, 200, 300, 500, 700, 1000.0])
cand = np.where(S['ok'] & ~res.clean.values)[0]
ks = [0, 50, 100, 200, 400]
rows = []
inj_sel = []
order = rng.permutation(len(cand))
pos = 0
need = max(ks)
Sinj = None
while sum(len(x) for x in inj_sel) < need and pos < len(order):
    ii = np.sort(cand[order[pos:pos + 20000]]); pos += 20000
    Ti = rng.choice(Tpool, len(ii))
    for T in Tpool:
        jj = ii[Ti == T]
        ok = S['tmin'][jj] <= T
        jj = jj[ok]
        if len(jj) == 0:
            continue
        Sj = L.inject_gauss(L.take(S, jj), ('single', float(T)), rng)
        cl = L.clean_excess(Sj, o); ci = np.where(cl)[0]
        if len(ci) == 0:
            continue
        c = L.cons_at_T(Sj, ci, T, o)
        keep = ci[c]
        Sk = L.take(Sj, keep)
        inj_sel.append((Sk, T))
pool_parts = [p for p, _ in inj_sel]
Spool = pool_parts[0]
for p in pool_parts[1:]:
    Spool = cat_S(Spool, p)
Spool = L.take(Spool, rng.permutation(Spool['n']))
print(f'injected, selected spheres available: {Spool["n"]}', flush=True)
for k in ks:
    Sk = cat_S(SE, L.take(Spool, np.arange(k))) if k else SE
    rk, dk = run(Sk, np.ones(Sk['n'], bool), 500, 10 + k)
    rows.append(dict(k=k, real=rk, mean=float(dk.mean()), sd=float(dk.std()), real_minus_mean=float(rk - dk.mean())))
    print('power', rows[-1], f'{time.time() - t0:.0f} s', flush=True)
P = pd.DataFrame(rows)
slope = float(np.polyfit(P.k, P.real_minus_mean, 1)[0])
out['power'] = rows; out['shift_per_sphere'] = slope; out['k_1645'] = float(1.645 * P.sd.iloc[0] / slope) if slope > 0 else None
json.dump(out, open(f'{WORK}/shuffle_{tag}.json', 'w'), indent=1)
print(json.dumps(out, indent=1)[:2500])
