"""dysonv2 stage c: companion masses (256-draw Monte Carlo), dark-companion triage, quality sample (paper Method 'Companion masses', Data 'Binary sample').

Input  : out/sonnet/dysonv2/sol_<tag>.parquet (dysonv2_prep.py; one solution per source, parallax / error > 5).
Method : primary mass M1 = FLAME mass where available, else the main-sequence table at M_G,0 = G + 5 log10(parallax/100 mas) - A_G (A_G = 0 where missing);
         giant flag = (M_G,0 < 3.5 and BP-RP > 0.95) or log g(GSP-Phot) < 3.6.
         Per system 256 draws, independent Gaussians with the catalogue errors of a0 (astrometric: Thiele-Innes constants where the four constants and their errors exist, else the photocentre
         semi-major axis 'sma' with its error), parallax, K1, period, eccentricity (clipped to 0-0.999, period > 0), and M1 log-normal with 10 per cent width.
         Astrometric: a1 = a0 / parallax [au]; a1^3 / P^2 = M2^3 / (M1 + M2)^2 (P in yr, solved for M2 by bisection).  Spectroscopic: mass function
         f = 1.0361e-7 (1 - e^2)^1.5 K^3 P [days] = M2^3 sin^3 i / (M1 + M2)^2 with sin i = 1, solved for M2.
         M2 = median over draws, M2_lo = 16th percentile.  Seeds: numpy SeedSequence([20261214, shard]), shard = block of SHARD rows in file order.
         Dark-companion triage (class III), copied from dysondr4_dyson.py: astrometric a1^3/P^2 normalised amplitude A_mrf (median over the draws, std = eA_mrf) larger than the brightest
         main-sequence triple's curve maximum by 2 sigma and orbit significance > 10.
         Quality sample: M2_lo >= 0.08, M2 <= 3, parallax / error > 10, significance > 10, not giant.
Outputs: out/sonnet/dysonv2/core_<tag>/part_NNN.parquet (per shard: source_id, M1, MG0, giant, M2, M2_lo, A_mrf, eA_mrf, a0, a0_src, A_triple_max, classIII, n_draw_ok),
         then `merge` -> core_<tag>.parquet (sol + core columns, all systems) and qs_<tag>.parquet (quality sample), counts_core_<tag>.json.
Usage  : python -I dysonv2_core.py <tag> shards <task> <ntask>    process shards task, task + ntask, ... (SLURM array)
         python -I dysonv2_core.py <tag> merge"""
import os, sys, json, time, glob
import numpy as np, pandas as pd, pyarrow.parquet as pq
sys.path.insert(0, '/path/to/project/scripts')
import dysonv2_lib as L

R = '/path/to/out'
WORK = os.environ.get('DYSONV2_WORK', f'{R}/sonnet/dysonv2')
NMC, SHARD, SEED = 256, 50000, 20261214
import warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)


def solve_q(y, fn, lo=1e-4, hi=1e3):
    """vectorised bisection for fn(q) = y (fn increasing)"""
    a = np.full_like(y, lo); b = np.full_like(y, hi)
    for _ in range(60):
        m = np.sqrt(a * b); g = fn(m) < y
        a = np.where(g, m, a); b = np.where(g, b, m)
    return np.sqrt(a * b)


def a0_of(A, B, F, G):
    u = (A ** 2 + B ** 2 + F ** 2 + G ** 2) / 2; v = A * G - B * F
    return np.sqrt(u + np.sqrt(np.clip((u + v) * (u - v), 0, None)))


qg = np.logspace(-2, 1.3, 300)


def A_curve(m1_, triple):
    m2 = qg * m1_
    f2 = 2 * 10 ** (-0.4 * L.MG_ms(m2 / 2)) if triple else 10 ** (-0.4 * L.MG_ms(m2))
    beta = f2 / (f2 + 10 ** (-0.4 * L.MG_ms(m1_)))
    return qg / (1 + qg) ** (2 / 3) - beta * (1 + qg) ** (1 / 3)


_AMAX = {}


def amax(m1g):
    for m in np.unique(m1g):
        if m not in _AMAX:
            _AMAX[m] = A_curve(m, True).max()
    return np.array([_AMAX[m] for m in m1g])


def process(D, rng):
    """masses and triage columns for the rows of D (a DataFrame of sol_<tag>.parquet)"""
    n = len(D)
    ia = (D.kind == 'astro').values
    plx = D.plx.values.astype(float); eplx = D.eplx.values.astype(float)
    ag = np.nan_to_num(D.ag_gspphot.values.astype(float), nan=0.0)
    MG0 = D.gmag.values.astype(float) + 5 * np.log10(plx / 100) - ag
    M1 = np.where(np.isfinite(D.mass_flame.values.astype(float)), D.mass_flame.values.astype(float), L.mass_from_MG(MG0))
    giant = ((MG0 < 3.5) & (D.bp_rp.values > 0.95)) | (D.logg_gspphot.values.astype(float) < 3.6)
    cols = {k: D[k].values.astype(float) for k in ('ta', 'tb', 'tf', 'tg', 'eta', 'etb', 'etf', 'etg')}
    hasTI = np.all([np.isfinite(cols[k]) for k in cols], 0)
    sma = D.sma.values.astype(float) if 'sma' in D else np.full(n, np.nan)
    esma = np.nan_to_num(D.esma.values.astype(float), nan=0.0) if 'esma' in D else np.zeros(n)
    useSMA = ia & ~hasTI & np.isfinite(sma)
    N = lambda: rng.standard_normal((n, NMC))
    TI = {k: cols[k][:, None] + cols['e' + k][:, None] * N() for k in ('ta', 'tb', 'tf', 'tg')}
    a0 = np.where(hasTI[:, None], a0_of(TI['ta'], TI['tb'], TI['tf'], TI['tg']), np.nan)
    del TI
    a0 = np.where(useSMA[:, None], np.clip(sma[:, None] + esma[:, None] * N(), 0, None), a0)
    plxs = np.clip(plx[:, None] + eplx[:, None] * N(), 1e-3, None)
    m1s = M1[:, None] * np.exp(0.1 * N())
    k1 = D.k1.values.astype(float); ek1 = np.nan_to_num(D.ek1.values.astype(float), nan=0.0)
    ks = k1[:, None] + ek1[:, None] * N()
    per = D.period.values.astype(float); eper = np.nan_to_num(D.period_error.values.astype(float), nan=0.0)
    pers = np.clip(per[:, None] + eper[:, None] * N(), 1e-3, None)
    ecc = np.nan_to_num(D.eccentricity.values.astype(float), nan=0.0); eecc = np.nan_to_num(D.eccentricity_error.values.astype(float), nan=0.0)
    eccs = np.clip(ecc[:, None] + eecc[:, None] * N(), 0.0, 0.999)
    Pyr = pers / 365.25
    Amrf = a0 / plxs / (m1s ** (1 / 3) * Pyr ** (2 / 3))
    fMs = 1.0361e-7 * (1 - eccs ** 2) ** 1.5 * np.abs(ks) ** 3 * pers
    qs = np.full((n, NMC), np.nan)
    qs[ia] = solve_q(Amrf[ia], lambda q: q / (1 + q) ** (2 / 3))
    qs[~ia] = solve_q(fMs[~ia] / m1s[~ia], lambda q: q ** 3 / (1 + q) ** 2)
    qs = np.where(np.where(ia[:, None], np.isfinite(Amrf), np.isfinite(fMs)), qs, np.nan)
    M2s = qs * m1s
    ok = np.isfinite(M2s)
    out = pd.DataFrame(dict(source_id=D.source_id.values, M1=M1, MG0=MG0, giant=giant))
    nok = ok.sum(1)
    out['n_draw_ok'] = nok.astype(np.int16)
    out['M2'] = np.where(nok > 0, np.nanmedian(np.where(ok, M2s, np.nan), 1), np.nan)
    out['M2_lo'] = np.where(nok > 0, np.nanpercentile(np.where(ok, M2s, np.nan), 16, 1), np.nan)
    Am = np.where(ia, np.nanmedian(Amrf, 1), np.nan); Ae = np.where(ia, np.nanstd(Amrf, 1), np.nan)
    out['A_mrf'] = Am; out['eA_mrf'] = Ae
    a0_cat = np.where(useSMA, sma, a0_of(cols['ta'], cols['tb'], cols['tf'], cols['tg']))
    out['a0'] = np.where(ia, a0_cat, np.nan)
    out['a0_src'] = np.where(useSMA, 'sma', np.where(ia & hasTI, 'TI', ''))
    m1g = np.round(np.clip(M1, 0.1, 3) * 50) / 50
    out['A_triple_max'] = amax(m1g)
    out['classIII'] = ia & (Am - 2 * Ae > out.A_triple_max.values) & (D.significance.values > 10)
    return out


def shards(tag, task, ntask):
    f = f'{WORK}/sol_{tag}.parquet'
    PF = pq.ParquetFile(f)
    n = PF.metadata.num_rows
    nsh = (n + SHARD - 1) // SHARD
    os.makedirs(f'{WORK}/core_{tag}', exist_ok=True)
    # row-group aware reading: read whole shard ranges by row groups
    rg_n = [PF.metadata.row_group(i).num_rows for i in range(PF.num_row_groups)]
    rg_start = np.r_[0, np.cumsum(rg_n)]
    for sh in range(task, nsh, ntask):
        outp = f'{WORK}/core_{tag}/part_{sh:03d}.parquet'
        if os.path.exists(outp):
            continue
        t0 = time.time()
        a, b = sh * SHARD, min((sh + 1) * SHARD, n)
        g0 = np.searchsorted(rg_start, a, side='right') - 1; g1 = np.searchsorted(rg_start, b, side='left')
        D = pd.concat([PF.read_row_group(g).to_pandas() for g in range(g0, g1)], ignore_index=True)
        D = D.iloc[a - rg_start[g0]: b - rg_start[g0]].reset_index(drop=True)
        rng = np.random.default_rng(np.random.SeedSequence([SEED, sh]))
        out = process(D, rng)
        out.to_parquet(outp + '.tmp'); os.replace(outp + '.tmp', outp)
        print(f'{tag} shard {sh} of {nsh}: {len(out):,} rows, {time.time() - t0:.0f} s', flush=True)


def merge(tag):
    t0 = time.time()
    parts = sorted(glob.glob(f'{WORK}/core_{tag}/part_*.parquet'))
    PF = pq.ParquetFile(f'{WORK}/sol_{tag}.parquet'); n = PF.metadata.num_rows
    partial = '--partial' in sys.argv                   # test runs: only the shards present
    assert partial or len(parts) == (n + SHARD - 1) // SHARD, (len(parts), n)
    C = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    D = PF.read().to_pandas() if not partial else PF.read().to_pandas().iloc[:len(C)].reset_index(drop=True)
    assert len(C) == len(D) and (C.source_id.values == D.source_id.values).all()
    for c in C.columns:
        if c != 'source_id':
            D[c] = C[c].values
    D['sig_ok'] = D.significance > 10
    qs = (D.M2_lo >= 0.08) & (D.M2 <= 3) & (D.plx / D.eplx > 10) & (D.significance > 10) & ~D.giant
    cnt = dict(tag=tag, n_all=int(len(D)), n_nan_mass=int(D.M2.isna().sum()), n_junk_M2_gt3_astro=int(((D.M2 > 3) & (D.kind == 'astro')).sum()),
               n_giant=int(D.giant.sum()), n_classIII_all=int(D.classIII.sum()),
               NQS=int(qs.sum()), NQSastro=int((qs & (D.kind == 'astro')).sum()), NQSsb=int((qs & (D.kind == 'sb1')).sum()), NQSwise=int((qs & (D.wise_sep < 1)).sum()),
               NQS_by_type={k: int(v) for k, v in D[qs].nss_solution_type.value_counts().items()},
               NQS_flame={'available': int((qs & D.mass_flame.notna()).sum())}, NQS_ag_available=int((qs & D.ag_gspphot.notna()).sum()),
               NQS_ag_error_available=int((qs & np.isfinite(D.ag_gspphot_lower.values.astype(float))).sum()),
               a0_src_QS={k: int(v) for k, v in D[qs].a0_src.value_counts().items()},
               # one cut at a time (denominators: all sources with parallax / error > 5)
               cut_plx10=int((D.plx / D.eplx > 10).sum()), cut_sig10=int((D.significance > 10).sum()), cut_notgiant=int((~D.giant).sum()),
               cut_M2lo=int((D.M2_lo >= 0.08).sum()), cut_M2le3=int((D.M2 <= 3).sum()))
    if tag == 'dr4' and not partial:           # comparison with the v1 masses (64 draws, period and eccentricity not drawn, other solution preference)
        v1 = pq.read_table(f'{R}/sonnet/dysondr4/dark_dyson_dr4.parquet', columns=['source_id', 'nss_solution_type', 'M2', 'M2_lo', 'classIII']).to_pandas()
        m = D[['source_id', 'nss_solution_type', 'kind', 'M2', 'M2_lo', 'classIII']].merge(v1, on=['source_id', 'nss_solution_type'], suffixes=('', '_v1'))
        vc = {'n_same_solution': int(len(m)), 'n_all': int(len(D))}
        for k in ('astro', 'sb1'):
            x = m[m.kind == k]
            vc[k] = dict(n=int(len(x)), M2_ratio_p16_50_84=np.nanpercentile(x.M2 / x.M2_v1, [16, 50, 84]).round(4).tolist(),
                         M2lo_ratio_p16_50_84=np.nanpercentile(x.M2_lo / x.M2_lo_v1, [16, 50, 84]).round(4).tolist(), M2_dev_gt20pct=int((np.abs(x.M2 / x.M2_v1 - 1) > 0.2).sum()))
        vc['classIII_v2'] = int(m.classIII.sum()); vc['classIII_v1'] = int(m.classIII_v1.sum()); vc['classIII_differ'] = int((m.classIII != m.classIII_v1).sum())
        cnt['v1_compare'] = vc
    D.to_parquet(f'{WORK}/core_{tag}.parquet')
    D[qs].reset_index(drop=True).to_parquet(f'{WORK}/qs_{tag}.parquet')
    cnt['seconds'] = round(time.time() - t0)
    json.dump(cnt, open(f'{WORK}/counts_core_{tag}.json', 'w'), indent=1)
    print(json.dumps(cnt, indent=1))


if __name__ == '__main__':
    tag, mode = sys.argv[1], sys.argv[2]
    if mode == 'shards':
        shards(tag, int(sys.argv[3]), int(sys.argv[4]))
    else:
        merge(tag)
