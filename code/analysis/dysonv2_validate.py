"""dysonv2 validation of scripts/dysonv2_lib.py against the v1 analysis (out/sonnet/dysondr4/dark_dyson_dr4.parquet, scripts/dysondr4_dyson.py + dysondr4_eval.py).

Tests (each prints numbers; every deviation is counted):
  K   band factors K_b(T): lib.KG / lib.K_at against a copy of the v1 bb_band() integral
  Q   split_q against v1 q_*/cc_* columns
  LOC build_locus_v1 + phot_pred_v1 against v1 Fph_*, sph_*
  S   make_S(ph='v1') against v1 L2, F_*, sF_*, E_*, sE_*
  F   fmax_cols against v1 f95_T (all 49 temperatures), fmax_sys against fmax_cols
  FIT fit() against v1 ffit_T and chi2_T (all 49 temperatures)
  EX  exclusion counts of the v1 selection: table rows, 'every T in 70-1000 K', 'every physically allowed T' (v1 rule: grid T >= T_min(M2) up to 1500 K) and the v2 rule of
      excluded_all (adds the point T = T_min and T_min from M2_lo)
  CL  clean_excess against v1 (zE_w3/zE_w4 > 5, quality A/B, cc 0, wise_sep < 1, ext_flag 0), consistency() grids against v1 and the v1 consistent / partial counts,
      cons_at_T against the consistency grid
  TK  take with slice / bool / int index
  INJ inject_gauss: flux added in detected bands, upper-limit bands, effect on exclusion
  REL build_relations / predict_mag / phot_pred / intrinsic on synthetic stars with known extinction, and with A_G = E = 0 against the v1 locus; save/load round trip
Usage: python -I dysonv2_validate.py [step]   step = use every step-th row of the v1 table for the per-row tests (default 1 = all rows; the locus uses all rows)
Output: out/sonnet/dysonv2/validation.txt (and stdout)."""
import sys, time, json, os
import numpy as np, pandas as pd, pyarrow.parquet as pq
sys.path.insert(0, '/path/to/project/scripts')
import dysonv2_lib as L

R = '/path/to/out'
V1 = f'{R}/sonnet/dysondr4/dark_dyson_dr4.parquet'
STEP = int(sys.argv[1]) if len(sys.argv) > 1 else 1
OUTF = f'{L.OUT}/validation.txt' if STEP == 1 else f'{L.OUT}/validation_step{STEP}.txt'
LOG = open(OUTF, 'w')
t00 = time.time()


def P(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + '\n'); LOG.flush()


def dev(name, a, b, rtol=1e-6, atol=0.0):
    """compare two float arrays (nan == nan): number of rows with |a-b| > atol + rtol |b|, nan mismatches, max relative deviation"""
    a = np.asarray(a, float); b = np.asarray(b, float)
    fa, fb = np.isfinite(a), np.isfinite(b)
    ia, ib = np.isinf(a), np.isinf(b)
    nanmis = int(((~fa & ~ia) != (~fb & ~ib)).sum()); infmis = int(((ia | ib) & (a != b)).sum())
    both = fa & fb
    d = np.abs(a - b)[both]; sc = np.abs(b)[both]
    rel = d / np.maximum(sc, 1e-300)
    bad = int((d > atol + rtol * sc).sum())
    P(f'  {name}: n = {both.sum():,} finite pairs; nan/inf mismatches {nanmis + infmis}; |a-b| > {atol} + {rtol} |b| in {bad}; max rel dev {rel.max() if len(rel) else 0:.3g}; '
      f'max abs dev {d.max() if len(d) else 0:.3g}')
    return bad + nanmis + infmis


# ---------------------------------------------------------------- data
BANDS = L.BANDS
cols = ['source_id', 'nss_solution_type', 'kind', 'plx', 'eplx', 'M1', 'M2', 'M2_lo', 'L2', 'L2_lo', 'period', 'gmag', 'bp_rp', 'b', 'ruwe', 'significance', 'giant', 'classIII',
        'wise_sep', 'ext_flag', 'ph_qual', 'cc_flags'] + [f'{b}mpro' for b in BANDS] + [f'{b}mpro_error' for b in BANDS]
cols += [f'{p}_{b}' for b in BANDS for p in ('F', 'sF', 'q', 'cc', 'Fph', 'sph', 'E', 'sE', 'zE')]
TF = [int(t) for t in L.TGRID]
vc = [f'{p}_{T}' for p in ('f95', 'ffit', 'chi2') for T in TF]
PF = pq.ParquetFile(V1)
NROW = PF.metadata.num_rows
LOCC = ['gmag', 'bp_rp', 'ph_qual', 'cc_flags', 'ext_flag', 'wise_sep', 'giant', 'ruwe'] + [f'{b}mpro' for b in BANDS]
Dloc = pq.read_table(V1, columns=LOCC).to_pandas()
P(f'v1 table: {NROW:,} rows (plx/sigma > 5, one row per source); locus columns read in {time.time() - t00:.0f} s; step {STEP}')

# ---------------------------------------------------------------- K
P('\n[K] band factors')
import numpy as _np
h, kB, c, sb = L.h, L.kB, L.c, L.sb
KBB = {}
for b in BANDS:                           # verbatim copy of dysondr4_dyson.bb_band
    r = np.loadtxt(f'{L.RSR}/RSR-{b.upper()}.txt', comments='#', usecols=(0, 1))
    lam = r[:, 0] * 1e-6; Rp = r[:, 1]; nu = c / lam
    o = np.argsort(nu); nu, Rp = nu[o], Rp[o]
    niso = c / (L.LISO[b] * 1e-6); den = np.trapezoid((niso / nu) ** 2 * Rp / nu, nu)
    out = []
    for T in L.TGRID:
        x = np.clip(h * nu / (kB * T), 1e-6, 700)
        Bn = 2 * h * nu ** 3 / c ** 2 / np.expm1(x)
        fnu = np.pi * Bn / (sb * T ** 4)
        out.append(np.trapezoid(fnu * Rp / nu, nu) / den / L.JY)
    KBB[b] = np.array(out)
for b in BANDS:
    dev(f'KG[{b}] vs v1 bb_band (49 T)', L.KG[b], KBB[b], rtol=1e-12)
    dev(f'K_at[{b}] (interpolated fine table) vs v1 bb_band at the grid (49 T)', L.K_at(b, L.TGRID), KBB[b], rtol=1e-5)
Tt = np.geomspace(60, 1400, 200)
for b in BANDS:
    ex = L.kvec(b, Tt)
    dev(f'K_at[{b}] vs exact kvec at 200 off-grid T', L.K_at(b, Tt), ex, rtol=1e-5)

# ---------------------------------------------------------------- LOC
P('\n[LOC] v1 locus (built on the full v1 table)')
t0 = time.time()
loc = L.build_locus_v1(Dloc)
P(f'  built in {time.time() - t0:.0f} s; ' + ', '.join(f'{b}: {len(loc[b]["cen"])} bins' for b in BANDS) + f'; W3-W4 offset {loc["w4off"]:.5f}')
del Dloc

# ---------------------------------------------------------------- S, F, FIT, EX, CL (chunked)
P('\n[S/F/FIT/EX/CL] per-row tests in chunks')
Tg70 = L.TGRID[L.TGRID >= 70]
j70 = np.where(L.TGRID >= 70)[0]
TT = [T for T in TF if 70 <= T <= 1000]
jTT = [TF.index(T) for T in TT]
o = L.Opts()
acc = dict(L2=0, L2lo=0, nrows=0)
mis = {}


def add(key, n):
    mis[key] = mis.get(key, 0) + int(n)


NCH = 250000
res = dict(exc_v1rule=0, exc_v1col=0, exc_allT_v1col=0, exc_allT_lib=0, exc_v2rule=0, tbl_lib=np.zeros(len(TF), int), tbl_v1=np.zeros(len(TF), int),
           clean_v1=0, clean_lib=0, clean_mis=0, base_v1=0, cons_v1=0, part_v1=0, cons_lib=0, part_lib=0, cons_mis=0, part_mis=0, nq=0,
           fmax_sys_bad=0, cons_at_T_bad=0, tmin_dev=0.0, ex_v2_not_v1=0, ex_v1_not_v2=0)
maxdev = {}


def upd(name, a, b, rtol, atol=0.0):
    a = np.asarray(a, float); b = np.asarray(b, float)
    both = np.isfinite(a) & np.isfinite(b)
    nanmis = int((np.isfinite(a) != np.isfinite(b)).sum() - (np.isinf(a) & np.isinf(b)).sum() * 0)
    ia, ib = np.isinf(a), np.isinf(b)
    infmis = int(((ia | ib) & (a != b)).sum())
    nanmis = int(((np.isnan(a)) != (np.isnan(b))).sum())
    d = np.abs(a - b)[both]; sc = np.abs(b)[both]
    bad = int((d > atol + rtol * sc).sum())
    m = maxdev.setdefault(name, dict(n=0, bad=0, nan=0, inf=0, rel=0.0, abs=0.0))
    m['n'] += int(both.sum()); m['bad'] += bad; m['nan'] += nanmis; m['inf'] += infmis
    m['rel'] = max(m['rel'], float((d / np.maximum(sc, 1e-300))[d > atol].max()) if (d > atol).any() else 0.0); m['abs'] = max(m['abs'], float(d.max()) if len(d) else 0.0)


SB_, LS_, AU_ = L.sb, L.LSUN, L.AU
POOL = []; MM = []
g0 = 0
for batch in PF.iter_batches(batch_size=NCH, columns=cols + vc):
    Dc = batch.to_pandas(); n_c = len(Dc)
    D = Dc[cols].copy(); V = Dc[vc]; del Dc
    D['junk'] = D.M2 > 3
    st = ((D.M2_lo >= 0.08) & ~D.junk & (D.plx / D.eplx > 10) & (D.significance > 10) & ~D.giant).values
    s0 = g0; g0 += n_c
    if len(POOL) < 3:
        POOL.append(D)
    sl = np.arange((-s0) % STEP, n_c, STEP)
    if len(sl) == 0:
        continue
    q_, k_ = L.split_q(D.iloc[sl])
    for b in BANDS:
        add(f'split_q {b}: ph_qual', (q_[b] != D[f'q_{b}'].values[sl]).sum()); add(f'split_q {b}: cc_flags', (k_[b] != D[f'cc_{b}'].values[sl]).sum())
    df = D.iloc[sl].drop(columns=['L2', 'L2_lo'])
    Vc = V.iloc[sl]
    S = L.make_S(df, loc=loc, ph='v1')
    upd('L2 (make_S from M2 vs v1 L2)', S['L2'], D.L2.values[sl], 1e-9); upd('L2_lo', S['L2lo'], D.L2_lo.values[sl], 1e-9)
    for b in BANDS:
        upd(f'F_{b}', S[f'F_{b}'], D[f'F_{b}'].values[sl], 1e-9); upd(f'sF_{b} (NaN of the upper-limit / unmatched rows set to 0, v1 stores 0)', np.nan_to_num(S[f'sF_{b}']), D[f'sF_{b}'].values[sl], 1e-9)
        upd(f'Fph_{b}', S[f'Fph_{b}'], D[f'Fph_{b}'].values[sl], 1e-9); upd(f'sph_{b}', S[f'sph_{b}'], D[f'sph_{b}'].values[sl], 1e-9)
        upd(f'E_{b}', S[f'E_{b}'], D[f'E_{b}'].values[sl], 1e-9); upd(f'sE_{b}', S[f'sE_{b}'], D[f'sE_{b}'].values[sl], 1e-9)
        add(f'q_{b} mismatch', (S[f'q_{b}'] != D[f'q_{b}'].values[sl]).sum()); add(f'cc_{b} mismatch', (S[f'cc_{b}'] != D[f'cc_{b}'].values[sl]).sum())
    # f_max
    Fm = L.fmax_cols(S, L.TGRID, o)
    V95 = Vc[[f'f95_{T}' for T in TF]].values.astype(float)
    upd('f_max vs v1 f95 (49 T)', Fm, V95, 2e-6)
    # fmax_sys at the grid temperature of each system (test): T = grid value chosen by row index
    jr = (np.arange(len(sl)) % len(TF)); Tr = L.TGRID[jr]
    fs = L.fmax_sys(S, Tr, o)
    fc = Fm[np.arange(len(sl)), jr]
    both = np.isfinite(fs) & np.isfinite(fc)
    res['fmax_sys_bad'] += int((np.abs(fs - fc)[both] > 2e-6 * np.abs(fc[both])).sum() + (np.isfinite(fs) != np.isfinite(fc)).sum())
    # fit
    Lf0, ch0 = L.fit(S, L.TGRID, o); ratio0 = Lf0 / S['L2'][:, None]
    o1 = L.Opts(v1fit=True)
    Lf, ch = L.fit(S, L.TGRID, o1)
    ratio = Lf / S['L2'][:, None]
    upd('L_fit/L2 vs v1 ffit (49 T; |a-b| <= 1e-9 + 2e-6 |b|)', ratio, Vc[[f'ffit_{T}' for T in TF]].values.astype(float), 2e-6, 1e-9)
    upd('chi2 vs v1 chi2 (49 T; |a-b| <= 1e-9 + 2e-6 |b|)', ch, Vc[[f'chi2_{T}' for T in TF]].values.astype(float), 2e-6, 1e-9)
    vf_ = Vc[[f'ffit_{T}' for T in TF]].values.astype(float); vc_ = Vc[[f'chi2_{T}' for T in TF]].values.astype(float)
    d1 = (vc_ < 16) & (vf_ >= 1 / 3) & (vf_ <= 3); d2 = (ch < 16) & (ratio >= 1 / 3) & (ratio <= 3)
    p1 = (vc_ < 16) & (vf_ >= 0.03) & (vf_ <= 1 / 3); p2 = (ch < 16) & (ratio >= 0.03) & (ratio <= 1 / 3)
    res['dec_full_mis'] = res.get('dec_full_mis', 0) + int((d1 != d2).sum()); res['dec_part_mis'] = res.get('dec_part_mis', 0) + int((p1 != p2).sum())
    res['dec_chi_mis'] = res.get('dec_chi_mis', 0) + int(((vc_ < 16) != (ch < 16)).sum()); res['dec_n'] = res.get('dec_n', 0) + d1.size
    res['dec_full_true'] = res.get('dec_full_true', 0) + int(d1.sum())
    # default lib rule (valid bands only) against v1: rows and (row, T) pairs whose decisions differ
    e1 = (ch0 < 16) & (ratio0 >= 1 / 3) & (ratio0 <= 3); e2 = (ch0 < 16) & (ratio0 >= 0.03) & (ratio0 <= 1 / 3)
    res['d0_full'] = res.get('d0_full', 0) + int((e1 != d1).sum()); res['d0_part'] = res.get('d0_part', 0) + int((e2 != p1).sum())
    res['d0_rows'] = res.get('d0_rows', 0) + int(((e1 != d1) | (e2 != p1)).any(1).sum())
    zb = np.zeros(len(sl), bool)
    for b_ in BANDS:
        zb |= (S[f'q_{b_}'] == 'Z') & np.isfinite(S[f'E_{b_}'])
    res['z_rows'] = res.get('z_rows', 0) + int(zb.sum()); res['z_rows_q'] = res.get('z_rows_q', 0) + int((zb & st[sl]).sum())
    mm = np.where((d1 != d2) | (p1 != p2) | ((vc_ < 16) != (ch < 16)))
    for a_, b_ in zip(*mm):
        if len(MM) < 40:
            MM.append((int(D.source_id.values[sl][a_]), TF[b_], ch[a_, b_], vc_[a_, b_], ratio[a_, b_], vf_[a_, b_]))
    # exclusion table and counts on the v1 selection
    s_ = st[sl]
    res['nq'] += int(s_.sum())
    res['tbl_lib'] += (Fm[s_] < o.thr).sum(0); res['tbl_v1'] += (V95[s_] < 0.8).sum(0)
    # v1 'every T in 70-1000'
    res['exc_allT_lib'] += int((s_ & np.all(Fm[:, jTT] < o.thr, 1)).sum()); res['exc_allT_v1col'] += int((s_ & np.all(V95[:, jTT] < 0.8, 1)).sum())
    # T_min of v1 (M2, L2 of the median) and the lib function
    qq = np.maximum(D.M2.values[sl] / D.M1.values[sl], 1e-3)
    aa = (D.M1.values[sl] + D.M2.values[sl]) ** (1 / 3) * (D.period.values[sl] / 365.25) ** (2 / 3) * AU_
    RL = aa * 0.49 * qq ** (2 / 3) / (0.6 * qq ** (2 / 3) + np.log1p(qq ** (1 / 3)))
    tm1 = (D.L2.values[sl] * LS_ / (4 * np.pi * SB_ * RL ** 2)) ** 0.25
    tm_lib = L.tmin_fn(D.M1.values[sl], D.M2.values[sl], D.period.values[sl], D.L2.values[sl])
    res['tmin_dev'] = max(res['tmin_dev'], float(np.nanmax(np.abs(tm_lib / tm1 - 1))))
    A1 = L.TGRID[None, :] >= tm1[:, None]
    res['exc_v1col'] += int((s_ & np.all((V95 < 0.8) | ~A1, 1) & (tm1 <= 1500)).sum())
    ev1 = s_ & np.all((Fm < o.thr) | ~A1, 1) & (tm1 <= 1500)
    res['exc_v1rule'] += int(ev1.sum())
    # v2 rule (excluded_all: T_min from M2_lo, T_min itself)
    ex, ft, fg = L.excluded_all(S, o)
    res['exc_v2rule'] += int((s_ & ex).sum())
    upd('excluded_all f_grid vs fmax_cols', fg.astype(float), Fm, 2e-6)
    # clean excess and consistency
    cl = L.clean_excess(S, o)
    zv = np.where(np.isnan(D.zE_w3.values[sl]), -9, D.zE_w3.values[sl]); z4 = np.where(np.isnan(D.zE_w4.values[sl]), -9, D.zE_w4.values[sl])
    q3 = np.isin(D.q_w3.values[sl], ['A', 'B']) & (D.cc_w3.values[sl] == '0'); q4 = np.isin(D.q_w4.values[sl], ['A', 'B']) & (D.cc_w4.values[sl] == '0')
    exc_v1 = ((zv > 5) & q3) | ((z4 > 5) & q4)
    base_v1 = s_ & (D.wise_sep.values[sl] < 1) & (D.ext_flag.values[sl] == 0)
    res['base_v1'] += int(base_v1.sum()); res['clean_v1'] += int((base_v1 & exc_v1).sum()); res['clean_lib'] += int((s_ & cl).sum())
    res['clean_mis'] += int((cl != (exc_v1 & (D.wise_sep.values[sl] < 1) & (D.ext_flag.values[sl] == 0))).sum())
    idx = np.where(s_ & cl)[0]
    if len(idx):
        C = L.consistency(S, idx, o1)
        C0 = L.consistency(S, idx, o)
        m1000_ = C0['Tg'] <= 1000
        okc0 = C0['chi2_grid'] < 16
        cf0 = (okc0 & (C0['ratio_grid'] >= 1 / 3) & (C0['ratio_grid'] <= 3) & m1000_[None, :]).any(1); cp0 = (okc0 & (C0['ratio_grid'] >= 0.03) & (C0['ratio_grid'] <= 1 / 3) & m1000_[None, :]).any(1)
        res['cons_lib0'] = res.get('cons_lib0', 0) + int(cf0.sum()); res['part_lib0'] = res.get('part_lib0', 0) + int((cp0 & ~cf0).sum())
        rg, cg = C['ratio_grid'], C['chi2_grid']
        j70v = [TF.index(int(T)) for T in C['Tg']]
        upd('consistency ratio_grid vs v1 ffit (T >= 70)', rg, Vc.iloc[idx][[f'ffit_{int(T)}' for T in C['Tg']]].values.astype(float), 2e-6, 1e-9)
        upd('consistency chi2_grid vs v1 chi2 (T >= 70)', cg, Vc.iloc[idx][[f'chi2_{int(T)}' for T in C['Tg']]].values.astype(float), 2e-6, 1e-9)
        # v1 consistent / partial from the lib grids (T 70-1000) and from the v1 columns
        m1000 = C['Tg'] <= 1000
        okc = cg < 16
        cf = (okc & (rg >= 1 / 3) & (rg <= 3) & m1000[None, :]).any(1); cp = (okc & (rg >= 0.03) & (rg <= 1 / 3) & m1000[None, :]).any(1)
        v1f = Vc.iloc[idx][[f'ffit_{T}' for T in TT]].values; v1c = Vc.iloc[idx][[f'chi2_{T}' for T in TT]].values
        cf1 = ((v1c < 16) & (v1f >= 1 / 3) & (v1f <= 3)).any(1); cp1 = ((v1c < 16) & (v1f >= 0.03) & (v1f <= 1 / 3)).any(1)
        res['cons_v1'] += int(cf1.sum()); res['part_v1'] += int((cp1 & ~cf1).sum()); res['cons_lib'] += int(cf.sum()); res['part_lib'] += int((cp & ~cf).sum())
        res['cons_mis'] += int((cf != cf1).sum()); res['part_mis'] += int(((cp & ~cf) != (cp1 & ~cf1)).sum())
        # cons_at_T vs grid at 300 K
        c300 = L.cons_at_T(S, idx, 300.0, o1); j300 = list(C['Tg']).index(300.0)
        g300 = (cg[:, j300] < 16) & (rg[:, j300] >= 1 / 3) & (rg[:, j300] <= 3)
        res['cons_at_T_bad'] += int((c300 != g300).sum())
    # v2 rule vs v1 rule differences (T_min from M2_lo and the T_min point)
    res['ex_v2_not_v1'] += int((s_ & ex & ~ev1).sum()); res['ex_v1_not_v2'] += int((s_ & ~ex & ev1).sum())
    if s0 == 0:
        # take() tests
        for nm, ix in (('slice', slice(100, 5000)), ('bool', (np.arange(S['n']) % 3 == 0)), ('int', np.array([5, 3, 99, 7]))):
            Si = L.take(S, ix)
            ref = np.arange(S['n'])[ix]
            okt = (Si['n'] == len(ref)) and all(np.array_equal(Si[kk], S[kk][ix], equal_nan=True) if S[kk].dtype.kind == 'f' else np.array_equal(Si[kk], S[kk][ix])
                                                 for kk in S if isinstance(S[kk], np.ndarray) and S[kk].ndim >= 1 and len(S[kk]) == S['n'])
            P(f'[TK] take({nm}): n = {Si["n"]} (expected {len(ref)}), all per-system arrays equal to direct indexing: {okt}')
    acc['nrows'] += len(sl)
    P(f'  chunk {s0:,}: rows {len(sl):,}, quality {int(s_.sum()):,}, {time.time() - t00:.0f} s')

P('\n  per-column comparison summary (max over all chunks); "bad" = beyond rtol:')
for k_, m in maxdev.items():
    P(f'  {k_}: finite pairs {m["n"]:,}; beyond tolerance {m["bad"]:,}; nan mismatches {m["nan"]:,}; inf mismatches {m["inf"]:,}; max rel dev {m["rel"]:.3g}; max abs dev {m["abs"]:.3g}')
P('  string columns: ' + '; '.join(f'{k_} {v:,}' for k_, v in mis.items()))
P(f'  default lib rule (bands with valid photometry A/B/C/U only in the fit) against v1: (row, T) pairs with a different full-window decision {res["d0_full"]:,}, partial-window {res["d0_part"]:,}; rows affected {res["d0_rows"]:,} of {acc["nrows"]:,}; rows with a quality-Z band that has a finite flux: {res["z_rows"]:,} ({res["z_rows_q"]:,} in the quality sample)')
P(f'  v1 band weights (Opts(v1fit=True)): decisions over all (row, T) pairs ({res["dec_n"]:,}): chi2 < 16 mismatches {res["dec_chi_mis"]:,}; full-window (chi2 < 16, 1/3 <= ratio <= 3) mismatches {res["dec_full_mis"]:,} (v1 true in {res["dec_full_true"]:,}); partial-window mismatches {res["dec_part_mis"]:,}')
P('  decision mismatches (source_id, T, chi2 lib, chi2 v1, ratio lib, ratio v1): ' + '; '.join(f'({a}, {b}, {c:.7g}, {d:.7g}, {e:.7g}, {f:.7g})' for a, b, c, d, e, f in MM[:12]))
P(f'  fmax_sys vs fmax_cols at per-row grid temperatures: rows differing {res["fmax_sys_bad"]:,}')
P(f'  tmin_fn vs v1 T_min formula: max relative deviation {res["tmin_dev"]:.3g}')
P(f'\n[EX] exclusion on the v1 quality sample ({res["nq"]:,} systems; v1: 1,616,456)')
P('  T [K]     v1 table (parquet f95 < 0.8)   lib f_max < 0.8   difference')
for j, T in enumerate(TF):
    if T in (50, 70, 100, 150, 200, 300, 400, 500, 700, 1000, 1500):
        P(f'  {T:5d}    {res["tbl_v1"][j]:>12,}            {res["tbl_lib"][j]:>12,}      {res["tbl_lib"][j] - res["tbl_v1"][j]:+d}')
P(f'  all 49 temperatures: sum of |difference| = {int(np.abs(res["tbl_lib"] - res["tbl_v1"]).sum()):,}')
P('  v1 results_dr4.txt table row "all": 50 K 43,751; 70 K 327,773; 100 K 782,310; 150 K 1,113,785; 200 K 1,258,000; 300 K 1,308,529; 400 K 1,300,033; 500 K 1,291,736; 700 K 1,272,979; 1000 K 1,216,848')
P(f'  excluded at every T in 70-1000 K (40 temperatures): lib {res["exc_allT_lib"]:,}; v1 columns {res["exc_allT_v1col"]:,}; v1 results_dr4.txt 324,610')
P(f'  excluded at every physically allowed T (v1 rule: grid T >= T_min(M2, L2), T_min <= 1500 K): lib f_max {res["exc_v1rule"]:,}; v1 columns {res["exc_v1col"]:,}; v1 results_dr4.txt 992,261')
P(f'  v2 rule of excluded_all (T_min from M2_lo and L_MS(M2_lo), plus the point T = T_min): {res["exc_v2rule"]:,}; in v2 rule but not in v1 rule {res["ex_v2_not_v1"]:,}; in v1 rule but not in v2 rule {res["ex_v1_not_v2"]:,}')
P(f'\n[CL] clean excess and consistency (v1 selection)')
P(f'  base (quality, AllWISE < 1", point source): {res["base_v1"]:,} (v1 results_dr4.txt 1,300,621)')
P(f'  clean significant excess: lib {res["clean_lib"]:,}; v1 {res["clean_v1"]:,} (v1 results_dr4.txt 7,214); row-by-row mismatches (all rows, not only the quality sample) {res["clean_mis"]:,}')
P(f'  consistent with f = 1 (T in 70-1000 K): lib grids {res["cons_lib"]:,}; v1 columns {res["cons_v1"]:,} (v1 results_dr4.txt 4,315); row mismatches {res["cons_mis"]:,}')
P(f'  default lib rule (valid bands only): consistent {res["cons_lib0"]:,}, partial {res["part_lib0"]:,}')
P(f'  partial: lib grids {res["part_lib"]:,}; v1 columns {res["part_v1"]:,} (v1 results_dr4.txt 1,295); row mismatches {res["part_mis"]:,}')
P(f'  cons_at_T(300 K) vs the consistency grid at 300 K: rows differing {res["cons_at_T_bad"]:,}')

# ---------------------------------------------------------------- INJ
P('\n[INJ] inject_gauss')
rng = np.random.default_rng(5)
DP = pd.concat(POOL, ignore_index=True); del POOL
stp = ((DP.M2_lo >= 0.08) & (DP.M2 <= 3) & (DP.plx / DP.eplx > 10) & (DP.significance > 10) & ~DP.giant).values
qi = np.where(stp & (DP.wise_sep.values < 1))[0]
qi = rng.choice(qi, 40000, replace=False); qi.sort()
Si = L.make_S(DP.iloc[qi].drop(columns=['L2', 'L2_lo']), loc=loc, ph='v1')
spec = ('single', 300.0)
sph = L.shell_flux(Si, spec)
for b in BANDS:
    K300 = float(L.kvec(b, [300.0])[0])
    dev(f'shell_flux {b} = K_b(300 K) Fbol(M2_lo)', sph[b], K300 * Si['Fbol_lo'], rtol=1e-5)
Sj = L.inject_gauss(Si, spec, np.random.default_rng(11), sphere=sph)
for b in BANDS:
    det = np.isin(Si[f'q_{b}'], list('ABC'))
    d = (Sj[f'F_{b}'] - Si[f'F_{b}'])[det] - sph[b][det]
    P(f'  {b}: detected-band rows {int(det.sum()):,}; max |F_after - F_before - sphere flux| = {np.nanmax(np.abs(d)):.3g} Jy; catalogue errors unchanged: '
      f'{bool(np.array_equal(Sj[f"sF_{b}"][det], Si[f"sF_{b}"][det], equal_nan=True))}')
    up = Si[f'up_{b}'] & Si[f'valid_{b}']
    nd = up & ~Sj[f'up_{b}']
    exp = np.mean(sph[b][up] > 0)
    P(f'  {b}: upper-limit rows {int(up.sum()):,}; became detections after injection {int(nd.sum()):,} ({100 * nd.sum() / max(up.sum(), 1):.1f}%); '
      f'new quality letters A/B/C: {int((Sj[f"q_{b}"][nd] == "A").sum())}/{int((Sj[f"q_{b}"][nd] == "B").sum())}/{int((Sj[f"q_{b}"][nd] == "C").sum())}')
fm0 = L.fmax_cols(Si, [300.0], o)[:, 0]; fm1 = L.fmax_cols(Sj, [300.0], o)[:, 0]
P(f'  f_max(300 K) of {len(qi):,} v1-quality systems with AllWISE match: median {np.nanmedian(fm0[np.isfinite(fm0)]):.3f} -> {np.nanmedian(fm1[np.isfinite(fm1)]):.3f} after injecting a 300 K sphere (f = 1); '
  f'excluded (f_max < 0.8) {int((fm0 < 0.8).sum()):,} -> {int((fm1 < 0.8).sum()):,} (wrongly excluded after injection, {100 * (fm1 < 0.8).mean():.2f}%)')

# ---------------------------------------------------------------- REL
P('\n[REL] photospheric relations (v2)')
rg = np.random.default_rng(3)
n = 400000
x0 = rg.uniform(-0.1, 3.0, n)
Atrue = rg.gamma(2.0, 0.08, n)
Etrue = 0.49 * Atrue                                                   # E(BP-RP) ~ 0.49 A_G (typical); only used consistently
bp = x0 + Etrue
gm = np.where(np.arange(n) % 7 == 0, 8.0, rg.uniform(8, 15, n))      # every 7th star bright (no giants at 50 pc)
y_true = {'w1': 0.9 + 0.55 * x0 + 0.03 * x0 ** 2, 'w2': 0.95 + 0.57 * x0, 'w3': 1.0 + 0.6 * x0 - 0.05 * x0 ** 2}
sg = {'w1': 0.03, 'w2': 0.035, 'w3': 0.06}
st_ = pd.DataFrame(dict(bp_rp=bp, gmag=gm, parallax=np.full(n, 20.0), ag_gspphot=Atrue, ebpminrp_gspphot=Etrue, logg_gspphot=np.full(n, 4.5), ruwe=np.ones(n),
                        wise_sep=np.full(n, 0.3), ext_flag=np.zeros(n)))
for b in ('w1', 'w2', 'w3'):
    ydat = y_true[b] + sg[b] * rg.standard_normal(n)
    st_[f'{b}mpro'] = gm - ydat - (1 - L.CEXT[b]) * Atrue
st_['w4mpro'] = st_.w3mpro - 0.02 + 0.08 * rg.standard_normal(n)
st_['ph_qual'] = 'AAAA'; st_['cc_flags'] = '0000'
rel = L.build_relations(st_)
P(f'  stars per band (A_G < 0.5, quality A, cc 0, point source, dwarf): ' + ', '.join(f'{b} {rel[b]["nstar"]:,}' for b in ('w1', 'w2', 'w3')) + f'; W3-W4 offset {rel["w4"]["offset"]:.4f} (true 0.02, n = {rel["w4"]["n_offset"]:,})')
for b in ('w1', 'w2', 'w3'):
    r = rel[b]; g = np.isfinite(r['med'])
    xc = r['cen'][g]
    yt = {'w1': 0.9 + 0.55 * xc + 0.03 * xc ** 2, 'w2': 0.95 + 0.57 * xc, 'w3': 1.0 + 0.6 * xc - 0.05 * xc ** 2}[b]
    P(f'  {b}: {int(g.sum())} bins with >= 20 stars; max |median - true| = {np.max(np.abs(r["med"][g] - yt)):.4f} mag (bin-centre evaluation of a curved relation); '
      f'median scatter {np.median(r["sig"][g]):.4f} (true {sg[b]})')
# prediction for stars with extinction beyond the relation sample (A_G up to 1.5): check recovered W magnitude
te = pd.DataFrame(dict(bp_rp=np.array([0.8, 1.2, 2.0]) + 0.49 * np.array([1.0, 1.5, 0.3]), gmag=np.array([12.0, 13.0, 14.0]),
                       ag_gspphot=np.array([1.0, 1.5, 0.3]), ebpminrp_gspphot=0.49 * np.array([1.0, 1.5, 0.3]),
                       ag_gspphot_lower=np.array([0.9, 1.3, 0.25]), ag_gspphot_upper=np.array([1.1, 1.7, 0.35])))
Fp2, sp2, have = L.phot_pred(rel, te)
for b in ('w1', 'w2', 'w3'):
    xx = np.array([0.8, 1.2, 2.0]); Ab = np.array([1.0, 1.5, 0.3])
    yt = {'w1': 0.9 + 0.55 * xx + 0.03 * xx ** 2, 'w2': 0.95 + 0.57 * xx, 'w3': 1.0 + 0.6 * xx - 0.05 * xx ** 2}[b]
    mtrue = te.gmag.values - yt - (1 - L.CEXT[b]) * Ab
    mpred = -2.5 * np.log10(Fp2[b] / L.ZP[b])
    P(f'  predicted vs true observed {b.upper()} for A_G = 1.0, 1.5, 0.3: dev (mag) ' + ', '.join(f'{x:+.4f}' for x in mpred - mtrue))
# sigma(A_G) term: half the change of the predicted magnitude when A_G +- sigma, E scaled with A_G
m0, s0 = L.predict_mag(rel, 'w3', te.gmag.values, te.bp_rp.values, te.ag_gspphot.values, te.ebpminrp_gspphot.values)
mp, _ = L.predict_mag(rel, 'w3', te.gmag.values, te.bp_rp.values, te.ag_gspphot.values + 0.1, te.ebpminrp_gspphot.values * (1.1 / 1.0))
mm, _ = L.predict_mag(rel, 'w3', te.gmag.values, te.bp_rp.values, te.ag_gspphot.values - 0.1, te.ebpminrp_gspphot.values * (0.9 / 1.0))
P(f'  W3 half-change for sigma(A_G) = 0.1 mag (star 1): {abs(mp[0] - mm[0]) / 2:.4f} mag; from phot_pred: sigma_F/(0.921 F) = ' f'{sp2["w3"][0] / (0.921 * Fp2["w3"][0]):.4f} (= sqrt(scatter^2 + dA^2), scatter {s0[0]:.4f})')
# intrinsic()
dfi = pd.DataFrame(dict(ag_gspphot=[0.3, np.nan, 0.5], ebpminrp_gspphot=[0.15, 0.2, np.nan], ag_gspphot_lower=[0.2, np.nan, 0.4], ag_gspphot_upper=[0.4, np.nan, 0.6]))
Ai, Ei, si, hv = L.intrinsic(dfi)
P(f'  intrinsic(): A = {Ai.tolist()}, E = {Ei.tolist()}, sigma(A_G) = {np.round(si, 3).tolist()}, have = {hv.tolist()} (expected A [0.3, 0, 0], E [0.15, 0, 0], sigma [0.1, 0, 0], have [T, F, F])')
# A = 0: v2 relation equals the v1 locus when the star set is identical
D0 = DP[(DP.wise_sep.values < 1) & (DP.ruwe.values < 1.4)].copy()
D0['ag_gspphot'] = 0.0; D0['ebpminrp_gspphot'] = 0.0; D0['parallax'] = D0.plx; D0['logg_gspphot'] = np.where(D0.giant, 3.0, 4.5)
D0['ruwe'] = 1.0
rel0 = L.build_relations(D0)
loc0 = L.build_locus_v1(D0.assign(ruwe=1.0))
for b in ('w1', 'w2', 'w3'):
    r = rel0[b]; g = np.isfinite(r['med']); l_ = loc0[b]
    same = len(l_['cen']) == int(g.sum()) and np.allclose(l_['cen'], r['cen'][g]) and np.allclose(l_['med'], r['med'][g], rtol=0, atol=1e-12) and np.allclose(l_['sig'], r['sig'][g], rtol=0, atol=1e-12)
    P(f'  A_G = E = 0, same stars: v2 relation {b} equals the v1 locus ({len(l_["cen"])} v1 bins, {int(g.sum())} v2 bins): {same}; max |median diff| '
      f'{np.max(np.abs(l_["med"] - r["med"][g])) if len(l_["cen"]) == int(g.sum()) else float("nan"):.3g}')
P(f'  W3-W4 offset: v2 {rel0["w4"]["offset"]:.6f} (n {rel0["w4"]["n_offset"]:,}); v1 locus {loc0["w4off"]:.6f}')
pv2, sv2, _ = L.phot_pred(rel0, D0.iloc[:200000])
pv1, sv1 = L.phot_pred_v1(loc0, D0.iloc[:200000])
for b in BANDS:
    if b == 'w4':
        P('  (W4 in the A_G = 0 comparison uses the W4 offset of the v2 star set: v1 locus offset differs only by the set definition)')
    dev(f'A=0 phot_pred (v2) vs phot_pred_v1, F_{b}', pv2[b], pv1[b], rtol=1e-9); dev(f'A=0 sigma {b}', sv2[b], sv1[b], rtol=1e-9)
# save / load
L.save_relations(rel, '/tmp/dysonv2_rel_test.json'); rl = L.load_relations('/tmp/dysonv2_rel_test.json')
okj = all(np.allclose(rl[b][kk], rel[b][kk], equal_nan=True) for b in ('w1', 'w2', 'w3') for kk in ('cen', 'med', 'sig', 'n')) and rl['w4']['offset'] == rel['w4']['offset']
P(f'  save_relations / load_relations round trip identical: {okj}')
os.remove('/tmp/dysonv2_rel_test.json')
P(f'\ntotal {time.time() - t00:.0f} s')
