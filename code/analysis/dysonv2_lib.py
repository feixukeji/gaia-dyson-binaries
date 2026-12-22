"""dysonv2 shared library: the revised dynamical Dyson-sphere method (paper/dyson/main.tex, sections Data and Method).

Contents
  constants, WISE band factors K_b(T) (exact on the analysis grid, interpolated on a fine ln T table elsewhere), shell spectra (single, two-component, power law);
  main-sequence tables (Pecaut & Mamajek 2013, v2022.04.16 via dyson_balance.mamajek()): L_MS(M), M_G(M), M(M_G), and the Mann et al. (2019) variant;
  photospheric relations in intrinsic colours (build_relations, predict_phot, W4 from W3), the v1 locus of the binary sample (build_locus_v1);
  make_S(): per-system arrays (photometry, photosphere, masses, T_min) from a table of systems; fmax(), fit(), clean_excess(), consistency(), excluded_all();
  Gaussian injections (inject_gauss) and own-residual flux (shell_flux).
Rules implemented (references to the task text): one band term (max(E,0) + kappa sigma) / P_b(T) with kappa = 2, 'excluded' = f_max < 0.8; upper-limit bands: E at the limit and
sigma = the photospheric scatter (incl. the A_G term) alone; allowed temperatures = T_min itself (T_min <= 1500 K) + grid T >= T_min; consistency at allowed T >= 70 K
(grid T >= max(70, T_min) up to 1500 K + the point T_min if >= 70 K): chi2 < 16 and L_fit/L_MS(M2) in [1/3, 3] (full) or [0.03, 1/3) (partial), model error 15 per cent of the
predicted shell flux, one-sided penalty for upper-limit bands.
No data are read at import time except the WISE response files (out/dark/rsr) and the Pecaut table."""
import os, sys
import numpy as np, pandas as pd

R = '/path/to/out'
OUT = f'{R}/sonnet/dysonv2'
RSR = f'{R}/dark/rsr'
sys.path.insert(0, '/path/to/project/scripts')
h, kB, c, sb = 6.62607e-34, 1.380649e-23, 2.99792458e8, 5.670374e-8
LSUN, PC, JY, AU = 3.828e26, 3.0857e16, 1e-26, 1.495978707e11
BANDS = ['w1', 'w2', 'w3', 'w4']
ZP = {'w1': 309.540, 'w2': 171.787, 'w3': 31.674, 'w4': 8.363}              # Jy (Wright et al. 2010)
LISO = {'w1': 3.3526, 'w2': 4.6028, 'w3': 11.5608, 'w4': 22.0883}           # um
TGRID = np.unique(np.r_[np.geomspace(50, 1500, 41).round(), [70, 100, 150, 200, 300, 400, 500, 700, 1000]]).astype(float)
NT = len(TGRID)
TF = [int(T) for T in TGRID]
JT = {int(T): j for j, T in enumerate(TGRID)}
TLIST = [100, 150, 200, 300, 500, 700, 1000]            # limit temperatures
TSHOW = [100, 200, 300, 500, 1000]
# extinction in the WISE bands relative to A_G: A_Wb = c_b A_G.  Wang & Chen (2019, ApJ 877, 116), Table 3: A_lambda/A_V = 0.789 (G), 0.039 (W1), 0.026 (W2),
# 0.040 (W3); the paper gives no W4 value, the W4 photosphere is the W3 relation plus a colour offset (c_w4 = c_w3).
AV_RATIO = {'g': 0.789, 'w1': 0.039, 'w2': 0.026, 'w3': 0.040}
CEXT = {'w1': AV_RATIO['w1'] / AV_RATIO['g'], 'w2': AV_RATIO['w2'] / AV_RATIO['g'], 'w3': AV_RATIO['w3'] / AV_RATIO['g']}
CEXT['w4'] = CEXT['w3']
_ln = lambda x: np.log(x)


class Opts:
    """analysis thresholds (defaults = the paper)"""
    def __init__(self, **kw):
        self.kappa = 2.0          # f_max term: max(E,0) + kappa sigma
        self.thr = 0.8            # excluded when f_max < thr
        self.ul = 'phot'          # sigma of an upper-limit band in f_max: 'phot' = photospheric scatter, 'half' = UL/2
        self.merr = 0.15          # model error (fraction of the shell flux)
        self.chi2max = 16.0
        self.v1fit = False        # True: v1 band weights in fit() (every non-'U' band with finite E, sigma and an AllWISE match, also quality Z / X); False: only valid bands (A, B, C, U)
        self.zcl = 5.0            # clean excess threshold
        self.full = (1 / 3, 3.0)
        self.partial = (0.03, 1 / 3)
        for k, v in kw.items():
            assert hasattr(self, k), k
            setattr(self, k, v)


# ---------------------------------------------------------------- band factors
_RSRC = {}


def _rsr(b):
    if b not in _RSRC:
        r = np.loadtxt(f'{RSR}/RSR-{b.upper()}.txt', comments='#', usecols=(0, 1))
        nu = c / (r[:, 0] * 1e-6); Rp = r[:, 1]; o = np.argsort(nu); nu, Rp = nu[o], Rp[o]
        niso = c / (LISO[b] * 1e-6); den = np.trapezoid((niso / nu) ** 2 * Rp / nu, nu)
        _RSRC[b] = (nu, Rp, den)
    return _RSRC[b]


def kvec(b, T):
    """K_b(T): WISE-quoted F_nu (Jy) per unit bolometric flux (W m^-2) of a blackbody of temperature T (RSR-averaged, F_nu ~ nu^-2 reference); same integral as dark_dyson.bb_band"""
    nu, Rp, den = _rsr(b)
    T = np.atleast_1d(np.asarray(T, float)); out = np.empty(len(T))
    for i0 in range(0, len(T), 500):
        Tb = T[i0:i0 + 500, None]
        x = np.clip(h * nu[None, :] / (kB * Tb), 1e-6, 700)
        Bn = 2 * h * nu[None, :] ** 3 / c ** 2 / np.expm1(x)
        fnu = np.pi * Bn / (sb * Tb ** 4)
        out[i0:i0 + 500] = np.trapezoid(fnu * Rp[None, :] / nu[None, :], nu, axis=1) / den / JY
    return out


_LT = np.linspace(np.log(10.0), np.log(5000.0), 12001)
_KF = None


def _kfine():
    global _KF
    if _KF is None:
        f = f'{OUT}/kfine.npz'
        if os.path.exists(f):
            z = np.load(f); _KF = {b: z[b] for b in BANDS}
        else:
            _KF = {b: kvec(b, np.exp(_LT)) for b in BANDS}
            os.makedirs(OUT, exist_ok=True); np.savez(f, **_KF)
    return _KF


def K_at(b, T):
    """K_b at arbitrary T (interpolation in ln T on a table of 12,001 points; relative error ~1e-6); the exact integral (KG) where T is a grid temperature"""
    T = np.asarray(T, float)
    out = np.exp(np.interp(np.log(np.clip(T, 10.0, 5000.0)), _LT, np.log(_kfine()[b])))
    j = np.clip(np.searchsorted(TGRID, T), 0, NT - 1)
    return np.where(np.abs(TGRID[j] - T) < 1e-9, KG[b][j], out)


KG = {b: kvec(b, TGRID) for b in BANDS}


def shell_K(spec, b):
    """band factor of a shell: ('single', T) | ('two', T1, T2, f_cold) (fraction of the luminosity at T1 < T2) | ('pow', p, T1, T2) (dL/dlnT ~ T^p)"""
    if spec[0] == 'single':
        return float(K_at(b, spec[1]))
    if spec[0] == 'two':
        return spec[3] * float(K_at(b, spec[1])) + (1 - spec[3]) * float(K_at(b, spec[2]))
    if spec[0] == 'pow':
        lt = np.linspace(np.log(spec[2]), np.log(spec[3]), 401); w = np.exp(spec[1] * lt)
        return float(np.trapezoid(w * K_at(b, np.exp(lt)), lt) / np.trapezoid(w, lt))
    raise ValueError(spec)


def shell_types():
    """the 18 shell types of the Gaussian injections: name -> spec; coldest temperature for the Roche condition"""
    t = {}
    for T in (120, 250, 600):
        t[f'{T}'] = ('single', float(T))
    for a, b in ((100, 300), (150, 400), (200, 600), (300, 1000)):
        for fc in (0.25, 0.5, 0.75):
            t[f'{a}+{b}_{int(fc * 100)}'] = ('two', float(a), float(b), fc)
    for p in (-1, 0, 1):
        t[f'pow{p:+d}'] = ('pow', float(p), 100.0, 1000.0)
    return t


def spec_tcold(spec):
    return spec[1] if spec[0] in ('single', 'two') else spec[2]


# ---------------------------------------------------------------- main-sequence tables
_MS = None


def ms_tables():
    global _MS
    if _MS is None:
        import dyson_balance as dbal
        M = dbal.mamajek(); M['Msun'] = pd.to_numeric(M.Msun, errors='coerce')
        M = M.dropna(subset=['Msun', 'logL', 'M_G']).sort_values('Msun')
        lm = np.log10(M.Msun.values); lL = np.maximum.accumulate(M.logL.values); MGt = np.minimum.accumulate(M.M_G.values)
        Mk = pd.to_numeric(M.M_Ks, errors='coerce').values
        _MS = dict(lm=lm, lL=lL, MGt=MGt, Mks=Mk, tab=M)
    return _MS


def logL_ms(m):
    """main-sequence log L/Lsun; extrapolated L ~ M^3.5 above the table and ~ M^2.3 below (dysondr4_dyson.py)"""
    t = ms_tables(); lm, lL = t['lm'], t['lL']
    x = np.log10(np.clip(m, 1e-3, None)); y = np.interp(x, lm, lL)
    y = np.where(x > lm[-1], lL[-1] + 3.5 * (x - lm[-1]), y)
    return np.where(x < lm[0], lL[0] + 2.3 * (x - lm[0]), y)


def MG_ms(m):
    t = ms_tables(); lm, MGt = t['lm'], t['MGt']
    x = np.log10(np.clip(m, 1e-3, None)); y = np.interp(x, lm, MGt)
    y = np.where(x > lm[-1], MGt[-1] - 2.5 * 3.5 * (x - lm[-1]), y)
    return np.where(x < lm[0], MGt[0] + 12 * (lm[0] - x), y)


def mass_from_MG(mg):
    t = ms_tables(); return 10 ** np.interp(-mg, -t['MGt'], t['lm'])


MANN = (-0.642, -0.208, -8.43e-4, 7.87e-3, 1.42e-4, -2.13e-4)    # Mann et al. (2019) eq. 4: log10 M = sum a_i (M_Ks - 7.5)^i, 4 < M_Ks < 11


def logL_mann(m):
    """L_MS with the Mann et al. (2019) M_Ks - mass relation for M < 0.7 Msun: the mass gives M_Ks (inversion of the polynomial on 4 < M_Ks < 11) and the Pecaut & Mamajek
    table gives log L at that M_Ks; M >= 0.7 Msun: the table (logL_ms)"""
    t = ms_tables(); Mk = t['Mks']; ok = np.isfinite(Mk)
    ks = np.linspace(4.0, 11.0, 1401)
    lm_ks = sum(a * (ks - 7.5) ** i for i, a in enumerate(MANN))                        # log10 M, decreasing with M_Ks
    o = np.argsort(Mk[ok]); ll = np.interp(ks, Mk[ok][o], t['lL'][ok][o])                # table log L at M_Ks
    x = np.log10(np.clip(m, 1e-3, None))
    y_m = np.interp(x, lm_ks[::-1], ll[::-1])
    return np.where(m < 0.7, y_m, logL_ms(m))


def tmin_fn(M1, M2, period, L2):
    """Roche-lobe minimum shell temperature: Eggleton (1983) radius of the companion of mass M2 at the Kepler semi-major axis of masses M1 + M2"""
    M1, M2, period, L2 = (np.asarray(x, float) for x in (M1, M2, period, L2))
    q = np.maximum(M2 / M1, 1e-3)
    a = (M1 + M2) ** (1 / 3) * (period / 365.25) ** (2 / 3) * AU
    RL = a * 0.49 * q ** (2 / 3) / (0.6 * q ** (2 / 3) + np.log1p(q ** (1 / 3)))
    return (L2 * LSUN / (4 * np.pi * sb * RL ** 2)) ** 0.25


# ---------------------------------------------------------------- photosphere
def split_q(df):
    """per-band quality (ph_qual) and contamination (cc_flags) characters as dicts band -> 1-char arrays; missing -> 'X'"""
    out = []
    for col in ('ph_qual', 'cc_flags'):
        a = df[col].fillna('XXXX').astype(str).str.pad(4, side='right', fillchar='X').str.slice(0, 4).values.astype('U4')
        v = a.view('U1').reshape(-1, 4)
        out.append({b: np.ascontiguousarray(v[:, i]) for i, b in enumerate(BANDS)})
    return out[0], out[1]


def intrinsic(df):
    """A_G, E(BP-RP), their use flags and the A_G error: A_G = ag_gspphot (0 where missing), E = ebpminrp_gspphot (0 where missing); sigma(A_G) = (upper - lower) / 2"""
    ag = df.ag_gspphot.values.astype(float); eb = df.ebpminrp_gspphot.values.astype(float)
    have = np.isfinite(ag) & np.isfinite(eb)
    A = np.where(have, ag, 0.0); E = np.where(have, eb, 0.0)
    if 'ag_gspphot_lower' in df:
        s = (df.ag_gspphot_upper.values.astype(float) - df.ag_gspphot_lower.values.astype(float)) / 2
        s = np.where(have & np.isfinite(s) & (s > 0), s, 0.0)
    else:
        s = np.zeros(len(df))
    return A, E, s, have


def build_relations(st, dx=0.05, nmin=20, agmax=0.5):
    """photospheric relations (G - W_b)_0 against (BP - RP)_0 from stars without orbits (table st: stars_noorbit.parquet columns).  Stars: AllWISE match < 1",
    A_G < agmax, quality A in the band, cc_flags 0 in the band, ext_flag 0, main-sequence primary (not giant), ruwe < 1.4.  Median in bins of dx mag of (BP - RP)_0
    with >= nmin stars; scatter 1.4826 MAD.  W4 = W3 relation + median W3 - W4 of stars with quality A in both bands and |W3 - W4| < 0.4, scatter in quadrature with 0.05.
    Returns dict with arrays per band: cen, med, sig (nan where bin empty) and metadata."""
    q, k = split_q(st)
    A, E, _, have = intrinsic(st)
    x0 = st.bp_rp.values - E
    g0 = st.gmag.values
    giant = ((g0 + 5 * np.log10(st.parallax.values / 100) - A < 3.5) & (st.bp_rp.values > 0.95)) | (st.logg_gspphot.values < 3.6)
    base = (st.wise_sep.values < 1.0) & (st.ext_flag.values == 0) & have & (A < agmax) & ~giant & (st.ruwe.values < 1.4) & (x0 > -0.3) & (x0 < 4.5)
    bins = np.arange(-0.3, 4.5 + dx, dx); idx = np.digitize(x0, bins) - 1
    rel = dict(dx=dx, nmin=nmin, agmax=agmax, cext=CEXT, av_ratio=AV_RATIO)
    for b in ('w1', 'w2', 'w3'):
        good = base & (q[b] == 'A') & (k[b] == '0') & np.isfinite(st[f'{b}mpro'].values)
        y = g0 - st[f'{b}mpro'].values - (1 - CEXT[b]) * A                  # (G - W_b)_0
        med = np.full(len(bins) - 1, np.nan); sig = np.full(len(bins) - 1, np.nan); cnt = np.zeros(len(bins) - 1, int)
        for j in range(len(bins) - 1):
            v = y[good & (idx == j)]; cnt[j] = len(v)
            if len(v) >= nmin:
                med[j] = np.median(v); sig[j] = 1.4826 * np.median(np.abs(v - med[j]))
        rel[b] = dict(cen=bins[:-1] + dx / 2, med=med, sig=sig, n=cnt, nstar=int(good.sum()))
    bb = base & (q['w3'] == 'A') & (q['w4'] == 'A') & (k['w3'] == '0') & (k['w4'] == '0') & (np.abs(st.w3mpro.values - st.w4mpro.values) < 0.4)
    rel['w4'] = dict(offset=float(np.median((st.w3mpro.values - st.w4mpro.values)[bb])), n_offset=int(bb.sum()), extra_sigma=0.05)
    return rel


def save_relations(rel, path):
    import json
    d = {k: ({kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in v.items()} if isinstance(v, dict) else v) for k, v in rel.items()}
    json.dump(d, open(path, 'w'))


def load_relations(path):
    import json
    d = json.load(open(path))
    for b in ('w1', 'w2', 'w3'):
        for kk in ('cen', 'med', 'sig', 'n'):
            d[b][kk] = np.array(d[b][kk], float)
    return d


def _interp_rel(rel, b, x):
    r = rel[b]; g = np.isfinite(r['med'])
    return np.interp(x, r['cen'][g], r['med'][g]), np.interp(x, r['cen'][g], r['sig'][g])


def predict_mag(rel, b, gmag, bprp, A, E):
    """predicted observed W_b (Vega mag) and the colour scatter (mag) for a star with extinction A_G = A, E(BP - RP) = E"""
    bb = 'w3' if b == 'w4' else b
    y, s = _interp_rel(rel, bb, bprp - E)
    off = 0.0
    if b == 'w4':
        off = -rel['w4']['offset']                       # (G - W4)_0 = (G - W3)_0 + (W3 - W4)  ->  W4 = W3 - offset
        s = np.sqrt(s ** 2 + rel['w4']['extra_sigma'] ** 2)
    # (G - W)_obs = (G - W)_0 + (1 - c_b) A_G ;  W4: (G - W4)_0 = (G - W3)_0 + offset
    gw = y + (rel['w4']['offset'] if b == 'w4' else 0.0) + (1 - CEXT[b]) * A
    return gmag - gw, s


def phot_pred(rel, df, sag_use=True):
    """photospheric flux (Jy) and its total 1-sigma (Jy) in each band: sigma^2 = (0.921 F_ph)^2 (scatter^2 + dA^2), dA = half the change of the predicted magnitude for A_G +- sigma(A_G)
    (E(BP-RP) scaled with A_G)"""
    A, E, sA, have = intrinsic(df)
    g = df.gmag.values.astype(float); x = df.bp_rp.values.astype(float)
    Fp, sp = {}, {}
    sc = np.where(A > 0, 1.0 / np.where(A > 0, A, 1), 0.0)
    Ap, Am = A + sA, np.clip(A - sA, 0, None)
    Ep, Em = np.where(A > 0, E * Ap * sc, E), np.where(A > 0, E * Am * sc, E)
    for b in BANDS:
        m0, s0 = predict_mag(rel, b, g, x, A, E)
        mp, _ = predict_mag(rel, b, g, x, Ap, Ep); mm, _ = predict_mag(rel, b, g, x, Am, Em)
        dA = np.abs(mp - mm) / 2
        F = ZP[b] * 10 ** (-0.4 * m0)
        Fp[b] = F; sp[b] = 0.921 * F * np.sqrt(s0 ** 2 + dA ** 2)
    return Fp, sp, have


def build_locus_v1(D):
    """v1 photosphere (dysondr4_dyson.py): G - W_b against the observed BP - RP of the binary sample itself (quality A (W4: A or B), cc 0, ext 0, dwarf), bins 0.05 mag (W4: 0.1),
    >= 20 stars, no extinction; W4 = W3 locus + median W3 - W4 of bright pairs (quality A in both) and 0.05 mag in quadrature.  D needs gmag, bp_rp, w?mpro, ph_qual, cc_flags,
    ext_flag, wise_sep, giant, ruwe."""
    q, k = split_q(D)
    ok_m = D.wise_sep.values < 1.0
    out = {}
    x = D.bp_rp.values
    for b in BANDS:
        m = D[f'{b}mpro'].values
        col = D.gmag.values - m
        qok = ['A'] if b != 'w4' else ['A', 'B']; dx = 0.05 if b != 'w4' else 0.1
        good = ok_m & np.isin(q[b], qok) & (k[b] == '0') & (D.ext_flag.values == 0) & (x > -0.3) & (x < 4.5) & ~D.giant.values.astype(bool) & (D.ruwe.values < 50)
        bins = np.arange(-0.3, 4.5 + dx, dx); idx = np.digitize(x, bins) - 1
        med = np.full(len(bins), np.nan); sig = np.full(len(bins), np.nan)
        for j in range(len(bins) - 1):
            v = col[good & (idx == j)]
            if len(v) >= 20:
                med[j] = np.median(v); sig[j] = 1.4826 * np.median(np.abs(v - med[j]))
        cen = bins[:-1] + dx / 2; g_ = np.isfinite(med[:-1])
        out[b] = dict(cen=cen[g_], med=med[:-1][g_], sig=sig[:-1][g_])
        if b == 'w4':        # v1: quality A in W3 and W4 (W3 cc 0), |W3 - W4| < 0.4, within the W4 'good' set
            bb_ = good & (q['w3'] == 'A') & (q['w4'] == 'A') & (k['w3'] == '0') & (np.abs(D.w3mpro.values - D.w4mpro.values) < 0.4)
            out['w4off'] = float(np.median((D.w3mpro.values - D.w4mpro.values)[bb_]))
    return out


def phot_pred_v1(loc, df):
    g = df.gmag.values.astype(float); x = df.bp_rp.values.astype(float)
    Fp, sp = {}, {}
    for b in BANDS:
        if b == 'w4':
            lc = np.interp(x, loc['w3']['cen'], loc['w3']['med']) + loc['w4off']
            ls = np.sqrt(np.interp(x, loc['w3']['cen'], loc['w3']['sig']) ** 2 + 0.05 ** 2)
        else:
            lc = np.interp(x, loc[b]['cen'], loc[b]['med']); ls = np.interp(x, loc[b]['cen'], loc[b]['sig'])
        F = ZP[b] * 10 ** (-0.4 * (g - lc)); Fp[b] = F; sp[b] = 0.921 * ls * F
    return Fp, sp


# ---------------------------------------------------------------- per-system arrays
def make_S(df, rel=None, loc=None, ph='v2', lscale=1.0, lfun='pecaut', tmin_from='lo'):
    """arrays of the systems of df for the tests.  df columns: plx, M1, M2, M2_lo, period, gmag, bp_rp, ag_gspphot, ebpminrp_gspphot (+ ag_gspphot_lower/upper), wise_sep, ext_flag,
    ph_qual, cc_flags, w?mpro, w?mpro_error, b.  Optional columns 'L2', 'L2_lo', 'T_min' override the mass-derived values.
    ph: 'v2' (relations rel) or 'v1' (locus loc).  lscale multiplies L_MS; lfun 'pecaut' | 'mann'; tmin_from 'lo' (M2_lo; the paper) | 'med' (M2)."""
    n = len(df)
    S = dict(n=n, plx=df.plx.values.astype(float), M1=df.M1.values.astype(float), M2=df.M2.values.astype(float), M2lo=df.M2_lo.values.astype(float),
             period=df.period.values.astype(float), b=df.b.values.astype(float))
    S['dist'] = 1000 / S['plx']
    lf = logL_mann if lfun == 'mann' else logL_ms
    S['L2'] = lscale * 10 ** lf(S['M2']) if 'L2' not in df else lscale * df.L2.values.astype(float)
    S['L2lo'] = lscale * 10 ** lf(S['M2lo']) if 'L2_lo' not in df else lscale * df.L2_lo.values.astype(float)
    S['tmin'] = tmin_fn(S['M1'], S['M2lo'], S['period'], S['L2lo']) if tmin_from == 'lo' else tmin_fn(S['M1'], S['M2'], S['period'], S['L2'])
    S['ok'] = df.wise_sep.values.astype(float) < 1.0
    S['ext0'] = df.ext_flag.values == 0
    q, k = split_q(df)
    if ph == 'v2':
        Fp, sp, S['have_ag'] = phot_pred(rel, df)
    else:
        Fp, sp = phot_pred_v1(loc, df); S['have_ag'] = np.zeros(n, bool)
    for b in BANDS:
        m = df[f'{b}mpro'].values.astype(float); e = df[f'{b}mpro_error'].values.astype(float)
        F = ZP[b] * 10 ** (-0.4 * m)
        up = q[b] == 'U'
        S[f'q_{b}'] = q[b]; S[f'cc_{b}'] = k[b]; S[f'up_{b}'] = up
        S[f'F_{b}'] = F
        S[f'sF_{b}'] = np.where(up, np.nan, F * 0.921 * np.nan_to_num(e, nan=0.3))
        S[f'Fph_{b}'] = Fp[b]; S[f'sph_{b}'] = sp[b]
        S[f'valid_{b}'] = np.isfinite(F) & np.isin(q[b], list('ABCU')) & S['ok'] & np.isfinite(Fp[b]) & np.isfinite(sp[b])
    S['dm2'] = 4 * np.pi * (S['dist'] * PC) ** 2
    S['Fbol_lo'] = S['L2lo'] * LSUN / S['dm2']
    S['Fbol'] = S['L2'] * LSUN / S['dm2']
    _derive(S)
    return S


def _derive(S):
    """E_b, sE_b from F, sF, Fph, sph"""
    for b in BANDS:
        with np.errstate(all='ignore'):
            S[f'E_{b}'] = S[f'F_{b}'] - S[f'Fph_{b}']
            S[f'sE_{b}'] = np.sqrt(np.nan_to_num(S[f'sF_{b}'], nan=0.0) ** 2 + S[f'sph_{b}'] ** 2)


def take(S, idx):
    """subset of the per-system arrays"""
    out = {}
    for k, v in S.items():
        out[k] = v[idx] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == S['n'] else v
    out['n'] = len(np.arange(S['n'])[idx]) if not isinstance(idx, slice) else len(range(*idx.indices(S['n'])))
    return out


# ---------------------------------------------------------------- tests
def _sig_lim(S, b, o):
    return np.where(S[f'up_{b}'], S[f'sph_{b}'] if o.ul == 'phot' else S[f'F_{b}'] / 2, S[f'sE_{b}'])


def _fmax_core(S, o, T, persys, extra=None):
    """band terms (max(E,0) + kappa sigma) / (K_b(T) Fbol(M2_lo)), minimum over valid bands.  extra: band -> flux (Jy) added to E, shape (n,) [persys] or (n, m) / (n, 1) / (1, m)"""
    F = None
    for b in BANDS:
        K = K_at(b, T); E = S[f'E_{b}']; sig = _sig_lim(S, b, o); v = S[f'valid_{b}']
        if not persys:
            E = E[:, None]; sig = sig[:, None]; v = v[:, None]
        if extra is not None and b in extra:
            E = E + extra[b]
        with np.errstate(all='ignore'):
            lim = np.maximum(E, 0) + o.kappa * sig
            P = (K * S['Fbol_lo']) if persys else (K[None, :] * S['Fbol_lo'][:, None])
            f = np.where(v & np.isfinite(lim), lim / P, np.inf)
        F = f if F is None else np.minimum(F, f)
    return F


def fmax_cols(S, Tcols, o=None, extra=None):
    """f_max at common temperatures Tcols (m,) -> (n, m)"""
    return _fmax_core(S, o or Opts(), np.asarray(Tcols, float), False, extra)


def fmax_sys(S, T, o=None, extra=None):
    """f_max at a per-system temperature T (n,) -> (n,)"""
    return _fmax_core(S, o or Opts(), np.asarray(T, float), True, extra)


def fit(S, T, o=None, persys=False):
    """shell fit at temperature T ((m,) common -> arrays (n, m); persys: (n,) -> (n,)): returns (L_fit in Lsun, chi2).  Free luminosity weighted by 1/sE^2 over the detected valid
    bands; chi2 = sum (E - L P1)^2 / (sE^2 + (merr L P1)^2) + upper-limit penalty sum clip(L P1 - E_ul, 0)^2 / (F_ul/2)^2 (dysondr4_dyson.py)"""
    o = o or Opts()
    T = np.asarray(T, float)
    ex = (lambda a: a) if persys else (lambda a: a[:, None])
    num = 0.0; den = 0.0; terms = []
    for b in BANDS:
        K = K_at(b, T)
        P1 = K * (LSUN / ex(S['dm2'])) if persys else K[None, :] * (LSUN / S['dm2'])[:, None]
        E = S[f'E_{b}']; s = S[f'sE_{b}']
        w = np.where(np.isfinite(E) & np.isfinite(s) & (s > 0) & ~S[f'up_{b}'] & (S['ok'] if o.v1fit else S[f'valid_{b}']), 1 / np.maximum(s, 1e-9) ** 2, 0.0)
        E = ex(np.nan_to_num(E)); w = ex(w)
        num = num + E * w * P1; den = den + w * P1 ** 2
        terms.append((b, P1, E, w))
    L = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    ch = 0.0
    for b, P1, E, w in terms:
        ch = ch + np.where(w > 0, (E - L * P1) ** 2 / (1 / np.where(w > 0, w, 1) + (o.merr * np.clip(L, 0, None) * P1) ** 2), 0)
    for b, P1, E, w in terms:
        up = ex(S[f'up_{b}'] & (S['ok'] if o.v1fit else S[f'valid_{b}']))
        Fu = S[f'F_{b}']; Eul = ex(Fu - S[f'Fph_{b}']); sg = ex(Fu / 2)
        with np.errstate(all='ignore'):
            ch = ch + np.where(up & np.isfinite(L), np.clip(L * P1 - Eul, 0, None) ** 2 / sg ** 2, 0)
    return L, ch


def clean_excess(S, o=None):
    """clean significant excess: W3 or W4 excess > zcl sigma with ph_qual A or B and cc_flags 0 in that band; AllWISE match < 1 arcsec, ext_flag 0"""
    o = o or Opts()
    ok = np.zeros(S['n'], bool)
    for b in ('w3', 'w4'):
        with np.errstate(all='ignore'):
            z = np.where(S[f'up_{b}'], np.nan, S[f'E_{b}'] / S[f'sE_{b}'])
        S[f'z_{b}'] = z
        ok |= (z > o.zcl) & np.isin(S[f'q_{b}'], ['A', 'B']) & (S[f'cc_{b}'] == '0')
    return ok & S['ok'] & S['ext0']


def allowed_grid(S):
    """(n, NT) bool: grid temperatures >= T_min (T_min <= 1500 K); the point T = T_min is handled separately"""
    return (TGRID[None, :] >= S['tmin'][:, None]) & (S['tmin'] <= 1500)[:, None]


def excluded_all(S, o=None, chunk=100000):
    """excluded (f_max < thr) at every allowed temperature (grid >= T_min up to 1500 K, and T_min itself; T_min <= 1500 K).  Returns (excl (n,), f_tmin (n,), f_grid (n, NT) float32)"""
    o = o or Opts()
    n = S['n']; ex = np.zeros(n, bool); ft = np.full(n, np.nan); fg = np.empty((n, NT), np.float32)
    for s in range(0, n, chunk):
        sl = slice(s, min(s + chunk, n)); Sc = take(S, sl)
        F = fmax_cols(Sc, TGRID, o); alw = allowed_grid(Sc)
        inr = Sc['tmin'] <= 1500
        Ft = np.full(Sc['n'], np.nan)
        if inr.any():
            Ft[inr] = fmax_sys(take(Sc, inr), Sc['tmin'][inr], o)
        ex[sl] = np.all((F < o.thr) | ~alw, 1) & inr & (Ft < o.thr)
        ft[sl] = Ft; fg[sl] = F
    return ex, ft, fg


def consistency(S, idx, o=None):
    """consistency of the systems idx at the allowed temperatures >= 70 K (grid >= max(70, T_min) up to 1500 K, and the point T_min if 70 <= T_min <= 1500 K).
    Returns dict: full, partial (partial only where not full), cons; any_full / any_part / any70 (some grid T in 70-1500 K or the point, ignoring T_min:
    used for 'consistent only below T_min'); T_best, ratio_best, chi2_best (smallest chi2 among the allowed temperatures); grids (n, m) of ratio and chi2 at Tg."""
    o = o or Opts()
    Si = take(S, idx); n = Si['n']
    Tg = TGRID[TGRID >= 70]
    L, ch = fit(Si, Tg, o)
    r = L / Si['L2'][:, None]
    okc = ch < o.chi2max
    cf = okc & (r >= o.full[0]) & (r <= o.full[1]); cp = okc & (r >= o.partial[0]) & (r < o.partial[1])
    alw = (Tg[None, :] >= Si['tmin'][:, None]) & (Si['tmin'] <= 1500)[:, None]
    inr = (Si['tmin'] <= 1500) & (Si['tmin'] >= 70)
    Lt = np.full(n, np.nan); ct = np.full(n, np.nan)
    if inr.any():
        Lt[inr], ct[inr] = fit(take(Si, inr), Si['tmin'][inr], o, persys=True)
    rt = Lt / Si['L2']; okt = ct < o.chi2max
    cft = okt & (rt >= o.full[0]) & (rt <= o.full[1]); cpt = okt & (rt >= o.partial[0]) & (rt < o.partial[1])
    full = (cf & alw).any(1) | cft; part = (cp & alw).any(1) | cpt
    any_full = cf.any(1) | cft; any_part = cp.any(1) | cpt
    chm = np.where(alw, ch, np.inf); jb = np.argmin(chm, 1); cb = chm[np.arange(n), jb]
    Tb = Tg[jb]; Lb = L[np.arange(n), jb]
    use_t = np.isfinite(ct) & (ct < cb) & inr
    Tb = np.where(use_t, Si['tmin'], Tb); Lb = np.where(use_t, Lt, Lb); cb = np.where(use_t, ct, cb)
    none = ~np.isfinite(cb)
    Tb = np.where(none, np.nan, Tb); Lb = np.where(none, np.nan, Lb)
    return dict(full=full, partial=part & ~full, cons=full | part, any_full=any_full, any_part=any_part & ~any_full, any70=any_full | any_part,
                T_best=Tb, ratio_best=Lb / Si['L2'], chi2_best=np.where(none, np.nan, cb), ratio_grid=r, chi2_grid=ch, Tg=Tg, alw=alw)


def cons_at_T(S, idx, T, o=None):
    """full-window consistency at the single temperature T (scalar) for the systems idx: chi2 < chi2max and L_fit / L2 in the full window"""
    o = o or Opts()
    Si = take(S, idx)
    L, ch = fit(Si, np.full(Si['n'], float(T)), o, persys=True)
    r = L / Si['L2']
    return (ch < o.chi2max) & (r >= o.full[0]) & (r <= o.full[1])


# ---------------------------------------------------------------- injections
def shell_flux(S, spec):
    """flux (Jy) per band of the shell of luminosity L_MS(M2_lo) (f = 1) of the given spec, for every system in S"""
    return {b: shell_K(spec, b) * S['Fbol_lo'] for b in BANDS}


def inject_gauss(S, spec, rng, sphere=None):
    """Gaussian injection: sphere flux (spec) added to the measured flux of detected bands (catalogue error kept); upper-limit bands: flux = photosphere + sphere + N(0, UL/2),
    detected when the result exceeds the limit (error UL/2, quality A / B / C by S/N >= 10 / 3 / else).  Returns a new S (copies of the changed arrays)."""
    T = dict(S)
    sph = sphere if sphere is not None else shell_flux(S, spec)
    for b in BANDS:
        F = S[f'F_{b}'].copy(); sF = S[f'sF_{b}'].copy(); q = S[f'q_{b}'].copy(); up = S[f'up_{b}'].copy()
        add = sph[b]
        det = np.isin(q, list('ABC'))
        with np.errstate(all='ignore'):
            F = np.where(det, F + add, F)
            ul = up & S[f'valid_{b}']
            sig = S[f'F_{b}'] / 2
            Fm = S[f'Fph_{b}'] + add + sig * rng.standard_normal(S['n'])
            newdet = ul & (Fm > S[f'F_{b}'])
            snr = Fm / sig
            F = np.where(newdet, Fm, F); sF = np.where(newdet, sig, sF)
            q = np.where(newdet, np.where(snr >= 10, 'A', np.where(snr >= 3, 'B', 'C')), q)
            up = up & ~newdet
        T[f'F_{b}'] = F; T[f'sF_{b}'] = sF; T[f'q_{b}'] = q.astype('U1'); T[f'up_{b}'] = up
    _derive(T)
    return T
