"""dysondr4vet shared helpers.

* paths and constants of dark_dyson.py / dysondr4_dyson.py (WISE zero points, isophotal wavelengths, 15% model error, RSR files);
* read_rows(): rows of a large parquet by source_id (row-group scan, column chunks, low memory);
* kvec(): band factor K_b(T) (WISE-quoted F_nu per unit bolometric flux of a blackbody, RSR-averaged) at ARBITRARY temperatures,
  the same integral as dark_dyson.bb_band() / dysondr4_inject.kbb();
* fit_at(): ffit, chi2 and f95 at arbitrary per-system temperatures from the system's stored photometry columns, with the formulas of
  dark_dyson.py (f95 = min_b (max(E_b, 0) + 2 sigma_b) / P_b with the 16th-percentile-mass luminosity; shell fit over all four bands with
  15% model error and one-sided penalty for 'U' bands);
* tmin(): Roche-lobe minimum shell temperature (Eggleton radius at the semi-major axis; dark_consistent_check.py);
* rule1(): Rule 1 in three versions (old = original; prev = first run; new = this rule): new rule allowed temperatures = T_min itself (T_min <= 1500 K)
  plus the grid temperatures in [max(70 K, T_min), 1500 K].
No outputs of its own."""
import numpy as np, pandas as pd
import pyarrow.parquet as pq

R = '/path/to/out'
O = f'{R}/dark'
DR4 = f'{R}/sonnet/dysondr4'
OUT = f'{R}/sonnet/dysonv2/vet'
h, kB, c, sb = 6.62607e-34, 1.380649e-23, 2.99792458e8, 5.670374e-8
LSUN, PC, JY = 3.828e26, 3.0857e16, 1e-26
SB_, LS_, AU_ = 5.670374e-8, 3.828e26, 1.495978707e11
BANDS = ['w1', 'w2', 'w3', 'w4']
ZP = {'w1': 309.540, 'w2': 171.787, 'w3': 31.674, 'w4': 8.363}
LISO = {'w1': 3.3526, 'w2': 4.6028, 'w3': 11.5608, 'w4': 22.0883}
MODEL_ERR = 0.15
# the f95_<T> temperatures of the parquet files (= TGRID of dark_dyson.py)
TGRID = np.unique(np.r_[np.geomspace(50, 1500, 41).round(), [70, 100, 150, 200, 300, 400, 500, 700, 1000]]).astype(float)
TF = [int(T) for T in TGRID]
TT = [T for T in TF if 70 <= T <= 1000]          # consistency range of the candidate definition (original Rule 1)
TX = [T for T in TF if 70 <= T <= 1500]          # allowed temperatures of the amended Rule 1 (this run)
TA = [T for T in TF if T <= 1500]                # exclusion range upper end
LOHI = {'full': (1 / 3, 3.0), 'partial': (0.03, 1 / 3)}

BASECOLS = (['source_id', 'ra', 'dec', 'l', 'b', 'pmra', 'pmdec', 'plx', 'eplx', 'M1', 'M2', 'M2_lo', 'L2', 'L2_lo', 'period', 'wise_sep',
             'ext_flag', 'significance', 'giant', 'ph_qual', 'cc_flags', 'nss_solution_type', 'gmag', 'bp_rp', 'T_best', 'ratio', 'chi2_best', 'Lir_best',
             'zE_w3', 'zE_w4', 'E_w3']
            + [f'{p}_{b}' for b in BANDS for p in ('F', 'sF', 'Fph', 'sph', 'E', 'sE', 'q', 'cc', 'zE')]
            + [f'{b}mpro' for b in BANDS] + [f'{b}mpro_error' for b in BANDS])
GRIDCOLS = [f'{p}_{T}' for p in ('chi2', 'ffit', 'f95') for T in TF]

_RSR = {}


def _rsr(b):
    if b not in _RSR:
        r = np.loadtxt(f'{O}/rsr/RSR-{b.upper()}.txt', comments='#', usecols=(0, 1))
        nu = c / (r[:, 0] * 1e-6); Rp = r[:, 1]; o = np.argsort(nu); nu, Rp = nu[o], Rp[o]
        niso = c / (LISO[b] * 1e-6); den = np.trapezoid((niso / nu) ** 2 * Rp / nu, nu)
        _RSR[b] = (nu, Rp, den)
    return _RSR[b]


def kvec(b, T):
    """K_b(T) for an array of temperatures (identical integral to dark_dyson.bb_band)"""
    nu, Rp, den = _rsr(b)
    T = np.atleast_1d(np.asarray(T, float))
    out = np.empty(len(T))
    for i0 in range(0, len(T), 500):
        Tb = T[i0:i0 + 500, None]
        x = np.clip(h * nu[None, :] / (kB * Tb), 1e-6, 700)
        Bn = 2 * h * nu[None, :] ** 3 / c ** 2 / np.expm1(x)
        fnu = np.pi * Bn / (sb * Tb ** 4)
        out[i0:i0 + 500] = np.trapezoid(fnu * Rp[None, :] / nu[None, :], nu, axis=1) / den / JY
    return out


def tmin(M1, M2, period, L2):
    """Roche-lobe minimum shell temperature: Eggleton radius at the semi-major axis (dark_consistent_check.py, float64)"""
    M1, M2, period, L2 = (np.asarray(x, float) for x in (M1, M2, period, L2))
    q = np.maximum(M2 / M1, 1e-3)
    a = (M1 + M2) ** (1 / 3) * (period / 365.25) ** (2 / 3) * AU_
    RL = a * 0.49 * q ** (2 / 3) / (0.6 * q ** (2 / 3) + np.log1p(q ** (1 / 3)))
    return (L2 * LS_ / (4 * np.pi * SB_ * RL ** 2)) ** 0.25


def fit_at(I, T):
    """ffit, chi2, f95 of every row of I (DataFrame with the BASECOLS photometry columns) at the per-row temperature T (array), float32
    like the stored columns.  Same formulas / operation order as dark_dyson.py."""
    T = np.asarray(T, float)
    n = len(I)
    plx = I.plx.values.astype(float)
    dm2 = 4 * np.pi * ((1000 / plx) * PC) ** 2
    L2 = I.L2.values.astype(float); L2lo = I.L2_lo.values.astype(float)
    ok_m = (I.wise_sep.values.astype(float) < 1.0)
    K = {b: kvec(b, T) for b in BANDS}
    Fbol2 = L2lo * LSUN / dm2
    F95 = np.full(n, np.inf)
    num = 0; den = 0; ws, Es, Ps = [], [], []
    with np.errstate(all='ignore'):
        for b in BANDS:
            E = I[f'E_{b}'].values.astype(float); s = I[f'sE_{b}'].values.astype(float); q = I[f'q_{b}'].values
            up = q == 'U'
            lim = np.where(up, np.maximum(E, 0) + I[f'sph_{b}'].values.astype(float) * 2, np.maximum(E, 0) + 2 * s)
            valid = np.isfinite(lim) & ok_m & np.isin(q, ['A', 'B', 'C', 'U'])
            P = K[b] * Fbol2
            F95 = np.where(valid, np.minimum(F95, lim / P), F95)
        for b in BANDS:
            P1 = K[b] * LSUN / dm2
            E = I[f'E_{b}'].values.astype(float); s = I[f'sE_{b}'].values.astype(float)
            w = np.where(np.isfinite(E) & np.isfinite(s) & (s > 0) & (I[f'q_{b}'].values != 'U') & ok_m, 1 / np.maximum(s, 1e-9) ** 2, 0)
            num = num + np.nan_to_num(E) * w * P1; den = den + w * P1 ** 2
            ws.append(w); Es.append(np.nan_to_num(E)); Ps.append(P1)
        L = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
        CH = sum(np.where(w > 0, (E - L * P1) ** 2 / (1 / np.where(w > 0, w, 1) + (MODEL_ERR * np.clip(L, 0, None) * P1) ** 2), 0)
                 for w, E, P1 in zip(ws, Es, Ps))
        for b, P1 in zip(BANDS, Ps):
            up = (I[f'q_{b}'].values == 'U') & ok_m
            Eul = I[f'F_{b}'].values.astype(float) - I[f'Fph_{b}'].values.astype(float); sig = I[f'F_{b}'].values.astype(float) / 2
            CH = CH + np.where(up & np.isfinite(L), np.clip(L * P1 - Eul, 0, None) ** 2 / sig ** 2, 0)
    ffit = L / L2
    return ffit.astype(np.float32), np.asarray(CH, float).astype(np.float32), F95.astype(np.float32)


def read_rows(path, ids, cols, idcol='source_id', chunk=40):
    """rows of a parquet file whose idcol is in ids; row-group scan and column chunks; returned in the order of ids (missing ids dropped)"""
    pf = pq.ParquetFile(path)
    names = pf.schema_arrow.names
    cols = [c_ for c_ in cols if c_ in names]
    ids = np.asarray(ids, dtype=np.int64)
    parts = []
    for g in range(pf.num_row_groups):
        sid = pf.read_row_group(g, columns=[idcol]).column(0).to_numpy()
        m = np.isin(sid, ids)
        ix = np.nonzero(m)[0]
        if not len(ix):
            continue
        d = {idcol: sid[ix]}
        for j in range(0, len(cols), chunk):
            cc = [x for x in cols[j:j + chunk] if x != idcol]
            if not cc:
                continue
            t = pf.read_row_group(g, columns=cc)
            for x in cc:
                d[x] = t.column(x).to_pandas().values[ix]
            del t
        parts.append(pd.DataFrame(d))
    X = pd.concat(parts, ignore_index=True)
    assert X[idcol].is_unique
    X = X.set_index(idcol)
    return X.loc[[i for i in ids if i in X.index]].reset_index()


def rule1(I, cls):
    """Rule 1 for the rows of I (BASECOLS + GRIDCOLS; cls array of 'full' / 'partial'), three versions:
      old   original rule (dark_consistent_check.py): consistent (chi2 < 16, class ratio window) at some grid T in 70-1000 K with T >= T_min  -> closed_old
      prev  rule of the first run: old + the point T = T_min when 70 <= T_min <= 1000 K                                                   -> closed_prev
      new   this rule: allowed T = T_min itself (T_min <= 1500 K) + grid temperatures in [max(70 K, T_min), 1500 K]                       -> closed_new
    A system is closed 'no allowed shell temperature' iff it is consistent at none of the allowed temperatures (T_min > 1500 K: none allowed).
    Returns DataFrame: T_min, T_ok_lo_old/hi_old, tpoint_in_range (T_min <= 1500 K), tpoint_ok (consistent at T = T_min, new rule),
    tpoint_ok_prev, chi2_tmin, ffit_tmin, f95_tmin, T_ok_lo/hi (consistent allowed temperatures, new rule), closed_old, closed_prev, closed_new."""
    n = len(I)
    Tm = tmin(I.M1.values, I.M2.values, I.period.values, I.L2.values)
    cls = np.asarray(cls)
    lo = np.where(cls == 'full', LOHI['full'][0], LOHI['partial'][0]); hi = np.where(cls == 'full', LOHI['full'][1], LOHI['partial'][1])

    def grid_ok(Ts):
        okg = np.zeros((n, len(Ts)), bool)
        for j, T in enumerate(Ts):
            ch = I[f'chi2_{T}'].values; ff = I[f'ffit_{T}'].values
            okg[:, j] = (Tm <= T) & (ch < 16) & (ff >= lo) & (ff <= hi)
        return okg
    okg = grid_ok(TT)                                   # 70-1000 K (old, prev)
    okx = grid_ok(TX)                                   # 70-1500 K (new)
    ff_t, ch_t, f95_t = fit_at(I, Tm)
    cons_t = (ch_t < 16) & (ff_t >= lo) & (ff_t <= hi)
    inrange_prev = (Tm >= 70) & (Tm <= 1000)
    inrange = Tm <= 1500
    okp_prev = inrange_prev & cons_t
    okp = inrange & cons_t
    allok = np.c_[okx, okp]; Tall = np.c_[np.broadcast_to(np.array(TX, float), (n, len(TX))), Tm]
    Tlo = np.where(okg.any(1), np.where(okg, np.array(TT, float)[None, :], np.inf).min(1), np.nan)
    Thi = np.where(okg.any(1), np.where(okg, np.array(TT, float)[None, :], -np.inf).max(1), np.nan)
    Tlo2 = np.where(allok.any(1), np.where(allok, Tall, np.inf).min(1), np.nan)
    Thi2 = np.where(allok.any(1), np.where(allok, Tall, -np.inf).max(1), np.nan)
    return pd.DataFrame(dict(T_min=Tm, T_ok_lo_old=Tlo, T_ok_hi_old=Thi, tpoint_in_range=inrange, tpoint_ok=okp, tpoint_ok_prev=okp_prev, chi2_tmin=ch_t,
                             ffit_tmin=ff_t, f95_tmin=f95_t, T_ok_lo=Tlo2, T_ok_hi=Thi2, closed_old=~okg.any(1), closed_prev=~(okg.any(1) | okp_prev),
                             closed_new=~allok.any(1)))
