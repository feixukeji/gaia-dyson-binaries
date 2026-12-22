"""dysonv2 analysis drivers shared by dysonv2_analyze / inject / control / robust / shuffle (functions only; nothing is read at import).

  config(**kw)            analysis configuration: photosphere ('v2' relations | 'v1' locus), L_MS scale / function, T_min from M2_lo | M2, thresholds (dysonv2_lib.Opts)
  build_S(df, cfg)        per-system arrays (dysonv2_lib.make_S) with the photosphere of the configuration
  analyse(S, o)           excluded_all, clean excess, consistency of the clean-excess systems -> dict of per-system arrays
  eps_at(S, T, o, seed)   injection of a single-temperature sphere (f = 1) at T into every system with T >= T_min: (index, recovered) with recovered = clean W3/W4 excess and consistent at T
  fine_grid_check(S, ex)  excluded systems on a grid of 600 temperatures
Photosphere files: <WORK>/phot_relations.json (dysonv2_phot.py), <WORK>/locus_v1.json (built on first use from <WORK>/core_dr4.parquet)."""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, '/path/to/project/scripts')
import dysonv2_lib as L

WORK = os.environ.get('DYSONV2_WORK', L.OUT)
MBINS = [0.08, 0.2, 0.4, 0.7, 1.0, 3.0001]
MBIN_LAB = ['0.08--0.2', '0.2--0.4', '0.4--0.7', '0.7--1.0', '1.0--3.0']
TLIST = [100, 150, 200, 300, 500, 700, 1000]


class Cfg:
    def __init__(self, **kw):
        self.ph = 'v2'; self.lscale = 1.0; self.lfun = 'pecaut'; self.tmin_from = 'lo'; self.opts = {}; self.name = 'baseline'
        for k, v in kw.items():
            assert hasattr(self, k), k
            setattr(self, k, v)
        self._rel = None; self._loc = None

    def o(self):
        return L.Opts(**self.opts)

    def rel(self):
        if self._rel is None:
            self._rel = L.load_relations(f'{WORK}/phot_relations.json')
        return self._rel

    def loc(self):
        if self._loc is None:
            self._loc = locus_v1()
        return self._loc


def locus_v1():
    f = f'{WORK}/locus_v1.json'
    if os.path.exists(f):
        d = json.load(open(f))
        return {k: ({kk: np.array(vv) for kk, vv in v.items()} if isinstance(v, dict) else v) for k, v in d.items()}
    cols = ['gmag', 'bp_rp', 'ph_qual', 'cc_flags', 'ext_flag', 'wise_sep', 'giant', 'ruwe'] + [f'{b}mpro' for b in L.BANDS]
    D = pd.read_parquet(f'{WORK}/core_dr4.parquet', columns=cols)
    loc = L.build_locus_v1(D)
    json.dump({k: ({kk: vv.tolist() for kk, vv in v.items()} if isinstance(v, dict) else v) for k, v in loc.items()}, open(f, 'w'))
    return loc


def build_S(df, cfg):
    return L.make_S(df, rel=cfg.rel() if cfg.ph == 'v2' else None, loc=cfg.loc() if cfg.ph == 'v1' else None, ph=cfg.ph, lscale=cfg.lscale, lfun=cfg.lfun,
                    tmin_from=cfg.tmin_from)


def analyse(S, o, tlist=TLIST):
    """returns dict: exc (excluded at every allowed T incl. T_min), f_tmin, f_grid (n, 49 float32), clean, full, partial, any70 (consistent at some T >= 70 K ignoring T_min), T_best,
    ratio_best, chi2_best (clean systems), cons_T{T} (full-window consistent at T, T >= T_min)"""
    n = S['n']
    ex, ft, fg = L.excluded_all(S, o)
    cl = L.clean_excess(S, o)
    idx = np.where(cl)[0]
    out = dict(exc=ex, f_tmin=ft, f_grid=fg, clean=cl)
    for k in ('full', 'partial', 'any_full', 'any_part'):
        out[k] = np.zeros(n, bool)
    for k in ('T_best', 'ratio_best', 'chi2_best'):
        out[k] = np.full(n, np.nan)
    for T in tlist:
        out[f'cons_T{T}'] = np.zeros(n, bool)
    if len(idx):
        C = L.consistency(S, idx, o)
        for k in ('full', 'partial', 'any_full', 'any_part'):
            out[k][idx] = C[k]
        for k in ('T_best', 'ratio_best', 'chi2_best'):
            out[k][idx] = C[k]
        for T in tlist:
            ok = S['tmin'][idx] <= T
            c = np.zeros(len(idx), bool)
            if ok.any():
                c[ok] = L.cons_at_T(S, idx[ok], T, o)
            out[f'cons_T{T}'][idx] = c
    out['cons'] = out['full'] | out['partial']
    out['any70'] = out['any_full'] | out['any_part']
    out['closed_roche'] = out['any70'] & ~out['cons']
    return out


def eps_at(S, T, o, seed, chunk=400000):
    """single-temperature sphere (L_MS(M2_lo), i.e. f = 1) at T injected once into every system whose Roche lobe allows it (T >= T_min); returns (indices, recovered flags)"""
    rng = np.random.default_rng(np.random.SeedSequence([20261215, int(T), seed]))
    idx = np.where((S['tmin'] <= T) & (S['tmin'] <= 1500))[0]
    rec = np.zeros(len(idx), bool)
    spec = ('single', float(T))
    for s in range(0, len(idx), chunk):
        sl = slice(s, s + chunk); ii = idx[sl]
        Si = L.take(S, ii)
        Sj = L.inject_gauss(Si, spec, rng)
        cl = L.clean_excess(Sj, o); ci = np.where(cl)[0]
        r = np.zeros(len(ii), bool)
        if len(ci):
            r[ci] = L.cons_at_T(Sj, ci, T, o)
        rec[sl] = r
    return idx, rec


def fine_grid_check(S, ex, o, nT=600, chunk=20000):
    """excluded systems on a grid of nT temperatures between 50 and 1500 K: number with f_max >= thr and >= 1 at some temperature >= T_min of the fine grid"""
    Tf = np.geomspace(50, 1500, nT)
    ii = np.where(ex)[0]
    n08 = 0; n1 = 0; worst = 0.0
    for s in range(0, len(ii), chunk):
        sel = ii[s:s + chunk]; Si = L.take(S, sel)
        F = L.fmax_cols(Si, Tf, o)
        alw = (Tf[None, :] >= Si['tmin'][:, None]) & (Si['tmin'] <= 1500)[:, None]
        Fa = np.where(alw, F, np.inf)
        mn = Fa.min(1)                          # lowest f_max over the allowed fine temperatures
        mx = np.where(alw & np.isfinite(F), F, -np.inf)
        # 'reach f_max >= thr between grid points' = the maximum over the allowed fine temperatures that are finite is >= thr (the grid values are < thr by construction)
        n08 += int((mx.max(1) >= o.thr).sum()); n1 += int((mx.max(1) >= 1.0).sum())
        worst = max(worst, float(mx.max()))
    return dict(n_excluded=int(len(ii)), n_reach_thr=n08, n_reach_1=n1, nT=nT)
