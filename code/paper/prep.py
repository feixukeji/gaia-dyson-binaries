"""Reduces the v2 analysis tables to the quality-sample tables used by numbers.py, fig_*.py and tab_*.py.

Inputs : out/sonnet/dysonv2/qs_<tag>.parquet (dysonv2_core.py merge) and res_<tag>.parquet (dysonv2_analyze.py), tag = dr4, dr3 (rows are in the same order).
Outputs: out/sonnet/dysonv2/paper/qs_<tag>.parquet: source_id, kind, ra, dec, l, b, gmag, bp_rp, plx, eplx, period, M1, M2, M2_lo, L2, L2_lo, classIII, significance, giant, wise_sep, ext_flag,
         (dr4: dr3_source_id), T_min (Roche minimum shell temperature from M2_lo), exc_new (excluded at every allowed T: T_min and grid T in [T_min, 1500 K]), exc_old (excluded at every grid T >= T_min
         only), f95_<T> (f_max on the 49-temperature grid, float32), f95_tmin, clean_exc, full, partial.
         counts_<tag>.json: rows read, columns.
Usage  : python prep.py [dr4|dr3|all]"""
import sys, os
_H = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or '.') != _H] + [_H]
import json
import numpy as np, pandas as pd
from common import *


def build(tag):
    Q = pd.read_parquet(f'{W}/qs_{tag}.parquet')
    Rr = pd.read_parquet(f'{W}/res_{tag}.parquet')
    n = len(Rr)
    Q = Q.iloc[:n].reset_index(drop=True)
    assert (Q.source_id.values == Rr.source_id.values).all()
    base = ['source_id', 'kind', 'ra', 'dec', 'l', 'b', 'gmag', 'bp_rp', 'plx', 'eplx', 'period', 'M1', 'M2', 'M2_lo', 'L2', 'L2_lo', 'classIII', 'significance', 'giant', 'wise_sep', 'ext_flag']
    if tag == 'dr4':
        base += ['dr3_source_id', 'dr3_sep']
    O = Q[[c for c in base if c in Q.columns]].copy()
    O['T_min'] = Rr.tmin.values; O['exc_new'] = Rr.exc.values; O['f95_tmin'] = Rr.f_tmin.values.astype(np.float32)
    O['clean_exc'] = Rr.clean.values; O['full'] = Rr.full.values; O['partial'] = Rr.partial.values
    tm = Rr.tmin.values
    F = np.stack([Rr[f'f95_{T}'].values for T in TF], 1)
    for j, T in enumerate(TF):
        O[f'f95_{T}'] = F[:, j].astype(np.float32)
    allowed = (TGRID[None, :] >= tm[:, None]) & (tm <= 1500)[:, None]
    O['exc_old'] = np.all((F < EXCL) | ~allowed, 1) & (tm <= 1500)
    O.to_parquet(f'{OUT}/qs_{tag}.parquet')
    json.dump(dict(n=int(n), columns=list(O.columns)), open(f'{OUT}/counts_{tag}.json', 'w'))
    print(f'{tag}: {n:,} rows; exc_new {int(O.exc_new.sum()):,}, exc_old {int(O.exc_old.sum()):,}')


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    for tag in ('dr4', 'dr3'):
        if what in (tag, 'all'):
            build(tag)
