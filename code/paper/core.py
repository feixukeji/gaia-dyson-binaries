"""Access functions of the paper layer to the v2 analysis outputs (out/sonnet/dysonv2/, see scripts/dysonv2_*.py) and the reduced tables of prep.py.

  load_qs(tag, columns)   quality-sample table written by prep.py ('dr4' / 'dr3')
  load_E()                clean-excess systems of the DR4 quality sample (scripts/dysonv2_analyze.py: E_dr4.parquet) with the vetting class (vet_classes_dr4.csv)
  load_json(name)         a JSON file of out/sonnet/dysonv2
  eps(tag), own(tag), gauss(tag), limits(tag), shuffle()   injection and limit results
"""
import sys, os
_H = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or '.') != _H] + [_H]   # numbers.py in this directory must not shadow the standard-library module 'numbers'
import json
import numpy as np, pandas as pd
from common import *


def exists(name):
    return os.path.exists(f'{W}/{name}')


def jload(name):
    p = f'{W}/{name}'
    return json.load(open(p)) if os.path.exists(p) else None


def load_qs(tag, columns=None):
    return pd.read_parquet(f'{OUT}/qs_{tag}.parquet', columns=columns)


def load_E():
    E = pd.read_parquet(f'{W}/E_dr4.parquet')
    E['cand'] = (E.full | E.partial).values
    E['cls'] = np.where(E.full, 'full', np.where(E.partial, 'partial', 'none'))
    p = f'{W}/vet_classes_dr4.csv'
    if os.path.exists(p):
        V = pd.read_csv(p)
        E = E.merge(V[['source_id', 'class', 'ls_verdict', 'unwise_verdict', 'deciding_source', 'deciding_verdict', 'w1mw3', 'e_w1mw3', 'simbad_main_id', 'simbad_otype']],
                    on='source_id', how='left')
    else:
        E['class'] = np.nan
    return E


def eps(tag):
    return pd.read_csv(f'{W}/eps_{tag}.csv') if exists(f'eps_{tag}.csv') else None


def own(tag):
    return jload(f'own_{tag}.json')


def gauss(tag):
    return pd.read_csv(f'{W}/gauss_table_{tag}.csv') if exists(f'gauss_table_{tag}.csv') else None


def limits(tag):
    return pd.read_csv(f'{W}/limits_{tag}.csv') if exists(f'limits_{tag}.csv') else None


def shuffle():
    j = jload('shuffle_dr4.json')
    if j is None:
        return None
    z = np.load(f'{W}/shuffle_draws_dr4.npz')
    return dict(j=j, draws=z['all'], draws_b10=z['highb'], real=int(z['real']), real_b10=int(z['real_highb']))
