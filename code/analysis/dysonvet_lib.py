"""dysonvet shared helpers: the 206 systems whose closures are withdrawn (dark/consistent_check.csv verdict
'W3 not point-like (extended / nebular)' (205) or 'natural mid-IR emitter ...' (1)) with their AllWISE data (dark/nss_wise.parquet,
duplicates of source_id removed: the duplicate rows are identical, they differ only in the NSS solution type).
Inputs: out/dark/consistent_check.csv, out/dark/nss_wise.parquet.   Output: targets_206.csv (via targets())."""
import numpy as np, pandas as pd

D = '/path/to/out/dark'
OUT = '/path/to/out/sonnet/dysonvet'
WCOLS = ['source_id', 'ra', 'dec', 'w1mpro', 'w1mpro_error', 'w3mpro', 'w3mpro_error']


def wise():
    W = pd.read_parquet(f'{D}/nss_wise.parquet', columns=WCOLS)
    return W.drop_duplicates('source_id')


def targets():
    C = pd.read_csv(f'{D}/consistent_check.csv')
    S = C[C.verdict.str.startswith('W3 not point-like') | C.verdict.str.startswith('natural mid-IR')]
    S = S.merge(wise(), on='source_id', how='left')
    assert len(S) == 206 and S.source_id.is_unique
    return S
