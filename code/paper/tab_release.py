"""Per-system release table of the DR4 quality sample (out/sonnet/dysonv2/paper/quality_sample_limits.csv and .parquet).
Columns: source_id (Gaia DR4), M2 and M2_lo (median and 16th percentile companion mass, Msun), T_min (K), exc_new (True: a complete sphere is excluded at every allowed
temperature), f95_100 ... f95_1000 (upper limit on the fraction of L_MS(M2_lo) re-radiated at that temperature; empty where there is no usable AllWISE photometry),
f95_tmin (the same at T = T_min; empty if T_min > 1500 K or no photometry), plus kind (astro / sb1), allwise (AllWISE match closer than 1 arcsec), allowed_100 ...
allowed_1000 (T >= T_min).  below_photosphere (True: the measured flux lies so far below the
predicted photosphere that a sphere added to it would still be judged excluded at every allowed temperature).  Input: qs_dr4.parquet (prep.py), own_false_ids_dr4.npy."""
import sys, os
_H = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or '.') != _H] + [_H]   # numbers.py in this directory must not shadow the standard-library module 'numbers'
import sys, os
from common import *
import core

T5 = [100, 200, 300, 500, 1000]
Q = core.load_qs('dr4', ['source_id', 'kind', 'M2', 'M2_lo', 'T_min', 'exc_new', 'wise_sep', 'f95_tmin'] + [f'f95_{T}' for T in T5])
O = pd.DataFrame({'source_id': Q.source_id, 'kind': Q.kind, 'M2': Q.M2.astype('float32'), 'M2_lo': Q.M2_lo.astype('float32'), 'T_min': Q.T_min.astype('float32'),
                  'exc_new': Q.exc_new, 'allwise': Q.wise_sep < 1})
O['below_photosphere'] = np.isin(Q.source_id.values, np.load(f'{W}/own_false_ids_dr4.npy'))
for T in T5:
    f = Q[f'f95_{T}'].astype('float32'); O[f'f95_{T}'] = f.where(np.isfinite(f))
f = Q.f95_tmin.astype('float32'); O['f95_tmin'] = f.where(np.isfinite(f))
for T in T5:
    O[f'allowed_{T}'] = Q.T_min.values <= T
O.to_parquet(f'{OUT}/quality_sample_limits.parquet', index=False)
O.to_csv(f'{OUT}/quality_sample_limits.csv', index=False, float_format='%.6g')
print(len(O), O.exc_new.sum(), O.columns.tolist())
