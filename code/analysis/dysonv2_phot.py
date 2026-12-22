"""dysonv2 stage a: photospheric relations (G - W_b)_0 against (BP - RP)_0 from the stars without orbits (paper Method 'The visible star's photosphere').

Input  : out/sonnet/dysonv2/stars_noorbit.parquet (STARS_READY).  Method: dysonv2_lib.build_relations (A_G < 0.5, quality A and cc_flags 0 in the band, ext_flag 0, AllWISE match < 1",
         dwarf (giant cut of the Data section), RUWE < 1.4; median in bins of 0.05 mag of (BP - RP)_0 with >= 20 stars, scatter 1.4826 MAD; W4 = W3 relation + median W3 - W4
         of stars with quality A in both bands and |W3 - W4| < 0.4, scatter in quadrature with 0.05 mag).  Extinction: A_G = ag_gspphot, E(BP-RP) = ebpminrp_gspphot (stars
         without GSP-Phot values are not used for the relations).
Outputs: phot_relations.json, counts_phot.json (stars in the table, with AllWISE match, with A_G, used per band, bins, W3-W4 offset, scatter medians), phot_relations.txt
Usage  : python -I dysonv2_phot.py [stars_parquet] [out_json]"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, '/path/to/project/scripts')
import dysonv2_lib as L

WORK = os.environ.get('DYSONV2_WORK', L.OUT)
src = sys.argv[1] if len(sys.argv) > 1 else f'{WORK}/stars_noorbit.parquet'
dst = sys.argv[2] if len(sys.argv) > 2 else f'{WORK}/phot_relations.json'
st = pd.read_parquet(src)
rel = L.build_relations(st)
L.save_relations(rel, dst)
A, E, sA, have = L.intrinsic(st)
cnt = dict(source=src, n_stars=int(len(st)), n_wise=int((st.wise_sep < 1).sum()), n_ag=int(have.sum()), n_ag_missing=int((~have).sum()),
           n_ag_missing_wise=int((~have & (st.wise_sep < 1)).sum()), n_ag_lt05=int((have & (A < 0.5)).sum()))
for b in ('w1', 'w2', 'w3'):
    r = rel[b]; g = np.isfinite(r['med'])
    cnt[b] = dict(n_stars=int(r['nstar']), n_bins=int(g.sum()), bin_range=[float(r['cen'][g].min()), float(r['cen'][g].max())], median_scatter=float(np.median(r['sig'][g])),
                  scatter_min_max=[float(r['sig'][g].min()), float(r['sig'][g].max())])
cnt['w4'] = dict(offset_w3_minus_w4=rel['w4']['offset'], n_offset=rel['w4']['n_offset'], extra_sigma=rel['w4']['extra_sigma'])
cnt['cext'] = L.CEXT
json.dump(cnt, open(dst.replace('.json', '_counts.json'), 'w'), indent=1)
print(json.dumps(cnt, indent=1))
