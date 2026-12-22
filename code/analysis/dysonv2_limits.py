"""dysonv2 stage g (limits part): F95(T) = mu95(n(T)) / (eps(T) N_T) (paper Method 'Population limit').

Inputs : eps_<tag>.csv (dysonv2_inject.py: N_T, eps for all and |b| > 10 deg), E_<tag>.parquet (cons_T<T> flags), vet_classes_<tag>.csv (dysonv2_vetlist.py; optional).
n(T)   : systems consistent at T (full window, T >= T_min) that are not closed by the checks.  Two counts: 'open' = all classes whose name starts with 'open' or 'pending' (pending = vetting not yet
         done, counted as open = conservative); 'star' = class 'open: excess on the star' only (pending not counted).  Without the class file every consistent system is counted ('unvetted').
mu95   : one-sided 95 per cent Poisson upper limit, chi2.ppf(0.95, 2 (n + 1)) / 2 (Gehrels 1986).
Output : limits_<tag>.csv (T, sample all / highb, N_T, eps, n_cons, n_open, n_star, n_pending, F95_unvetted, F95_open, F95_star).   Usage: python -I dysonv2_limits.py <tag>"""
import os, sys, json
import numpy as np, pandas as pd
from scipy.stats import chi2
sys.path.insert(0, '/path/to/project/scripts')
import dysonv2_ana as A

WORK = A.WORK; tag = sys.argv[1]
eps = pd.read_csv(f'{WORK}/eps_{tag}.csv').set_index('T')
E = pd.read_parquet(f'{WORK}/E_{tag}.parquet')
vp = f'{WORK}/vet_classes_{tag}.csv'
cl = pd.read_csv(vp)[['source_id', 'class']] if os.path.exists(vp) else None
E = E.merge(cl, on='source_id', how='left') if cl is not None else E.assign(**{'class': 'unvetted'})
E['class'] = E['class'].fillna('none')
mu = lambda n: float(chi2.ppf(0.95, 2 * (n + 1)) / 2)
hib = np.abs(E.b.values) > 10
rows = []
for T in A.TLIST:
    c = E[f'cons_T{T}'].values
    opn = E['class'].str.startswith(('open', 'pending')).values | (E['class'] == 'unvetted').values
    star = (E['class'] == 'open: excess on the star').values
    pend = E['class'].str.startswith('pending').values
    for lab, m, NT, ep in (('all', np.ones(len(E), bool), eps.loc[T, 'N_T'], eps.loc[T, 'eps']), ('highb', hib, eps.loc[T, 'N_T_highb'], eps.loc[T, 'eps_highb'])):
        n_c = int((c & m).sum()); n_o = int((c & m & opn).sum()); n_s = int((c & m & star).sum()); n_p = int((c & m & pend).sum())
        f = lambda n: mu(n) / (ep * NT) if ep > 0 and NT > 0 else np.nan
        rows.append(dict(T=T, sample=lab, N_T=int(NT), eps=float(ep), n_cons=n_c, n_open=n_o, n_star=n_s, n_pending=n_p, F95_unvetted=f(n_c), F95_open=f(n_o), F95_star=f(n_s)))
D = pd.DataFrame(rows); D.to_csv(f'{WORK}/limits_{tag}.csv', index=False); print(D.to_string(index=False))
