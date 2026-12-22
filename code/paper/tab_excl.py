"""Table 'excl' (paper/dyson/tab_excl.tex): number of quality-sample systems for which a sphere at T fits in the Roche lobe (T >= T_min, 'allowed') and number of these
in which a complete sphere is excluded (f95 < 0.8), by companion-mass bin (median M2) and T = 100, 200, 300, 500, 1000 K; last column: systems excluded at every
allowed temperature (T_min and grid T in [T_min, 1500 K]).  Input: out/sonnet/dysonpaper/qs_dr4.parquet.  Also writes tab_excl.csv."""
import sys, os
_H = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or '.') != _H] + [_H]   # numbers.py in this directory must not shadow the standard-library module 'numbers'
import sys, os
from common import *
import core

Q = core.load_qs('dr4', ['M2', 'T_min', 'exc_new'] + [f'f95_{T}' for T in TSHOW])
rows = []
for i in range(5):
    m = (Q.M2.values >= MBINS[i]) & (Q.M2.values < MBINS[i + 1])
    rows.append((MBIN_LAB[i], m))
rows.append(('all', np.ones(len(Q), bool)))
rec = []
for lab, m in rows:
    r = dict(bin=lab, N=int(m.sum()))
    for T in TSHOW:
        al = m & (Q.T_min.values <= T)
        r[f'allowed_{T}'] = int(al.sum()); r[f'excluded_{T}'] = int((al & (Q[f'f95_{T}'].values < EXCL)).sum())
    r['excluded_all_allowed'] = int((m & Q.exc_new.values).sum())
    rec.append(r)
D = pd.DataFrame(rec); D.to_csv(f'{OUT}/tab_excl.csv', index=False)
assert D.N.iloc[:5].sum() == D.N.iloc[5] == len(Q)
T_ = lambda n: thin(n)
L = [r'\begin{table*}', r'\centering',
     r'\caption{Systems in which a complete sphere is excluded ($f_\mathrm{max}<0.8$), by companion mass $M_2$ and sphere temperature $T$. For each $T$, \textit{allowed} is the number of systems whose Roche lobe can hold a sphere of that temperature ($T\geq T_\mathrm{min}$) and \textit{excl.} the number of these in which the sphere is excluded. The last column counts systems in which a sphere is excluded at every allowed temperature, including $T_\mathrm{min}$ itself.}',
     r'\label{tab:excl}', r'\setlength{\tabcolsep}{4.5pt}', r'\begin{tabular}{lr' + 'rr' * len(TSHOW) + 'r}', r'\hline',
     r'$M_2$ ($\mathrm{M}_\odot$) & $N$ & ' + ' & '.join(rf'\multicolumn{{2}}{{c}}{{{T}\,K}}' for T in TSHOW) + r' & every $T$ \\',
     r' & & ' + ' & '.join('allowed & excl.' for T in TSHOW) + r' & \\', r'\hline']
for _, r in D.iterrows():
    lab = 'all' if r['bin'] == 'all' else r['bin']
    if r['bin'] == 'all':
        L.append(r'\hline')
    L.append(f'{lab} & {T_(r.N)} & ' + ' & '.join(f'{T_(r[f"allowed_{T}"])} & {T_(r[f"excluded_{T}"])}' for T in TSHOW) + f' & {T_(r.excluded_all_allowed)} \\\\')
L += [r'\hline', r'\end{tabular}', r'\end{table*}']
open(f'{TEXDIR}/tab_excl.tex', 'w').write('\n'.join(L) + '\n'); print(D.to_string(index=False))
