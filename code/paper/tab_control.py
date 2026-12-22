"""Table 'control' (paper/dyson/tab_control.tex): binaries against the stars without orbits matched to them in the same sky tiles (scripts/dysonv2_control.py).
Inputs: out/sonnet/dysonv2/control_counts_dr4.csv, control_w12_dr4.csv."""
import sys, os
_H = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or '.') != _H] + [_H]
from common import *
import core

C = pd.read_csv(f'{W}/control_counts_dr4.csv').set_index(['subset', 'quantity'])
Z = pd.read_csv(f'{W}/control_w12_dr4.csv').set_index(['band', 'subset', 'sample'])
QU = [('clean', 'Excess above $5\\sigma$ in W3 or W4'), ('full', 'Candidates, complete sphere'), ('partial', 'Candidates, partial sphere')] + [(f'cons_T{T}', f'Candidates at {T}\\,K') for T in TLIST if T > 100]


def block(subsets, heads):
    n = len(subsets)
    L = [r' & ' + ' & '.join(rf'\multicolumn{{2}}{{c}}{{{h}}}' for h in heads) + r' \\', r' & ' + ' & '.join('binaries & controls' for _ in heads) + r' \\', r'\hline',
         'Systems compared & ' + ' & '.join(rf'\multicolumn{{2}}{{c}}{{{thin(C.loc[(s, "clean"), "N_binaries"])}}}' for s in subsets) + r' \\']
    for q, lab in QU:
        cells = []
        for s in subsets:
            r = C.loc[(s, q)]
            cells.append(rf'${int(r.binary)}\pm{r.binary_err:.0f}$'); cells.append(rf'${r.control_per_binary:.1f}\pm{r.control_err:.1f}$')
        L.append(f'{lab} & ' + ' & '.join(cells) + r' \\')
    for b in ('w1', 'w2'):
        for col, lab, fmt, sc in (('median_z', f'{b.upper()}: median $E/\\sigma$', '.2f', 1), ('frac_gt3', f'{b.upper()}: per cent with $E>3\\sigma$', '.2f', 100)):
            cells = []
            for s in subsets:
                for smp in ('binary', 'control'):
                    r = Z.loc[(b, s, smp)]
                    cells.append(f'${sc * r[col]:{fmt}}$'.replace('$-0.00$', '$0.00$'))
            L.append(f'{lab} & ' + ' & '.join(cells) + r' \\')
        if b == 'w1':
            pass
    return L


L = [r'\begin{table*}', r'\centering',
     r'\caption{Binaries and control stars. Each binary with an AllWISE match in the sky tiles is compared with \NctlPer{} stars without an orbit from the same tile; the control numbers are divided by \NctlPer{} (numbers per binary). Errors are Poisson errors. The rows for single temperatures count the candidates with a successful fit at that temperature. The last rows give the excess $E$ in W1 and W2 in units of its error $\sigma$, for the systems with a detection in the band.}',
     r'\label{tab:control}', r'\begin{tabular}{lcccccc}', r'\hline']
L += block(['all', 'b10', 'b20'], ['all', r'$|b|>10^\circ$', r'$|b|>20^\circ$'])
L += [r'\hline', r'\end{tabular}', r'\end{table*}']
open(f'{TEXDIR}/tab_control.tex', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
