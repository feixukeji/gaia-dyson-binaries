"""Table 'classIII' (paper/dyson/tab_classIII.tex): every system whose companion lies above the class III limit (too massive for any luminous companion on this orbit, including a
pair of stars) and whose excess is consistent with a complete or partial sphere, with its vetting class and diagnostics (scripts/dysonv2_diag.py).
Input: out/sonnet/dysonv2/class3_consistent_dr4.csv (the full set of columns)."""
import sys, os
_H = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or '.') != _H] + [_H]
from common import *
import core

K = pd.read_csv(f'{W}/class3_consistent_dr4.csv').sort_values('ra').reset_index(drop=True)
CL = {'closed (neighbours, calibrated)': 'neighbours', 'open: excess on the star': 'on the star', 'open: undeterminable': 'undetermined', 'open: neighbours, not calibrated': 'neighbours?'}


def v(x, fmt):
    return '--' if not np.isfinite(x) else f'{x:{fmt}}'


def flags(r):
    f = []
    if r.nb > 1 or r.na == 1:
        f.append('fitted with neighbour')
    if r.halpha_emission:
        f.append(r'H$\alpha$')
    if r.variable:
        f.append('variable')
    if r.spicy:
        f.append('SPICY')
    if r.marton_yso:
        f.append('young-star cand.')
    return ', '.join(f) if f else '--'


L = [r'\begin{table*}', r'\centering', r'\small',
     r'\caption{All candidates whose companion must be dark according to the orbit (class III). $P$ is the orbital period, $M_1$ and $M_{2,\mathrm{lo}}$ the masses, $T_\mathrm{min}$ the minimum temperature, $z_\mathrm{W3}$ the W3 excess in units of its error, $T_\mathrm{best}$ and $L_\mathrm{fit}/L_\mathrm{MS}$ the temperature and the luminosity of the best-fitting sphere, relative to a main-sequence star of mass $M_2$. The notes mark sources that AllWISE fitted together with a neighbour, H$\alpha$ emission, variable stars in Gaia, and candidate young stars.}',
     r'\label{tab:classIII}', r'\begin{tabular}{rrrrrrrrrll}', r'\hline',
     r'Gaia DR4 \texttt{source\_id} & $P$ (d) & $M_1$ & $M_{2,\mathrm{lo}}$ & $T_\mathrm{min}$ (K) & $G$ & $z_\mathrm{W3}$ & $T_\mathrm{best}$ (K) & $L_\mathrm{fit}/L_\mathrm{MS}$ & excess & notes \\', r'\hline']
for _, r in K.iterrows():
    L.append(f'{int(r.source_id)} & {r.period:.0f} & {r.M1:.2f} & {r.M2_lo:.2f} & {r.tmin:.0f} & {r.gmag:.2f} & {v(r.z_w3, ".1f")} & {v(r.T_best, ".0f")} & {v(r.ratio_best, ".2f")} & {CL.get(r["class"], r["class"])} & {flags(r)} \\\\')
L += [r'\hline', r'\end{tabular}', r'\end{table*}']
open(f'{TEXDIR}/tab_classIII.tex', 'w').write('\n'.join(L) + '\n'); print(len(K), 'rows'); print(K[['source_id', 'period', 'M1', 'M2_lo', 'tmin', 'class']].to_string(index=False))
