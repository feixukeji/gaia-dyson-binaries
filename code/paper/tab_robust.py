"""Table 'robust' (paper/dyson/tab_robust.tex): the analysis repeated with one assumption changed at a time (scripts/dysonv2_robust.py).
F95 of a variant counts every consistent system as a possible sphere (no deblending) with the variant's own injection efficiency.
Inputs: out/sonnet/dysonv2/robust_dr4_<variant>.json.  Also writes tab_robust.csv."""
import sys, os
_H = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or '.') != _H] + [_H]
from common import *
import core

VAR = [('baseline', 'Standard analysis'), ('lms07', r'$L_\mathrm{MS}\times0.7$'), ('lms05', r'$L_\mathrm{MS}\times0.5$'), ('mann', r'Mann et al.\ (2019) $L_\mathrm{MS}$ below $0.7\,\mathrm{M}_\odot$'),
       ('kappa3', r'$3\sigma_b$ instead of $2\sigma_b$ in $f_\mathrm{max}$'), ('thr05', r'Excluded if $f_\mathrm{max}<0.5$'), ('thr10', r'Excluded if $f_\mathrm{max}<1$'), ('ul_half', r'Bands with upper limits: $\sigma_b=$ limit/2'),
       ('v1phot', r'Photospheric colours of the binaries, no extinction'), ('tmin_med', r'$T_\mathrm{min}$ from the median $M_2$'), ('clean3', r'Excess above $3\sigma$ in W3 or W4'),
       ('clean7', r'Excess above $7\sigma$ in W3 or W4'), ('merr05', r'Model error 5 per cent'), ('merr30', r'Model error 30 per cent'), ('chi2_78', r'Fit accepted if $\chi^2<7.8$')]
rec = []
for v, lab in VAR:
    r = core.jload(f'robust_dr4_{v}.json')
    rec.append(dict(variant=v, label=lab, n_exc=r['n_exc'], clean=r['NcleanExc'], full=r['NconsFull'], partial=r['NconsPartial'], F300=r['T300_all']['F95'], F300_b10=r['T300_highb']['F95'],
                    F1000=r['T1000_all']['F95'], F1000_b10=r['T1000_highb']['F95']))
D = pd.DataFrame(rec); D.to_csv(f'{OUT}/tab_robust.csv', index=False)
m = lambda x: f'${sig2(x)}$'
L = [r'\begin{table*}', r'\centering',
     r'\caption{The analysis with one assumption changed at a time. \textit{Excluded}: systems in which a complete sphere is excluded at every allowed temperature. \textit{Excess}: systems with an excess above $5\sigma$ in W3 or W4 (or as stated); \textit{complete} and \textit{partial}: candidates for a complete or partial sphere. $F_{95}$ is the upper limit on the enclosed fraction at 300 and 1000\,K, for all systems and for $|b|>10^\circ$. Here all candidates count as possible spheres, including those with the excess from neighbours, so the values of the first row are slightly higher than those of Section~\ref{sec:limres}.}',
     r'\label{tab:robust}', r'\begin{tabular}{lrrrrrrrr}', r'\hline',
     r'Variant & Excluded & Excess & Complete & Partial & \multicolumn{2}{c}{$F_{95}$(300\,K)} & \multicolumn{2}{c}{$F_{95}$(1000\,K)} \\',
     r' & & & & & all & $|b|>10^\circ$ & all & $|b|>10^\circ$ \\', r'\hline']
for _, r in D.iterrows():
    L.append(f'{r.label} & {thin(r.n_exc)} & {thin(r.clean)} & {thin(r.full)} & {thin(r.partial)} & {m(r.F300)} & {m(r.F300_b10)} & {m(r.F1000)} & {m(r.F1000_b10)} \\\\')
L += [r'\hline', r'\end{tabular}', r'\end{table*}']
open(f'{TEXDIR}/tab_robust.tex', 'w').write('\n'.join(L) + '\n'); print(D.drop(columns='label').to_string(index=False))
