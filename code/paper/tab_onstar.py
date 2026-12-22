"""Table 'onstar' (paper/dyson/tab_onstar.tex) and the machine-readable list out/sonnet/dysonv2/paper/onstar_dr4.csv.
The list: the DR4 systems of the vetting class 'open: excess on the star' (scripts/dysonv2_vetlist.py, plus the new vetting): clean W3/W4 excess above 5 sigma consistent with a complete or partial
sphere at an allowed temperature, W3 excess attributed to the star by deblended photometry.  If no system is classified yet (vetting pending) the consistent systems of class 'full' with the most
significant W3 excess are listed and the table caption says so in the log file.  The LaTeX table: the first ten, sorted by right ascension.  Inputs: E_dr4.parquet, vet_classes_dr4.csv."""
import sys, os
_H = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or '.') != _H] + [_H]
from common import *
import core

E = core.load_E()
C = E[E.cand].copy()
star = (C['class'] == 'open: excess on the star') if 'class' in C else pd.Series(False, index=C.index)
pending = not star.any()
M = C[star] if not pending else C.sort_values('z_w3', ascending=False).head(200)
O = pd.DataFrame({
    'source_id': M.source_id.values, 'dr3_source_id': M.dr3_source_id.values if 'dr3_source_id' in M else np.nan, 'ra_deg': M.ra.values, 'dec_deg': M.dec.values, 'l_deg': M.l.values, 'b_deg': M.b.values,
    'G_mag': M.gmag.values, 'bp_rp': M.bp_rp.values, 'nss_solution_type': M.nss_solution_type.values, 'M1_Msun': M.M1.values, 'M2_Msun': M.M2.values, 'M2_lo_Msun': M.M2_lo.values,
    'period_d': M.period.values, 'T_min_K': M.tmin.values, 'T_best_K': M.T_best.values, 'Lfit_over_LMS': M.ratio_best.values, 'chi2_best': M.chi2_best.values, 'fit_class': M.cls.values,
    'z_w3': M.z_w3.values, 'z_w4': M.z_w4.values, 'vetting_class': M['class'].values if 'class' in M else '',
    'deblend_source': M.deciding_source.values if 'deciding_source' in M else '', 'deblend_verdict': M.deciding_verdict.values if 'deciding_verdict' in M else '',
    'ls_verdict': M.ls_verdict.values if 'ls_verdict' in M else '', 'unwise_verdict': M.unwise_verdict.values if 'unwise_verdict' in M else '',
    'w1mw3_star': M.w1mw3.values if 'w1mw3' in M else np.nan, 'e_w1mw3_star': M.e_w1mw3.values if 'e_w1mw3' in M else np.nan,
    'simbad_main_id': M.simbad_main_id.values if 'simbad_main_id' in M else '', 'simbad_otype': M.simbad_otype.values if 'simbad_otype' in M else ''}).sort_values('ra_deg').reset_index(drop=True)
O.to_csv(f'{OUT}/onstar_dr4.csv', index=False, float_format='%.7g')
T10 = O.head(10)
L = [r'\begin{table*}', r'\centering',
     r'\caption{The first ten of the \NonStar{} candidates with the excess on the star, sorted by right ascension. $M_2$ is the companion mass, $P$ the orbital period, $T_\mathrm{min}$ the minimum temperature, and $T_\mathrm{best}$ and $L_\mathrm{fit}/L_\mathrm{MS}$ are the temperature and the relative luminosity of the best-fitting sphere. The last column gives the photometry used to locate the excess: the Legacy Surveys (LS) or our fit to the unWISE images. The full list is available online.}',
     r'\label{tab:onstar}', r'\begin{tabular}{rrrrrrrrrl}', r'\hline',
     r'Gaia DR4 \texttt{source\_id} & RA (deg) & Dec (deg) & $G$ & $M_2$ ($\mathrm{M}_\odot$) & $P$ (d) & $T_\mathrm{min}$ (K) & $T_\mathrm{best}$ (K) & $L_\mathrm{fit}/L_\mathrm{MS}$ & photometry \\', r'\hline']
for _, r in T10.iterrows():
    L.append(f'{int(r.source_id)} & {r.ra_deg:.4f} & ${r.dec_deg:+.4f}$ & {r.G_mag:.2f} & {r.M2_Msun:.2f} & {r.period_d:.0f} & {r.T_min_K:.0f} & {r.T_best_K:.0f} & {r.Lfit_over_LMS:.2f} & {r.deblend_source} \\\\')
L += [r'\hline', r'\end{tabular}', r'\end{table*}']
open(f'{TEXDIR}/tab_onstar.tex', 'w').write('\n'.join(L) + '\n')
open(f'{OUT}/tab_onstar_note.txt', 'w').write(('VETTING PENDING: the table lists the consistent systems with the most significant W3 excess, not vetted on-star systems.\n' if pending else 'vetted on-star systems\n') + f'{len(O)} rows\n')
print(len(O), 'rows;', 'vetting pending' if pending else 'vetted'); print(T10[['source_id', 'ra_deg', 'dec_deg', 'G_mag', 'M2_Msun', 'period_d', 'T_min_K', 'T_best_K', 'Lfit_over_LMS', 'deblend_source']].to_string(index=False))
