"""Figure 'limits' (paper/dyson/figs/fig_limits.pdf): 95 per cent upper limit F95(T) on the fraction of companions enclosed by a complete sphere of temperature T.
F95 = mu95(n) / (eps N_T) with the exact one-sided Poisson limit mu95 (Gehrels 1986), n the number of systems consistent at T (T >= T_min, chi2 < 16, 1/3 < L_fit/L_MS < 3) that are not closed
by the checks, eps the selection efficiency and N_T the number of systems whose Roche lobe allows T.  Points are not connected (the temperatures are separate tests that share the same systems); points of different series at the same temperature are shifted horizontally by 3.5 per cent per series so that they do not overlap.
Shown: DR4 counting every open system as a possible sphere (all systems and |b| > 10 deg), DR4 counting only the systems with the excess on the star, and DR3 (every consistent system counted
when the DR3 systems have not been vetted).  Input: out/sonnet/dysonv2/limits_dr4.csv, limits_dr3.csv (scripts/dysonv2_limits.py).  Writes fig_limits_numbers.csv."""
import sys, os
_H = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or '.') != _H] + [_H]
from common import *
import core
plt = mpl_style()

L4, L3 = core.limits('dr4'), core.limits('dr3')
fig, ax = plt.subplots(figsize=(COL1, 2.9))
a, h = L4[L4['sample'] == 'all'], L4[L4['sample'] == 'highb']
dx = 1.035
ax.plot(a['T'] / dx, a.F95_open, color=OI['blue'], ls='none', marker='o', ms=4, label='DR4, all except from neighbours')
ax.plot(a['T'], a.F95_star, color=OI['vermillion'], ls='none', marker='s', ms=4, label='DR4, excess on the star only')
ax.plot(h['T'] * dx, h.F95_open, color=OI['green'], ls='none', marker='^', ms=4.5, mfc='white', label=r'DR4, all except from neighbours, $|b|>10^\circ$')
if L3 is not None:
    d3 = L3[L3['sample'] == 'all']
    ax.plot(d3['T'] * dx ** 2, d3.F95_unvetted, color='0.3', ls='none', marker='x', ms=4.5, label='DR3, all candidates')
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlim(80, 1300); ax.set_xticks([100, 200, 300, 500, 1000]); ax.set_xticklabels(['100', '200', '300', '500', '1000'])
ax.set_xlabel('sphere temperature $T$ (K)'); ax.set_ylabel(r'upper limit $F_{95}(T)$ on the enclosed fraction')
ax.legend(loc='upper right', fontsize=6.3, labelspacing=0.3)
save_fig(fig, 'fig_limits')
pd.concat([L4.assign(dataset='DR4')] + ([L3.assign(dataset='DR3')] if L3 is not None else [])).to_csv(f'{OUT}/fig_limits_numbers.csv', index=False)
print(L4.to_string(index=False))
