"""Figure 'excl_T' (paper/dyson/figs/fig_excl_T.pdf): fraction of the Roche-allowed systems in which a complete sphere at temperature T is excluded
(f95(T) < 0.8), as a function of T, for five bins of the companion mass M2 (median, Gaia DR4) and for all masses of the DR3 quality sample (dashed grey).
Roche-allowed at T: T >= T_min.  The denominator is every Roche-allowed system, including those without a usable AllWISE match, so the curves
saturate at the AllWISE-matched fraction.  Points with fewer than 100 allowed systems in a bin are not drawn.
Inputs: out/sonnet/dysonpaper/qs_dr4.parquet, qs_dr3.parquet (prep.py).  Also writes fig_excl_T_numbers.csv (the plotted values)."""
import sys, os
_H = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or '.') != _H] + [_H]   # numbers.py in this directory must not shadow the standard-library module 'numbers'
import sys, os
from common import *
import core
plt = mpl_style()

cols = ['M2', 'T_min'] + [f'f95_{T}' for T in TF]
Q4 = core.load_qs('dr4', cols); Q3 = core.load_qs('dr3', cols)
NMIN = 100
rows = []


def curve(Q, sel):
    x, y, n = [], [], []
    for T in TF:
        al = sel & (Q.T_min.values <= T)
        k = int(al.sum())
        f = Q[f'f95_{T}'].values
        ne = int((al & (f < EXCL)).sum())
        x.append(T); n.append(k); y.append(ne / k if k >= NMIN else np.nan)
        rows.append(dict(T=T, n_allowed=k, n_excluded=ne))
    return np.array(x), np.array(y), np.array(n)


fig, ax = plt.subplots(figsize=(COL1, 2.9))
lab_bins = ['0.08\u20130.2', '0.2\u20130.4', '0.4\u20130.7', '0.7\u20131.0', '1.0\u20133.0']
cols_ = [OI['blue'], OI['vermillion'], OI['green'], OI['orange'], OI['purple']]
for i in range(5):
    sel = (Q4.M2.values >= MBINS[i]) & (Q4.M2.values < MBINS[i + 1])
    x, y, n = curve(Q4, sel)
    for r_ in rows[-len(TF):]:
        r_['sample'] = f'DR4 M2 {MBIN_LAB[i]}'
    ax.plot(x, y, color=cols_[i], ls=LSTY[i], marker=MARK[i], markevery=4, ms=3, lw=1.0, label=lab_bins[i])
x, y, n = curve(Q3, np.ones(len(Q3), bool))
for r_ in rows[-len(TF):]:
    r_['sample'] = 'DR3 all'
ax.plot(x, y, color='0.35', ls=(0, (6, 2)), lw=1.1, label='DR3, all masses')
ax.set_xscale('log'); ax.set_xlim(50, 1500); ax.set_ylim(0, 1.38); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_xlabel('sphere temperature $T$ (K)'); ax.set_ylabel(r'fraction of systems excluded')
ax.set_xticks([50, 100, 200, 500, 1000]); ax.set_xticklabels(['50', '100', '200', '500', '1000'])
leg = ax.legend(loc='upper center', ncol=2, title=r'DR4: $M_2$ bin (M$_\odot$)', title_fontsize=7, labelspacing=0.25, columnspacing=1.0, handlelength=2.2)
save_fig(fig, 'fig_excl_T')
pd.DataFrame(rows)[['sample', 'T', 'n_allowed', 'n_excluded']].to_csv(f'{OUT}/fig_excl_T_numbers.csv', index=False)
print('written fig_excl_T.pdf')
