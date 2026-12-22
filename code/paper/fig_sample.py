"""Figure 'sample' (paper/dyson/figs/fig_sample.pdf): (a) distribution of the companion mass M2 of the quality sample, astrometric versus
single-lined spectroscopic orbits; (b) distribution of the Roche-lobe minimum sphere temperature T_min, with 70 K (lower end of the fitted range) and
1500 K (upper end of the allowed temperatures) marked.  Both panels are normalised to unit area per logarithmic bin so that the two orbit types can be compared.
Input: out/sonnet/dysonpaper/qs_dr4.parquet (prep.py).  Also writes out/sonnet/dysonpaper/fig_sample_numbers.txt (the plotted counts)."""
import sys, os
_H = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or '.') != _H] + [_H]   # numbers.py in this directory must not shadow the standard-library module 'numbers'
import sys, os
from common import *
import core
plt = mpl_style()

Q = core.load_qs('dr4', ['kind', 'M2', 'T_min'])
ast = (Q.kind == 'astro').values
grp = [('astrometric', ast, OI['blue'], '-'), ('spectroscopic (SB1)', ~ast, OI['vermillion'], '--')]
fig, axs = plt.subplots(1, 2, figsize=(COL2, 2.55))
log = []
# (a) M2
ax = axs[0]
be = np.geomspace(0.08, 3.0, 36)
for lab, m, c, ls in grp:
    h, _ = np.histogram(Q.M2.values[m], be)
    dens = h / m.sum() / np.diff(np.log10(be))
    ax.stairs(dens, be, color=c, ls=ls, lw=1.1, label=lab + ', $N=' + f'{int(m.sum()):,}'.replace(',', '{,}') + '$')
    log.append(f'(a) {lab}: N {int(m.sum())}, median M2 {np.median(Q.M2.values[m]):.3f}')
ax.set_xscale('log'); ax.set_xlabel(r'companion mass $M_2$ ($\mathrm{M}_\odot$)'); ax.set_ylabel(r'fraction per dex')
ax.set_xlim(0.08, 3.0); ax.set_xticks([0.1, 0.2, 0.5, 1, 2]); ax.set_xticklabels(['0.1', '0.2', '0.5', '1', '2'])
ax.set_ylim(0, 1.35 * ax.get_ylim()[1]); ax.legend(loc='upper right'); ax.text(0.03, 0.94, '(a)', transform=ax.transAxes, va='top', ha='left')
# (b) T_min
ax = axs[1]
be = np.geomspace(20, 6000, 60)
for lab, m, c, ls in grp:
    t = Q.T_min.values[m]
    h, _ = np.histogram(t[np.isfinite(t)], be)
    ax.stairs(h / m.sum() / np.diff(np.log10(be)), be, color=c, ls=ls, lw=1.1, label=lab)
    log.append(f'(b) {lab}: T_min < 70 K {int((t < 70).sum())}, > 1500 K {int((t > 1500).sum())}, > 6000 K {int((t > 6000).sum())}')
for x, txt in ((70, '70 K'), (1500, '1500 K')):
    ax.axvline(x, color='0.35', lw=0.7, ls=(0, (1, 1.5)))
    ax.text(x * 1.06, 0.95, txt, transform=ax.get_xaxis_transform(), rotation=90, va='top', ha='left', fontsize=7, color='0.25')
n70, n1500 = int((Q.T_min < 70).sum()), int((Q.T_min > 1500).sum())
ax.text(0.03, 0.94, '(b)', transform=ax.transAxes, va='top', ha='left')
ax.set_xscale('log'); ax.set_xlabel(r'minimum sphere temperature $T_\mathrm{min}$ (K)'); ax.set_ylabel(r'fraction per dex')
ax.set_xlim(20, 6000); ax.set_ylim(0, 1.45 * ax.get_ylim()[1]); ax.legend(loc='upper left', bbox_to_anchor=(0.29, 1.0))
log.append(f'quality sample {len(Q)}; T_min < 70 K: {n70}; T_min > 1500 K: {n1500}')
fig.tight_layout(pad=0.4, w_pad=1.2)
save_fig(fig, 'fig_sample')
open(f'{OUT}/fig_sample_numbers.txt', 'w').write('\n'.join(log) + '\n'); print('\n'.join(log))
