"""Figure 'shuffle' (paper/dyson/figs/fig_shuffle.pdf): distribution of the number of systems consistent with a complete sphere (clean excess above 5 sigma, chi2 < 16 and 1/3 < L_fit/L_MS < 3 at an allowed
temperature of at least 70 K) after shuffling the companion masses among the excess systems within cells of primary mass and distance (T_min recomputed for the shuffled companion), with the count in
the real sample marked.  Input: out/sonnet/dysonv2/shuffle_dr4.json, shuffle_draws_dr4.npz (scripts/dysonv2_shuffle.py)."""
import sys, os
_H = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or '.') != _H] + [_H]
from common import *
import core
plt = mpl_style()

z = core.shuffle()
dr, real = z['draws'], z['real']
fig, ax = plt.subplots(figsize=(COL1, 2.5))
w = max(1, int(round((dr.max() - dr.min()) / 25)))
lo, hi = int(min(dr.min(), real)) - 5, int(max(dr.max(), real)) + 6
be = np.arange(lo, hi + 1, w) - 0.5
cnt, _, _ = ax.hist(dr, bins=be, histtype='step', color=OI['blue'], lw=1.1, ls='-', label=f'random masses ({len(dr)} trials)')
ax.axvline(real, color=OI['vermillion'], ls='--', lw=1.3, ymax=0.68, label=f'real masses ({real})')
ax.axvline(dr.mean(), color=OI['blue'], ls=':', lw=1.0, ymax=0.68, label=f'mean {dr.mean():.1f}, s.d. {dr.std():.1f}')
ax.set_ylim(0, 1.75 * cnt.max()); ax.set_xlim(min(dr.mean() - 5 * dr.std(), real - 3 * dr.std()), max(dr.mean() + 5 * dr.std(), real + 3 * dr.std()))
ax.set_xlabel('systems consistent with a complete sphere'); ax.set_ylabel('number of trials')
ax.legend(loc='upper left', fontsize=6.5, labelspacing=0.3)
ax.text(0.97, 0.95, rf'$p={float((dr >= real).mean()):.2f}$', transform=ax.transAxes, ha='right', va='top')
save_fig(fig, 'fig_shuffle')
print(f'shuffle: real {real}, mean {dr.mean():.2f}, sd {dr.std():.2f}, p {(dr >= real).mean():.4f}; draws min {dr.min()} max {dr.max()}')
