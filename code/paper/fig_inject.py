"""Figure 'inject' (paper/dyson/figs/fig_inject.pdf).
(a) Selection efficiency eps(T): fraction of the single-temperature spheres (f = 1) injected once into every quality-sample system whose Roche lobe allows T (T >= T_min; systems without an AllWISE
    match count as not recovered) that pass the selection (clean W3 / W4 excess above 5 sigma and consistent with a complete sphere at T); DR4 for all systems and for |b| > 10 deg, DR3 for all.
(b) Own-residual injection: the flux of a complete sphere at T is added to the measured excess of every system whose Roche lobe allows T (its own residual); the sphere is wrongly judged excluded
    when f_max(T) < 0.8.  Fraction of such false exclusions against T on the analysis grid (DR4 and DR3); dotted horizontal lines: the trials at T = T_min.  Grid points with fewer than 1000 allowed systems are not drawn.
Inputs: out/sonnet/dysonv2/eps_<tag>.csv, own_<tag>.json (scripts/dysonv2_inject.py).  Writes fig_inject_numbers.csv."""
import sys, os
_H = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or '.') != _H] + [_H]
from common import *
import core
plt = mpl_style()

fig, axs = plt.subplots(1, 2, figsize=(COL2, 2.7))
rows = []
ax = axs[0]
e4, e3 = core.eps('dr4'), core.eps('dr3')
if e4 is not None:
    ax.plot(e4['T'], e4.eps, color=OI['blue'], ls='-', marker='o', ms=3.5, label='DR4, all')
    ax.plot(e4['T'], e4.eps_highb, color=OI['vermillion'], ls=':', marker='s', ms=3.5, label=r'DR4, $|b|>10^\circ$')
    rows += [dict(panel='a', series='DR4 all', T=r['T'], value=r.eps, n=r.N_T) for _, r in e4.iterrows()] + [dict(panel='a', series='DR4 |b|>10', T=r['T'], value=r.eps_highb, n=r.N_T_highb) for _, r in e4.iterrows()]
if e3 is not None:
    ax.plot(e3['T'], e3.eps, color='0.3', ls=(0, (6, 2)), marker='x', ms=4, label='DR3, all')
    rows += [dict(panel='a', series='DR3 all', T=r['T'], value=r.eps, n=r.N_T) for _, r in e3.iterrows()]
ax.set_xscale('log'); ax.set_xlim(80, 1250); ax.set_ylim(0, 1.0)
ax.set_xticks([100, 200, 300, 500, 1000]); ax.set_xticklabels(['100', '200', '300', '500', '1000'])
ax.set_xlabel('injected sphere temperature $T$ (K)'); ax.set_ylabel(r'detection efficiency $\epsilon(T)$')
ax.legend(loc='upper right', fontsize=6.5, labelspacing=0.25); ax.text(0.03, 0.96, '(a)', transform=ax.transAxes, va='top', ha='left')
ax = axs[1]
for tag, lab, c, ls, mk in (('dr4', 'DR4', OI['blue'], '-', 'o'), ('dr3', 'DR3', OI['vermillion'], '--', 's')):
    o = core.own(tag)
    if o is None:
        continue
    d = pd.DataFrame(o['per_T']); d['frac'] = d.false / d.trials
    gr = d[(d['T'] != 'tmin') & (d.trials >= 1000)].copy(); gr['T'] = gr['T'].astype(float)
    ax.plot(gr['T'], 100 * gr.frac, color=c, ls=ls, marker=mk, ms=2.8, markevery=2, label=f'{lab}, grid temperatures')
    tm = d[d['T'] == 'tmin'].iloc[0]
    ax.axhline(100 * tm.frac, color=c, ls=(0, (1, 1.5)), lw=1.0, label=rf'{lab}, $T=T_\mathrm{{min}}$')
    rows += [dict(panel='b', series=f'{lab} grid', T=r['T'], value=r.frac, n=r.trials) for _, r in gr.iterrows()] + [dict(panel='b', series=f'{lab} T_min', T=0, value=tm.frac, n=tm.trials)]
ax.set_xscale('log'); ax.set_xlim(50, 1500)
ax.set_xticks([50, 100, 200, 500, 1000]); ax.set_xticklabels(['50', '100', '200', '500', '1000'])
ax.set_xlabel('injected sphere temperature $T$ (K)'); ax.set_ylabel('wrongly excluded (per cent)')
ax.legend(loc='upper center', ncol=2, fontsize=6.5, labelspacing=0.25, columnspacing=1.0, handlelength=2.2); ax.text(0.03, 0.96, '(b)', transform=ax.transAxes, va='top', ha='left')
ymax = ax.get_ylim()[1]; ax.set_ylim(0, 1.3 * ymax)
fig.tight_layout(pad=0.4, w_pad=1.2)
save_fig(fig, 'fig_inject')
pd.DataFrame(rows).to_csv(f'{OUT}/fig_inject_numbers.csv', index=False); print('written fig_inject.pdf')
