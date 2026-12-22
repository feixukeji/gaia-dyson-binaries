"""Figure 'sed' (paper/dyson/figs/fig_sed.pdf): two example spectral energy distributions in the four WISE bands.
(a) A system in which a complete sphere is excluded at every allowed temperature: among the DR4 quality-sample systems with 0.45 <= M2 < 0.55 Msun that are excluded at every allowed T, the one whose
    f_max at 300 K is closest to the median f_max(300 K) of that group.  Shown: AllWISE flux densities, the predicted photosphere, and photosphere plus a complete sphere (L = L_MS(M2_lo)) at 300 K and at T_min.
(b) The consistent system (class 'full') with the most significant W3 excess whose excess is on the star (vetting class 'open: excess on the star'; while the vetting is pending: among the vetted
    on-star systems, or, if there are none, among all consistent systems, and the panel says so).  Shown: AllWISE flux densities, photosphere, and photosphere plus the best-fit blackbody shell.
Photospheres and band factors are those of the analysis (dysonv2_lib.make_S, K_b(T)).  Upper limits (AllWISE quality U) are drawn as triangles.
Inputs: qs_dr4.parquet and E_dr4.parquet, phot_relations.json of out/sonnet/dysonv2, the reduced table paper/qs_dr4.parquet.  Writes fig_sed_numbers.txt."""
import sys, os
_H = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or '.') != _H] + [_H]
from common import *
import core
import pyarrow.parquet as pq
import dysonv2_lib as L
plt = mpl_style()
PC = 3.0857e16
LAM = np.array([L.LISO[b] for b in BANDS])
log = []
REL = L.load_relations(f'{W}/phot_relations.json')


def system(source_id):
    df = pq.read_table(f'{W}/qs_dr4.parquet', filters=[('source_id', '=', int(source_id))]).to_pandas()
    S = L.make_S(df, rel=REL)
    return S, df.iloc[0]


# ---- (a)
Q = core.load_qs('dr4', ['source_id', 'M2', 'exc_new', 'f95_300', 'T_min', 'f95_tmin'])
sel = (Q.M2 >= 0.45) & (Q.M2 < 0.55) & Q.exc_new & np.isfinite(Q.f95_300)
G = Q[sel]
med = float(np.median(G.f95_300))
ia = G.index[np.argmin(np.abs(G.f95_300.values - med))]
sa = Q.loc[ia]
log.append(f'(a) group: {int(sel.sum()):,} systems with 0.45 <= M2 < 0.55 excluded at every allowed T; median f_max(300 K) = {med:.4g}; chosen source_id {int(sa.source_id)}, f_max(300 K) {sa.f95_300:.4g}, M2 {sa.M2:.3f}, T_min {sa.T_min:.1f} K')
Sa, ra = system(sa.source_id)
# ---- (b)
E = core.load_E()
C = E[E.cand & (E.cls == 'full')]
tag_b = 'excess on the star'
if 'class' in C and (C['class'] == 'open: excess on the star').any():
    C = C[C['class'] == 'open: excess on the star']
else:
    tag_b = 'consistent with a complete sphere (vetting pending)'
ib = C.z_w3.astype(float).idxmax()
Xb = C.loc[ib]
log.append(f'(b) group: {len(C)} systems of class full ({tag_b}); largest z_w3 = {Xb.z_w3:.2f}, source_id {int(Xb.source_id)}; T_best {Xb.T_best:.0f} K, L_fit/L_MS {Xb.ratio_best:.3f}, chi2 at T_best {Xb.chi2_best:.2f}')
Sb, rb = system(Xb.source_id)


def photo(S):
    F = np.array([S[f'F_{b}'][0] for b in BANDS], float); sF = np.array([S[f'sF_{b}'][0] for b in BANDS], float)
    Fp = np.array([S[f'Fph_{b}'][0] for b in BANDS], float); sp = np.array([S[f'sph_{b}'][0] for b in BANDS], float)
    up = np.array([bool(S[f'up_{b}'][0]) for b in BANDS])
    return F * 1e3, sF * 1e3, Fp * 1e3, sp * 1e3, up


def shell_flux(T, Lum, plx):
    """band flux densities (mJy) of a blackbody shell radiating Lum (Lsun) at temperature T for parallax plx (mas), WISE convention"""
    Fbol = Lum * LS_ / (4 * np.pi * ((1000 / plx) * PC) ** 2)
    return np.array([L.kvec(b, [T])[0] for b in BANDS]) * Fbol * 1e3


def panel(ax, S, models, letter, title):
    F, sF, Fp, sp, up = photo(S)
    det = ~up & np.isfinite(F)
    ax.errorbar(LAM[det], F[det], yerr=np.where(np.isfinite(sF[det]), sF[det], 0), fmt='o', color='k', ms=3.5, lw=0.8, capsize=1.5, label='AllWISE', zorder=5)
    if up.any():
        ax.plot(LAM[up], F[up], 'v', color='k', mfc='white', ms=4.5, label='AllWISE upper limit', zorder=5)
    ax.errorbar(LAM, Fp, yerr=sp, fmt='s', color='0.45', mfc='white', ms=4, lw=0.8, capsize=1.5, label='photosphere', zorder=4)
    for lab, y, c, ls, mk in models:
        ax.plot(LAM, y, color=c, ls=ls, marker=mk, ms=3.5, lw=1.0, label=lab, zorder=3)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlim(2.8, 29); ax.set_xticks([3.4, 4.6, 12, 22]); ax.set_xticklabels(['3.4', '4.6', '12', '22'])
    ax.set_xlabel(r'wavelength ($\mu$m)'); ax.set_ylabel(r'flux density (mJy)')
    ax.set_title(f'({letter}) ' + title, fontsize=7, pad=3)
    ax.legend(loc='lower left', fontsize=6.5, labelspacing=0.25)


fig, axs = plt.subplots(1, 2, figsize=(COL2, 2.9))
Fp_a = photo(Sa)[2]
Ls = float(Sa['L2lo'][0]); plx_a = float(Sa['plx'][0])
mods = []
for T, c, ls, mk in ((300., OI['blue'], '--', '^'), (float(sa.T_min), OI['vermillion'], '-.', 'D')):
    sf = shell_flux(T, Ls, plx_a)
    mods.append((rf'photosphere + sphere, $T={T:.0f}$ K' if T == 300 else rf'photosphere + sphere, $T_\mathrm{{min}}={T:.0f}$ K', Fp_a + sf, c, ls, mk))
    log.append(f'(a) sphere at {T:.1f} K: shell fluxes (mJy) W1..W4 {np.round(sf, 4).tolist()}; (photosphere + sphere) / measured W3 {(Fp_a + sf)[2] / photo(Sa)[0][2]:.2f}, W4 {(Fp_a + sf)[3] / photo(Sa)[0][3]:.2f}')
log.append(f'(a) measured (mJy) {np.round(photo(Sa)[0], 4).tolist()}, errors {np.round(photo(Sa)[1], 4).tolist()}, photosphere {np.round(Fp_a, 4).tolist()}, upper limits {photo(Sa)[4].tolist()}')
panel(axs[0], Sa, mods, 'a', rf'Gaia DR4 {int(sa.source_id)}, $M_2={sa.M2:.2f}\,\mathrm{{M}}_\odot$' + '\n' + r'excluded at every allowed $T$')
F_b, sF_b, Fp_b, sp_b, up_b = photo(Sb)
Lfit = float(Xb.ratio_best) * float(Sb['L2'][0])
sf = shell_flux(float(Xb.T_best), Lfit, float(Sb['plx'][0]))
log.append(f'(b) best-fit shell fluxes (mJy) W1..W4 {np.round(sf, 4).tolist()}; measured {np.round(F_b, 4).tolist()}, errors {np.round(sF_b, 4).tolist()}, photosphere {np.round(Fp_b, 4).tolist()}')
mods = [(rf'photosphere + best-fit sphere, $T={float(Xb.T_best):.0f}$ K', Fp_b + sf, OI['green'], '-', 's')]
ttl = 'excess on the star' if tag_b == 'excess on the star' else 'consistent with a sphere'
panel(axs[1], Sb, mods, 'b', rf'Gaia DR4 {int(Xb.source_id)}, $M_2={float(Sb["M2"][0]):.2f}\,\mathrm{{M}}_\odot$' + '\n' + rf'{ttl}, $L_\mathrm{{fit}}/L_\mathrm{{MS}}={Xb.ratio_best:.2f}$')
fig.tight_layout(pad=0.4, w_pad=1.2)
save_fig(fig, 'fig_sed')
open(f'{OUT}/fig_sed_numbers.txt', 'w').write('\n'.join(log) + '\n'); print('\n'.join(log))
