"""'Missing light' energy-balance search for partial Dyson spheres in the Gaia Catalogue of Nearby Stars.

A swarm that intercepts a fraction g of a star's light (i) dims the star *greyly* - it drops straight
down in the colour-magnitude diagram by dG = -2.5 log10(1-g) at fixed colour - and (ii) re-radiates
L_IR = g L* as warm (100-600 K) thermal emission.  Previous work used either (i) alone (Zackrisson+2018)
or the mid-IR excess alone (Suazo+2022/2024, Contardo & Hogg 2024).  Here both are measured
independently and required to balance:  R = L_IR(excess) / L_missing  ~ 1.

 * sample: GCNS (100 pc), clean astrometry/photometry, not WD
 * dG: offset below a data-driven main-sequence ridge in (BP-RP, M_G) (thin-disk kinematics stars)
 * IR excess: Ks-W3, Ks-W4 relative to the photospheric locus vs BP-RP
 * L_missing = L_obs (10^(0.4 dG) - 1),  L_obs from M_G + BC_G(BP-RP) (Pecaut & Mamajek table)
 * L_IR: blackbody through the W3/W4 excess fluxes (T from the excess colour, else 300 K)
Output: dyson/balance_all.parquet, dyson/candidates_*.csv, out/figs/dyson_cmd.png
"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ROOT = '/path/to/out/dyson'
FIG = '/path/to/out/figs'
h, k, c, sb = 6.62607e-34, 1.380649e-23, 2.99792458e8, 5.670374e-8
LSUN, PC = 3.828e26, 3.0857e16
ZP = {'W3': (31.674, 11.56e-6), 'W4': (8.363, 22.08e-6)}   # Jy, isophotal wavelength (Jarrett+2011)


def mamajek():
    rows, hdr = [], None
    for line in open(f'{ROOT}/ext/mamajek.txt'):
        if line.startswith('#SpT') and hdr is None:
            hdr = line[1:].split()
            continue
        if hdr is not None:
            if line.startswith('#'):
                break
            p = line.split()
            if len(p) >= len(hdr) - 1:
                rows.append(p[:len(hdr)])
    M = pd.DataFrame(rows, columns=hdr[:len(rows[0])])
    for col in ['Teff', 'logL', 'Mbol', 'Bp-Rp', 'M_G']:
        M[col] = pd.to_numeric(M[col], errors='coerce')
    M = M.dropna(subset=['Bp-Rp', 'Teff', 'Mbol', 'M_G']).sort_values('Bp-Rp')
    M['BCG'] = M.Mbol - M.M_G
    return M


def cstar(C, x):
    f = np.where(x < 0.5, 1.154360 + 0.033772 * x + 0.032277 * x ** 2,
                 np.where(x < 4, 1.162004 + 0.011464 * x + 0.049255 * x ** 2 - 0.005879 * x ** 3,
                          1.057572 + 0.140537 * x))
    return C - f


def ridge(x, y, bins, clip=2.5):
    """robust running centre and scatter of y(x)"""
    cen, sig = [], []
    for a, b in zip(bins[:-1], bins[1:]):
        v = y[(x >= a) & (x < b)]
        v = v[np.isfinite(v)]
        if len(v) < 20:
            cen.append(np.nan); sig.append(np.nan); continue
        m, s = np.median(v), 1.4826 * np.median(np.abs(v - np.median(v)))
        for _ in range(4):
            w = v[np.abs(v - m) < clip * max(s, 1e-3)]
            m, s = np.median(w), 1.4826 * np.median(np.abs(w - np.median(w)))
        cen.append(m); sig.append(s)
    xc = 0.5 * (bins[1:] + bins[:-1])
    cen, sig = np.array(cen), np.array(sig)
    ok = np.isfinite(cen)
    return lambda q: np.interp(q, xc[ok], cen[ok], left=np.nan, right=np.nan), \
        lambda q: np.interp(q, xc[ok], sig[ok], left=np.nan, right=np.nan)


def planck_nu(lam, T):
    nu = c / lam
    return 2 * h * nu ** 3 / c ** 2 / np.expm1(h * nu / (k * T))


def t_from_ratio(r43):
    """blackbody T for which F_nu(W4)/F_nu(W3) = r43"""
    Ts = np.geomspace(30, 3000, 600)
    rr = planck_nu(ZP['W4'][1], Ts) / planck_nu(ZP['W3'][1], Ts)
    o = np.argsort(rr)
    return np.interp(r43, rr[o], Ts[o], left=np.nan, right=np.nan)


if __name__ == '__main__':
    D = pd.read_parquet(f'{ROOT}/gcns.parquet')
    D['bprp'] = D.BPmag - D.RPmag
    D['MG'] = D.Gmag + 5 * np.log10(D.Plx / 100)
    D['vtan'] = 4.74047 * np.hypot(D.pmRA, D.pmDE) / D.Plx
    D['cstar'] = cstar(D['E(BP/RP)'], D.bprp)
    D['sig_c'] = 0.0059898 + 8.817481e-12 * D.Gmag ** 7.618399
    q = ((D.GCNSprob >= 0.9) & (D.WDprob < 0.1) & (D.RUWE < 1.4) & (D.Plx / D.e_Plx > 20) & (D.IPDfmp < 2)
         & (D.RFG > 50) & (D.RFBP > 20) & (D.RFRP > 20) & (np.abs(D.cstar) < 3 * D.sig_c)
         & D.bprp.between(0.3, 4.5))
    S = D[q].copy()
    print('GCNS', len(D), ' clean', len(S), flush=True)
    # ---- main-sequence ridge from thin-disk-kinematics stars
    bins = np.arange(0.3, 4.55, 0.05)
    disk = S.vtan < 50
    # exclude the evolved branch (subgiants/giants above the MS) from the ridge fit with a loose cut
    ms0 = S.MG > 2.0 * S.bprp + 0.5
    rg, rs = ridge(S.bprp[disk & ms0].values, S.MG[disk & ms0].values, bins)
    S['dG'] = S.MG - rg(S.bprp)
    S['sig_dG'] = rs(S.bprp)
    # ---- photospheric Ks-W3, Ks-W4 loci
    for b in ['W3', 'W4']:
        col = S.Ksmag - S[f'{b}mag']
        good = (S[f'e_{b}mag'] < (0.05 if b == 'W3' else 0.15)) & (S.e_Ksmag < 0.05) & (S.Ksmag > 4.5)
        fc, fs = ridge(S.bprp[good].values, col[good].values, np.arange(0.3, 4.55, 0.1), clip=2.0)
        S[f'K{b}_phot'] = fc(S.bprp)
        sint = np.nan_to_num(fs(S.bprp), nan=0.1)
        S[f'chi_{b}'] = (col - S[f'K{b}_phot']) / np.sqrt(S.e_Ksmag ** 2 + S[f'e_{b}mag'] ** 2 + sint ** 2)
        S[f'det_{b}'] = S[f'e_{b}mag'].notna()
        # excess flux density (Jy): observed minus photosphere predicted from Ks
        fobs = ZP[b][0] * 10 ** (-0.4 * S[f'{b}mag'])
        fph = ZP[b][0] * 10 ** (-0.4 * (S.Ksmag - S[f'K{b}_phot']))
        S[f'Fx_{b}'] = np.where(S[f'det_{b}'], fobs - fph, np.nan)
    # ---- luminosities
    M = mamajek()
    S['BCG'] = np.interp(S.bprp, M['Bp-Rp'], M.BCG)
    S['Teff'] = np.interp(S.bprp, M['Bp-Rp'], M.Teff)
    d_m = 1000 / S.Plx * PC
    S['L_obs'] = 10 ** (-0.4 * (S.MG + S.BCG - 4.74))                       # Lsun
    S['L_miss'] = S.L_obs * (10 ** (0.4 * S.dG.clip(lower=0)) - 1)
    r43 = (S.Fx_W4 / S.Fx_W3).where((S.Fx_W3 > 0) & (S.Fx_W4 > 0))
    S['T_x'] = t_from_ratio(r43.values)
    T = S.T_x.fillna(300.0).clip(80, 1500)
    fx = S.Fx_W3.where(S.Fx_W3 > 0, S.Fx_W4)
    lam = np.where(S.Fx_W3 > 0, ZP['W3'][1], ZP['W4'][1])
    S['L_IR'] = 4 * np.pi * d_m ** 2 * fx * 1e-26 * (sb * T ** 4 / np.pi) / planck_nu(lam, T) / LSUN
    S['R_bal'] = S.L_IR / S.L_miss
    S['gamma'] = 1 - 10 ** (-0.4 * S.dG.clip(lower=0))
    S.to_parquet(f'{ROOT}/balance_all.parquet')
    # ---- selections
    under = (S.dG > np.maximum(0.75, 4 * S.sig_dG)) & S.dG.notna()
    irx = ((S.chi_W3 > 5) & S.det_W3) | ((S.chi_W4 > 5) & S.det_W4 & (S.e_W4mag < 0.2))
    clean_ir = S.Ksmag > 4.5
    print(f'underluminous (dG > max(0.75, 4 sigma)): {under.sum()}   thin-disk (vtan<50): {(under & disk).sum()}')
    print(f'mid-IR excess (chi>5): {irx.sum()}   underluminous & IR excess: {(under & irx).sum()}  '
          f'(thin disk {(under & irx & disk).sum()})')
    A = S[under & irx & clean_ir].sort_values('dG', ascending=False)
    B = S[under & ~irx & disk].sort_values('dG', ascending=False)
    cols = ['GaiaEDR3', 'RA_ICRS', 'DE_ICRS', 'Plx', 'Gmag', 'bprp', 'MG', 'dG', 'sig_dG', 'gamma', 'vtan', 'RUWE',
            'Ksmag', 'W3mag', 'e_W3mag', 'W4mag', 'e_W4mag', 'chi_W3', 'chi_W4', 'T_x', 'L_obs', 'L_miss', 'L_IR', 'R_bal', 'WISE']
    A[cols].to_csv(f'{ROOT}/candidates_balance.csv', index=False)
    B[cols].to_csv(f'{ROOT}/candidates_grey_noIR.csv', index=False)
    pd.set_option('display.width', 250)
    print('== underluminous + mid-IR excess ==')
    print(A[cols[:-1]].head(40).to_string(index=False))
    print('energy-balance 0.3 < R < 3:', int(A.R_bal.between(0.3, 3).sum()))
    # ---- figure
    fig, ax = plt.subplots(1, 2, figsize=(13, 6))
    ax[0].hexbin(S.bprp, S.MG, gridsize=300, bins='log', cmap='Greys', mincnt=1)
    xx = np.linspace(0.3, 4.5, 200)
    ax[0].plot(xx, rg(xx), 'b', lw=1, label='MS ridge')
    ax[0].plot(xx, rg(xx) + 0.75, 'b--', lw=0.8, label='+0.75 mag (g=0.5)')
    ax[0].scatter(S.bprp[under & disk & ~irx], S.MG[under & disk & ~irx], s=3, c='C0', label='grey-dimmed, no IR')
    ax[0].scatter(A.bprp, A.MG, s=12, c='C3', label='dimmed + IR excess')
    ax[0].invert_yaxis(); ax[0].set_xlabel('BP-RP'); ax[0].set_ylabel('M_G'); ax[0].legend(fontsize=8)
    ax[1].scatter(A.gamma, A.R_bal, s=12, c='C3')
    ax[1].axhspan(0.3, 3, color='y', alpha=0.2); ax[1].set_yscale('log')
    ax[1].set_xlabel('covering fraction from dimming  g = 1 - 10^(-0.4 dG)'); ax[1].set_ylabel('R = L_IR / L_missing')
    fig.tight_layout(); fig.savefig(f'{FIG}/dyson_cmd.png', dpi=110)
