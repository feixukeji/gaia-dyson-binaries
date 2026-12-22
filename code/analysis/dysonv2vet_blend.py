"""dysonv2 vetting: expected number of chance blends of unrelated AllWISE W3 sources with the systems with the excess on the star (paper 'Chance blends';
method of dysoncat_blend.py): mu_i = n_i pi r^2 with n_i the surface density of AllWISE sources with W3 S/N >= 3 and W3 flux >= E_w3 (the system's own W3
excess, Jy; threshold 0 when E_w3 <= 0) in the 30" - 180" annulus; r = 1.0" where a Legacy Surveys result exists (LS verdict not 'not covered'), 2.5"
otherwise; P_i = 1 - exp(-mu_i).  Matched control: binary-sample systems (qs_dr4 / res_dr4) with AllWISE match < 1", ext_flag 0, no clean excess and a W3
detection (A / B / C), one per set system, greedy nearest neighbour in random order without replacement in ln(|b| + 1) (scale 0.1) and W3 magnitude
(scale 0.25); the control inherits E_w3 and r (dysoncat_blend.match_control).  Systems without an AllWISE W3 magnitude or W3 excess are excluded from
set and control and counted (blend_excluded.csv).  Sensitivity numbers: r = 1.0" for all, r = 2.5" for all, artifact-flagged sources removed, and all
S/N >= 3 sources without the flux floor (blend_numbers_dr4.txt).
Stages:  prep   -> dl/blend_positions.csv, blend_set.csv, blend_control_sel.csv   (needs vet_classes_dr4.csv)
         fetch  -> IRSA TAP sync with uploaded positions (50 per request, allwise_p3as_psd, w3snr >= 3, 180"), dl/allwise/batch_<k>.csv.gz
         calc   -> blend_dr4.csv, blend_control_dr4.csv, blend_numbers_dr4.txt
The own AllWISE counterpart of every system is removed from its field (within 8", |W3 - W3_system| < 0.03 mag, nearest)."""
import sys, os, io, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dysonv2vet_lib as L
import dysonv2vet_net as N
import dysoncat_blend as B

DLD = f'{L.OUT}/dl/allwise'
BATCH = 50
Q = ("SELECT u.sid, a.designation, a.ra, a.dec, a.w3mpro, a.w3sigmpro, a.w3snr, a.w1mpro, a.cc_flags, a.ext_flg, a.nb, a.na, "
     "DISTANCE(POINT('ICRS', a.ra, a.dec), POINT('ICRS', u.ra, u.dec)) AS dist FROM TAP_UPLOAD.t AS u, allwise_p3as_psd AS a WHERE "
     "1 = CONTAINS(POINT('ICRS', a.ra, a.dec), CIRCLE('ICRS', u.ra, u.dec, 0.05)) AND a.w3snr >= 3")
COLS = ['source_id', 'ra', 'dec', 'l', 'b', 'M2_lo', 'M2', 'plx', 'eplx', 'significance', 'giant', 'wise_sep', 'ext_flag', 'q_w3', 'cc_w3', 'q_w4', 'cc_w4',
        'zE_w3', 'zE_w4', 'E_w3', 'sE_w3', 'sF_w3', 'w3mpro', 'kind']


def prep():
    W = os.path.dirname(L.OUT)
    V = pd.read_csv(f'{W}/vet_classes_dr4.csv', low_memory=False)
    E = V[V['class'] == 'open: excess on the star'].copy()
    Q = pd.read_parquet(f'{W}/qs_dr4.parquet', columns=['source_id', 'ra', 'dec', 'b', 'w3mpro', 'ph_qual', 'ext_flag', 'wise_sep'])
    R = pd.read_parquet(f'{W}/res_dr4.parquet', columns=['source_id', 'clean'])
    assert (Q.source_id.values == R.source_id.values).all()
    q3 = Q.ph_qual.fillna('XXXX').astype(str).str[2]
    pool = Q[(Q.wise_sep < 1) & (Q.ext_flag == 0) & ~R.clean.values & q3.isin(['A', 'B', 'C']) & Q.w3mpro.notna()].copy().reset_index(drop=True)
    nom = E.w3mpro.isna() | E.E_w3.isna()       # no AllWISE W3 magnitude / W3 excess (excess in W4 only): W3 match of the control and W3 threshold undefined
    E[nom][['source_id', 'ra', 'dec', 'b', 'w3mpro', 'E_w3', 'z_w4']].to_csv(f'{L.OUT}/blend_excluded.csv', index=False)
    print(f'excluded from set and control (no W3 magnitude or W3 excess): {int(nom.sum())} of {len(E)}')
    E = E[~nom].copy()
    E['zE_w3'] = E.z_w3; E['zE_w4'] = E.z_w4
    E['ls_deblended'] = ~E.ls_verdict.fillna('').isin(['', 'not covered'])
    E['r_arcsec'] = np.where(E.ls_deblended, 1.0, 2.5)
    E['is_open113'] = False
    E = E.reset_index(drop=True)
    C = B.match_control(E, pool)
    E.to_csv(f'{L.OUT}/blend_set.csv', index=False)
    C.to_csv(f'{L.OUT}/blend_control_sel.csv', index=False)
    pos = pd.concat([E[['source_id', 'ra', 'dec']].assign(grp='set'), C[['source_id', 'ra', 'dec']].assign(grp='control')], ignore_index=True)
    assert pos.source_id.is_unique
    pos.to_csv(f'{L.OUT}/dl/blend_positions.csv', index=False)
    print(f'set {len(E)} (LS-deblended {int(E.ls_deblended.sum())}); pool {len(pool)}; control {len(C)}; |d ln(|b|+1)| median {C.dist_ln_b.median():.3f} max {C.dist_ln_b.max():.3f}; '
          f'|dW3| median {C.d_w3mag.median():.3f} max {C.d_w3mag.max():.3f}; control unique {C.source_id.is_unique}')


def fetch():
    os.makedirs(DLD, exist_ok=True)
    pos = pd.read_csv(f'{L.OUT}/dl/blend_positions.csv')
    nb = int(np.ceil(len(pos) / BATCH))
    fail = []
    for k in range(nb):
        f = f'{DLD}/batch_{k:03d}.csv.gz'
        if os.path.exists(f):
            continue
        b = pos.iloc[k * BATCH:(k + 1) * BATCH]
        tf = f'{L.OUT}/dl/blend_upload.csv'
        pd.DataFrame(dict(sid=np.arange(len(b)), ra=b.ra.values, dec=b.dec.values)).to_csv(tf, index=False, float_format='%.10f')
        t0 = time.time()
        code, body = N.get_retry('https://irsa.ipac.caltech.edu/TAP/sync', rounds=3, pause=30, timeout=400, ok=lambda c, x: c == 200 and x.startswith(b'sid,'),
                                 form=[('REQUEST', 'doQuery'), ('LANG', 'ADQL'), ('FORMAT', 'csv'), ('QUERY', Q), ('UPLOAD', 't,param:t'), ('t', f'@{tf}')])
        if code != 200:
            fail.append(k); print('FAILED batch', k, flush=True); continue
        R = pd.read_csv(io.BytesIO(body), dtype={'cc_flags': str})
        R['source_id'] = b.source_id.values[R.sid.values]
        R.drop(columns='sid').to_csv(f, index=False)
        print(f'batch {k + 1}/{nb}: {len(R)} rows {time.time() - t0:.0f}s', flush=True)
        time.sleep(2)
    open(f'{L.OUT}/dl/blend_failed.log', 'w').write('\n'.join(map(str, fail)) + ('\n' if fail else ''))
    print('finished; failed batches', len(fail))


def calc():
    from scipy.stats import wilcoxon
    E = pd.read_csv(f'{L.OUT}/blend_set.csv'); C = pd.read_csv(f'{L.OUT}/blend_control_sel.csv')
    pos = pd.read_csv(f'{L.OUT}/dl/blend_positions.csv')
    nb = int(np.ceil(len(pos) / BATCH))
    A = pd.concat([pd.read_csv(f'{DLD}/batch_{k:03d}.csv.gz', dtype={'cc_flags': str}) for k in range(nb)], ignore_index=True)
    A['F3'] = B.ZP3 * 10 ** (-0.4 * A.w3mpro)
    A['w3flag'] = A.cc_flags.str[2] != '0'
    A['dist_as'] = A.dist
    A = A.drop_duplicates(['source_id', 'designation'])
    w3sys = dict(zip(E.source_id, E.w3mpro)); w3sys.update(dict(zip(C.source_id, C.w3mpro)))
    A['dw3'] = np.abs(A.w3mpro.values - A.source_id.map(w3sys).values)
    own = A[(A.dist_as < 8) & (A.dw3 < 0.03)].sort_values('dist_as').drop_duplicates('source_id')
    log = []

    def say(s):
        log.append(s); print(s, flush=True)
    say(f'AllWISE rows {len(A)} (w3snr >= 3, within 180"); fields with rows {A.source_id.nunique()} of {len(pos)}; own counterpart removed in {len(own)} fields '
        f'(median offset {own.dist_as.median():.2f}", max {own.dist_as.max():.2f}")')
    A = A.drop(index=own.index)
    G = {k: g for k, g in A.groupby('source_id')}

    def count(sid, thr, clean=False):
        g = G.get(sid)
        if g is None:
            return 0
        m = (g.dist_as >= B.RIN) & (g.dist_as <= B.ROUT) & (g.F3 >= thr)
        if clean:
            m &= ~g.w3flag
        return int(m.sum())

    def per(S, thr):
        o = S.copy()
        o['thr_Jy'] = thr
        o['N_ann'] = [count(s, max(t, 0.0)) for s, t in zip(S.source_id, thr)]
        o['N_ann_noartifact'] = [count(s, max(t, 0.0), True) for s, t in zip(S.source_id, thr)]
        o['N_ann_snr3'] = [count(s, 0.0) for s in S.source_id]
        o['n_per_deg2'] = o.N_ann / B.AREA * 3600.0 ** 2
        for lab, r in (('', o.r_arcsec), ('_r1.0', 1.0), ('_r2.5', 2.5)):
            o['mu' + lab] = o.N_ann / B.AREA * np.pi * r ** 2
        o['P'] = 1 - np.exp(-o.mu)
        o['mu_noartifact'] = o.N_ann_noartifact / B.AREA * np.pi * o.r_arcsec ** 2
        return o
    Ee = per(E, E.E_w3.values); Cc = per(C, C.E_w3_thr_Jy.values)

    def block(lab, S):
        k = (np.pi * S.r_arcsec ** 2 / B.AREA) ** 2 * S.N_ann
        say(f'{lab}: N = {len(S)}; sum mu = {S.mu.sum():.4f} +- {np.sqrt(k.sum()):.4f} (Poisson on the annulus counts); sum P = {S.P.sum():.4f}; mean n = {S.n_per_deg2.mean():.0f} per deg2 '
            f'(median {S.n_per_deg2.median():.0f}); mu: median {S.mu.median():.2e}, 90% {S.mu.quantile(.9):.2e}, 99% {S.mu.quantile(.99):.2e}, max {S.mu.max():.2e}; '
            f'systems with P > 1%: {int((S.P > 0.01).sum())}, P > 0.1%: {int((S.P > 0.001).sum())}; N_annulus = 0: {int((S.N_ann == 0).sum())}')
        say(f'    sensitivity: all r = 1.0": sum mu = {S["mu_r1.0"].sum():.4f}; all r = 2.5": {S["mu_r2.5"].sum():.4f}; artifact-flagged sources removed: {S.mu_noartifact.sum():.4f}; '
            f'S/N >= 3 only (no E_w3 floor): {(S.N_ann_snr3 / B.AREA * np.pi * S.r_arcsec ** 2).sum():.4f}')
    say('--- expected number of chance blends (sum of mu_i) ---')
    block('excess on the star', Ee)
    block('matched control', Cc)
    for r_lab, g in Ee.groupby('r_arcsec'):
        say(f'  set, r = {r_lab}": N = {len(g)}, sum mu = {g.mu.sum():.4f}, sum P = {g.P.sum():.4f}')
    for r_lab, g in Cc.groupby('r_arcsec'):
        say(f'  control, r = {r_lab}": N = {len(g)}, sum mu = {g.mu.sum():.4f}, sum P = {g.P.sum():.4f}')
    say(f'sum N_annulus set / control: {int(Ee.N_ann.sum())} / {int(Cc.N_ann.sum())} (ratio {Ee.N_ann.sum() / Cc.N_ann.sum():.3f} +- {np.sqrt(1 / Ee.N_ann.sum() + 1 / Cc.N_ann.sum()) * Ee.N_ann.sum() / Cc.N_ann.sum():.3f}); '
        f'mean density ratio {Ee.n_per_deg2.mean() / Cc.n_per_deg2.mean():.3f}')
    d = Ee.n_per_deg2.values - Cc.n_per_deg2.values
    say(f'paired density difference (set - control): mean {d.mean():.0f} +- {d.std() / np.sqrt(len(d)):.0f} per deg2; Wilcoxon signed-rank p = {wilcoxon(d).pvalue:.2g}; '
        f'set denser {int((d > 0).sum())}, equal {int((d == 0).sum())}, control denser {int((d < 0).sum())}')
    bb = pd.cut(Ee.b.abs(), [0, 2, 5, 10, 20, 40, 90]); bc = pd.cut(Cc.b.abs(), [0, 2, 5, 10, 20, 40, 90])
    say('set by |b| bin: ' + '; '.join(f'{k}: N {len(g)}, sum mu {g.mu.sum():.4f}' for k, g in Ee.groupby(bb, observed=True)))
    say('control by |b| bin: ' + '; '.join(f'{k}: N {len(g)}, sum mu {g.mu.sum():.4f}' for k, g in Cc.groupby(bc, observed=True)))
    say(f'E_w3 <= 0 (threshold 0): {int((Ee.E_w3 <= 0).sum())} of {len(Ee)}; E_w3 NaN (the comparison F3 >= NaN is false, N_annulus = 0, as in dysoncat_blend.py): set {int(Ee.E_w3.isna().sum())}, control {int(Cc.thr_Jy.isna().sum())}')
    ex = pd.read_csv(f'{L.OUT}/blend_excluded.csv')
    say(f'systems of the open "excess on the star" class excluded (no W3 magnitude / W3 excess; control match and threshold undefined): {len(ex)}; source_id {ex.source_id.tolist()}; N of the set = {len(Ee)} of {len(Ee) + len(ex)}')
    cols = ['source_id', 'dr3_source_id', 'ra', 'dec', 'l', 'b', 'w3mpro', 'E_w3', 'sE_w3', 'zE_w3', 'zE_w4', 'ls_deblended', 'r_arcsec', 'N_ann', 'n_per_deg2', 'mu', 'P',
            'N_ann_snr3', 'N_ann_noartifact', 'mu_noartifact', 'mu_r1.0', 'mu_r2.5']
    Ee[cols].to_csv(f'{L.OUT}/blend_dr4.csv', index=False, float_format='%.6g')
    Cc[['source_id', 'matched_to', 'ra', 'dec', 'b', 'w3mpro', 'thr_Jy', 'r_arcsec', 'd_absb', 'd_w3mag', 'N_ann', 'n_per_deg2', 'mu', 'P', 'N_ann_snr3', 'N_ann_noartifact',
        'mu_noartifact', 'mu_r1.0', 'mu_r2.5']].to_csv(f'{L.OUT}/blend_control_dr4.csv', index=False, float_format='%.6g')
    open(f'{L.OUT}/blend_numbers_dr4.txt', 'w').write('\n'.join(log) + '\n')


if __name__ == '__main__':
    {'prep': prep, 'fetch': fetch, 'calc': calc}[sys.argv[1]]()
