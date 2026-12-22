"""dysoncat (B): expected number of chance blends of unrelated AllWISE W3 sources with the clean-excess systems.

Question.  How often would an unrelated mid-IR source, unresolved from the star at the blend radius r, add a W3 flux at least as
large as the measured W3 excess E_w3 of the system?  Expected number mu_i = n_i * pi * r^2 with n_i the local surface density
of AllWISE sources with W3 S/N >= 3 and W3 flux >= E_w3 (system i) in the annulus 30"-180" around the system; P_i = 1 - exp(-mu_i).
Blend radius: r = 1.0" for systems that have a Legacy Survey deblending result (dark/ls_check.csv verdict != 'not covered'; LS resolves
optical sources beyond that), r = 2.5" for all others (the CatWISE matching radius used in dark_unwise_check.py).
Sets: (1) the 898 clean-excess systems (the set of the mass-shuffle test, base & exc of dark_dyson_eval.py), of which (2) the 113
open systems (out/sonnet/dysoncat/table_open.csv); (3) a control of 898 quality-sample systems without excess (not 'exc', W3 detected,
same selection base as the 898), matched one-to-one (greedy nearest neighbour in random order, without replacement) in ln(|b|+1 deg)
(tolerance 0.1) and W3 magnitude (tolerance 0.25 mag); the control inherits E_w3 and r of the system it is matched to.
W3 flux = 31.674 Jy * 10**(-0.4 w3mpro) (as dark_dyson.py); E_w3 <= 0 (W4-selected systems): the threshold is 0 (all S/N >= 3 sources).
Data: IRSA TAP allwise_p3as_psd (one request stream, batches of 150 positions uploaded, 180" cone, w3snr >= 3; generic User-Agent);
responses cached in out/sonnet/dysoncat/dl/ (resumable).  Incompleteness diagnostics from the same data: radial profile of the source
density around the system, around bright W3 sources, flag fractions, E_w3 against the S/N = 3 flux limit.
Seed: 20261212 (control matching).
Outputs: blend.csv, blend_control.csv, blend_numbers.txt, blend_radial.csv, blend_brightstar.csv (all in out/sonnet/dysoncat/).
Usage: python scripts/dysoncat_blend.py
"""
import os, time, sys
import numpy as np, pandas as pd
from scipy.spatial import cKDTree

R = '/path/to/out'
O = f'{R}/sonnet/dysoncat'
DL = f'{O}/dl'
SEED = 20261212
ZP3 = 31.674
RIN, ROUT = 30.0, 180.0
AREA = np.pi * (ROUT ** 2 - RIN ** 2)                 # arcsec^2
BATCH = 150
log = []
P = log.append


def say(s):
    P(s); print(s, flush=True)


# ---------------- sets
def build_sets():
    D = pd.read_parquet(f'{R}/dark/dark_dyson.parquet',
                        columns=['source_id', 'ra', 'dec', 'l', 'b', 'M2_lo', 'M2', 'plx', 'eplx', 'significance', 'giant', 'wise_sep', 'ext_flag', 'q_w3', 'cc_w3',
                                 'q_w4', 'cc_w4', 'zE_w3', 'zE_w4', 'E_w3', 'sE_w3', 'F_w3', 'sF_w3', 'w3mpro', 'kind'])
    st = (D.M2_lo >= 0.08) & (D.M2 <= 3) & (D.plx / D.eplx > 10) & (D.significance > 10) & ~D.giant
    base = st & (D.wise_sep < 1) & (D.ext_flag == 0)
    c3 = D.q_w3.isin(['A', 'B']) & (D.cc_w3 == '0'); c4 = D.q_w4.isin(['A', 'B']) & (D.cc_w4 == '0')
    exc = ((D.zE_w3 > 5) & c3) | ((D.zE_w4 > 5) & c4)
    E = D[base & exc].copy()
    E['w3_selected'] = ((E.zE_w3 > 5) & c3[E.index])
    ls = pd.read_csv(f'{R}/dark/ls_check.csv').drop_duplicates('source_id')
    lscov = set(ls.source_id[ls.verdict != 'not covered'])
    E['ls_deblended'] = E.source_id.isin(lscov)
    E['r_arcsec'] = np.where(E.ls_deblended, 1.0, 2.5)
    T = pd.read_csv(f'{O}/table_open.csv')
    E['is_open113'] = E.source_id.isin(set(T.source_id))
    E['open_class'] = E.source_id.map(dict(zip(T.source_id, T.open_class))).fillna('')
    pool = D[base & ~exc & D.q_w3.isin(['A', 'B', 'C']) & D.w3mpro.notna()].copy()
    return D, E, pool, st, base, exc, lscov


def match_control(E, pool):
    rng = np.random.default_rng(SEED)
    u = lambda b: np.log(np.abs(b) + 1.0) / 0.1
    w = lambda m: m / 0.25
    pc = np.c_[u(pool.b.values), w(pool.w3mpro.values)]
    tree = cKDTree(pc)
    used = np.zeros(len(pool), bool)
    order = rng.permutation(len(E))
    sel = np.full(len(E), -1)
    q = np.c_[u(E.b.values), w(E.w3mpro.values)]
    for k in (50, 400, 3000):
        for i in order:
            if sel[i] >= 0:
                continue
            dd, ii = tree.query(q[i], k=min(k, len(pool)))
            for j in ii:
                if not used[j]:
                    sel[i] = j; used[j] = True; break
    assert (sel >= 0).all()
    C = pool.iloc[sel].copy().reset_index(drop=True)
    C['matched_to'] = E.source_id.values
    C['E_w3_thr_Jy'] = E.E_w3.values
    C['r_arcsec'] = E.r_arcsec.values
    C['is_open113_match'] = E.is_open113.values
    C['dist_ln_b'] = np.abs(u(C.b.values) - u(E.b.values)) * 0.1
    C['d_absb'] = np.abs(np.abs(C.b.values) - np.abs(E.b.values))
    C['d_w3mag'] = np.abs(C.w3mpro.values - E.w3mpro.values)
    return C


def match_sky(E, pool, used_ids):
    """auxiliary control matched on the sky: nearest (angular separation) no-excess quality-sample system with |dW3| < 0.5 mag, without replacement,
    not used in the primary control; same E_w3 / r inheritance"""
    rng = np.random.default_rng(SEED + 1)
    p = pool[~pool.source_id.isin(used_ids)].reset_index(drop=True)
    xyz = lambda ra, dec: np.c_[np.cos(np.radians(dec)) * np.cos(np.radians(ra)), np.cos(np.radians(dec)) * np.sin(np.radians(ra)), np.sin(np.radians(dec))]
    tree = cKDTree(xyz(p.ra.values, p.dec.values))
    q = xyz(E.ra.values, E.dec.values)
    used = np.zeros(len(p), bool); sel = np.full(len(E), -1); sep = np.full(len(E), np.nan)
    for i in rng.permutation(len(E)):
        dd, ii = tree.query(q[i], k=20000)
        for tol in (0.5, 1.0, 2.0, 20.0):      # W3 tolerance widened only for the few very bright / very faint systems without a partner
            ok = [j for j in ii if (not used[j]) and abs(p.w3mpro.values[j] - E.w3mpro.values[i]) < tol]
            if ok:
                sel[i] = ok[0]; used[ok[0]] = True
                sep[i] = np.degrees(2 * np.arcsin(np.linalg.norm(tree.data[ok[0]] - q[i]) / 2))
                break
    assert (sel >= 0).all()
    C = p.iloc[sel].copy().reset_index(drop=True)
    C['matched_to'] = E.source_id.values
    C['E_w3_thr_Jy'] = E.E_w3.values
    C['r_arcsec'] = E.r_arcsec.values
    C['is_open113_match'] = E.is_open113.values
    C['sep_deg'] = sep
    C['d_w3mag'] = np.abs(C.w3mpro.values - E.w3mpro.values)
    C['d_absb'] = np.abs(np.abs(C.b.values) - np.abs(E.b.values))
    return C


# ---------------- TAP
def query_all(pos, prefix='allwise'):
    """pos: DataFrame sid, ra, dec -> dict of cached raw responses; resumable"""
    import pyvo, requests
    from astropy.table import Table
    sess = requests.Session(); sess.headers['User-Agent'] = 'tap-client/1.0'
    s = pyvo.dal.TAPService('https://irsa.ipac.caltech.edu/TAP', session=sess)
    nb = int(np.ceil(len(pos) / BATCH))
    for k in range(nb):
        f = f'{DL}/{prefix}_batch_{k:03d}.csv.gz'
        if os.path.exists(f):
            continue
        b = pos.iloc[k * BATCH:(k + 1) * BATCH]
        t = Table({'sid': b.sid.values.astype('int64'), 'ra': b.ra.values, 'dec': b.dec.values})
        q = ("SELECT u.sid, a.designation, a.ra, a.dec, a.w3mpro, a.w3sigmpro, a.w3snr, a.w1mpro, a.cc_flags, a.ext_flg, a.nb, a.na, "
             "DISTANCE(POINT('ICRS', a.ra, a.dec), POINT('ICRS', u.ra, u.dec)) AS dist "
             "FROM TAP_UPLOAD.t AS u, allwise_p3as_psd AS a WHERE 1 = CONTAINS(POINT('ICRS', a.ra, a.dec), "
             "CIRCLE('ICRS', u.ra, u.dec, 0.05)) AND a.w3snr >= 3")
        for a in range(5):
            try:
                r = s.run_async(q, uploads={'t': t}).to_table().to_pandas()
                break
            except Exception as e:
                print('retry', k, repr(e)[:200], flush=True); time.sleep(30)
        else:
            raise RuntimeError(f'batch {k} failed')
        for c in r.columns:
            if r[c].dtype == object:
                r[c] = r[c].map(lambda v: v.decode() if isinstance(v, bytes) else v)
        r.to_csv(f, index=False)
        open(f'{DL}/{prefix}_batch_{k:03d}.query.txt', 'w').write(q + f'\n-- {len(b)} positions; sids {b.sid.min()}..{b.sid.max()}\n')
        print(f'batch {k + 1}/{nb}: {len(r)} rows', flush=True)
        time.sleep(3)
    return pd.concat([pd.read_csv(f'{DL}/{prefix}_batch_{k:03d}.csv.gz', dtype={'cc_flags': str}) for k in range(nb)], ignore_index=True)


def main():
    os.makedirs(DL, exist_ok=True)
    D, E, pool, st, base, exc, lscov = build_sets()
    say(f'clean-excess systems: {len(E)} (W3-selected {int(E.w3_selected.sum())}, W4-only {int((~E.w3_selected).sum())}); open 113 among them: {int(E.is_open113.sum())}; '
        f'quality sample {int(st.sum())}, base {int(base.sum())}')
    say(f'systems with a Legacy Survey deblending result (ls_check verdict != not covered): {len(lscov)} in ls_check; among the 898: {int(E.ls_deblended.sum())}; among the 113: '
        f'{int((E.ls_deblended & E.is_open113).sum())}')
    C = match_control(E.reset_index(drop=True), pool)
    E = E.reset_index(drop=True)
    say(f'control pool: {len(pool)} quality-sample systems without excess and with a W3 detection; matched {len(C)} (seed {SEED}); '
        f'|d ln(|b|+1)|: median {C.dist_ln_b.median():.3f}, max {C.dist_ln_b.max():.3f}; |d|b||: median {C.d_absb.median():.2f} deg, max {C.d_absb.max():.2f}; '
        f'|dW3|: median {C.d_w3mag.median():.3f}, max {C.d_w3mag.max():.3f} mag; control sources unique: {C.source_id.is_unique}; overlap with the 898: {int(C.source_id.isin(E.source_id).sum())}')
    pos = pd.concat([E[['source_id', 'ra', 'dec']].assign(grp='excess'), C[['source_id', 'ra', 'dec']].assign(grp='control')], ignore_index=True)
    pos['sid'] = np.where(pos.grp == 'excess', pos.source_id, pos.source_id)
    assert pos.sid.is_unique
    Cs = match_sky(E, pool, set(C.source_id))
    say(f'auxiliary sky-matched control (nearest no-excess quality-sample system with |dW3| < 0.5 mag, not in the primary control; seed {SEED + 1}): separation median {Cs.sep_deg.median():.3f} deg, '
        f'90% {Cs.sep_deg.quantile(.9):.3f}, max {Cs.sep_deg.max():.3f}; |dW3| median {Cs.d_w3mag.median():.3f}, with |dW3| >= 0.5 mag: {int((Cs.d_w3mag >= 0.5).sum())} (max {Cs.d_w3mag.max():.2f}); unique: {Cs.source_id.is_unique}')
    pos2 = Cs[['source_id', 'ra', 'dec']].assign(grp='control_sky'); pos2['sid'] = pos2.source_id
    assert pos2.sid.is_unique and not set(pos2.sid) & set(pos.sid)
    A = query_all(pos[['sid', 'ra', 'dec']])
    A2 = query_all(pos2[['sid', 'ra', 'dec']], prefix='allwisesky')
    A = pd.concat([A, A2], ignore_index=True)
    pos = pd.concat([pos, pos2], ignore_index=True)
    say(f'AllWISE rows retrieved: {len(A)} (w3snr >= 3, within 180"); fields with rows: {A.sid.nunique()} of {len(pos)}')
    A['dist_as'] = A.dist          # IRSA DISTANCE() returns arcsec (checked: max = 180)
    A['F3'] = ZP3 * 10 ** (-0.4 * A.w3mpro)
    A['w3flag'] = A.cc_flags.str[2] != '0'
    A['snr'] = A.w3snr
    A = A.drop_duplicates(['sid', 'designation'])
    # remove the system's own AllWISE counterpart (within 8" and |W3 - W3_system| < 0.03 mag; nearest if several)
    w3sys = dict(zip(E.source_id, E.w3mpro)); w3sys.update(dict(zip(C.source_id, C.w3mpro))); w3sys.update(dict(zip(Cs.source_id, Cs.w3mpro)))
    A['dw3'] = np.abs(A.w3mpro.values - A.sid.map(w3sys).values)
    cand_t = A[(A.dist_as < 8) & (A.dw3 < 0.03)].sort_values('dist_as').drop_duplicates('sid')
    say(f'own AllWISE counterpart removed from the field lists in {len(cand_t)} of {len(pos)} fields (median offset {cand_t.dist_as.median():.2f}", max {cand_t.dist_as.max():.2f}"); '
        f'fields without one (W3 upper limit or no S/N >= 3 detection): {len(pos) - len(cand_t)}')
    A = A.drop(index=cand_t.index)
    G = {k: g for k, g in A.groupby('sid')}

    def count(sid, thr, rmin=RIN, rmax=ROUT, clean=False):
        g = G.get(sid)
        if g is None:
            return 0
        m = (g.dist_as >= rmin) & (g.dist_as <= rmax) & (g.F3 >= thr)
        if clean:
            m &= ~g.w3flag
        return int(m.sum())

    def per_system(S, thr_col, sid_col):
        o = S.copy()
        o['N_ann'] = [count(s, max(t, 0.0)) for s, t in zip(S[sid_col], S[thr_col])]
        o['N_ann_noartifact'] = [count(s, max(t, 0.0), clean=True) for s, t in zip(S[sid_col], S[thr_col])]
        o['N_ann_snr3'] = [count(s, 0.0) for s in S[sid_col]]
        o['N_15_30'] = [count(s, max(t, 0.0), 15.0, 30.0) for s, t in zip(S[sid_col], S[thr_col])]
        o['mu_15_30'] = o.N_15_30 / (np.pi * (30.0 ** 2 - 15.0 ** 2)) * np.pi * o.r_arcsec ** 2
        o['n_per_deg2'] = o.N_ann / AREA * 3600.0 ** 2
        for lab, r in (('', o.r_arcsec), ('_r1.0', 1.0), ('_r2.5', 2.5)):
            o['mu' + lab] = o.N_ann / AREA * np.pi * r ** 2
        o['P'] = 1 - np.exp(-o.mu)
        o['mu_noartifact'] = o.N_ann_noartifact / AREA * np.pi * o.r_arcsec ** 2
        # local W3 S/N = 3 flux limit: 3 x median flux uncertainty of the annulus sources with snr in [3, 6)
        lim = []
        for s in S[sid_col]:
            g = G.get(s)
            if g is None:
                lim.append(np.nan); continue
            g = g[(g.dist_as >= RIN) & (g.dist_as <= ROUT) & (g.snr < 6)]
            lim.append(3 * np.median(g.F3 / g.snr) if len(g) >= 3 else np.nan)
        o['F3_snr3_local_Jy'] = lim
        return o

    E['thr_Jy'] = E.E_w3
    Ee = per_system(E, 'thr_Jy', 'source_id')
    C['thr_Jy'] = C.E_w3_thr_Jy
    Cc = per_system(C, 'thr_Jy', 'source_id')
    # ---- outputs
    ccols = ['source_id', 'is_open113', 'open_class', 'w3_selected', 'ls_deblended', 'ra', 'dec', 'l', 'b', 'w3mpro', 'E_w3', 'sE_w3', 'sF_w3', 'zE_w3', 'zE_w4', 'r_arcsec', 'N_ann', 'n_per_deg2',
             'mu', 'P', 'N_ann_snr3', 'N_ann_noartifact', 'mu_noartifact', 'mu_r1.0', 'mu_r2.5', 'N_15_30', 'mu_15_30', 'F3_snr3_local_Jy']
    Ee[ccols].rename(columns={'E_w3': 'E_w3_Jy', 'sE_w3': 'sE_w3_Jy', 'sF_w3': 'sF_w3_Jy', 'N_ann': 'N_annulus', 'n_per_deg2': 'n_per_deg2_annulus'}).to_csv(f'{O}/blend.csv', index=False, float_format='%.6g')
    ccc = ['source_id', 'matched_to', 'is_open113_match', 'ra', 'dec', 'l', 'b', 'w3mpro', 'thr_Jy', 'r_arcsec', 'd_absb', 'd_w3mag', 'N_ann', 'n_per_deg2', 'mu', 'P',
           'N_ann_snr3', 'N_ann_noartifact', 'mu_noartifact', 'mu_r1.0', 'mu_r2.5', 'N_15_30', 'mu_15_30', 'F3_snr3_local_Jy']
    Cs['thr_Jy'] = Cs.E_w3_thr_Jy
    Cs = per_system(Cs, 'thr_Jy', 'source_id')
    Cs[['source_id', 'matched_to', 'is_open113_match', 'ra', 'dec', 'l', 'b', 'w3mpro', 'thr_Jy', 'r_arcsec', 'sep_deg', 'd_w3mag', 'N_ann', 'n_per_deg2', 'mu', 'P', 'N_ann_snr3', 'N_15_30', 'mu_15_30']].rename(columns={'thr_Jy': 'E_w3_thr_Jy', 'N_ann': 'N_annulus', 'n_per_deg2': 'n_per_deg2_annulus'}).to_csv(f'{O}/blend_control_sky.csv', index=False, float_format='%.6g')
    Cc[ccc].rename(columns={'thr_Jy': 'E_w3_thr_Jy', 'N_ann': 'N_annulus', 'n_per_deg2': 'n_per_deg2_annulus'}).to_csv(f'{O}/blend_control.csv', index=False, float_format='%.6g')

    def block(lab, S, key='mu'):
        mu = S[key].values; Pp = S.P.values if key == 'mu' else 1 - np.exp(-mu)
        k = (np.pi * S.r_arcsec ** 2 / AREA) ** 2 * S.N_ann
        sd = float(np.sqrt(k.sum()))
        say(f'{lab}: N = {len(S)}; sum mu = {mu.sum():.4f} +- {sd:.4f} (Poisson on the annulus counts); sum P = {Pp.sum():.4f}; '
            f'mean n = {S.n_per_deg2.mean():.0f} per deg2 (median {S.n_per_deg2.median():.0f}, 16-84% {S.n_per_deg2.quantile(.16):.0f}-{S.n_per_deg2.quantile(.84):.0f}); '
            f'mu: median {np.median(mu):.2e}, 90% {np.quantile(mu, .9):.2e}, 99% {np.quantile(mu, .99):.2e}, max {mu.max():.2e}; '
            f'systems with P > 1%: {int((Pp > 0.01).sum())}, P > 0.1%: {int((Pp > 0.001).sum())}; with N_annulus = 0: {int((S.N_ann == 0).sum())}')
        say(f'    sensitivity: all r = 1.0": sum mu = {S["mu_r1.0"].sum():.4f}; all r = 2.5": sum mu = {S["mu_r2.5"].sum():.4f}; '
            f'artifact-flagged W3 sources removed (cc_flags W3 != 0): sum mu = {S.mu_noartifact.sum():.4f}; S/N >= 3 only (no E_w3 flux floor, assigned r): '
            f'{(S.N_ann_snr3 / AREA * np.pi * S.r_arcsec ** 2).sum():.4f}; local 15"-30" ring density instead of the annulus: sum mu = {S.mu_15_30.sum():.4f} (counts {int(S.N_15_30.sum())})')

    say('--- expected number of chance blends (sum of mu_i) ---')
    block('898 clean-excess systems', Ee)
    block('  of which W3-selected (zE_w3 > 5 clean) [700]', Ee[Ee.w3_selected])
    block('  of which W4-only selection [198]', Ee[~Ee.w3_selected])
    block('113 open systems', Ee[Ee.is_open113])
    for cl, g in Ee[Ee.is_open113].groupby('open_class'):
        block(f'  open class "{cl}"', g)
    block('control 898 (matched in |b| and W3 mag)', Cc)
    block('control matched to the 113 open systems', Cc[Cc.is_open113_match])
    block('auxiliary sky-matched control 898', Cs)
    block('auxiliary sky-matched control, matched to the 113', Cs[Cs.is_open113_match])
    for lab, S in (('898', Ee), ('113', Ee[Ee.is_open113]), ('control 898', Cc)):
        for r_lab, g in S.groupby('r_arcsec'):
            say(f'  {lab}, r = {r_lab}": N = {len(g)}, sum mu = {g.mu.sum():.4f}, sum P = {g.P.sum():.4f}')
    ratio = Ee.n_per_deg2.mean() / Cc.n_per_deg2.mean()
    say(f'density ratio excess / control: mean n {ratio:.3f}; sum N_annulus {int(Ee.N_ann.sum())} vs {int(Cc.N_ann.sum())} '
        f'(ratio {Ee.N_ann.sum() / Cc.N_ann.sum():.3f} +- {np.sqrt(1 / Ee.N_ann.sum() + 1 / Cc.N_ann.sum()) * Ee.N_ann.sum() / Cc.N_ann.sum():.3f})')
    from scipy.stats import wilcoxon
    for lab, X_ in (('control (|b|, W3 mag)', Cc), ('sky-matched control', Cs)):
        d_ = Ee.n_per_deg2.values - X_.n_per_deg2.values
        w_ = wilcoxon(d_)
        say(f'paired difference of n (excess - {lab}, per deg2): mean {d_.mean():.0f} +- {d_.std() / np.sqrt(len(d_)):.0f} (SE over {len(d_)} pairs); mean n {Ee.n_per_deg2.mean():.0f} vs {X_.n_per_deg2.mean():.0f} '
            f'(ratio {Ee.n_per_deg2.mean() / X_.n_per_deg2.mean():.2f}); sum N_annulus {int(Ee.N_ann.sum())} vs {int(X_.N_ann.sum())}; Wilcoxon signed-rank p = {w_.pvalue:.2g}; '
            f'pairs with excess denser {int((d_ > 0).sum())}, equal {int((d_ == 0).sum())}, control denser {int((d_ < 0).sum())}')
        say(f'   ratio mean n (excess / {lab}) by |b|: ' + '; '.join(f'{k}: {Ee.n_per_deg2[m1].mean() / X_.n_per_deg2[m2].mean():.2f}' for k, m1, m2 in
            [(str(iv), (pd.cut(Ee.b.abs(), [0, 2, 5, 10, 20, 40, 90]) == iv).values, (pd.cut(X_.b.abs(), [0, 2, 5, 10, 20, 40, 90]) == iv).values) for iv in pd.cut(Ee.b.abs(), [0, 2, 5, 10, 20, 40, 90]).cat.categories]))
    for sub, mk in (('W3-selected', Ee.w3_selected.values), ('W4-only', ~Ee.w3_selected.values), ('open 113', Ee.is_open113.values)):
        for lab, X_ in (('control', Cc), ('sky-matched control', Cs)):
            say(f'   mean n {sub}: {Ee.n_per_deg2[mk].mean():.0f} vs {lab} (their matches): {X_.n_per_deg2[mk].mean():.0f} (ratio {Ee.n_per_deg2[mk].mean() / X_.n_per_deg2[mk].mean():.2f})')
    say('--- largest mu_i, 898 systems (r assigned) ---')
    cols = ['source_id', 'is_open113', 'b', 'E_w3', 'r_arcsec', 'N_ann', 'n_per_deg2', 'mu', 'P']
    say(Ee.sort_values('mu', ascending=False)[cols].head(15).to_string(index=False, float_format=lambda v: f'{v:.3g}'))
    say('--- largest mu_i, 113 open systems ---')
    say(Ee[Ee.is_open113].sort_values('mu', ascending=False)[cols + ['open_class']].head(10).to_string(index=False, float_format=lambda v: f'{v:.3g}'))
    say('--- distribution of mu (898): quantiles ---')
    say(str(Ee.mu.quantile([0, .1, .25, .5, .75, .9, .95, .99, 1]).to_dict()))
    # mu versus |b|
    bb = pd.cut(Ee.b.abs(), [0, 2, 5, 10, 20, 40, 90])
    say('898 by |b| bin: ' + '; '.join(f'{k}: N {len(g)}, sum mu {g.mu.sum():.4f}, mean n {g.n_per_deg2.mean():.0f}/deg2' for k, g in Ee.groupby(bb, observed=True)))
    bbc = pd.cut(Cc.b.abs(), [0, 2, 5, 10, 20, 40, 90])
    say('control by |b| bin: ' + '; '.join(f'{k}: N {len(g)}, sum mu {g.mu.sum():.4f}, mean n {g.n_per_deg2.mean():.0f}/deg2' for k, g in Cc.groupby(bbc, observed=True)))

    # ---------------- incompleteness diagnostics
    say('--- AllWISE incompleteness / assumptions: measured ---')
    k0 = Ee.E_w3 <= 0
    say(f'E_w3 <= 0 (threshold set to 0): {int(k0.sum())} of 898 (open: {int((k0 & Ee.is_open113).sum())})')
    lowE = Ee.E_w3 < 3 * Ee.sF_w3
    say(f'E_w3 < 3 x the system\'s own W3 flux uncertainty (the S/N >= 3 floor, not E_w3, is the binding threshold; a source with flux between E_w3 and the S/N = 3 limit '
        f'is missed, so mu is a lower limit): {int(lowE.sum())} of 898 (open: {int((lowE & Ee.is_open113).sum())})')
    lim = Ee.F3_snr3_local_Jy
    say(f'local S/N = 3 W3 flux limit (3 x median sigma_F of annulus sources with 3 <= S/N < 6): median {lim.median() * 1e3:.2f} mJy (16-84% {lim.quantile(.16) * 1e3:.2f}-{lim.quantile(.84) * 1e3:.2f}); '
        f'E_w3 median {Ee.E_w3.median() * 1e3:.2f} mJy; systems with E_w3 < local limit: {int((Ee.E_w3 < lim).sum())} of {int(lim.notna().sum())}; (open: {int(((Ee.E_w3 < lim) & Ee.is_open113).sum())} of {int(Ee.is_open113.sum())})')
    say(f'N_annulus with the S/N >= 3 floor only vs with the E_w3 floor: {int(Ee.N_ann_snr3.sum())} vs {int(Ee.N_ann.sum())} (898); ratio {Ee.N_ann.sum() / Ee.N_ann_snr3.sum():.3f}')
    say(f'fraction of annulus sources with W3 artifact flag (cc_flags[2] != 0): {1 - Ee.N_ann_noartifact.sum() / Ee.N_ann.sum():.4f} (898), {1 - Cc.N_ann_noartifact.sum() / Cc.N_ann.sum():.4f} (control), {1 - Cs.N_ann_noartifact.sum() / Cs.N_ann.sum():.4f} (sky-matched control)')

    # radial profiles around the system: density relative to the 30-180" annulus, per set and by target W3 brightness
    edges = [0, 3, 6, 10, 15, 20, 30, 60, 120, 180]
    rows = []
    for lab, S, thrcol in (('excess898', Ee, 'thr_Jy'), ('control898', Cc, 'thr_Jy'), ('skycontrol898', Cs, 'thr_Jy')):
        for blab, bm in (('all', np.ones(len(S), bool)), ('target W3 < 8 mag', (S.w3mpro < 8).values), ('target W3 >= 8 mag', (S.w3mpro >= 8).values),
                         ('|b| < 5', (S.b.abs() < 5).values), ('|b| >= 5', (S.b.abs() >= 5).values)):
            for flab, usethr in (('flux >= E_w3', True), ('S/N >= 3 only', False)):
                Sb = S[bm]
                cnt = np.zeros(len(edges) - 1)
                for s, t in zip(Sb.source_id, Sb[thrcol]):
                    g = G.get(s)
                    if g is None:
                        continue
                    m = g.F3 >= max(t, 0) if usethr else np.ones(len(g), bool)
                    cnt += np.histogram(g.dist_as[m], bins=edges)[0]
                ann = cnt[(np.array(edges[:-1]) >= RIN)].sum()
                area_b = np.pi * (np.array(edges[1:]) ** 2 - np.array(edges[:-1]) ** 2)
                dens = cnt / (len(Sb) * area_b)
                ref = ann / (len(Sb) * AREA)
                for j in range(len(cnt)):
                    rows.append(dict(set=lab, subset=blab, flux_floor=flab, n_systems=len(Sb), r_lo=edges[j], r_hi=edges[j + 1], N=int(cnt[j]), density_per_arcsec2=dens[j],
                                     ratio_to_annulus=dens[j] / ref if ref > 0 else np.nan,
                                     ratio_err=(np.sqrt(cnt[j]) / (len(Sb) * area_b[j]) / ref) if ref > 0 else np.nan))
    RP = pd.DataFrame(rows); RP.to_csv(f'{O}/blend_radial.csv', index=False, float_format='%.5g')
    for lab in ('excess898', 'control898', 'skycontrol898'):
        for flab in ('flux >= E_w3', 'S/N >= 3 only'):
            for blab in ('all', 'target W3 < 8 mag', 'target W3 >= 8 mag', '|b| < 5', '|b| >= 5'):
                x = RP[(RP.set == lab) & (RP.flux_floor == flab) & (RP.subset == blab)]
                say(f'radial profile, {lab}, {flab}, {blab} (n = {int(x.n_systems.iloc[0])}): density / density(30-180") by r bin ["]: ' +
                    '; '.join(f'{r.r_lo:g}-{r.r_hi:g}: {r.ratio_to_annulus:.2f}+-{r.ratio_err:.2f} (N={r.N})' for r in x.itertuples()))

    # bright W3 sources inside the fields: density of fainter sources around them (excluding the target)
    Aall = A.merge(pd.concat([Ee[['source_id', 'thr_Jy']].assign(sid=Ee.source_id), Cc[['source_id', 'thr_Jy']].assign(sid=Cc.source_id), Cs[['source_id', 'thr_Jy']].assign(sid=Cs.source_id)])[['sid', 'thr_Jy']], on='sid')
    bedges = [0, 6, 12, 20, 30, 45, 60]
    brows = []
    for lab, wmax in (('W3 < 4', 4.0), ('4 <= W3 < 6', 6.0)):
        wmin = 0.0 if wmax == 4.0 else 4.0
        Bs = Aall[(Aall.w3mpro < wmax) & (Aall.w3mpro >= wmin) & (Aall.dist_as >= 30) & (Aall.dist_as <= 115)].drop_duplicates('designation')
        cnt = np.zeros(len(bedges) - 1); cntf = np.zeros(len(bedges) - 1); area = np.pi * (np.array(bedges[1:]) ** 2 - np.array(bedges[:-1]) ** 2)
        nB = 0; exp = np.zeros(len(bedges) - 1); expf = np.zeros(len(bedges) - 1); flag = np.zeros(len(bedges) - 1)
        for r in Bs.itertuples():
            g = G[r.sid]
            fld = g[(g.dist_as >= RIN) & (g.dist_as <= ROUT)]
            fld_thr = fld[fld.F3 >= max(r.thr_Jy, 0)]
            dx = (g.ra.values - r.ra) * np.cos(np.radians(r.dec)) * 3600.0; dy = (g.dec.values - r.dec) * 3600.0
            d = np.hypot(dx, dy)
            sel = (g.designation.values != r.designation) & (d > 0.5)
            h = np.histogram(d[sel & (g.F3.values >= max(r.thr_Jy, 0))], bins=bedges)[0]
            hs = np.histogram(d[sel], bins=bedges)[0]
            hf = np.histogram(d[sel & g.w3flag.values], bins=bedges)[0]
            cnt += h; cntf += hs; flag += hf; nB += 1
            exp += len(fld_thr) / AREA * area; expf += len(fld) / AREA * area
        for j in range(len(bedges) - 1):
            brows.append(dict(bright=lab, n_bright=nB, r_lo=bedges[j], r_hi=bedges[j + 1], N_flux_ge_Ew3=int(cnt[j]), expected_flux_ge_Ew3=exp[j],
                              ratio_flux_ge_Ew3=cnt[j] / exp[j] if exp[j] > 0 else np.nan, N_snr3=int(cntf[j]), expected_snr3=expf[j],
                              ratio_snr3=cntf[j] / expf[j] if expf[j] > 0 else np.nan, N_flagged=int(flag[j]),
                              flag_fraction=flag[j] / cntf[j] if cntf[j] > 0 else np.nan))
    BR = pd.DataFrame(brows); BR.to_csv(f'{O}/blend_brightstar.csv', index=False, float_format='%.5g')
    for lab, x in BR.groupby('bright', sort=False):
        say(f'bright-star profile ({lab}; {int(x.n_bright.iloc[0])} bright AllWISE W3 sources 30"-115" from the system, target excluded): observed / expected from the field density by distance ["]: ' +
            '; '.join(f'{r.r_lo:g}-{r.r_hi:g}: {r.ratio_snr3:.2f} (N={r.N_snr3}, exp {r.expected_snr3:.1f}; flux>=E_w3 {r.ratio_flux_ge_Ew3:.2f}; flagged {r.flag_fraction:.2f})' for r in x.itertuples()))
    # fraction of annulus area within 30" of a bright (W3 < 4) source
    open(f'{O}/blend_numbers.txt', 'w').write('\n'.join(log) + '\n')


if __name__ == '__main__':
    main()
