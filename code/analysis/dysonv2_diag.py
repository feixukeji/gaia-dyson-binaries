"""dysonv2 diagnostics of the candidates (clean excess, consistent with a complete or partial sphere; PENDING item 3).

Stages
  fetch : for every candidate (vet_classes_dr4.csv), from the CDS VizieR mirror at CfA (position lists, 200 per request; raw answers kept in vet/dl/diag/)
            AllWISE (II/328) within 3" at epoch 2010.5 (nb, na),
            Marton et al. 2019 (II/360, Gaia DR2 x AllWISE classifier) within 1" at epoch 2015.5,
            SPICY (J/ApJS/254/33/table1, whole table);
          SIMBAD (within 3") for the open candidates without a v1 SIMBAD answer (dysonv2vet_fetch_simbad.py on vet/open_for_simbad.csv).  Positions are propagated from the
          DR4 epoch 2017.5 with the DR4 proper motion.
  calc  : diag_dr4.csv (one row per candidate), diag_summary.json (on-star systems and dark-companion systems, all and |b| > 10 deg, against the whole binary sample),
          class3_consistent_dr4.csv (every class III system consistent with a sphere).
SPICY match: within 1" at epoch 2005.0 (Spitzer observations 2003-2010).  Marton membership: listed within 1" with probability LY (all WISE bands) or SY > 0.9.
H-alpha: ew_espels_halpha (column ew_ha; negative = emission).  L_fit / L_MS(M1) = ratio_best L_MS(M2) / L_MS(M1).
Usage : python -I dysonv2_diag.py fetch | missing <i> <n> | calc"""
import os, sys, io, json, time, subprocess
import numpy as np, pandas as pd
sys.path.insert(0, '/path/to/project/scripts')

W = '/path/to/out/sonnet/dysonv2'
V1 = '/path/to/out/sonnet/dysondr4vet'
D = f'{W}/vet/dl/diag'
URL = 'https://vizier.cfa.harvard.edu/viz-bin/asu-tsv'
BATCH = 200
CATS = dict(aw=('II/328/allwise', 2010.5, 3, 'AllWISE,RAJ2000,DEJ2000,W1mag,W2mag,W3mag,W4mag,nb,na'),
            mt=('II/360/catalog', 2015.5, 1, 'Source,RA_ICRS,DE_ICRS,LY,SY,LMS,LE,LEG'))


def cand():
    return pd.read_csv(f'{W}/vet_classes_dr4.csv', low_memory=False).sort_values('source_id').reset_index(drop=True)


def at_epoch(C, ep):
    dt = ep - 2017.5
    dec = C.dec.values + np.nan_to_num(C.pmdec.values) * dt / 3.6e6
    ra = C.ra.values + np.nan_to_num(C.pmra.values) * dt / 3.6e6 / np.cos(np.radians(C.dec.values))
    return ra % 360, dec


def post(text, ok, rounds=3, timeout=200):
    f = f'{D}/request_{os.getpid()}.txt'
    open(f, 'w').write(text)
    for i in range(rounds):
        r = subprocess.run(['curl', '-s', '-m', str(timeout), '-A', 'tap-client/1.0', '-X', 'POST', '--data-binary', f'@{f}', '-w', '\n%{http_code}', URL], capture_output=True)
        body, _, code = r.stdout.rpartition(b'\n')
        if r.returncode == 0 and code == b'200' and ok(body):
            return body
        time.sleep(20 * (i + 1))
    return None


def complete(b):
    return (b'#END#' in b[-200:] or b'#INFO' in b) and b'QUERY_STATUS=ERROR' not in b and b'#INFO\tError' not in b


def parse(body):
    """asu-tsv answer with one block per position -> DataFrame (all blocks have the same columns)"""
    rows, hdr = [], None
    lines = body.decode('utf-8', 'replace').splitlines()
    for i, l in enumerate(lines):
        if l.startswith('_q\t'):
            hdr = l.split('\t')
        elif hdr is not None and '\t' in l and l.split('\t')[0].strip().isdigit():
            rows.append([x.strip() for x in l.split('\t')])
    return pd.DataFrame(rows, columns=hdr) if rows else pd.DataFrame(columns=hdr or ['_q'])


def fetch_missing(i, n):
    """only the missing position batches, every n-th one starting with the i-th (two processes can share the work)"""
    C = cand()
    todo = [(key, k) for key in CATS for k in range(int(np.ceil(len(C) / BATCH))) if not os.path.exists(f'{D}/{key}_{k:03d}.tsv')][i::n]
    for key, k in todo:
        cat, ep, rad, cols = CATS[key]
        ra, dec = at_epoch(C, ep); sl = slice(k * BATCH, (k + 1) * BATCH)
        pos = '\n'.join(f'{a:010.6f}{b:+010.6f}' for a, b in zip(ra[sl], dec[sl]))
        body = post(f'-source={cat}\n-out.max=unlimited\n-out={cols}\n-out.add=_q\n-oc.form=d\n-c.rs={rad}\n-c=<<====L\n{pos}\n====L\n', complete)
        if body is None:
            print('FAILED', key, k, flush=True); continue
        open(f'{D}/{key}_{k:03d}.tsv', 'wb').write(body)
        print(key, k, len(parse(body)), time.strftime('%H:%M:%S'), flush=True)


def fetch():
    os.makedirs(D, exist_ok=True)
    C = cand()
    fail = []
    for key, (cat, ep, rad, cols) in CATS.items():
        ra, dec = at_epoch(C, ep)
        for k in range(int(np.ceil(len(C) / BATCH))):
            f = f'{D}/{key}_{k:03d}.tsv'
            if os.path.exists(f):
                continue
            sl = slice(k * BATCH, (k + 1) * BATCH)
            pos = '\n'.join(f'{a:010.6f}{b:+010.6f}' for a, b in zip(ra[sl], dec[sl]))
            text = f'-source={cat}\n-out.max=unlimited\n-out={cols}\n-out.add=_q\n-oc.form=d\n-c.rs={rad}\n-c=<<====L\n{pos}\n====L\n'
            body = post(text, complete)
            if body is None:
                fail.append(f'{key} {k}'); print('FAILED', key, k, flush=True); continue
            open(f, 'wb').write(body)
            print(key, k, len(parse(body)), time.strftime('%H:%M:%S'), flush=True)
            time.sleep(1)
    f = f'{D}/spicy.tsv'
    if not os.path.exists(f):
        body = post('-source=J/ApJS/254/33/table1\n-out.max=unlimited\n-out=SPICY,RA_ICRS,DE_ICRS,p1,p2,p3,class,Env,GaiaDR2\n', lambda b: len(b) > 1000000, timeout=600)
        if body is None:
            fail.append('spicy'); print('FAILED spicy', flush=True)
        else:
            open(f, 'wb').write(body)
    open(f'{D}/failed.log', 'w').write('\n'.join(fail) + ('\n' if fail else ''))
    # SIMBAD for open candidates that have no v1 answer
    v1 = pd.read_csv(f'{V1}/dl/simbad.csv') if os.path.exists(f'{V1}/dl/simbad.csv') else pd.DataFrame(columns=['key'])
    O = C[C['class'].str.startswith('open') & C.dr3_source_id.notna()]
    O = O[~O.dr3_source_id.astype('int64').isin(v1.key)]
    pd.DataFrame(dict(key=O.dr3_source_id.astype('int64'))).to_csv(f'{W}/vet/open_for_simbad.csv', index=False)
    P = pd.read_csv(f'{W}/vet/positions.csv')
    P1 = pd.read_csv(f'{V1}/positions.csv')
    P = pd.concat([P, P1]).drop_duplicates('key')
    P.to_csv(f'{W}/vet/positions.csv', index=False)
    print('SIMBAD: open candidates without a v1 answer', len(O), '; without a position', int((~O.dr3_source_id.astype('int64').isin(P.key)).sum()), flush=True)
    miss = O[~O.dr3_source_id.astype('int64').isin(P.key)].dr3_source_id.astype('int64')
    pd.DataFrame(dict(key=O.dr3_source_id[~O.dr3_source_id.astype('int64').isin(miss)].astype('int64'))).to_csv(f'{W}/vet/open_for_simbad.csv', index=False)
    print('fetch finished; failed', len(fail))


def read_cat(key, C):
    out = []
    for k in range(int(np.ceil(len(C) / BATCH))):
        f = f'{D}/{key}_{k:03d}.tsv'
        if not os.path.exists(f):
            continue
        T = parse(open(f, 'rb').read())
        if len(T):
            T['row'] = k * BATCH + T['_q'].astype(int) - 1
            out.append(T)
    T = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=['row'])
    for c in T.columns:
        if c not in ('AllWISE', 'Source'):
            T[c] = pd.to_numeric(T[c], errors='coerce')
    return T


def calc():
    from scipy.spatial import cKDTree
    import dysonv2_lib as L
    C = cand(); n = len(C)
    have = {key: sorted(f for f in os.listdir(D) if f.startswith(key + '_') and f.endswith('.tsv')) for key in CATS}
    nb_exp = int(np.ceil(n / BATCH))
    for key in CATS:
        assert len(have[key]) == nb_exp, (key, len(have[key]), nb_exp)
    # AllWISE: the answer whose magnitudes equal the stored AllWISE values
    A = read_cat('aw', C)
    d1 = np.abs(A.W1mag.values - C.w1mpro.values[A.row.values]); d3 = np.abs(A.W3mag.values - C.w3mpro.values[A.row.values])
    A['dm'] = np.nan_to_num(d1, nan=9) + np.where(np.isnan(C.w3mpro.values[A.row.values]) & np.isnan(A.W3mag.values), 0, np.nan_to_num(d3, nan=9))
    A = A[A.dm < 0.005].sort_values(['row', 'dm']).drop_duplicates('row').set_index('row')
    out = C[['source_id', 'dr3_source_id', 'cls', 'class', 'b', 'l', 'ag_gspphot', 'ew_ha', 'phot_variable_flag', 'classIII', 'M1', 'M2', 'L2', 'ratio_best', 'T_best', 'chi2_best']].copy()
    ix = np.arange(n)
    out['allwise'] = A.AllWISE.reindex(ix).values
    out['nb'] = A.nb.reindex(ix).values; out['na'] = A.na.reindex(ix).values
    M = read_cat('mt', C)
    ra, dec = at_epoch(C, 2015.5)
    if len(M):
        M['sep'] = 3600 * np.hypot((M.RA_ICRS - ra[M.row]) * np.cos(np.radians(dec[M.row])), M.DE_ICRS - dec[M.row])
        M = M[M.sep <= 1.0].sort_values(['row', 'sep']).drop_duplicates('row').set_index('row')
    for c in ('LY', 'SY', 'LMS', 'LE', 'LEG'):
        out['marton_' + c] = M[c].reindex(ix).values if len(M) else np.nan
    out['marton_listed'] = np.isin(ix, M.index if len(M) else [])
    out['marton_yso'] = (out.marton_LY > 0.9) | (out.marton_SY > 0.9)
    txt = open(f'{D}/spicy.tsv', 'rb').read().decode().splitlines()
    rows = [l.split('\t') for l in txt if l and not l.startswith('#') and '\t' in l]
    S = pd.DataFrame([[x.strip() for x in r] for r in rows[1:] if r[0].strip().isdigit()], columns=rows[0])
    for c in ('RA_ICRS', 'DE_ICRS', 'p1', 'p2', 'p3'):
        S[c] = pd.to_numeric(S[c], errors='coerce')
    xyz = lambda r, d: np.c_[np.cos(np.radians(d)) * np.cos(np.radians(r)), np.cos(np.radians(d)) * np.sin(np.radians(r)), np.sin(np.radians(d))]
    ra5, de5 = at_epoch(C, 2005.0)
    dd, j = cKDTree(xyz(S.RA_ICRS.values, S.DE_ICRS.values)).query(xyz(ra5, de5))
    sep = np.degrees(dd) * 3600
    out['spicy'] = sep <= 1.0
    out['spicy_id'] = np.where(sep <= 1.0, S.SPICY.values[j], '')
    out['spicy_class'] = np.where(sep <= 1.0, S['class'].values[j], '')
    out['A_G'] = out.ag_gspphot.fillna(0.0); out['has_AG'] = out.ag_gspphot.notna()
    out['L_fit'] = out.ratio_best * out.L2
    out['L_fit_over_L1'] = out.L_fit / 10 ** L.logL_ms(out.M1.values.astype(float))
    out['halpha_emission'] = out.ew_ha < 0
    out['variable'] = out.phot_variable_flag == 'VARIABLE'
    out.to_csv(f'{W}/diag_dr4.csv', index=False)

    Q = pd.read_parquet(f'{W}/qs_dr4.parquet', columns=['source_id', 'b', 'ag_gspphot', 'ew_ha', 'phot_variable_flag', 'classIII'])
    Q['A_G'] = Q.ag_gspphot.fillna(0.0)

    def dist(X):
        ab = np.abs(X.b.values); ag = X.A_G.values
        e = X.ew_ha.values.astype(float); fe = np.isfinite(e)
        return dict(N=int(len(X)),
                    absb=dict(median=float(np.median(ab)), p16=float(np.percentile(ab, 16)), p84=float(np.percentile(ab, 84)), n_le5=int((ab <= 5).sum()), n_5_10=int(((ab > 5) & (ab <= 10)).sum()),
                              n_10_20=int(((ab > 10) & (ab <= 20)).sum()), n_gt20=int((ab > 20).sum())),
                    AG=dict(n_with=int(X.ag_gspphot.notna().sum()), median=float(np.median(X.ag_gspphot.dropna())), p16=float(np.percentile(X.ag_gspphot.dropna(), 16)),
                            p84=float(np.percentile(X.ag_gspphot.dropna(), 84)), n_gt05=int((X.ag_gspphot > 0.5).sum()), n_gt1=int((X.ag_gspphot > 1).sum())),
                    halpha=dict(n_with=int(fe.sum()), n_emission=int((e[fe] < 0).sum()), median=float(np.median(e[fe])) if fe.any() else None,
                                n_lt_m01=int((e[fe] < -0.1).sum()), n_lt_m03=int((e[fe] < -0.3).sum())),
                    variable=int((X.phot_variable_flag == 'VARIABLE').sum())) if len(X) else dict(N=0)

    def more(X):
        d = dist(X)
        if len(X):
            d.update(n_allwise_row=int(X.nb.notna().sum()), nb_gt1=int((X.nb > 1).sum()), na_1=int((X.na == 1).sum()), nb_gt1_or_na=int(((X.nb > 1) | (X.na == 1)).sum()),
                     spicy=int(X.spicy.sum()), marton_listed=int(X.marton_listed.sum()), marton_yso=int(X.marton_yso.sum()), marton_LY_gt05=int((X.marton_LY > 0.5).sum()),
                     spicy_or_marton=int((X.spicy | X.marton_yso).sum()), lfit_l1_median=float(np.median(X.L_fit_over_L1.dropna())), lfit_l1_p16=float(np.percentile(X.L_fit_over_L1.dropna(), 16)),
                     lfit_l1_p84=float(np.percentile(X.L_fit_over_L1.dropna(), 84)), n_classIII=int(X.classIII.astype(bool).sum()))
        return d

    on = out[out['class'] == 'open: excess on the star']
    c3 = out[out.classIII.astype(bool)]
    sm = dict(n_candidates=n, n_allwise_matched=int(out.nb.notna().sum()))
    for lab, X in (('onstar', on), ('candidates', out), ('undet', out[out['class'] == 'open: undeterminable']), ('classIII', c3)):
        sm[lab] = more(X); sm[lab + '_b10'] = more(X[np.abs(X.b) > 10])
    sm['sample'] = dist(Q); sm['sample_b10'] = dist(Q[np.abs(Q.b) > 10])
    sm['onstar_by_cls'] = {k: int(v) for k, v in on.cls.value_counts().items()}
    sm['classIII_by_class'] = {k: int(v) for k, v in c3['class'].value_counts().items()}
    json.dump(sm, open(f'{W}/diag_summary.json', 'w'), indent=1)

    cols = ['source_id', 'dr3_source_id', 'cls', 'class', 'reason', 'kind', 'nss_solution_type', 'ra', 'dec', 'l', 'b', 'period', 'period_error', 'eccentricity', 'a0', 'k1', 'significance',
            'plx', 'eplx', 'ruwe', 'M1', 'M2', 'M2_lo', 'A_mrf', 'eA_mrf', 'A_triple_max', 'L2', 'tmin', 'gmag', 'bp_rp', 'ag_gspphot', 'w1mpro', 'w1mpro_error', 'w2mpro', 'w2mpro_error',
            'w3mpro', 'w3mpro_error', 'w4mpro', 'w4mpro_error', 'ph_qual', 'cc_flags', 'wise_sep', 'E_w1', 'sE_w1', 'E_w2', 'sE_w2', 'E_w3', 'sE_w3', 'E_w4', 'sE_w4', 'z_w3', 'z_w4',
            'T_best', 'ratio_best', 'chi2_best', 'cons_T100', 'cons_T150', 'cons_T200', 'cons_T300', 'cons_T500', 'cons_T700', 'cons_T1000',
            'ls_verdict', 'unwise_verdict', 'ls_f3_mJy', 'ls_f3_err_mJy', 'ls_w1mw3', 'ls_e_w1mw3', 'ls_nb_share', 'uw_f3_mJy', 'uw_f3_err_mJy', 'uw_w1mw3', 'uw_e_w1mw3', 'uw_nb_share',
            'inj_n', 'inj_false_calls', 'simbad_main_id', 'simbad_otype']
    K = C[C.classIII.astype(bool)][[c for c in cols if c in C.columns]]
    K = K.merge(out[['source_id', 'nb', 'na', 'halpha_emission', 'ew_ha', 'variable', 'spicy', 'spicy_class', 'marton_LY', 'marton_SY', 'marton_yso', 'L_fit_over_L1']], on='source_id')
    K.sort_values('tmin').to_csv(f'{W}/class3_consistent_dr4.csv', index=False)
    print(json.dumps(sm, indent=1))
    print('class III consistent systems:', len(K), sm['classIII_by_class'])


if __name__ == '__main__':
    if sys.argv[1] == 'missing':
        fetch_missing(int(sys.argv[2]), int(sys.argv[3]))
    else:
        {'fetch': fetch, 'calc': calc}[sys.argv[1]]()
