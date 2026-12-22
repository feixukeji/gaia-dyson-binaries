"""dysonv2 vetting, final classes (paper Method 'Is the excess on the star?').

Inputs : E_dr4.parquet (clean-excess systems; candidates = full | partial), the forced-photometry and injection results of v1 (out/sonnet/dysondr4vet/phot/*.jsonl,
         candidates that already had them) and of v2 (vet/phot/*.jsonl; preferred where both exist), SIMBAD (v1 dl/simbad.csv and vet/dl/simbad.csv).
Verdicts (criteria of dark_ls_check.py / dark_unwise_check.py, unchanged): LS = 'excess from neighbours' | 'excess on the star' | 'unclear' | 'not covered' | 'no LS match';
         unWISE = the first three.
Deciding verdict: LS where the LS verdict is not 'not covered', unWISE elsewhere (as in v1; 'no LS match' therefore decides, and is undetermined).
Class    : 'open: excess on the star'        deciding verdict 'on the star';
           'closed (neighbours, calibrated)' unWISE 'neighbours', LS not 'on the star', >= 50 own-scene injections and none attributed to neighbours;
           'open: neighbours, not calibrated' another neighbour verdict (LS or unWISE) that does not meet the closure rule;
           'open: undeterminable'            everything else.
Outputs  : vet_classes_dr4.csv (one row per candidate: the columns of E_dr4 except f95_*, the measured numbers, class, reason), injection_neighbours_v2.csv (one row per
           system with injections), counts_vet.json.   Usage: python -I dysonv2vet_report.py"""
import os, sys, glob, json
import numpy as np, pandas as pd

R = '/path/to/out/sonnet'
W = os.environ.get('DYSONV2_WORK', f'{R}/dysonv2')
V1 = f'{R}/dysondr4vet'
V2 = f'{W}/vet'
NB, ON, UN = 'excess from neighbours', 'excess on the star', 'unclear'
NINJ = 50
W3_JY = 31.674


def rd(d, kind, ver):
    rows = [json.loads(l) for f in sorted(glob.glob(f'{d}/{kind}_[0-9]*.jsonl')) for l in open(f) if l.strip()]
    D = pd.DataFrame(rows)
    if len(D):
        D['ver'] = ver
    return D


def num(x):
    if x is None:
        return np.nan
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def latest(kind):
    """key -> record with status ok; v2 preferred over v1; returns (dict of records, dict of failure statuses)"""
    ok, bad = {}, {}
    for d, ver in ((f'{V1}/phot', 'v1'), (f'{V2}/phot', 'v2')):
        for rec in rd(d, kind, ver).to_dict('records'):
            if rec.get('status') == 'ok':
                ok[rec['key']] = rec
            else:
                bad[rec['key']] = rec.get('status')
    return ok, bad


E = pd.read_parquet(f'{W}/E_dr4.parquet')
E = E[(E.full | E.partial).values].reset_index(drop=True)
E['cls'] = np.where(E.full, 'full', 'partial')
E = E.drop(columns=[c for c in E.columns if c.startswith('f95_')])
LS, LSbad = latest('ls')
UW, UWbad = latest('uw')
INJ = {}
for d, ver in ((f'{V1}/phot', 'v1'), (f'{V2}/phot', 'v2')):
    D = rd(d, 'inj', ver)
    if len(D):
        D = D[D.status == 'ok'].drop_duplicates(['key', 'A', 'i'], keep='last')
        for k, g in D.groupby('key'):
            INJ[k] = g
sim = []
for f in (f'{V1}/dl/simbad.csv', f'{V2}/dl/simbad.csv'):
    if os.path.exists(f):
        sim.append(pd.read_csv(f))
sim = pd.concat(sim).drop_duplicates('key', keep='last').set_index('key') if sim else pd.DataFrame(columns=['main_id', 'otype', 'sep_arcsec'])

rows, injrows = [], []
for r in E.itertuples():
    k = None if pd.isna(r.dr3_source_id) else int(r.dr3_source_id)
    l, u = LS.get(k), UW.get(k)
    lv = None if l is None else l['verdict']
    uv = None if u is None else u['verdict']
    o = dict(source_id=r.source_id, ls_verdict=lv or '', unwise_verdict=uv or '', phot_run=(u or l or {}).get('ver', ''), ls_table='', ls_type='', ls_sep=np.nan,
             ls_f3_mJy=np.nan, ls_f3_err_mJy=np.nan, ls_w1mw3=np.nan, ls_e_w1mw3=np.nan, ls_nb_share=np.nan, ls_n_nb8=np.nan,
             uw_f3_mJy=np.nan, uw_f3_err_mJy=np.nan, uw_f1_over_err=np.nan, uw_w1mw3=np.nan, uw_e_w1mw3=np.nan, uw_w1mw3_lo=np.nan, uw_w1mw3_hi=np.nan, uw_nb_share=np.nan,
             uw_n_nb8=np.nan, uw_chi3=np.nan, inj_n=0, inj_false_calls=np.nan, inj_false_A1=np.nan, inj_false_A05=np.nan)
    if l is not None:
        o['ls_table'] = l.get('ls', '')
        if lv in (NB, ON, UN):
            f, snr = num(l.get('f3_star_ls')), num(l.get('snr_w3_ls'))
            m = 1e3 * W3_JY * 10 ** (-0.4 * (22.5 - 5.174))          # LS AB nanomaggies -> mJy (W3 Vega zero point; Vega - AB offset 5.174 mag)
            o.update(ls_type=l.get('type', ''), ls_sep=num(l.get('sep')), ls_f3_mJy=f * m, ls_f3_err_mJy=abs(f / snr) * m if (np.isfinite(snr) and snr != 0) else np.nan,
                     ls_w1mw3=num(l.get('w1mw3_ls')), ls_e_w1mw3=num(l.get('e_ls')), ls_nb_share=num(l.get('nb_frac_of_excess')), ls_n_nb8=num(l.get('n_nb8')))
    if u is not None and uv in (NB, ON, UN):
        f1, e1, f3, e3 = (num(u.get(x)) for x in ('f1', 'e1', 'f3', 'e3'))
        m = 1e3 * W3_JY * 10 ** (-0.4 * 22.5)
        o.update(uw_f3_mJy=f3 * m, uw_f3_err_mJy=e3 * m, uw_f1_over_err=f1 / e1 if e1 else np.nan, uw_w1mw3=num(u.get('w1mw3_unwise')),
                 uw_e_w1mw3=1.0857 * np.hypot(e1 / f1, e3 / f3) if (f1 and f3) else np.nan, uw_w1mw3_lo=num(u.get('w1mw3_lo')), uw_w1mw3_hi=num(u.get('w1mw3_hi')),
                 uw_nb_share=num(u.get('nb_frac_of_excess')), uw_n_nb8=num(u.get('n_nb8')), uw_chi3=num(u.get('chi3')))
    g = INJ.get(k)
    if g is not None:
        fc = g.verdict == NB
        o.update(inj_n=int(len(g)), inj_false_calls=int(fc.sum()), inj_false_A1=int(fc[g.A == 1.0].sum()), inj_false_A05=int(fc[g.A == 0.5].sum()))
    # ---- class
    if lv is None:
        dv, src = None, 'none'
    elif lv != 'not covered':
        dv, src = lv, 'LS'
    else:
        dv, src = uv, 'unWISE'
    closed = uv == NB and lv is not None and lv != ON and o['inj_n'] >= NINJ and o['inj_false_calls'] == 0
    if dv == ON:
        cl, why = 'open: excess on the star', f'{src}: on the star'
    elif closed:
        cl, why = 'closed (neighbours, calibrated)', f'unWISE neighbours, LS {lv}, 0 of {o["inj_n"]} injections attributed to neighbours'
    elif NB in (lv, uv):
        cl = 'open: neighbours, not calibrated'
        w_ = []
        if uv != NB:
            w_.append(f'unWISE {uv or "no result"}')
        if lv == ON:
            w_.append('LS on the star')
        if uv == NB and o['inj_n'] < NINJ:
            w_.append(f'{o["inj_n"]} of {NINJ} injections')
        if o['inj_n'] >= NINJ and o['inj_false_calls'] > 0:
            w_.append(f'{int(o["inj_false_calls"])} of {o["inj_n"]} injections attributed to neighbours')
        why = f'LS {lv}; ' + '; '.join(w_)
    else:
        cl = 'open: undeterminable'
        why = f'{src}: {dv}' if dv is not None else f'no result (LS {LSbad.get(k)}; unWISE {UWbad.get(k)})'
    o.update(deciding_source=src, deciding_verdict=dv or '', w1mw3=o['ls_w1mw3'] if src == 'LS' else o['uw_w1mw3'], e_w1mw3=o['ls_e_w1mw3'] if src == 'LS' else o['uw_e_w1mw3'])
    op = cl.startswith('open')
    o.update(simbad_queried=bool(k in sim.index), simbad_main_id=sim.main_id.get(k, '') if op else '', simbad_otype=sim.otype.get(k, '') if op else '')
    o['class'], o['reason'] = cl, why
    rows.append(o)
    if g is not None:
        injrows.append(dict(source_id=r.source_id, dr3_source_id=k, ver=g.ver.iloc[0], ls_verdict=lv, unwise_verdict=uv, n=o['inj_n'], false_calls=o['inj_false_calls'],
                            false_A1=o['inj_false_A1'], false_A05=o['inj_false_A05'], n_on_star=int((g.verdict == ON).sum()), n_unclear=int((g.verdict == UN).sum()), **{'class': cl}))

X = pd.DataFrame(rows)
V = E.merge(X, on='source_id', how='left')
assert len(V) == len(E)
V.to_csv(f'{W}/vet_classes_dr4.csv', index=False)
I = pd.DataFrame(injrows); I.to_csv(f'{W}/injection_neighbours_v2.csv', index=False)
hib = np.abs(V.b.values) > 10
nbv = (V.ls_verdict == NB) | (V.unwise_verdict == NB)
C = dict(n_candidates=int(len(V)), classes={k: int(v) for k, v in V['class'].value_counts().items()}, classes_b10={k: int(v) for k, v in V[hib]['class'].value_counts().items()},
         classes_by_cls={k: {c: int(n) for c, n in g['class'].value_counts().items()} for k, g in V.groupby('cls')},
         ls_verdict={str(k): int(v) for k, v in V.ls_verdict.value_counts().items()}, unwise_verdict={str(k): int(v) for k, v in V.unwise_verdict.value_counts().items()},
         ls_x_unwise={f'{a} | {b}': int(n) for (a, b), n in V.groupby(['ls_verdict', 'unwise_verdict']).size().items()},
         n_neighbour_verdict=int(nbv.sum()), n_neighbour_with_50=int((nbv & (V.inj_n >= NINJ)).sum()),
         neighbour_without_50=V[nbv & (V.inj_n < NINJ)].source_id.tolist(),
         inj_systems_neighbour=int((nbv & (V.inj_n > 0)).sum()), inj_trials=int(V[nbv].inj_n.sum()), inj_false=int(np.nansum(V[nbv].inj_false_calls)),
         inj_systems_with_false=int((nbv & (V.inj_false_calls > 0)).sum()), phot_run={str(k): int(v) for k, v in V.phot_run.value_counts().items()},
         n_no_result=int((V.deciding_source == 'none').sum()), n_no_unwise=int((V.unwise_verdict == '').sum()), n_no_ls=int((V.ls_verdict == '').sum()))
json.dump(C, open(f'{W}/counts_vet.json', 'w'), indent=1)
print(json.dumps(C, indent=1))
