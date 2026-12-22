"""dysonv2 step 1: Gaia DR4 stars without an orbital solution (photosphere calibration and control sample) with the DR3 best-neighbour AllWISE match.

Selection (archive side): gaiadr4.gaia_source with parallax_over_error > 10, ruwe < 1.4 inside a set of sky tiles.  A tile is a pair of adjacent
level-5 HEALPix pixels (12,288 pixels of 3.36 deg2; the pair index is source_id >> 50, 6,144 pairs of 6.7 deg2), i.e. ONE CONTIGUOUS source_id RANGE.
The tiles are taken in the order of a seeded random permutation (numpy default_rng(20261217)), so every prefix of the list is a random subset of the sky.
Sources that have a row in gaiadr4.nss_two_body_orbit, nss_two_body_orbit_supp or nss_multiple_orbits (any solution type) are removed locally (ids paged from the archive).
WHY TILES AND NOT random_index (the first version of this script): a query that selects rows by random_index reads rows scattered over the whole table; on
2026-12-17/18 its server time was ~8 s per output column per 40,000 rows (4 columns 33 s, 6 columns 50 s, 9 columns > 60 s; one 67-row range with 16 columns also > 60 s),
so every query of the full column list exceeded the anonymous execution limit of 60 s (job phase ABORTED, message 'Maximum execution time (60 s) reached').
The same 19 columns for one contiguous tile of 8,368 stars take 2.7 s (14 s with the ap_xp join).  Diagnostics: out/sonnet/dysonv2/diag/, scripts/dysonv2_tapdiag.py.
The random_index of every star is kept as a column.
Columns follow out/sonnet/dysondr4/nss_wise_dr4.parquet (same names where they exist): gaia_source columns as the 'nss' query of dysondr4_fetch.py
(without the orbit columns), ap_xp columns as its 'apo' query plus ag_gspphot_lower/upper and ebpminrp_gspphot_lower/upper (A_G and E(BP-RP) errors),
the closest DR3 counterpart (dr3_neighbourhood; smallest angular distance, ties: probable_match, smaller |magnitude difference|) and the AllWISE
photometry of its best neighbour (gaiadr3.allwise_best_neighbour, gaiadr1.allwise_original_valid).  New column: random_index.
Per tile three queries (gs = gaia_source LEFT JOIN ap_xp; nb = dr3_neighbourhood; wi = best-neighbour AllWISE; a single query with all joins is ABORTED).
Stop rule: after every tile the number of 'eligible' stars (no orbit, AllWISE match closer than 1 arcsec, main-sequence primary:
not (M_G,0 < 3.5 and BP-RP > 0.95) and not log g < 3.6; A_G = 0 where missing) is counted on the assembled table of the tile; the download stops at the first
tile where that number is >= STAR_TARGET (default 6,000,000).
Archive transport: anonymous async TAP, one sequential stream, generic User-Agent; the anonymous limits (60 s, 50,000 rows) are handled as in
dysondr4_fetch.py (a range that aborts or is truncated is split in two; a range of one source_id that fails is an error).  While the archive is unavailable
(HTML page instead of a job) the script waits (poll every 15 min) and continues; every part is cached, the run is resumable.
Usage: dysonv2_fetch_stars.py [extra|download|merge|all|extra,download]   (default all: extra = A_G errors of the DR4 and DR3 orbit tables, then download, then merge)
Outputs (out/sonnet/dysonv2/): dl_stars/ (parts, id lists, progress.log), stars_noorbit.parquet, stars_noorbit_info.json, STARS_READY (written when the table is complete),
extra_dr4.parquet (source_id, nss_solution_type, ag_gspphot_lower/upper, ebpminrp_gspphot_lower/upper), extra_dr3.parquet."""
import io, json, os, sys, time
import numpy as np, pandas as pd, requests

R = '/path/to/out'
O = f'{R}/sonnet/dysonv2'
DL = f'{O}/dl_stars'
B = 'https://gea.esac.esa.int/tap-server/tap'
TARGET = int(os.environ.get('STAR_TARGET', 6_000_000))
CUTS = 'g.parallax_over_error > 10 AND g.ruwe < 1.4'
NPAIR = 6144                                           # level-5 pixel pairs (source_id >> 50)
SEED = 20261217
for d in ('part', 'ids', 'extra'):
    os.makedirs(f'{DL}/{d}', exist_ok=True)

GS = [('source_id', 'g', 'source_id'), ('random_index', 'g', 'random_index'), ('ra', 'g', 'ra'), ('dec', 'g', 'dec'), ('l', 'g', 'l'), ('b', 'g', 'b'),
      ('parallax', 'g', 'parallax'), ('parallax_error', 'g', 'parallax_error'), ('pmra', 'g', 'pmra'), ('pmdec', 'g', 'pmdec'), ('ruwe', 'g', 'ruwe'),
      ('gmag', 'g', 'phot_g_mean_mag'), ('bp_rp', 'g', 'bp_rp'), ('radial_velocity', 'g', 'radial_velocity'),
      ('phot_variable_flag', 'g', 'phot_variable_flag'), ('p_star', 'g', 'classprob_dsc_combmod_star'), ('ag_adopt', 'g', 'ag'),
      ('logg_adopt', 'g', 'logg'), ('ap_origin', 'g', 'ap_origin'),
      ('mass_flame', 'ap', 'mass_flame'), ('lum_flame', 'ap', 'lum_flame'), ('age_flame', 'ap', 'age_flame'), ('evolstage_flame', 'ap', 'evolstage_flame'),
      ('teff_gspphot', 'ap', 'teff_gspphot'), ('logg_gspphot', 'ap', 'logg_gspphot'), ('mh_gspphot', 'ap', 'mh_gspphot'), ('ag_gspphot', 'ap', 'ag_gspphot'),
      ('ag_gspphot_lower', 'ap', 'ag_gspphot_lower'), ('ag_gspphot_upper', 'ap', 'ag_gspphot_upper'),
      ('ebpminrp_gspphot', 'ap', 'ebpminrp_gspphot'), ('ebpminrp_gspphot_lower', 'ap', 'ebpminrp_gspphot_lower'),
      ('ebpminrp_gspphot_upper', 'ap', 'ebpminrp_gspphot_upper'), ('ew_ha', 'ap', 'ew_espels_halpha')]
NB = [('source_id', 'n', 'source_id'), ('dr3_source_id', 'n', 'dr3_source_id'), ('dr3_sep', 'n', 'angular_distance'),
      ('dr3_dmag', 'n', 'magnitude_difference'), ('dr3_pmprop', 'n', 'proper_motion_propagation'), ('dr3_probable', 'n', 'probable_match')]
WI = [('source_id', 'n', 'source_id'), ('dr3_source_id', 'n', 'dr3_source_id'), ('wise_sep', 'x', 'angular_distance'),
      ('wise_nn', 'x', 'number_of_neighbours'), ('w1mpro', 'w', 'w1mpro'), ('w1mpro_error', 'w', 'w1mpro_error'), ('w2mpro', 'w', 'w2mpro'),
      ('w2mpro_error', 'w', 'w2mpro_error'), ('w3mpro', 'w', 'w3mpro'), ('w3mpro_error', 'w', 'w3mpro_error'), ('w4mpro', 'w', 'w4mpro'),
      ('w4mpro_error', 'w', 'w4mpro_error'), ('cc_flags', 'w', 'cc_flags'), ('ext_flag', 'w', 'ext_flag'), ('ph_qual', 'w', 'ph_qual'),
      ('var_flag', 'w', 'var_flag')]
STR = {'phot_variable_flag', 'ap_origin', 'cc_flags', 'ph_qual', 'var_flag', 'nss_solution_type'}
TABLES = {'g': 'gaiadr4.gaia_source', 'ap': 'gaiadr4.ap_xp', 'n': 'gaiadr4.dr3_neighbourhood', 'x': 'gaiadr3.allwise_best_neighbour',
          'w': 'gaiadr1.allwise_original_valid'}


def sel(cols):
    return ', '.join(f'{t}.{c} AS {a}' if a != c else f'{t}.{c}' for a, t, c in cols)


def rng(a, b):
    return f'g.source_id >= {a} AND g.source_id < {b} AND {CUTS}'


QUERY = {
    'gs': lambda a, b: (f'SELECT {sel(GS)} FROM gaiadr4.gaia_source AS g LEFT OUTER JOIN gaiadr4.ap_xp AS ap ON ap.source_id = g.source_id WHERE {rng(a, b)}'),
    'nb': lambda a, b: (f'SELECT {sel(NB)} FROM gaiadr4.gaia_source AS g JOIN gaiadr4.dr3_neighbourhood AS n ON n.source_id = g.source_id WHERE {rng(a, b)}'),
    'wi': lambda a, b: (f'SELECT {sel(WI)} FROM gaiadr4.gaia_source AS g JOIN gaiadr4.dr3_neighbourhood AS n ON n.source_id = g.source_id '
                        f'JOIN gaiadr3.allwise_best_neighbour AS x ON x.source_id = n.dr3_source_id '
                        f'JOIN gaiadr1.allwise_original_valid AS w ON w.allwise_oid = x.allwise_oid WHERE {rng(a, b)}'),
}
S = requests.Session()
S.headers['User-Agent'] = 'tap-client/1.0'
LOG = open(f'{DL}/progress.log', 'a')


def log(*a):
    s = time.strftime('%Y-%m-%d %H:%M:%S ') + ' '.join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + '\n'); LOG.flush()


def archive_up():
    try:
        r = S.post(B + '/async', data=dict(REQUEST='doQuery', LANG='ADQL', FORMAT='csv', PHASE='RUN', QUERY='SELECT TOP 1 source_id FROM gaiadr4.gaia_source'),
                   allow_redirects=False, timeout=(10, 60))
        return r.headers.get('Location') is not None
    except Exception:
        return False


def wait_up():
    n = 0
    while not archive_up():
        if n % 4 == 0:
            log('archive unavailable; waiting (poll every 15 min)')
        n += 1; time.sleep(900)


def job(q, dtype=None):
    """one async query; (DataFrame | None, status); None with 'ABORTED' = execution time exceeded"""
    for k in range(8):
        try:
            r = S.post(B + '/async', data=dict(REQUEST='doQuery', LANG='ADQL', FORMAT='csv', PHASE='RUN', QUERY=q), allow_redirects=False, timeout=(10, 60))
            loc = r.headers.get('Location')
            if loc is None:
                raise RuntimeError(f'no job location, HTTP {r.status_code}')
            while True:
                ph = S.get(loc + '/phase', timeout=(10, 60)).text.strip()
                if ph in ('COMPLETED', 'ERROR', 'ABORTED'):
                    break
                time.sleep(2)
            if ph == 'ABORTED':
                return None, 'ABORTED'
            if ph == 'ERROR':
                msg = S.get(loc, timeout=(10, 60)).text[:900].replace('\n', ' ')
                log('job ERROR:', msg[:400], '| query:', q[:200])
                if k >= 1:
                    raise RuntimeError('job ERROR (twice): ' + q[:200])
                time.sleep(60); continue
            res = S.get(loc + '/results/result', timeout=(10, 300))
            if res.status_code != 200:
                raise RuntimeError(f'result HTTP {res.status_code}')
            return pd.read_csv(io.BytesIO(res.content), dtype=dtype), 'COMPLETED'
        except Exception as e:
            log('retry', k, repr(e)[:300])
            if 'job ERROR (twice)' in repr(e):
                raise
            if 'no job location' in repr(e):
                wait_up()
            else:
                time.sleep(30 * (k + 1))
    raise RuntimeError('query failed after retries: ' + q[:200])


def fetch(name, a, b):
    """result of query `name` for source_id in [a, b): file cache, recursive split on abort / truncation"""
    f = f'{DL}/part/{name}_{a}_{b}.parquet'
    if os.path.exists(f):
        return pd.read_parquet(f)
    if os.path.exists(f + '.split'):
        m = (a + b) // 2
        return pd.concat([fetch(name, a, m), fetch(name, m, b)], ignore_index=True)
    t0 = time.time()
    d, st = job(QUERY[name](a, b), dtype={c: str for c in STR})
    if st != 'COMPLETED' or len(d) >= 50000:
        if b - a < 2:
            raise RuntimeError(f'cannot split [{a}, {b}) any further: {st}')
        open(f + '.split', 'w').write(st)
        log(f'split {name} [{a}, {b}) status {st} rows {0 if d is None else len(d)} after {time.time() - t0:.0f} s')
        m = (a + b) // 2
        return pd.concat([fetch(name, a, m), fetch(name, m, b)], ignore_index=True)
    d.to_parquet(f)
    log(f'{name} [{a}, {b}) {len(d)} rows {time.time() - t0:.0f} s') if os.environ.get('STAR_VERBOSE') else None
    time.sleep(1)
    return d


def trigger(name):
    """submit the downstream SLURM chain once (marker file): 'bc' after the extras, 'post' after STARS_READY"""
    mk = f'{DL}/trigger_{name}.done'
    if os.path.exists(mk):
        return
    import subprocess
    r = subprocess.run(['bash', f'/path/to/project/scripts/dysonv2_chain_{name}.sh'], capture_output=True, text=True, cwd='/tmp')
    log(f'trigger {name}: exit {r.returncode}; {r.stdout.strip()[-400:]} {r.stderr.strip()[-300:]}')
    if r.returncode == 0:
        open(mk, 'w').write(r.stdout)


def schema():
    f = f'{DL}/schema.csv'
    if not os.path.exists(f):
        names = ','.join(f"'{v}'" for v in TABLES.values())
        d, st = job(f'SELECT table_name, column_name, datatype FROM tap_schema.columns WHERE table_name IN ({names})')
        d.to_csv(f, index=False)
    return pd.read_csv(f)


def cast(D, cols):
    dt = {(r.table_name, r.column_name): r.datatype for r in schema().itertuples()}
    for a, t, c in cols:
        if a not in D.columns or a in STR:
            continue
        k = dt.get((TABLES[t], c))
        if k == 'float':
            D[a] = D[a].astype('float32')
        elif k == 'double':
            D[a] = D[a].astype('float64')
    return D


def nss_ids():
    """ids of every source with a row in the two-body / multiple-orbit solution tables (any type); cached"""
    f = f'{DL}/nss_ids.parquet'
    if os.path.exists(f):
        return pd.read_parquet(f).source_id.values
    out = []
    for tab in ('nss_two_body_orbit', 'nss_two_body_orbit_supp', 'nss_multiple_orbits', 'nss_multiple_orbits_supp'):
        last, k = 0, 0
        while True:
            p = f'{DL}/ids/{tab}_{k:04d}.parquet'
            if os.path.exists(p):
                ids = pd.read_parquet(p).source_id.values
            else:
                try:
                    d, st = job(f'SELECT TOP 49000 source_id FROM gaiadr4.{tab} WHERE source_id > {last} ORDER BY source_id')
                except RuntimeError as e:
                    log('id table failed', tab, repr(e)[:200]); break
                if st != 'COMPLETED':
                    break
                ids = d.source_id.values.astype('int64'); d.to_parquet(p); time.sleep(1)
            if len(ids) == 0:
                break
            out.append(ids); last = int(ids.max()); k += 1
            if len(ids) < 49000:
                break
        log('id list', tab, 'pages', k)
    ids = np.unique(np.concatenate(out))
    pd.DataFrame({'source_id': ids}).to_parquet(f)
    log('sources with an orbit / multiple-orbit solution:', len(ids))
    return ids


def giant(gs):
    ag = gs.ag_gspphot.fillna(0.0).values
    mg0 = gs.gmag.values + 5 * np.log10(gs.parallax.values / 100) - ag
    return ((mg0 < 3.5) & (gs.bp_rp.values > 0.95)) | (gs.logg_gspphot.values < 3.6)


def assemble(gs, nb, wi, nss):
    """one tile: stars without orbit, closest DR3 counterpart, its AllWISE photometry (left merges, one row per star)"""
    gs = cast(gs, GS).drop_duplicates('source_id'); nb = cast(nb, NB).drop_duplicates(['source_id', 'dr3_source_id'])
    wi = cast(wi, WI).drop_duplicates(['source_id', 'dr3_source_id'])
    gs = gs[~gs.source_id.isin(nss)]
    nb = nb.assign(n_dr3=nb.groupby('source_id').source_id.transform('size'), adm=nb.dr3_dmag.abs())
    nb = nb.sort_values(['source_id', 'dr3_sep', 'dr3_probable', 'adm'], ascending=[True, True, False, True]).drop_duplicates('source_id').drop(columns='adm')
    nb['dr3_source_id'] = nb.dr3_source_id.astype('Int64'); wi['dr3_source_id'] = wi.dr3_source_id.astype('Int64')
    D = gs.merge(nb, on='source_id', how='left').merge(wi, on=['source_id', 'dr3_source_id'], how='left')
    D['wise_sep'] = D.wise_sep.astype('float32')
    return D


def eligible(D):
    return int(((D.wise_sep < 1.0) & ~giant(D)).sum())


def tiles():
    """tile order: seeded permutation of the 6,144 level-5 pixel pairs; tile i = source_id range [q 2^50, (q + 1) 2^50)"""
    q = np.random.default_rng(SEED).permutation(NPAIR)
    return [(int(x) << 50, (int(x) + 1) << 50) for x in q]


def download():
    if os.path.exists(f'{O}/STARS_DOWNLOADED'):
        log('STARS_DOWNLOADED exists'); return
    wait_up()
    nss = nss_ids(); schema()
    T = tiles(); prog = f'{DL}/chunks.json'
    st = json.load(open(prog)) if os.path.exists(prog) else dict(ndone=0, n_el=0, ntot=0, n_after_nss=0)
    t0 = time.time(); n0 = st['ndone']
    while st['n_el'] < TARGET and st['ndone'] < len(T):
        a, b = T[st['ndone']]
        gs = fetch('gs', a, b); nb = fetch('nb', a, b); wi = fetch('wi', a, b)
        D = assemble(gs, nb, wi, nss)
        st['n_el'] += eligible(D); st['ntot'] += len(gs); st['n_after_nss'] += len(D); st['ndone'] += 1
        json.dump(st, open(prog, 'w'))
        if st['ndone'] % 5 == 0:
            el = (time.time() - t0) / 60
            log(f"tile {st['ndone']} of {len(T)}: stars {st['ntot']:,}, without orbit {st['n_after_nss']:,}, eligible {st['n_el']:,} of target {TARGET:,}; "
                f"{el:.1f} min this run, {el / max(st['ndone'] - n0, 1):.2f} min/tile")
    log('download complete', st)
    open(f'{O}/STARS_DOWNLOADED', 'w').write(json.dumps(st) + '\n')
    trigger('merge')


def merge():
    """assemble every downloaded tile -> stars_noorbit.parquet (+ info json, STARS_READY)"""
    if os.path.exists(f'{O}/STARS_READY'):
        log('STARS_READY exists'); return
    st = json.load(open(f'{DL}/chunks.json'))
    assert st['n_el'] >= TARGET, ('target not reached', st)
    nss = nss_ids(); schema(); T = tiles()[:st['ndone']]
    parts = [assemble(fetch('gs', a, b), fetch('nb', a, b), fetch('wi', a, b), nss) for a, b in T]
    D = pd.concat(parts, ignore_index=True).sort_values('source_id').reset_index(drop=True)
    assert D.source_id.is_unique
    n_el = eligible(D)
    assert n_el == st['n_el'], (n_el, st)
    D.to_parquet(f'{O}/stars_noorbit.parquet')
    info = dict(n_tiles=len(T), n_tiles_total=NPAIR, tile='pair of adjacent level-5 HEALPix pixels (source_id >> 50), seeded random permutation, seed %d' % SEED,
                sky_fraction=len(T) / NPAIR, n_stars_downloaded=st['ntot'], n_with_orbit_removed=st['ntot'] - len(D), n_stars=len(D),
                n_wise=int((D.wise_sep < 1).sum()), n_eligible=n_el, target=TARGET)
    json.dump(info, open(f'{O}/stars_noorbit_info.json', 'w'), indent=1)
    open(f'{O}/STARS_READY', 'w').write(json.dumps(info) + '\n')
    log('stars_noorbit.parquet written', info)
    trigger('post')


# ---------------------------------------------------------------- A_G / E(BP-RP) errors of the orbit tables (binary sample)
def extra():
    for tag in ('dr4', 'dr3'):
        f = f'{O}/extra_{tag}.parquet'
        if os.path.exists(f):
            continue
        if tag == 'dr4':
            sys.path.insert(0, '/path/to/project/scripts')
            import dysondr4_fetch as F1
            ch = list(F1.pages())
            TY = F1.TY
            q = lambda a, b: (f'SELECT DISTINCT o.source_id, o.solution_type AS nss_solution_type, ap.ag_gspphot_lower, ap.ag_gspphot_upper, ap.ebpminrp_gspphot_lower, '
                              f'ap.ebpminrp_gspphot_upper FROM gaiadr4.nss_two_body_orbit AS o JOIN gaiadr4.ap_xp AS ap ON ap.source_id = o.source_id '
                              f'WHERE o.solution_type IN {TY} AND o.source_id > {a} AND o.source_id <= {b}')
            rows = [(ch[i][0], ch[min(i + 1, len(ch) - 1)][1]) for i in range(0, len(ch), 2)]
        else:
            idf = f'{DL}/extra/dr3_ids.parquet'
            if os.path.exists(idf):
                ids = pd.read_parquet(idf).source_id.values
            else:
                ids = []; last = 0
                while True:
                    d, st = job(f'SELECT TOP 49000 source_id FROM gaiadr3.nss_two_body_orbit WHERE source_id > {last} ORDER BY source_id')
                    assert st == 'COMPLETED', st
                    if len(d) == 0:
                        break
                    ids.append(d.source_id.values.astype('int64')); last = int(ids[-1].max())
                    if len(d) < 49000:
                        break
                    time.sleep(1)
                ids = np.sort(np.unique(np.concatenate(ids)))
                pd.DataFrame({'source_id': ids}).to_parquet(idf); log('DR3 orbit ids', len(ids))
            bd = [0] + [int(ids[i]) for i in range(29999, len(ids), 30000)] + [int(ids[-1])]
            rows = [(a_, b_) for a_, b_ in zip(bd[:-1], bd[1:]) if b_ > a_]
            q = lambda a, b: (f'SELECT DISTINCT o.source_id, ap.ag_gspphot_lower, ap.ag_gspphot_upper, ap.ebpminrp_gspphot_lower, ap.ebpminrp_gspphot_upper '
                              f'FROM gaiadr3.nss_two_body_orbit AS o JOIN gaiadr3.astrophysical_parameters AS ap ON ap.source_id = o.source_id '
                              f'WHERE o.source_id > {a} AND o.source_id <= {b}')
        parts = []
        lim = int(os.environ.get('EXTRA_LIMIT', 0))
        for i, (a, b) in enumerate(rows):
            if lim and i >= lim:
                break
            pf = f'{DL}/extra/{tag}_{a}_{b}.parquet'
            if os.path.exists(pf):
                parts.append(pd.read_parquet(pf)); continue
            d = fetch_range(q(a, b), pf, (a, b), q)
            parts.append(d)
            if i % 10 == 0:
                log(f'extra {tag} {i + 1} of {len(rows)}')
        if lim:
            print(tag, 'test', [len(p) for p in parts]); print(parts[0].head(3).to_string()); continue
        X = pd.concat(parts, ignore_index=True)
        for c in X.columns:
            if c.endswith(('_lower', '_upper')):
                X[c] = X[c].astype('float32')
        X.to_parquet(f)
        log(f'extra_{tag}.parquet', len(X))
    if os.path.exists(f'{O}/extra_dr4.parquet') and os.path.exists(f'{O}/extra_dr3.parquet'):
        trigger('bc')


def fetch_range(qtext, pf, ab, qf):
    d, st = job(qtext, dtype={c: str for c in STR})
    if st != 'COMPLETED' or len(d) >= 50000:
        a, b = ab; m = (a + b) // 2
        if b - a < 2:
            raise RuntimeError(f'cannot split ({a}, {b}] any further: {st}')
        log(f'extra split ({a}, {b}] {st}')
        d = pd.concat([fetch_range(qf(a, m), pf + f'.{a}.{m}', (a, m), qf), fetch_range(qf(m, b), pf + f'.{m}.{b}', (m, b), qf)], ignore_index=True)
    d.to_parquet(pf); time.sleep(1)
    return d


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    ws = set(what.replace('all', 'extra,download,merge').split(','))
    if ws & {'extra', 'download'}:                  # one archive stream only: wait while another process of this script runs
        import fcntl
        LK = open(f'{DL}/.lock', 'w')
        while True:
            try:
                fcntl.flock(LK, fcntl.LOCK_EX | fcntl.LOCK_NB); break
            except OSError:
                log('another download stream holds the lock; waiting 5 min'); time.sleep(300)
        LK.write(f'{os.getpid()} {os.uname().nodename}\n'); LK.flush()
    for attempt in range(60):
        try:
            if 'extra' in ws:
                wait_up(); extra()
            if 'download' in ws:
                download()
            if 'merge' in ws:
                merge()
            break
        except Exception as e:
            log('failed', attempt, repr(e)[:300]); time.sleep(600)
    log('done', what)
