"""dysondr4 step 1: download every Gaia DR4 two-body orbit of the types used by the dynamical Dyson-sphere test with the
source photometry, the FLAME / GSP-Phot parameters and the AllWISE photometry of the DR3 counterpart.
Copy of the data model of dark_fetch.py (DR3) for DR4.  Anonymous async TAP (https://gea.esac.esa.int/tap-server/tap), one
sequential request stream.  The anonymous executionDuration is 60 s and the row cap 50,000, so the sample is cut into
source_id ranges of ~CHUNK rows: the boundaries come from paging through the (cheap) id list of nss_two_body_orbit with
TOP/ORDER BY; each range is then fetched with four queries (all text below; nss per chunk, the others per pair of consecutive chunks):
  nss   : nss_two_body_orbit JOIN gaia_source                       (orbit elements, DR4 photometry/astrometry)
  apo   : nss_two_body_orbit LEFT JOIN ap_xp                        (FLAME mass, GSP-Phot A_G / log g / ...; semi_major_axis + error = the photocentre a0 of the
                                                                    Orbital / AstroSpectroSB1 rows, which have no Thiele-Innes columns in DR4)
  nb    : nss_two_body_orbit JOIN dr3_neighbourhood                 (DR4 -> DR3 source ids)
  wise  : ... JOIN dr3_neighbourhood JOIN gaiadr3.allwise_best_neighbour JOIN gaiadr1.allwise_original_valid
A range whose query is aborted (60 s) or truncated (50,000 rows) is split in two and retried.
Solution types: Orbital, AstroSpectroSB1, OrbitalAlternative (astrometric), SB1, EclipsingSpectroSB1 (spectroscopic).
Usage: python dysondr4_fetch.py            download (resumable), merge when complete, then submit the SLURM analysis chain (dysondr4_submit.sh)
       python dysondr4_fetch.py merge      merge the parts that are complete (whole pairs of chunks) -> nss_wise_dr4.parquet
Outputs (out/sonnet/dysondr4/): dl/pages, dl/part (raw parts), dl/counts.json, dl/progress.log, queries.txt, nss_wise_dr4.parquet.
Merged column names follow dark/nss_wise.parquet (DR3) so that dysondr4_dyson.py can read both."""
import io, json, os, sys, time
import numpy as np, pandas as pd, requests

R = '/path/to/out'
O = f'{R}/sonnet/dysondr4'
DL = f'{O}/dl'
B = 'https://gea.esac.esa.int/tap-server/tap'
ASTRO = ['Orbital', 'AstroSpectroSB1', 'OrbitalAlternative']
SB1 = ['SB1', 'EclipsingSpectroSB1']
TY = '(' + ','.join(f"'{t}'" for t in ASTRO + SB1) + ')'
CHUNK, PAGE = 15000, 49000
for d in ('pages', 'part'):
    os.makedirs(f'{DL}/{d}', exist_ok=True)

# alias -> (table alias, archive column)
NSS = [('source_id', 'o', 'source_id'), ('nss_solution_type', 'o', 'solution_type'), ('plx_o', 'o', 'parallax'), ('eplx_o', 'o', 'parallax_error'),
       ('ta', 'o', 'a_thiele_innes'), ('eta', 'o', 'a_thiele_innes_error'), ('tb', 'o', 'b_thiele_innes'), ('etb', 'o', 'b_thiele_innes_error'),
       ('tf', 'o', 'f_thiele_innes'), ('etf', 'o', 'f_thiele_innes_error'), ('tg', 'o', 'g_thiele_innes'), ('etg', 'o', 'g_thiele_innes_error'),
       ('period', 'o', 'period'), ('period_error', 'o', 'period_error'), ('eccentricity', 'o', 'eccentricity'),
       ('eccentricity_error', 'o', 'eccentricity_error'), ('k1', 'o', 'semi_amplitude_primary'), ('ek1', 'o', 'semi_amplitude_primary_error'),
       ('k2', 'o', 'semi_amplitude_secondary'), ('mass_ratio', 'o', 'mass_ratio'), ('inclination', 'o', 'inclination'),
       ('significance', 'o', 'significance'), ('goodness_of_fit', 'o', 'gof'), ('nss_flags', 'o', 'flags'),
       ('ra', 'g', 'ra'), ('dec', 'g', 'dec'), ('l', 'g', 'l'), ('b', 'g', 'b'), ('parallax', 'g', 'parallax'), ('parallax_error', 'g', 'parallax_error'),
       ('pmra', 'g', 'pmra'), ('pmdec', 'g', 'pmdec'), ('ruwe', 'g', 'ruwe'), ('gmag', 'g', 'phot_g_mean_mag'), ('bp_rp', 'g', 'bp_rp'),
       ('radial_velocity', 'g', 'radial_velocity'), ('phot_variable_flag', 'g', 'phot_variable_flag'),
       ('p_star', 'g', 'classprob_dsc_combmod_star'), ('ag_adopt', 'g', 'ag'), ('logg_adopt', 'g', 'logg'), ('ap_origin', 'g', 'ap_origin')]
AP = [('source_id', 'o', 'source_id'), ('mass_flame', 'ap', 'mass_flame'), ('lum_flame', 'ap', 'lum_flame'), ('age_flame', 'ap', 'age_flame'),
      ('evolstage_flame', 'ap', 'evolstage_flame'), ('teff_gspphot', 'ap', 'teff_gspphot'), ('logg_gspphot', 'ap', 'logg_gspphot'),
      ('mh_gspphot', 'ap', 'mh_gspphot'), ('ag_gspphot', 'ap', 'ag_gspphot'), ('ebpminrp_gspphot', 'ap', 'ebpminrp_gspphot'),
      ('ew_ha', 'ap', 'ew_espels_halpha')]
APO = [('source_id', 'o', 'source_id'), ('nss_solution_type', 'o', 'solution_type'), ('sma', 'o', 'semi_major_axis'), ('esma', 'o', 'semi_major_axis_error')] + AP[1:]
NB = [('source_id', 'n', 'source_id'), ('dr3_source_id', 'n', 'dr3_source_id'), ('dr3_sep', 'n', 'angular_distance'),
      ('dr3_dmag', 'n', 'magnitude_difference'), ('dr3_pmprop', 'n', 'proper_motion_propagation'), ('dr3_probable', 'n', 'probable_match')]
WI = [('source_id', 'n', 'source_id'), ('dr3_source_id', 'n', 'dr3_source_id'), ('wise_sep', 'x', 'angular_distance'),
      ('wise_nn', 'x', 'number_of_neighbours'), ('w1mpro', 'w', 'w1mpro'), ('w1mpro_error', 'w', 'w1mpro_error'), ('w2mpro', 'w', 'w2mpro'),
      ('w2mpro_error', 'w', 'w2mpro_error'), ('w3mpro', 'w', 'w3mpro'), ('w3mpro_error', 'w', 'w3mpro_error'), ('w4mpro', 'w', 'w4mpro'),
      ('w4mpro_error', 'w', 'w4mpro_error'), ('cc_flags', 'w', 'cc_flags'), ('ext_flag', 'w', 'ext_flag'), ('ph_qual', 'w', 'ph_qual'),
      ('var_flag', 'w', 'var_flag')]
TABLES = {'o': 'gaiadr4.nss_two_body_orbit', 'g': 'gaiadr4.gaia_source', 'ap': 'gaiadr4.ap_xp', 'n': 'gaiadr4.dr3_neighbourhood',
          'x': 'gaiadr3.allwise_best_neighbour', 'w': 'gaiadr1.allwise_original_valid'}


def sel(cols):
    return ', '.join(f'{t}.{c} AS {a}' if a != c else f'{t}.{c}' for a, t, c in cols)


def where(a, b):
    return f'WHERE o.solution_type IN {TY} AND o.source_id > {a} AND o.source_id <= {b}'


QUERY = {
    'nss': lambda a, b: (f'SELECT {sel(NSS)} FROM gaiadr4.nss_two_body_orbit AS o JOIN gaiadr4.gaia_source AS g ON g.source_id = o.source_id '
                         f'{where(a, b)}'),
    'apo': lambda a, b: (f'SELECT DISTINCT {sel(APO)} FROM gaiadr4.nss_two_body_orbit AS o LEFT OUTER JOIN gaiadr4.ap_xp AS ap ON ap.source_id = o.source_id '
                         f'{where(a, b)}'),
    'nb': lambda a, b: (f'SELECT DISTINCT {sel(NB)} FROM gaiadr4.nss_two_body_orbit AS o JOIN gaiadr4.dr3_neighbourhood AS n ON n.source_id = o.source_id '
                        f'{where(a, b)}'),
    'wise': lambda a, b: (f'SELECT DISTINCT {sel(WI)} FROM gaiadr4.nss_two_body_orbit AS o JOIN gaiadr4.dr3_neighbourhood AS n ON n.source_id = o.source_id '
                          f'JOIN gaiadr3.allwise_best_neighbour AS x ON x.source_id = n.dr3_source_id '
                          f'JOIN gaiadr1.allwise_original_valid AS w ON w.allwise_oid = x.allwise_oid {where(a, b)}'),
}
PAGEQ = lambda last: (f'SELECT TOP {PAGE} o.source_id FROM gaiadr4.nss_two_body_orbit AS o WHERE o.solution_type IN {TY} '
                      f'AND o.source_id > {last} ORDER BY o.source_id')
STR = {'nss_solution_type', 'phot_variable_flag', 'ap_origin', 'cc_flags', 'ph_qual', 'var_flag'}
BIGQ = ('apo', 'nb', 'wise')      # cheap per row: one query per pair of consecutive chunks (~30,000 rows); 'nss' per chunk
S = requests.Session()
S.headers['User-Agent'] = 'tap-client/1.0'
LOG = open(f'{DL}/progress.log', 'a')


def log(*a):
    s = time.strftime('%Y-%m-%d %H:%M:%S ') + ' '.join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + '\n'); LOG.flush()


def job(q, dtype=None, tmax=58):
    """run one async query; returns (DataFrame | None, status); None with 'ABORTED' = execution time exceeded"""
    for k in range(6):
        try:
            r = S.post(B + '/async', data=dict(REQUEST='doQuery', LANG='ADQL', FORMAT='csv', PHASE='RUN', QUERY=q), allow_redirects=False, timeout=(10, 60))
            loc = r.headers.get('Location')
            if loc is None:
                raise RuntimeError(f'no job location, HTTP {r.status_code}')
            t0 = time.time(); ph = ''
            while True:
                ph = S.get(loc + '/phase', timeout=(10, 60)).text.strip()
                if ph in ('COMPLETED', 'ERROR', 'ABORTED'):
                    break
                time.sleep(2)
            if ph == 'ABORTED':
                return None, 'ABORTED'
            if ph == 'ERROR':
                raise RuntimeError('job ERROR: ' + S.get(loc, timeout=(10, 60)).text[:600].replace('\n', ' '))
            res = S.get(loc + '/results/result', timeout=(10, 300))
            if res.status_code != 200:
                raise RuntimeError(f'result HTTP {res.status_code}')
            d = pd.read_csv(io.BytesIO(res.content), dtype=dtype)
            return d, 'COMPLETED'
        except Exception as e:
            log('retry', k, repr(e)[:300]); time.sleep(30 * (k + 1))
    raise RuntimeError('query failed after retries: ' + q[:200])


def fetch(name, a, b, depth=0):
    """result for (a, b]: file cache, split on abort / truncation"""
    f = f'{DL}/part/{name}_{a}_{b}.parquet'
    if os.path.exists(f):
        return pd.read_parquet(f)
    if os.path.exists(f + '.split'):
        m = (a + b) // 2
        return pd.concat([fetch(name, a, m, depth + 1), fetch(name, m, b, depth + 1)], ignore_index=True)
    t0 = time.time()
    d, st = job(QUERY[name](a, b), dtype={c: str for c in STR})
    if st != 'COMPLETED' or len(d) >= 50000:
        open(f + '.split', 'w').write(st)
        log(f'split {name} ({a}, {b}] status {st} rows {0 if d is None else len(d)} after {time.time() - t0:.0f} s')
        m = (a + b) // 2
        return pd.concat([fetch(name, a, m, depth + 1), fetch(name, m, b, depth + 1)], ignore_index=True)
    d.to_parquet(f)
    time.sleep(1)
    return d


def pages():
    """yield (a, b) chunk boundaries; id pages cached in dl/pages"""
    last, k = 0, 0
    while True:
        f = f'{DL}/pages/p{k:04d}.parquet'
        if os.path.exists(f):
            ids = pd.read_parquet(f).source_id.values
        else:
            d, st = job(PAGEQ(last))
            assert st == 'COMPLETED', st
            ids = d.source_id.values.astype('int64'); d.to_parquet(f)
            time.sleep(1)
        if len(ids) == 0:
            return
        ids = np.sort(ids)
        bounds = [last] + [int(ids[i]) for i in range(CHUNK - 1, len(ids), CHUNK)]
        if bounds[-1] != int(ids[-1]):
            bounds.append(int(ids[-1]))
        bounds = [bounds[0]] + [x for p, x in zip(bounds[:-1], bounds[1:]) if x > p]
        for a, b in zip(bounds[:-1], bounds[1:]):
            yield a, b
        last = int(ids[-1]); k += 1
        if len(ids) < PAGE:
            return


def chunks_done():
    out = []
    for a, b in pages():
        yield a, b


def counts():
    f = f'{DL}/counts.json'
    if os.path.exists(f):
        return json.load(open(f))
    c = {}
    for tab in ('nss_two_body_orbit', 'nss_two_body_orbit_supp'):
        d, st = job(f'SELECT solution_type, COUNT(*) AS n FROM gaiadr4.{tab} GROUP BY solution_type')
        c[tab] = dict(zip(d.solution_type, d.n.astype(int)))
    json.dump(c, open(f, 'w'), indent=1); return c


def schema():
    f = f'{DL}/schema.csv'
    if not os.path.exists(f):
        names = ','.join(f"'{v}'" for v in TABLES.values())
        d, st = job(f'SELECT table_name, column_name, datatype FROM tap_schema.columns WHERE table_name IN ({names})')
        d.to_csv(f, index=False)
    return pd.read_csv(f)


def cast(D, cols):
    """archive datatype -> pandas dtype (float -> float32 as in the VOTable products of dark_fetch.py, double -> float64)"""
    sc = schema()
    dt = {(r.table_name, r.column_name): r.datatype for r in sc.itertuples()}
    for a, t, c in cols:
        if a not in D.columns or a in STR:
            continue
        k = dt.get((TABLES[t], c))
        if k == 'float':
            D[a] = D[a].astype('float32')
        elif k == 'double':
            D[a] = D[a].astype('float64')
    return D


def pairs(rows):
    """super-ranges of two consecutive chunks (the last one single if the number of chunks is odd)"""
    return [(rows[i][0], rows[min(i + 1, len(rows) - 1)][1]) for i in range(0, len(rows), 2)]


def merge(rows):
    P = {'nss': [fetch('nss', a, b) for a, b in rows]}
    for n in BIGQ:
        P[n] = [fetch(n, a, b) for a, b in pairs(rows)]
    A = cast(pd.concat(P['nss'], ignore_index=True), NSS).drop_duplicates(['source_id', 'nss_solution_type'])
    Ao = cast(pd.concat(P['apo'], ignore_index=True), APO)
    Ob = Ao[['source_id', 'nss_solution_type', 'sma', 'esma']].drop_duplicates(['source_id', 'nss_solution_type'])
    Ap = Ao.drop(columns=['nss_solution_type', 'sma', 'esma']).drop_duplicates('source_id')
    Nb = cast(pd.concat(P['nb'], ignore_index=True), NB).drop_duplicates(['source_id', 'dr3_source_id'])
    W = cast(pd.concat(P['wise'], ignore_index=True), WI).drop_duplicates(['source_id', 'dr3_source_id'])
    # closest DR3 counterpart: smallest angular distance (ties: probable_match first, then smaller |magnitude difference|)
    Nb['n_dr3'] = Nb.groupby('source_id').source_id.transform('size')
    Nb = Nb.assign(adm=Nb.dr3_dmag.abs()).sort_values(['source_id', 'dr3_sep', 'dr3_probable', 'adm'], ascending=[True, True, False, True])
    Nc = Nb.drop_duplicates('source_id').drop(columns='adm')
    Nc['dr3_source_id'] = Nc.dr3_source_id.astype('Int64'); W['dr3_source_id'] = W.dr3_source_id.astype('Int64')   # exact ids with missing matches
    A = A.merge(Ob, on=['source_id', 'nss_solution_type'], how='left')
    D = A.merge(Ap, on='source_id', how='left').merge(Nc, on='source_id', how='left').merge(W, on=['source_id', 'dr3_source_id'], how='left')
    for a, t, c in WI:                      # left merge turns the archive types into NaN-capable ones
        if a in ('wise_sep',):
            D[a] = D[a].astype('float32')
    return D


def main():
    c = counts()
    log('archive counts', json.dumps(c['nss_two_body_orbit']))
    open(f'{O}/queries.txt', 'w').write(
        'Anonymous async TAP https://gea.esac.esa.int/tap-server/tap ; <a>, <b> = source_id range (a, b]\n\n' +
        '\n\n'.join(f'[{n}]\n{QUERY[n]("<a>", "<b>")}' for n in QUERY) + f'\n\n[id pages]\n{PAGEQ("<last>")}\n\n[counts]\n'
        'SELECT solution_type, COUNT(*) AS n FROM gaiadr4.nss_two_body_orbit GROUP BY solution_type  (also nss_two_body_orbit_supp)\n')
    rows = []; t0 = time.time(); buf = []
    for i, (a, b) in enumerate(pages()):
        fetch('nss', a, b)
        rows.append((a, b)); buf.append((a, b))
        if len(buf) == 2:
            for n in BIGQ:
                fetch(n, buf[0][0], buf[1][1])
            buf = []
        if i % 10 == 0:
            log(f'chunk {i} ({a}, {b}] done; elapsed {(time.time() - t0) / 60:.1f} min')
    for n in BIGQ:                          # odd last chunk
        if buf:
            fetch(n, buf[0][0], buf[0][1])
    log('download complete', len(rows), 'chunks')
    if not os.environ.get('DYSONDR4_NO_SUBMIT'):      # SLURM chain: merge -> dyson -> eval / eff / injection -> compare -> summary
        import subprocess
        r = subprocess.run(['bash', '/path/to/project/scripts/dysondr4_submit.sh'], capture_output=True, text=True)
        log('submit', r.returncode, r.stdout.strip(), r.stderr.strip()[:300])


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'merge':
        ok = lambda n, a, b: os.path.exists(f'{DL}/part/{n}_{a}_{b}.parquet') or os.path.exists(f'{DL}/part/{n}_{a}_{b}.parquet.split')
        ch = []
        for a, b in pages():
            if not ok('nss', a, b):
                break
            ch.append((a, b))
        rows = []
        for i in range(0, len(ch), 2):              # whole pairs (or the single last chunk) with all their parts
            grp = ch[i:i + 2]
            a, b = grp[0][0], grp[-1][1]
            if not all(ok(n, a, b) for n in BIGQ):
                break
            rows += grp
        D = merge(rows); D.to_parquet(f'{O}/nss_wise_dr4.parquet')
        print('merged', len(D), 'rows from', len(rows), 'of', len(ch), 'chunks;', D.nss_solution_type.value_counts().to_dict(), flush=True)
    else:
        for attempt in range(30):                      # transient archive failures: retry the (resumable) download
            try:
                main(); break
            except Exception as e:
                log('main failed', attempt, repr(e)[:300]); time.sleep(600)
