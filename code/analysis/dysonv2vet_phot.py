"""dysonv2 vetting, forced photometry on the cached downloads (no network): per target (vet/targets.csv, key = the star's Gaia DR3 source_id)
  LS    dysonvet_ls.check() (criteria of dark_ls_check.py unchanged) on the cached Legacy Surveys cones (vet/dl/ls; DR10, DR9 when the DR10 cone is empty);
        a missing cone gives no result (never 'not covered');
  UW    dysonvet_unwise.check() (criteria of dark_unwise_check.py unchanged: unWISE AllWISE-epoch coadd W1 / W3 forced PSF photometry of the Gaia DR3 sources of
        the 95" cone, propagated to 2010.5, and of the CatWISE2020 sources without a Gaia counterpart within 2.5") on the cached cutouts and cones;
  INJ   own-scene injection for every neighbour verdict (LS or unWISE): into the system's own W3 cutout the W3 PSF model is added at the star's 2010.5 pixel position
        plus a uniform offset in [-0.5, 0.5] pixel per axis, with flux A x E3 (E3 = the star's AllWISE W3 excess flux over a W1 - W3 = 0.15 photosphere), nothing in W1;
        A = 1 and 0.5, 25 injections each; dysonvet_unwise.check() is rerun unchanged.  Seeds: numpy SeedSequence([20261213, key, 1000 A]).
Usage: dysonv2vet_phot.py <task> <ntask> (targets with index % ntask == task); outputs vet/phot/<ls|uw|inj>_<task>.jsonl (resumable)."""
import os, sys, json, time, gzip, io, warnings
from collections import namedtuple
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dysonv2vet_lib as L
import dysonv2vet_fetch_gaia as FG
import dysonv2vet_fetch_unwise as FU
import dark_unwise_check as U
import dysonvet_unwise as DU
import dysonvet_ls as DLS
from scipy.ndimage import shift as ndshift
warnings.filterwarnings('ignore')

CUT = f'{L.OUT}/dl/unwise_cut'
U.CUT = CUT
DL = f'{L.OUT}/dl'
PH = os.environ.get('DYSONV2VET_PH', f'{L.OUT}/phot'); os.makedirs(PH, exist_ok=True)
SEED = 20261213
AS = (1.0, 0.5)
NINJ = 25
FAILV = ('no Gaia sources', 'no unWISE cutout', 'star not in Gaia query')
C = namedtuple('C', 'source_id cls ra dec w1mpro w1mpro_error w3mpro w3mpro_error ls_verdict')

# ------------------------------------------------------------------ LS: cached cones instead of Data Lab
_cur = {'key': None}


def ls_cached(table, ra, dec, rad):
    f = f"{DL}/ls/{_cur['key']}_{'dr10' if 'dr10' in table else 'dr9'}.csv"
    if not os.path.exists(f):
        return None
    return pd.read_csv(f)


DLS.LSC.q = ls_cached
DLS.qr = lambda table, ra, dec, rad, rounds=5: ls_cached(table, ra, dec, rad)      # no retries / sleeps on the cache (missing cone -> None -> no result)


# ------------------------------------------------------------------ unWISE: cached cutouts, optional injection
_orig_cutout = U.cutout
_state = {'inj': None, 'cache': {}, 'w1': None}


def psf_image(band, x, y, shape):
    """the shifted, padded PSF stamp of forced() for a unit-flux source at pixel (x, y), placed in an image of the given shape"""
    ny, nx = shape
    P = U.PSF[band]; HALF = U.HALF
    ix, iy = int(np.round(x)), int(np.round(y))
    st = ndshift(P, (y - iy, x - ix), order=3, mode='constant')
    pad = HALF + 12
    m = np.zeros((ny + 2 * pad, nx + 2 * pad))
    y0, x0 = iy + pad - HALF, ix + pad - HALF
    m[y0:y0 + 2 * HALF + 1, x0:x0 + 2 * HALF + 1] = st
    return m[pad:pad + ny, pad:pad + nx]


def cutout_patched(ra, dec, band, size=61):
    d = f'{CUT}/{ra:.5f}_{dec:+.5f}_w{band}'
    if not FU.have(d):
        return None                                           # never download here
    k = (ra, dec, band)
    if k not in _state['cache']:
        _state['cache'][k] = _orig_cutout(ra, dec, band, size)
    cu = _state['cache'][k]
    inj = _state['inj']
    if band == 3 and inj is not None and cu is not None:
        edge, im, ivar, w = cu
        x, y = w.world_to_pixel_values(inj['ra'], inj['dec'])
        im2 = im + inj['flux'] * psf_image(3, x + inj['dx'], y + inj['dy'], im.shape)
        return edge, im2, ivar, w
    return cu


_orig_forced = U.forced


def forced_memo(im, ivar, w, src, band):
    """forced() unchanged; the W1 image is never modified by an injection, so its (deterministic) fit is computed once per system"""
    if band == 1 and _state['inj'] is not None and _state['w1'] is not None:
        return _state['w1']
    r = _orig_forced(im, ivar, w, src, band)
    if band == 1 and _state['inj'] is None:
        _state['w1'] = r
    return r


U.cutout = cutout_patched
U.forced = forced_memo


def cone_gaia(key, ra, dec):
    """Gaia DR3 sources within 95" of the DR3 position (NOIRLab Data Lab gaia_dr3 cone or VizieR I/355 cone, whichever was cached); returns (DataFrame, provider)"""
    f = f'{DL}/gaia_dl/{key}.csv.gz'; f2 = f'{DL}/gaia_esa/{key}.csv.gz'
    if os.path.exists(f) or os.path.exists(f2):
        G = pd.read_csv(f if os.path.exists(f) else f2); prov = 'datalab' if os.path.exists(f) else 'esa'
    else:
        f = f'{DL}/gaia/{key}.tsv.gz'
        if not os.path.exists(f):
            return None, None
        G = FG.parse(gzip.open(f).read()); prov = 'vizier'
    ra1, de1, ra0, de0 = np.radians(G.ra.values), np.radians(G.dec.values), np.radians(ra), np.radians(dec)
    a = np.sin((de1 - de0) / 2) ** 2 + np.cos(de1) * np.cos(de0) * np.sin((ra1 - ra0) / 2) ** 2
    sep = np.degrees(2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))) * 3600
    return G[sep <= 95.0].reset_index(drop=True), prov


def cone_catwise(key):
    f = f'{DL}/catwise/{key}.csv'
    return pd.read_csv(f) if os.path.exists(f) else None


def star_2010(G, key):
    """the star's position propagated to 2010.5 exactly as in dysonvet_unwise.check()"""
    g = G[G.source_id == key]
    if not len(g):
        return None
    dt = 2010.5 - 2016.0
    pmra = g.pmra.fillna(0.0).values[0]; pmdec = g.pmdec.fillna(0.0).values[0]
    ra = g.ra.values[0] + pmra * dt / 3.6e6 / np.cos(np.radians(g.dec.values[0])); dec = g.dec.values[0] + pmdec * dt / 3.6e6
    return float(ra), float(dec)


def e3_of(c):
    f3_all = 10 ** ((22.5 - c.w3mpro) / 2.5); f3_ph = 10 ** ((22.5 - (c.w1mpro - 0.15)) / 2.5)
    return f3_all - f3_ph


def clean(o):
    d = {}
    for k, v in o.items():
        if hasattr(v, 'item'):
            v = v.item()
        if isinstance(v, float):
            v = None if np.isnan(v) else (('inf' if v > 0 else '-inf') if np.isinf(v) else v)
        d[k] = v
    return d


def run_target(t, P, out):
    key = int(t.key)
    r = P.loc[key]
    ra, dec = float(r.ra), float(r.dec)
    _cur['key'] = key
    _state['cache'] = {}; _state['w1'] = None; _state['inj'] = None
    c = C(source_id=key, cls=t.cls, ra=ra, dec=dec, w1mpro=t.w1mpro, w1mpro_error=t.w1mpro_error, w3mpro=t.w3mpro, w3mpro_error=t.w3mpro_error, ls_verdict='')
    rec = dict(key=key, tags=t.tags)
    f10 = f'{DL}/ls/{key}_dr10.csv'
    if not os.path.exists(f10) or (sum(1 for _ in open(f10)) <= 1 and not os.path.exists(f'{DL}/ls/{key}_dr9.csv')):
        out['uw'].write(json.dumps(dict(key=key, status='missing input', why='LS cone not downloaded yet')) + '\n'); out['uw'].flush()      # redone on rerun
        return dict(rec, ls=None, uw='missing input')
    ls = DLS.check(c)
    if ls is None:
        out['ls'].write(json.dumps(dict(key=key, status='missing cone')) + '\n'); out['ls'].flush()
        rec['ls'] = None
    else:
        ls = dict(ls); ls['key'] = key; ls['status'] = 'ok'
        out['ls'].write(json.dumps(clean(ls)) + '\n'); out['ls'].flush()
        rec['ls'] = ls['verdict']
    G, prov = cone_gaia(key, ra, dec); Cw = cone_catwise(key)
    st = 'ok'
    if G is None or Cw is None or not all(FU.have(f'{CUT}/{ra:.5f}_{dec:+.5f}_w{b}') for b in (1, 3)):
        st = 'missing input'
    if st == 'ok':
        c2 = c._replace(ls_verdict=rec['ls'] or '')
        _state['inj'] = None
        uw = DU.check(c2, G.copy(), Cw)
        uw = dict(uw); uw['key'] = key; uw['gaia_src'] = prov; uw['status'] = 'ok' if uw['verdict'] not in FAILV else 'failed: ' + uw['verdict']
        out['uw'].write(json.dumps(clean(uw)) + '\n'); out['uw'].flush()
        rec['uw'] = uw['verdict']
        deciding = rec['ls'] if (rec['ls'] is not None and rec['ls'] != 'not covered') else uw['verdict']
        rec['deciding'] = deciding
        need = 'excess from neighbours' in (rec['ls'], rec['uw'])          # v2: own-scene injections for every neighbour verdict (either method)
        if need and uw['status'] == 'ok' and np.isfinite(t.w3mpro) and np.isfinite(t.w1mpro):
            E3 = e3_of(c)
            sp = star_2010(G, key)
            for ia, A in enumerate(AS):
                rng = np.random.default_rng(np.random.SeedSequence([SEED, key, int(1000 * A)]))
                for i in range(NINJ):
                    dx, dy = rng.uniform(-0.5, 0.5, 2)
                    _state['inj'] = dict(ra=sp[0], dec=sp[1], flux=A * E3, dx=float(dx), dy=float(dy))
                    uj = dict(DU.check(c2, G.copy(), Cw))
                    uj.update(key=key, A=A, i=i, dx=float(dx), dy=float(dy), E3=float(E3), flux_inj=float(A * E3), seed=[SEED, key, int(1000 * A)],
                              status='ok' if uj['verdict'] not in FAILV else 'failed: ' + uj['verdict'])
                    out['inj'].write(json.dumps(clean(uj)) + '\n')
                out['inj'].flush()
            _state['inj'] = None
    else:
        out['uw'].write(json.dumps(dict(key=key, status=st)) + '\n'); out['uw'].flush()
    return rec


def main():
    task, ntask = int(sys.argv[1]), int(sys.argv[2])
    only = [a.split('=')[1] for a in sys.argv[3:] if a.startswith('only=')]
    T = pd.read_csv(f'{L.OUT}/targets.csv').sort_values('key').reset_index(drop=True)
    P = pd.read_csv(f'{L.OUT}/positions.csv').drop_duplicates('key').set_index('key')
    sfx = f'{only[0]}_' if only else ''
    T = T[T.index % ntask == task]
    if only:
        T = T[T.tags.str.contains(only[0])]
    done = set()
    fn = {k: f'{PH}/{sfx}{k}_{task}.jsonl' for k in ('ls', 'uw', 'inj')}
    if os.path.exists(fn['uw']):
        done = {json.loads(l)['key'] for l in open(fn['uw']) if l.strip() and json.loads(l).get('status') != 'missing input'}
    out = {k: open(f, 'a') for k, f in fn.items()}
    t0 = time.time(); n = 0
    for t in T.itertuples():
        if t.key in done or t.key not in P.index:
            continue
        rec = run_target(t, P, out)
        n += 1
        print(n, rec, f'{time.time() - t0:.0f}s', flush=True)
    print('finished', n, 'targets', f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
