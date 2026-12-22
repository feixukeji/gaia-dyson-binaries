"""dysondr4vet download 4: unWISE AllWISE-epoch coadd cutouts (61 x 61 pixels, W1 and W3) centred on every target's DR3 position, exactly the
request of dark_unwise_check.cutout() (unwise.me/cutout_fits?version=allwise&ra=..&dec=..&size=61&bands=<b>), stored in the layout that
cutout() reads (dl/unwise_cut/<ra:.5f>_<dec:+.5f>_w<b>/*-img-m.fits, *-invvar-m.fits).  Hard timeout per request (curl -m 120), 4 attempts,
archive members extracted with the tarfile 'data' filter.  Resumable."""
import sys, os, tarfile, time
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dysonv2vet_lib as L
import dysonv2vet_net as N

CUT = f'{L.OUT}/dl/unwise_cut'


def dname(ra, dec, band):
    return f'{CUT}/{ra:.5f}_{dec:+.5f}_w{band}'


def have(d):
    return os.path.isdir(d) and any(f.endswith('-img-m.fits') for f in os.listdir(d)) and any('-invvar-m' in f for f in os.listdir(d))


def fetch(ra, dec, band, size=61):
    d = dname(ra, dec, band)
    if have(d):
        return True
    os.makedirs(d, exist_ok=True)
    tf = f'{d}/c.tgz'
    for i in range(4):
        code, body = N.get(f'https://unwise.me/cutout_fits?version=allwise&ra={ra}&dec={dec}&size={size}&bands={band}', timeout=120)
        if code == 200 and len(body) > 100:
            open(tf, 'wb').write(body)
            try:
                with tarfile.open(tf) as t:
                    t.extractall(d, filter='data')
                os.remove(tf)
                if have(d):
                    return True
            except Exception:
                pass
        time.sleep(10 * (i + 1))
    if os.path.exists(tf):
        os.remove(tf)
    return False


if __name__ == '__main__':
    os.makedirs(CUT, exist_ok=True)
    T = pd.read_csv(f'{L.OUT}/targets.csv'); P = pd.read_csv(f'{L.OUT}/positions.csv').drop_duplicates('key').set_index('key')
    T = T.assign(p=T.tags.str.contains('repro30|dr3_').map({True: 0, False: 1})).sort_values(['p', 'key'])
    fail = []; n = 0
    for k in T.key:
        if k not in P.index:
            continue
        r = P.loc[k]
        for band in (1, 3):
            if not fetch(float(r.ra), float(r.dec), band):
                fail.append((k, band)); print('FAILED', k, band, flush=True)
        n += 1
        if n % 100 == 0:
            print(n, 'systems', time.strftime('%H:%M:%S'), flush=True)
        time.sleep(0.2)
    open(f'{L.OUT}/dl/unwise_failed.log', 'w').write('\n'.join(f'{k} {b}' for k, b in fail) + ('\n' if fail else ''))
    print('finished; failed', len(fail))
