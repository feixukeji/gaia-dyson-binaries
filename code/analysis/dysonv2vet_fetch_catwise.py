"""dysondr4vet download 2: CatWISE2020 sources (ra, dec, w1mpro, w2mpro) within 95" of every target's DR3 position (the cone of
dark_unwise_check.catwise(), IRSA catwise_2020).  IRSA TAP sync with an uploaded position table (batches of 50 positions, upload id = running
index in the batch; a hard timeout of 400 s per request, retries).  Cache: dl/catwise/<key>.csv (a header-only file = the query succeeded and the
cone is empty).  Resumable; dl/catwise_failed.log lists keys without a response."""
import sys, os, io, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dysonv2vet_lib as L
import dysonv2vet_net as N

D = f'{L.OUT}/dl/catwise'; os.makedirs(D, exist_ok=True)
URL = 'https://irsa.ipac.caltech.edu/TAP/sync'
B = 50
Q = ("SELECT u.sid, a.ra, a.dec, a.w1mpro, a.w2mpro FROM TAP_UPLOAD.t AS u, catwise_2020 AS a WHERE "
     "CONTAINS(POINT('ICRS', a.ra, a.dec), CIRCLE('ICRS', u.ra, u.dec, 0.026388888888888889)) = 1")

if __name__ == '__main__':
    T = pd.read_csv(f'{L.OUT}/targets.csv'); P = pd.read_csv(f'{L.OUT}/positions.csv').drop_duplicates('key').set_index('key')
    T = T.assign(p=T.tags.str.contains('repro30|dr3_').map({True: 0, False: 1})).sort_values(['p', 'key'])
    todo = [k for k in T.key if k in P.index and not os.path.exists(f'{D}/{k}.csv')]
    print(len(todo), 'to fetch', flush=True)
    fail = []
    for i in range(0, len(todo), B):
        ks = todo[i:i + B]
        up = pd.DataFrame(dict(sid=np.arange(len(ks)), ra=[P.loc[k].ra for k in ks], dec=[P.loc[k].dec for k in ks]))
        tf = f'{L.OUT}/dl/catwise_upload.csv'; up.to_csv(tf, index=False, float_format='%.12f')
        t0 = time.time()
        code, body = N.get_retry(URL, rounds=3, pause=30, timeout=400, ok=lambda c, b: c == 200 and b.startswith(b'sid,'),
                                 form=[('REQUEST', 'doQuery'), ('LANG', 'ADQL'), ('FORMAT', 'csv'), ('QUERY', Q), ('UPLOAD', 't,param:t'), ('t', f'@{tf}')])
        if code != 200:
            fail += ks; print('FAILED batch', i, flush=True); continue
        R = pd.read_csv(io.BytesIO(body))
        for j, k in enumerate(ks):
            R[R.sid == j][['ra', 'dec', 'w1mpro', 'w2mpro']].to_csv(f'{D}/{k}.csv', index=False)
        print(i + len(ks), 'of', len(todo), 'rows', len(R), f'{time.time() - t0:.0f}s', flush=True)
        time.sleep(2)
    open(f'{L.OUT}/dl/catwise_failed.log', 'w').write('\n'.join(map(str, fail)) + ('\n' if fail else ''))
    print('finished; failed', len(fail), '; cached', len(os.listdir(D)))
