"""dysonv2 diagnostic: run ONE anonymous async TAP query on the ESA Gaia archive and print phase, elapsed time, the job document (error / quote /
execution duration) and the first rows of the result.  Used to find why the gaia_source LEFT JOIN ap_xp queries of dysonv2_fetch_stars.py were ABORTED.
Usage: dysonv2_tapdiag.py "<ADQL>" [max_wait_s=150] [phase_only]
Output: stdout only.  Generic User-Agent, no credentials."""
import io, sys, time, re
import requests, pandas as pd

B = 'https://gea.esac.esa.int/tap-server/tap'
S = requests.Session(); S.headers['User-Agent'] = 'tap-client/1.0'
q = sys.argv[1]; tmax = float(sys.argv[2]) if len(sys.argv) > 2 else 150
t0 = time.time()
r = S.post(B + '/async', data=dict(REQUEST='doQuery', LANG='ADQL', FORMAT='csv', PHASE='RUN', QUERY=q), allow_redirects=False, timeout=(10, 60))
loc = r.headers.get('Location')
print('HTTP', r.status_code, 'job', loc)
if loc is None:
    print(r.text[:500]); sys.exit(1)
ph = ''
while time.time() - t0 < tmax:
    ph = S.get(loc + '/phase', timeout=(10, 60)).text.strip()
    if ph in ('COMPLETED', 'ERROR', 'ABORTED'):
        break
    time.sleep(2)
print('phase', ph, 'after %.0f s' % (time.time() - t0))
doc = S.get(loc, timeout=(10, 60)).text
doc = re.sub(r'\s+', ' ', doc)
m = {k: (re.search(r'<uws:%s>(.*?)</uws:%s>' % (k, k), doc) or [None, None])[1] for k in ('startTime', 'endTime', 'executionDuration')}
print('server times:', m)
for k in ('errorSummary', 'message'):
    e = re.search(r'<uws:%s.*?</uws:%s>' % (k, k), doc)
    if e: print(k, e.group(0)[:500])
if '-v' in sys.argv: print('job doc:', doc[:1800])
if ph == 'COMPLETED':
    res = S.get(loc + '/results/result', timeout=(10, 300))
    d = pd.read_csv(io.BytesIO(res.content))
    print(len(d), 'rows'); print(d.head(5).to_string()[:1500])
    import os
    if os.environ.get('DIAG_OUT'):
        d.to_csv(os.environ['DIAG_OUT'], index=False)
elif ph not in ('ERROR', 'ABORTED'):
    try:
        S.post(loc + '/phase', data=dict(PHASE='ABORT'), timeout=(10, 60)); print('sent ABORT')
    except Exception as e:
        print('abort failed', e)
