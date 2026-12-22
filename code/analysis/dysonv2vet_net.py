"""dysondr4vet network helpers: every request is a curl subprocess with a hard total timeout (-m), a generic User-Agent, and a
status-code check.  get() returns (http_code, bytes) or (0, b'') on any failure (timeout, connection error); callers never treat a
failure as an empty answer."""
import subprocess, time, os, tempfile

UA = 'tap-client/1.0'


def get(url, params=None, form=None, headers=None, timeout=120, method='GET'):
    """params: list of (key, value) sent url-encoded (GET query or POST body); form: list of (key, value-or-@file) sent as multipart."""
    cmd = ['curl', '-s', '-L', '-m', str(timeout), '--connect-timeout', '20', '-A', UA, '-w', '\n%{http_code}']
    for k, v in (headers or {}).items():
        cmd += ['-H', f'{k}: {v}']
    if form:
        for k, v in form:
            cmd += ['-F', f'{k}={v}']
        cmd.append(url)
    elif params:
        if method == 'GET':
            cmd += ['-G']
        for k, v in params:
            cmd += ['--data-urlencode', f'{k}={v}']
        cmd.append(url)
    else:
        cmd.append(url)
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=timeout + 30)
    except Exception:
        return 0, b''
    if r.returncode != 0:
        return 0, b''
    body, _, code = r.stdout.rpartition(b'\n')
    try:
        return int(code), body
    except ValueError:
        return 0, b''


def get_retry(url, rounds=3, pause=15, ok=lambda code, body: code == 200, **kw):
    for i in range(rounds):
        code, body = get(url, **kw)
        if ok(code, body):
            return code, body
        time.sleep(pause * (i + 1))
    return 0, b''
