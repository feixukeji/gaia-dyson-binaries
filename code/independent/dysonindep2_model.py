"""Physical and statistical kernels derived from spec.tex; no catalogue I/O beyond
the supplied main-sequence and WISE response tables. Imported by the run stages.
"""

from pathlib import Path

import numpy as np
from numba import njit, prange
from scipy.interpolate import CubicSpline
from scipy.special import logsumexp

ROOT = Path("/path/to/project")
OUT = ROOT / "out/codex/exec_dysonindep2"
GRID = np.union1d(np.rint(np.geomspace(50, 1500, 41)).astype(int),
                  [70, 100, 150, 200, 300, 400, 500, 700, 1000])
ZERO_JY = np.array([309.540, 171.787, 31.674, 8.363])
EXT = np.array([0.039, 0.026, 0.040, 0.040]) / 0.789
H, C, KB, SIGMA = 6.62607015e-34, 299792458., 1.380649e-23, 5.670374419e-8
LSUN, AU, PC = 3.828e26, 149597870700., 648000 / np.pi * 149597870700.
BOL_FACTOR = LSUN / (4 * np.pi * (1000 * PC)**2)
MAG_FACTOR = np.log(10) / 2.5


def main_sequence():
    rows = []
    with (ROOT / "out/dyson/ext/mamajek.txt").open() as file:
        for line in file:
            if line.startswith("#SpT"):
                names = line[1:].split()
                if rows:
                    break
                continue
            if line.startswith("#") or not line.strip() or len(line.split()) != len(names):
                continue
            row = line.split()
            try:
                mass = float(row[names.index("Msun")])
            except ValueError:
                continue
            vals = []
            for col in ("M_G", "logL"):
                try:
                    vals.append(float(row[names.index(col)]))
                except ValueError:
                    vals.append(np.nan)
            rows.append((mass, *vals))
    mass, mg, logl = np.asarray(rows).T
    assert len(mass) > 50 and np.all(mass > 0)

    def relation(x, y):
        ok = np.isfinite(x) & np.isfinite(y)
        xs = np.unique(x[ok])
        return xs, np.array([np.median(y[ok & (x == x0)]) for x0 in xs])

    return relation(mg, np.log10(mass)), relation(np.log10(mass), logl)


class Response:
    """Integrate the photon-weighted response relative to the WISE reference slope."""

    def __init__(self):
        self.bands = []
        for band, ref_um in enumerate((3.4, 4.6, 12., 22.), start=1):
            wavelength, response = np.loadtxt(ROOT / f"out/dark/rsr/RSR-W{band}.txt",
                                              usecols=(0, 1)).T
            assert np.all(np.diff(wavelength) > 0) and np.all(response >= 0)
            dw = np.diff(wavelength)
            widths = 0.5 * (np.r_[0., dw] + np.r_[dw, 0.])
            use = response > 0
            weights = (response * widths / wavelength)[use]
            wave = wavelength[use]
            nu = C / (wave * 1e-6)
            reference = np.sum(weights * (wave / ref_um)**2)
            log_norm = np.log(weights * (2 * np.pi * H * nu**3 / C**2) /
                              (SIGMA * reference) * 1e26)
            self.bands.append((H * nu / KB, log_norm))

    def log_kernel(self, temp):
        temp = np.atleast_1d(np.asarray(temp, dtype=float))
        output = np.empty((len(temp), 4))
        for start in range(0, len(temp), 256):
            tt = temp[start:start + 256]
            log_t = np.log(tt)
            for band, (energy, norm) in enumerate(self.bands):
                x = energy / tt[:, None]
                log_expm1 = x + np.log(-np.expm1(-x))
                output[start:start + len(tt), band] = (
                    logsumexp(norm - log_expm1, axis=1) - 4 * log_t)
        return output

    def kernel(self, temp):
        return np.exp(self.log_kernel(temp))

    def interpolator(self):
        temp = np.geomspace(2, 1e5, 2400)
        spline = CubicSpline(np.log(temp), self.log_kernel(temp), extrapolate=False)
        check = np.geomspace(2.02, 99000., 73)
        assert np.max(np.abs(spline(np.log(check)) - self.log_kernel(check))) < 1e-5
        return spline

    def variable(self, temp, spline):
        result = np.full((len(temp), 4), np.nan)
        good = np.isfinite(temp) & (temp > 0)
        on = good & (temp >= 2) & (temp <= 1e5)
        result[on] = np.exp(spline(np.log(temp[on])))
        result[good & ~on] = self.kernel(temp[good & ~on])
        return result


@njit(inline="always")
def inverse_mass(f, primary):
    """Invert the mass function on its positive, monotone branch."""
    m = max(f, (f * primary**2)**(1 / 3))
    for _ in range(8):
        frac = m / (m + primary)
        m -= (m * frac**2 - f) / (frac**2 * (3 - 2 * frac))
    return m


@njit(parallel=True)
def companion_masses(rows, first_seed):
    median = np.full(len(rows), np.nan)
    lower = np.full(len(rows), np.nan)
    valid = np.zeros(len(rows), np.uint16)
    for i in prange(len(rows)):
        astro, m1, p, ep, a, ea, par, epar, k, ek, e, ee = rows[i]
        if not (m1 > 0 and p > 0 and ep >= 0):
            continue
        if astro:
            if not (a > 0 and ea >= 0 and par > 0 and epar > 0):
                continue
        elif not (k > 0 and ek >= 0 and 0 <= e < 1 and ee >= 0):
            continue
        np.random.seed(first_seed + i)
        values = np.empty(256)
        n = 0
        for _ in range(256):
            m = m1 * np.exp(0.1 * np.random.standard_normal())
            period = p + ep * np.random.standard_normal()
            if astro:
                angle = a + ea * np.random.standard_normal()
                pi = par + epar * np.random.standard_normal()
                if not (angle > 0 and pi > 0 and period > 0):
                    continue
                f = (angle / pi)**3 / (period / 365.25)**2
            else:
                speed = k + ek * np.random.standard_normal()
                ecc = e + ee * np.random.standard_normal()
                if not (speed > 0 and 0 <= ecc < 1 and period > 0):
                    continue
                f = 1.0361e-7 * (1 - ecc**2)**1.5 * speed**3 * period
            if f > 0 and np.isfinite(f):
                value = inverse_mass(f, m)
                if value > 0 and np.isfinite(value):
                    values[n] = value
                    n += 1
        valid[i] = n
        if n:
            ordered = np.sort(values[:n])
            median[i] = (ordered[n // 2] + ordered[(n - 1) // 2]) / 2
            pos = 0.16 * (n - 1)
            j = int(pos)
            lower[i] = ordered[j] + (pos - j) * (ordered[min(j + 1, n - 1)] - ordered[j])
    return median, lower, valid


def roche_temperature(m1, m2lo, period, luminosity):
    with np.errstate(invalid="ignore", divide="ignore"):
        q13 = np.cbrt(m2lo / m1)
        eggleton = (0.49 * q13**2) / (0.6 * q13**2 + np.log1p(q13))
        separation = np.cbrt((m1 + m2lo) * (period / 365.25)**2) * AU
        return (luminosity * LSUN / (4 * np.pi * SIGMA * (separation * eggleton)**2))**0.25


@njit(inline="always")
def fmax_at(bounds, spectrum, scale):
    f = np.inf
    if not (scale > 0):
        return np.nan
    for j in range(4):
        if np.isfinite(bounds[j]):
            p = scale * spectrum[j]
            if p > 0:
                f = min(f, bounds[j] / p)
    return f


@njit(inline="always")
def is_excluded(bounds, spectrum, scale):
    for j in range(4):
        if bounds[j] < 0.8 * scale * spectrum[j]:
            return True
    return False


@njit(inline="always")
def excludes_all(bounds, scale, grid_kernel, min_kernel, first):
    if first == -1 or not is_excluded(bounds, min_kernel, scale):
        return False
    for t in range(first, len(grid_kernel)):
        if not is_excluded(bounds, grid_kernel[t], scale):
            return False
    return True


@njit(inline="always")
def score(a, rel, error_over_model, upper):
    total = 0.
    for j in range(4):
        if not np.isfinite(rel[j]):
            continue
        r = a - rel[j]
        if upper[j] and r <= 0:
            continue
        sigma = error_over_model[j]
        variance = sigma**2 + (0.15 * a)**2
        if variance == 0.:
            if r != 0.:
                return np.inf
        else:
            total += r**2 / variance
    return total


@njit
def golden(lo, hi, rel, err, upper):
    c = hi - 0.6180339887498949 * (hi - lo)
    d = lo + 0.6180339887498949 * (hi - lo)
    fc, fd = score(c, rel, err, upper), score(d, rel, err, upper)
    for _ in range(35):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - 0.6180339887498949 * (hi - lo)
            fc = score(c, rel, err, upper)
        else:
            lo, c, fc = c, d, fd
            d = lo + 0.6180339887498949 * (hi - lo)
            fd = score(d, rel, err, upper)
    if fc < fd:
        return fc, c
    return fd, d


@njit
def scan_fit(xs, rel, err, upper):
    best_x = xs[0]
    best_value = score(best_x, rel, err, upper)
    left, middle = np.inf, best_value
    for k in range(1, len(xs)):
        right = score(xs[k], rel, err, upper)
        if right < best_value:
            best_value, best_x = right, xs[k]
        if k > 1 and middle <= left and middle <= right and (middle < left or middle < right):
            value, x = golden(xs[k - 2], xs[k], rel, err, upper)
            if value < best_value:
                best_value, best_x = value, x
        left, middle = middle, right
    return best_value, best_x


@njit
def fit_at(excess, err, upper, kernel, flux_scale, only_class, preferred):
    """Fit L/L_MS. A per-band chi-square bound prunes recovery-only calls."""
    rel = np.full(4, np.nan)
    se = np.full(4, np.nan)
    lo, hi = 0., np.inf
    num, den = 0., 0.
    count = 0
    for j in range(4):
        s = flux_scale * kernel[j]
        if not (np.isfinite(excess[j]) and np.isfinite(err[j]) and err[j] >= 0 and s > 0):
            continue
        r, e = excess[j] / s, err[j] / s
        rel[j], se[j] = r, e
        width = np.hypot(0.6 * r, 3.2 * e)
        if not upper[j]:
            lo = max(lo, (r - width) / 0.64)
            w = 1. / e**2
            num += w * r
            den += w
        hi = min(hi, (r + width) / 0.64)
        count += 1
    if count == 0:
        return np.nan, np.nan
    if only_class and (hi <= max(lo, 0.03) or lo >= 3.):
        return np.inf, np.nan
    if hi > lo and np.isfinite(hi):
        trial = min(hi, max(lo, preferred if preferred > 0 else (num / den if den > 0 else 0.)))
        if only_class and (lo > 1/3 and hi < 3. or lo > 0.03 and hi < 1/3):
            val = score(trial, rel, se, upper)
            if val < 16.:
                return val, trial
        xs = np.empty(33)
        for k in range(33):
            u = k / 32.
            xs[k] = lo + (hi - lo) * u * u
        value, x = scan_fit(xs, rel, se, upper)
        if only_class or value < 16.:
            return value, x
    if only_class:
        return np.inf, np.nan
    # Above chi-square 16, bracket minima across the scales of both the
    # residuals and the model-error turnover. Include zero and the limit at infinity.
    knots = np.empty(count * 24 + 1)
    knots[0] = 0.
    n = 1
    for j in range(4):
        if np.isfinite(rel[j]):
            for scale in (abs(rel[j]), se[j] / 0.15):
                for exponent in range(-5, 7):
                    knots[n] = scale * 2.**exponent
                    n += 1
    value, x = scan_fit(np.sort(knots), rel, se, upper)
    asymptote = count / 0.15**2
    if asymptote < value:
        return asymptote, np.inf
    return value, x


@njit(inline="always")
def fit_class(chi2, ratio):
    if chi2 < 16.:
        if 1/3 < ratio < 3.:
            return 2
        if 0.03 < ratio < 1/3:
            return 1
    return 0


@njit(inline="always")
def has_clean(excess, err, eligible):
    return ((eligible[2] and excess[2] > 5 * err[2]) or
            (eligible[3] and excess[3] > 5 * err[3]))


@njit
def recover(excess, err, upper, permitted, tmin, grid_temp, grid_kernel, min_kernel, first,
            scale, preferred_index, preferred_ratio):
    if first == -1 or not has_clean(excess, err, permitted):
        return 0
    best = 0
    if tmin >= 70.:
        chi, ratio = fit_at(excess, err, upper, min_kernel, scale, True, preferred_ratio)
        best = fit_class(chi, ratio)
        if best == 2:
            return best
    start = max(first, 4)  # GRID[4] = 70 K
    if start <= preferred_index < len(grid_temp):
        chi, ratio = fit_at(excess, err, upper, grid_kernel[preferred_index], scale, True,
                            preferred_ratio)
        best = max(best, fit_class(chi, ratio))
        if best == 2:
            return best
    for k in range(start, len(grid_temp)):
        if k != preferred_index:
            chi, ratio = fit_at(excess, err, upper, grid_kernel[k], scale, True, preferred_ratio)
            best = max(best, fit_class(chi, ratio))
            if best == 2:
                break
    return best
