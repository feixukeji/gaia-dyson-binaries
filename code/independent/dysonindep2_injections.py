"""Calibrate exclusion and clean-excess recovery on the staged Gaia systems.
Write per-shell and per-temperature counts with explicit denominators.
"""

import argparse
from collections import Counter
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numba import njit, prange

from dysonindep2_catalogue import BANDS, STAGE, write_json
from dysonindep2_evaluate import column, first_grid, matrix
from dysonindep2_model import (BOL_FACTOR, GRID, OUT, Response, excludes_all, has_clean,
                              is_excluded, recover)

TRIAL, TESTABLE, PHYSICAL, ALL_TESTED = 1, 2, 4, 8
WRONG_SHAPE, WRONG_ALL, FULL, PARTIAL, CLEAN = 16, 32, 64, 128, 256
DRAW_SIZE = 10000
GAUSSIAN_SEED = 716418
FIELDS = ["excess_jy", "excess_error_jy", "upper_limit", "eligible_for_clean_excess"]
GAUSS_FIELDS = ["photo_flux_jy", "photo_flux_error_jy", "upper_limit_jy", "clear_point_source"]
STAGE_COLUMNS = ["source_id", "in_binary_sample", "has_allwise_match", "T_min",
                 "parallax_used_mas", "L_MS_M2_lo", "L_MS_M2"]


def shells(response):
    shapes = []
    for temp in (120, 250, 600):
        shapes.append((f"single_{temp}K", temp, float(temp), response.kernel([temp])[0]))
    for cold, warm in ((100, 300), (150, 400), (200, 600), (300, 1000)):
        cold_k, warm_k = response.kernel([cold, warm])
        for frac in (0.25, 0.5, 0.75):
            shapes.append((f"dual_{cold}_{warm}K_cold{int(frac * 100)}pct", None, float(cold),
                           frac * cold_k + (1 - frac) * warm_k))
    x, w = np.polynomial.legendre.leggauss(64)
    temp = np.exp(np.log(100) + ((x + 1) / 2) * np.log(10))
    spectra = response.kernel(temp)
    for power in (-1, 0, 1):
        weights = w * temp**power
        shapes.append((f"powerlaw_p{power:+d}_100_1000K", None, 100.,
                       weights @ spectra / weights.sum()))
    assert len(shapes) == 18
    return shapes


@njit
def trial(excess, err, upper, permitted, injected, lowest, temp, first, lo_scale, med_scale,
          kg, km, preferred_index, true_point_is_on_grid):
    status = TRIAL
    if np.isfinite(temp) and temp <= lowest:
        status |= PHYSICAL
    if not (lo_scale > 0 and np.any(np.isfinite(excess) & np.isfinite(err))):
        return status
    status |= TESTABLE
    bounds = np.maximum(excess, 0.) + 2 * err
    at_injected = is_excluded(bounds, injected, lo_scale)
    if at_injected:
        status |= WRONG_SHAPE
    if first != -1:
        status |= ALL_TESTED
        if (at_injected or not true_point_is_on_grid) and excludes_all(bounds, lo_scale, kg, km, first):
            status |= WRONG_ALL
    if has_clean(excess, err, permitted):
        status |= CLEAN
        cl = recover(excess, err, upper, permitted, temp, GRID, kg, km, first, med_scale,
                     preferred_index, lo_scale / med_scale)
        if cl == 2:
            status |= FULL
        elif cl == 1:
            status |= PARTIAL
    return status


@njit(parallel=True)
def fixed_real(excess, err, upper, permitted, temp, first, flo, fmed, kg, km, shape,
               cold, preferred):
    result = np.zeros((len(temp), len(shape)), dtype=np.uint16)
    for i in prange(len(temp)):
        for s in range(len(shape)):
            result[i, s] = trial(excess[i] + flo[i] * shape[s], err[i], upper[i], permitted[i],
                                 shape[s], cold[s], temp[i], first[i], flo[i], fmed[i], kg, km[i],
                                 preferred[s], False)
    return result


@njit(parallel=True)
def variable_real(excess, err, upper, permitted, temp, first, flo, fmed, kg, km):
    result = np.zeros((len(temp), len(GRID) + 1), dtype=np.uint16)
    for i in prange(len(temp)):
        if first[i] == -1:
            continue
        for t in range(first[i], len(GRID) + 1):
            if t < len(GRID):
                kernel, tt = kg[t], GRID[t]
            else:
                kernel, tt = km[i], temp[i]
            result[i, t] = trial(excess[i] + flo[i] * kernel, err[i], upper[i], permitted[i],
                                 kernel, tt, temp[i], first[i], flo[i], fmed[i], kg, km[i],
                                 t, True)
    return result


@njit(parallel=True)
def fixed_gaussian(excess, err, upper, permitted, temp, first, flo, fmed, kg, km,
                   model, model_err, limit, clear, shape, cold, preferred, noise):
    result = np.zeros(len(temp), dtype=np.uint16)
    for i in prange(len(temp)):
        e = excess[i] + flo[i] * shape
        se = err[i].copy()
        up = upper[i].copy()
        clean = permitted[i].copy()
        for b in range(4):
            if up[b]:
                sigma = limit[i, b] / 2.
                draw = model[i, b] + flo[i] * shape[b] + sigma * noise[i, b]
                if draw > limit[i, b]:
                    e[b] = draw - model[i, b]
                    se[b] = np.hypot(sigma, model_err[i, b])
                    up[b] = False
                    clean[b] = clear[i, b] and draw >= 3 * sigma
                else:
                    e[b] = excess[i, b]
        result[i] = trial(e, se, up, clean, shape, cold, temp[i], first[i], flo[i], fmed[i],
                          kg, km[i], preferred, False)
    return result


def summarized(code):
    def n(bits):
        return int(np.count_nonzero(code & bits == bits))

    rec = code & (FULL | PARTIAL) != 0
    phys = code & PHYSICAL != 0
    return {
        "trials": n(TRIAL),
        "shape_testable": n(TESTABLE),
        "physical_trials": n(PHYSICAL),
        "physical_shape_testable": n(PHYSICAL | TESTABLE),
        "allowed_range_testable": n(ALL_TESTED),
        "physical_allowed_range_testable": n(PHYSICAL | ALL_TESTED),
        "wrong_at_injected_spectrum": n(WRONG_SHAPE),
        "physical_wrong_at_injected_spectrum": n(PHYSICAL | WRONG_SHAPE),
        "wrong_every_allowed_T": n(WRONG_ALL),
        "physical_wrong_every_allowed_T": n(PHYSICAL | WRONG_ALL),
        "clean_excess": n(CLEAN),
        "physical_clean_excess": n(PHYSICAL | CLEAN),
        "recovered_any": int(np.count_nonzero(rec)),
        "recovered_full": n(FULL),
        "recovered_partial": n(PARTIAL),
        "physical_recovered_any": int(np.count_nonzero(rec & phys)),
        "physical_recovered_full": n(PHYSICAL | FULL),
        "physical_recovered_partial": n(PHYSICAL | PARTIAL),
    }


def fixed_records(shapes, counts):
    records = []
    for (name, single, cold, _), counter in zip(shapes, counts):
        row = dict(counter)
        row["wrong_at_injected_temperature"] = row["wrong_at_injected_spectrum"] if single else None
        row["physical_wrong_at_injected_temperature"] = (
            row["physical_wrong_at_injected_spectrum"] if single else None)
        records.append({"shell": name, "injected_temperature_K": single,
                        "coldest_component_K": cold, **row})
    return records


def write_csv(name, records):
    path = OUT / f"{name}.csv"
    tmp = path.with_suffix(".tmp")
    pd.DataFrame(records).to_csv(tmp, index=False)
    tmp.replace(path)


def prepare(batch, row, model, spline):
    temp = column(batch, "T_min")[row]
    bol = BOL_FACTOR * column(batch, "parallax_used_mas")[row]**2
    return (*[matrix(batch, f, bool if j >= 2 else np.float64)[row]
              for j, f in enumerate(FIELDS)], temp, first_grid(temp),
            bol * column(batch, "L_MS_M2_lo")[row], bol * column(batch, "L_MS_M2")[row],
            model.variable(temp, spline))


def real(mode, model, spline, kg, catalogue):
    temp = np.array([true if true else lowest for _, true, lowest, _ in catalogue])
    cold = np.array([lowest for _, _, lowest, _ in catalogue])
    shape = np.stack([k for _, _, _, k in catalogue])
    preferred = np.argmin(np.abs(GRID[None, :] - temp[:, None]), axis=1)
    variable = mode == "real_allowed"
    ngroups = len(GRID) + 1 if variable else len(catalogue)
    sums = [Counter() for _ in range(ngroups)]
    any_system = Counter()
    totals = Counter()
    pf = pq.ParquetFile(STAGE)
    cols = STAGE_COLUMNS + [f"{b}_{f}" for b in BANDS for f in FIELDS]
    for batch in pf.iter_batches(batch_size=32768, columns=cols):
        use = column(batch, "in_binary_sample")
        if not np.any(use):
            continue
        *args, km = prepare(batch, use, model, spline)
        if variable:
            codes = variable_real(*args, kg, km)
            any_system.update({
                "binary_systems": len(codes),
                "systems_with_allowed_injection": int(np.sum(np.any(codes & TRIAL, axis=1))),
                "systems_with_testable_injection": int(np.sum(np.any(codes & TESTABLE, axis=1))),
                "systems_wrong_at_any_injected_T": int(np.sum(np.any(codes & WRONG_SHAPE, axis=1))),
                "systems_wrong_every_allowed_T_in_any_trial": int(np.sum(np.any(codes & WRONG_ALL, axis=1))),
                "systems_recovered_any": int(np.sum(np.any(codes & (FULL | PARTIAL), axis=1))),
                "systems_recovered_full": int(np.sum(np.any(codes & FULL, axis=1))),
                "systems_recovered_partial_in_at_least_one_trial": int(np.sum(np.any(codes & PARTIAL, axis=1))),
            })
        else:
            codes = fixed_real(*args, kg, km, shape, cold, preferred)
        for t in range(ngroups):
            sums[t].update(summarized(codes[:, t]))
    if variable:
        descriptions = [f"{t}K" for t in GRID] + ["T_min"]
        records = []
        for description, counter in zip(descriptions, sums):
            totals.update(counter)
            records.append({"injected_temperature": description,
                            "wrong_at_injected_temperature": counter["wrong_at_injected_spectrum"],
                            **dict(counter)})
        records.append({"injected_temperature": "ALL_TRIALS",
                        "wrong_at_injected_temperature": totals["wrong_at_injected_spectrum"],
                        **dict(totals)})
        write_csv("injections_measured_allowed", records)
    else:
        write_csv("injections_measured_18", fixed_records(catalogue, sums))
        for counter in sums:
            totals.update(counter)
    return {"counts": dict(totals), "unique_system_counts": dict(any_system)}


def gaussian(model, spline, kg, catalogue):
    rng = np.random.default_rng(GAUSSIAN_SEED)
    pf = pq.ParquetFile(STAGE)
    pool = []
    for batch in pf.iter_batches(columns=STAGE_COLUMNS[:3]):
        pool.append(column(batch, "source_id")[column(batch, "in_binary_sample") &
                                               column(batch, "has_allwise_match")])
    pool = np.concatenate(pool)
    assert len(pool) >= DRAW_SIZE
    draws = np.stack([np.sort(rng.choice(pool, DRAW_SIZE, replace=False)) for _ in catalogue])
    noise = rng.standard_normal((len(catalogue), DRAW_SIZE, 4))
    sums = [Counter() for _ in catalogue]
    cols = STAGE_COLUMNS + [f"{b}_{f}" for b in BANDS for f in FIELDS + GAUSS_FIELDS]
    for batch in pf.iter_batches(batch_size=32768, columns=cols):
        ids = column(batch, "source_id")
        matched_rows = [np.searchsorted(x, [ids[0], ids[-1]], side="left") for x in draws]
        for s, ((_, true, cold, shape), (lo, hi)) in enumerate(zip(catalogue, matched_rows)):
            if hi < DRAW_SIZE and draws[s, hi] == ids[-1]:
                hi += 1
            if lo == hi:
                continue
            row = np.searchsorted(ids, draws[s, lo:hi])
            assert np.array_equal(ids[row], draws[s, lo:hi])
            *args, km = prepare(batch, row, model, spline)
            gauss = [matrix(batch, f, bool if j == 3 else np.float64)[row]
                     for j, f in enumerate(GAUSS_FIELDS)]
            preferred = np.argmin(np.abs(GRID - (true if true else cold)))
            code = fixed_gaussian(*args, kg, km, *gauss, shape, cold, preferred, noise[s, lo:hi])
            sums[s].update(summarized(code))
    assert all(c["trials"] == DRAW_SIZE for c in sums)
    write_csv("injections_gaussian", fixed_records(catalogue, sums))
    totals = Counter()
    for counter in sums:
        totals.update(counter)
    return {"counts": dict(totals), "seed": GAUSSIAN_SEED, "sampling_pool_systems": len(pool)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["gaussian", "real_fixed", "real_allowed"])
    mode = parser.parse_args().mode
    start = perf_counter()
    model = Response()
    spline = model.interpolator()
    catalogue = shells(model)
    kg = model.kernel(GRID)
    result = (gaussian(model, spline, kg, catalogue) if mode == "gaussian"
              else real(mode, model, spline, kg, catalogue))
    write_json(mode + "_audit.json", {**result, "seconds": perf_counter() - start})


if __name__ == "__main__":
    main()
