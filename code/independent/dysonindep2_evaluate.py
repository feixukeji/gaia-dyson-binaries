"""Evaluate the paper's exclusion and clean-excess rules on the staged systems.
Write indep_dr4.parquet, fine-grid diagnostics and an audit for the final report.
"""

from collections import Counter
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numba import njit, prange

from dysonindep2_catalogue import BANDS, STAGE, write_json
from dysonindep2_model import (BOL_FACTOR, GRID, OUT, Response, excludes_all, fit_at,
                              fit_class, fmax_at, has_clean, is_excluded)

GRID_FINE = np.geomspace(50., 1500., 600)
RESULT = OUT / "indep_dr4.parquet"


def matrix(batch, field, dtype=np.float64):
    return np.column_stack([column(batch, f"{b}_{field}") for b in BANDS]).astype(dtype)


def column(batch, name):
    return batch.column(name).to_numpy(zero_copy_only=False)


def first_grid(tmin):
    first = np.searchsorted(GRID, tmin, side="right").astype(np.int16)
    first[~np.isfinite(tmin) | (tmin <= 0) | (tmin > 1500)] = -1
    return first


@njit(parallel=True)
def evaluate(excess, err, upper, eligible, binary, tmin, first, first_fine, fluxlo, fluxmed,
             grid, kg, kfine, km):
    n = len(excess)
    fgrid = np.full((n, len(grid)), np.nan)
    fmin = np.full(n, np.nan)
    excluded = np.zeros(n, dtype=np.bool_)
    clean = np.zeros(n, dtype=np.bool_)
    cls = np.zeros(n, dtype=np.int8)
    below = np.zeros(n, dtype=np.bool_)
    fine_cross = np.zeros(n, dtype=np.int8)
    chi = np.full((n, len(grid) + 1), np.nan)
    ratio = np.full_like(chi, np.nan)
    for i in prange(n):
        bounds = np.maximum(excess[i], 0.) + 2 * err[i]
        if fluxlo[i] > 0 and np.any(np.isfinite(bounds)):
            for t in range(len(grid)):
                fgrid[i, t] = fmax_at(bounds, kg[t], fluxlo[i])
            if np.isfinite(tmin[i]) and tmin[i] > 0:
                fmin[i] = fmax_at(bounds, km[i], fluxlo[i])
            if binary[i]:
                excluded[i] = excludes_all(bounds, fluxlo[i], kg, km[i], first[i])
        if excluded[i]:
            for t in range(first_fine[i], len(kfine)):
                if not is_excluded(bounds, kfine[t], fluxlo[i]):
                    f = fmax_at(bounds, kfine[t], fluxlo[i])
                    fine_cross[i] = max(fine_cross[i], 2 if f >= 1. else 1)
                    if fine_cross[i] == 2:
                        break
        clean[i] = binary[i] and has_clean(excess[i], err[i], eligible[i])
        if not (clean[i] and fluxmed[i] > 0):
            continue
        candidate_below = False
        for t in range(len(grid) + 1):
            if t == len(grid):
                temp, kernel = tmin[i], km[i]
                if not (np.isfinite(temp) and temp > 0):
                    continue
            else:
                temp, kernel = grid[t], kg[t]
            c, a = fit_at(excess[i], err[i], upper[i], kernel, fluxmed[i], False, 0.)
            chi[i, t], ratio[i, t] = c, a
            ctype = fit_class(c, a)
            if ctype and temp >= 70. and np.isfinite(tmin[i]):
                if temp < tmin[i]:
                    candidate_below = True
                elif temp <= 1500.:
                    cls[i] = max(cls[i], ctype)
        below[i] = cls[i] == 0 and candidate_below
    return fgrid, fmin, excluded, clean, cls, below, fine_cross, chi, ratio


def main():
    start = perf_counter()
    counts = Counter()
    roche = []
    model = Response()
    spline = model.interpolator()
    kg, kfine = model.kernel(GRID), model.kernel(GRID_FINE)
    temporary = RESULT.with_suffix(".tmp")
    writer = None
    prev = -1
    try:
        for batch in pq.ParquetFile(STAGE).iter_batches(batch_size=32768):
            ids = column(batch, "source_id")
            assert ids[0] > prev and np.all(ids[1:] > ids[:-1])
            prev = ids[-1]
            binary = column(batch, "in_binary_sample")
            temp = column(batch, "T_min")
            first = first_grid(temp)
            first_fine = np.searchsorted(GRID_FINE, temp, side="right")
            bol = BOL_FACTOR * column(batch, "parallax_used_mas")**2
            flo = bol * column(batch, "L_MS_M2_lo")
            fmed = bol * column(batch, "L_MS_M2")
            fgrid, fmin, excluded, clean, cls, below, fine, chi, ratio = evaluate(
                matrix(batch, "excess_jy"), matrix(batch, "excess_error_jy"),
                matrix(batch, "upper_limit", bool), matrix(batch, "eligible_for_clean_excess", bool),
                binary, temp, first, first_fine, flo, fmed, GRID, kg, kfine,
                model.variable(temp, spline))
            new = {
                "f_max_T_min": fmin, "excluded_every_allowed_T": excluded,
                "clean_excess": clean, "cls": np.array(["none", "partial", "full"])[cls],
                "only_below_Tmin": below, "chi2_T_min": chi[:, -1], "L_fit_over_L_MS_M2_T_min": ratio[:, -1]
            }
            for j, t in enumerate(GRID):
                suffix = f"{t:04d}K"
                new["f_max_" + suffix] = fgrid[:, j]
                new["chi2_" + suffix] = chi[:, j]
                new["L_fit_over_L_MS_M2_" + suffix] = ratio[:, j]
            tbl = pa.Table.from_batches([batch])
            tbl = pa.Table.from_arrays([*tbl.columns, *(pa.array(v, from_pandas=True)
                                                        for v in new.values())],
                                       names=[*tbl.column_names, *new])
            if writer is None:
                writer = pq.ParquetWriter(temporary, tbl.schema, compression="zstd")
            writer.write_table(tbl)
            roche.append(temp[binary & np.isfinite(temp)])
            counts.update({
                "result_rows": len(batch),
                "binary_with_allowed_temperature": int(np.sum(binary & (first != -1))),
                "binary_testable_for_exclusion": int(np.sum(binary & (first != -1) & ~np.isnan(fmin))),
                "excluded_every_allowed_T": int(excluded.sum()),
                "clean_excess": int(clean.sum()),
                "full": int(np.sum(cls == 2)),
                "partial": int(np.sum(cls == 1)),
                "only_below_Tmin": int(below.sum()),
                "clean_none": int(np.sum(clean & (cls == 0))),
                "fine_grid_excluded_reaches_0p8": int(np.sum(fine >= 1)),
                "fine_grid_excluded_reaches_1": int(np.sum(fine >= 2)),
                "excluded_and_clean": int(np.sum(excluded & clean)),
                "excluded_and_full_fit": int(np.sum(excluded & (cls == 2))),
            })
    finally:
        if writer is not None:
            writer.close()
    assert counts["result_rows"] > 0 and counts["excluded_every_allowed_T"] <= counts["binary_testable_for_exclusion"]
    temporary.replace(RESULT)
    roche = np.concatenate(roche)
    counts["T_min_finite"] = len(roche)
    counts["median_T_min_K"] = float(np.median(roche))
    write_json("evaluation_audit.json", {**counts, "evaluation_seconds": perf_counter() - start})


if __name__ == "__main__":
    main()
