"""Build the colour calibrations and unique Gaia systems from the three input
Parquets. Write the photosphere tables, staged systems and selection audits.
"""

import argparse
from collections import Counter, defaultdict
import json
import os
from time import perf_counter

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from dysonindep2_model import (EXT, MAG_FACTOR, OUT, ROOT, ZERO_JY,
                              companion_masses, main_sequence, roche_temperature)

ORBITS = ROOT / "out/sonnet/dysondr4/nss_wise_dr4.parquet"
BOUNDS = ROOT / "out/sonnet/dysonv2/extra_dr4.parquet"
CONTROLS = ROOT / "out/sonnet/dysonv2/stars_noorbit.parquet"
TYPES = ["AstroSpectroSB1", "Orbital", "OrbitalAlternative", "SB1", "EclipsingSpectroSB1"]
STAGE = OUT / "systems_stage.parquet"
BANDS = ("w1", "w2", "w3", "w4")
PHOT = "gmag bp_rp ag_gspphot ebpminrp_gspphot logg_gspphot wise_sep cc_flags ext_flag ph_qual".split()
PHOT += [band + col for band in BANDS for col in ("mpro", "mpro_error")]
ORBIT = "period period_error eccentricity eccentricity_error k1 ek1 sma esma significance".split()
LIMITS = [f"{p}_gspphot_{l}" for p in ("ag", "ebpminrp") for l in ("lower", "upper")]
MASS_SEED = 4309200
BATCH = 32768


def write_json(name, values):
    target = OUT / name
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(values, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(target)


def numeric(frame, column):
    return frame[column].to_numpy(dtype=np.float64, na_value=np.nan)


def flags(frame, column):
    array = np.ascontiguousarray(frame[column].fillna("").to_numpy(dtype="S4"))
    return array.view("S1").reshape(-1, 4)


def matched(frame):
    sep = numeric(frame, "wise_sep")
    return np.isfinite(sep) & (sep >= 0) & (sep < 1)


def is_dwarf(frame, abs_g):
    logg = numeric(frame, "logg_gspphot")
    colour = numeric(frame, "bp_rp")
    return (((abs_g >= 3.5) | (colour <= 0.95) |
             (np.isfinite(abs_g) & np.isfinite(colour))) &
            ~((abs_g < 3.5) & (colour > 0.95)) & ~(logg < 3.6))


def absolute_g(frame, parallax, ag):
    with np.errstate(divide="ignore", invalid="ignore"):
        return numeric(frame, "gmag") + 5 * np.log10(parallax) - 10 - ag


def colour_bin(colour):
    return np.floor(colour * 20).astype(np.int32)


def calibrate():
    start = perf_counter()
    columns = [*PHOT, "parallax", "parallax_error", "ruwe"]
    bins = [defaultdict(list) for _ in range(3)]
    offsets = []
    audit = Counter()
    for rb in pq.ParquetFile(CONTROLS).iter_batches(batch_size=262144, columns=columns):
        d = rb.to_pandas()
        plx = numeric(d, "parallax")
        error = numeric(d, "parallax_error")
        ag0 = numeric(d, "ag_gspphot")
        ebp = numeric(d, "ebpminrp_gspphot")
        ag = np.where(np.isfinite(ag0), ag0, 0.)
        abs_g = absolute_g(d, plx, ag)
        eligible = ((plx > 10 * error) & (error > 0) & (numeric(d, "ruwe") < 1.4)
                    & is_dwarf(d, abs_g) & matched(d))
        audit["control_input_rows"] += len(d)
        audit["control_eligible_matched"] += int(eligible.sum())
        parent = (eligible & np.isfinite(ag0) & (ag < 0.5) & np.isfinite(ebp)
                  & np.isfinite(numeric(d, "bp_rp")) & np.isfinite(numeric(d, "gmag"))
                  & (numeric(d, "ext_flag") == 0))
        d = d.loc[parent]
        ag, ebp = ag[parent], ebp[parent]
        bp0 = numeric(d, "bp_rp") - ebp
        g0 = numeric(d, "gmag") - ag
        IDs = colour_bin(bp0)
        good = (flags(d, "ph_qual") == b"A") & (flags(d, "cc_flags") == b"0")
        mag = np.column_stack([numeric(d, b + "mpro") for b in BANDS])
        for j in range(3):
            use = good[:, j] & np.isfinite(mag[:, j])
            index = IDs[use]
            val = (g0 - mag[:, j] + EXT[j] * ag)[use]
            order = np.argsort(index, kind="stable")
            keys, starts = np.unique(index[order], return_index=True)
            for key, values in zip(keys, np.split(val[order], starts[1:])):
                bins[j][int(key)].append(values)
        delta = mag[:, 2] - mag[:, 3]
        use = good[:, 2] & good[:, 3] & np.isfinite(delta) & (np.abs(delta) < 0.4)
        offsets.append(delta[use])
    offsets = np.concatenate(offsets)
    assert len(offsets), "No usable W3-W4 calibration stars"
    offset = float(np.median(offsets))
    offset_mad = float(np.median(np.abs(offsets - offset)))
    write_json("w3_w4_offset.json", {"offset_mag": offset, "n_stars": len(offsets),
                                    "mad_mag": offset_mad})
    records = []
    for band, band_bins in enumerate(bins):
        for bid, blocks in sorted(band_bins.items()):
            values = np.concatenate(blocks)
            med = np.median(values)
            scat = 1.48 * np.median(np.abs(values - med))
            count = len(values)
            audit[f"photosphere_{BANDS[band]}_parent"] += count
            if count >= 20:
                audit[f"photosphere_{BANDS[band]}_retained"] += count
            records.append((BANDS[band].upper(), bid / 20, (bid + 1) / 20,
                            (bid + 0.5) / 20, med, scat, count, count >= 20))
            if band == 2:
                records.append(("W4", bid / 20, (bid + 1) / 20, (bid + 0.5) / 20,
                                med + offset, np.hypot(scat, 0.05), count, count >= 20))
    table = pd.DataFrame(records, columns=["band", "bp_rp0_left_mag", "bp_rp0_right_mag",
                                         "bp_rp0_center_mag", "g_minus_w0_median_mag",
                                         "scatter_mag", "n_stars", "used"])
    assert table.loc[table.used, "band"].nunique() == 4
    target = OUT / "photosphere.csv"
    table.sort_values(["band", "bp_rp0_center_mag"]).to_csv(target.with_suffix(".tmp"), index=False)
    target.with_suffix(".tmp").replace(target)
    audit["calibration_seconds"] = perf_counter() - start
    write_json("photosphere_audit.json", dict(audit))


def photo_models():
    table = pd.read_csv(OUT / "photosphere.csv")
    return [table.loc[table.used & (table.band == b.upper()),
                      ["bp_rp0_center_mag", "g_minus_w0_median_mag", "scatter_mag"]]
            .to_numpy().T for b in BANDS]


def uncertainty(frame, name):
    delta = (numeric(frame, name + "_upper") - numeric(frame, name + "_lower")) / 2
    return np.where(np.isfinite(delta) & (delta >= 0), delta, 0.)


def predict(d, models, ag, ebp, has_match):
    g = numeric(d, "gmag")
    colour = numeric(d, "bp_rp") - ebp
    eag = uncertainty(d, "ag_gspphot")
    eebp = uncertainty(d, "ebpminrp_gspphot")
    photos = np.full((len(d), 4), np.nan)
    scat = np.full_like(photos, np.nan)
    photo_err = np.full_like(photos, np.nan)
    for j, (nodes, med, s) in enumerate(models):
        nominal = g - (1 - EXT[j]) * ag - np.interp(colour, nodes, med)
        pred_plus = g - (1 - EXT[j]) * (ag + eag) - np.interp(colour - eebp, nodes, med)
        pred_minus = g - (1 - EXT[j]) * (ag - eag) - np.interp(colour + eebp, nodes, med)
        shift = np.maximum(np.abs(pred_plus - nominal), np.abs(pred_minus - nominal))
        domain = (colour >= nodes[0] - 0.025) & (colour < nodes[-1] + 0.025) & np.isfinite(g)
        photos[domain, j] = nominal[domain]
        scat[domain, j] = np.interp(colour[domain], nodes, s)
        photo_err[domain, j] = np.hypot(scat[domain, j], shift[domain])
    q = flags(d, "ph_qual")
    cc_clear = flags(d, "cc_flags") == b"0"
    ext_clear = numeric(d, "ext_flag")[:, None] == 0
    obs = np.column_stack([numeric(d, b + "mpro") for b in BANDS])
    oe = np.column_stack([numeric(d, b + "mpro_error") for b in BANDS])
    with np.errstate(over="ignore", invalid="ignore"):
        flux = ZERO_JY * np.exp(-MAG_FACTOR * obs)
        model = ZERO_JY * np.exp(-MAG_FACTOR * photos)
    model_err = MAG_FACTOR * model * photo_err
    obs_err = MAG_FACTOR * flux * oe
    scatter_err = MAG_FACTOR * model * scat
    common = has_match[:, None] & np.isfinite(model) & np.isfinite(flux) & (flux > 0)
    detections = common & np.isin(q, [b"A", b"B", b"C"]) & np.isfinite(obs_err) & (obs_err > 0)
    up = common & (q == b"U")
    err = np.where(detections, np.hypot(obs_err, model_err), np.where(up, scatter_err, np.nan))
    excess = np.where(detections | up, flux - model, np.nan)
    limit = np.where(up, flux, np.nan)
    clear = cc_clear & ext_clear
    return photos, photo_err, model, model_err, excess, err, up, limit, clear, (
        detections & np.isin(q, [b"A", b"B"]) & clear)


def orbit_query():
    cols = ", ".join("o." + c for c in PHOT + ORBIT + ["mass_flame"])
    rank = "CASE nss_solution_type " + " ".join(
        f"WHEN '{name}' THEN {i}" for i, name in enumerate(TYPES)) + " ELSE 99 END"
    limits = ", ".join("x." + c for c in LIMITS)
    names = ", ".join("'" + n + "'" for n in TYPES)
    counts = ", ".join(f"o.{k}" for k in ("source_id", "nss_solution_type"))
    return f"""
        WITH orbit AS (
          SELECT * FROM read_parquet('{ORBITS}', file_row_number=true)
          WHERE nss_solution_type IN ({names})
        ), preferred AS (
          SELECT file_row_number, source_id,
              count(*) OVER (PARTITION BY source_id) AS n_solutions,
              {rank} < 3 AS astrometric
          FROM orbit
          QUALIFY row_number() OVER (PARTITION BY source_id
              ORDER BY {rank}, significance DESC NULLS LAST, file_row_number) = 1
        ), ancillary AS (
          SELECT source_id, nss_solution_type, {", ".join(LIMITS)}
          FROM read_parquet('{BOUNDS}', file_row_number=true)
          QUALIFY row_number() OVER (PARTITION BY source_id, nss_solution_type
              ORDER BY file_row_number) = 1
        ), selected AS (
          SELECT {counts}, p.n_solutions, p.astrometric,
              CASE WHEN p.astrometric THEN o.plx_o ELSE o.parallax END AS parallax_used,
              CASE WHEN p.astrometric THEN o.eplx_o ELSE o.parallax_error END AS parallax_err_used,
              {cols}
          FROM preferred p JOIN orbit o USING(file_row_number)
        )
        SELECT o.*, x.source_id IS NOT NULL AS ancillary_match, {limits}
        FROM selected o LEFT JOIN ancillary x USING(source_id, nss_solution_type)
        WHERE isfinite(parallax_used) AND isfinite(parallax_err_used) AND parallax_err_used > 0
              AND parallax_used > 5 * parallax_err_used
        ORDER BY source_id
    """


def sample():
    start = perf_counter()
    models = photo_models()
    (mg_nodes, m1_nodes), (mass_nodes, logl) = main_sequence()
    count = Counter()
    temporary = STAGE.with_suffix(".tmp")
    duck_tmp = OUT / ".duckdb_tmp"
    con = duckdb.connect()
    con.execute(f"SET threads={int(os.environ.get('SLURM_CPUS_PER_TASK', 1))}")
    con.execute("SET memory_limit='5GB'")
    con.execute(f"SET temp_directory='{duck_tmp}'")
    archive = con.execute(f"SELECT nss_solution_type, count(*) FROM read_parquet('{ORBITS}') "
                          "GROUP BY nss_solution_type").fetchall()
    count.update({f"archive_{t}": n for t, n in archive})
    reader = con.execute(orbit_query()).fetch_record_batch(BATCH)
    writer = None
    offset = 0
    try:
        for batch in reader:
            d = batch.to_pandas()
            plx, eplx = (numeric(d, name) for name in ("parallax_used", "parallax_err_used"))
            ag0, ebp0 = (numeric(d, name) for name in ("ag_gspphot", "ebpminrp_gspphot"))
            ag = np.where(np.isfinite(ag0), ag0, 0.)
            ebp = np.where(np.isfinite(ebp0), ebp0, 0.)
            abs_g = absolute_g(d, plx, ag)
            raw_m1 = numeric(d, "mass_flame")
            fallback = np.isfinite(abs_g) & ~((raw_m1 > 0) & np.isfinite(raw_m1))
            m1 = np.where((raw_m1 > 0) & np.isfinite(raw_m1), raw_m1, np.nan)
            m1[fallback] = 10**np.interp(abs_g[fallback], mg_nodes, m1_nodes)
            astro = d.astrometric.to_numpy(dtype=bool)
            columns = ["period", "period_error", "sma", "esma", "k1", "ek1",
                       "eccentricity", "eccentricity_error"]
            p, ep, a, ea, k, ek, e, ee = (numeric(d, col) for col in columns)
            m2, m2lo, valid = companion_masses(
                np.column_stack((astro, m1, p, ep, a, ea, plx, eplx, k, ek, e, ee)),
                MASS_SEED + offset)
            offset += len(d)
            with np.errstate(invalid="ignore", divide="ignore"):
                lum, lumlo = (10**np.interp(np.log10(m), mass_nodes, logl, left=np.nan,
                                           right=np.nan) for m in (m2, m2lo))
            tmin = roche_temperature(m1, m2lo, p, lumlo)
            sig = numeric(d, "significance")
            prec = (plx > 10 * eplx) & (sig > 10)
            dwarf = is_dwarf(d, abs_g)
            binary = prec & dwarf & (m2lo >= 0.08) & (m2 <= 3)
            has_match = matched(d)
            photos, photo_err, model, model_err, excess, err, up, limit, clear, clean = (
                predict(d, models, ag, ebp, has_match))
            # Positive physical fluxes and a finite error suffice for exclusion,
            # including an exactly zero intrinsic scatter in some bins.
            usable = np.isfinite(excess) & np.isfinite(err) & (err >= 0)
            excess[~usable] = np.nan
            err[~usable] = np.nan
            up &= usable
            result = {
                "source_id": d.source_id.to_numpy(dtype=np.int64),
                "nss_solution_type": d.nss_solution_type.to_numpy(),
                "kind": np.where(astro, "astrometric", "SB1"),
                "in_binary_sample": binary, "has_allwise_match": has_match,
                "parallax_used_mas": plx, "parallax_error_used_mas": eplx,
                "n_mass_draws_valid": valid, "M1": m1, "M2": m2, "M2_lo": m2lo,
                "L_MS_M2": lum, "L_MS_M2_lo": lumlo, "T_min": tmin
            }
            for j, b in enumerate(BANDS):
                for name, arr in (
                    ("photo_mag", photos), ("photo_mag_error", photo_err),
                    ("photo_flux_jy", model), ("photo_flux_error_jy", model_err),
                    ("excess_jy", excess), ("excess_error_jy", err), ("upper_limit", up),
                    ("upper_limit_jy", limit), ("clear_point_source", clear),
                    ("eligible_for_clean_excess", clean)
                ):
                    result[f"{b}_{name}"] = arr[:, j]
            tbl = pa.table({key: pa.array(value, from_pandas=True) for key, value in result.items()})
            if writer is None:
                writer = pq.ParquetWriter(temporary, tbl.schema, compression="zstd")
            writer.write_table(tbl)
            booleans = {
                "multiple_solutions_above_5sigma": d.n_solutions.to_numpy() > 1,
                "above_10sigma_and_significance_10": prec,
                "passes_above_and_main_sequence": prec & dwarf,
                "no_ancillary_join_above_5sigma": ~d.ancillary_match.to_numpy(),
                "no_valid_mass_draw": valid == 0,
                "some_invalid_mass_draws": (valid > 0) & (valid < 256),
                "fewer_than_half_valid_mass_draws": (valid > 0) & (valid < 128),
                "period_error_ge_1e9_days": ep >= 1e9,
                "sb1_eccentricity_error_ge_1e9": ~astro & (ee >= 1e9),
                "mass_fallback": fallback,
                "mass_fallback_clamped": fallback & ((abs_g < mg_nodes[0]) | (abs_g > mg_nodes[-1])),
                "binary_sample": binary, "binary_astrometric": binary & astro,
                "binary_sb1": binary & ~astro, "binary_allwise": binary & has_match,
                "binary_missing_ag": binary & ~np.isfinite(ag0),
                "binary_missing_reddening": binary & ~np.isfinite(ebp0),
                "binary_has_no_usable_band": binary & ~np.any(usable, axis=1),
                "binary_matched_no_usable_band": binary & has_match & ~np.any(usable, axis=1),
                "binary_missing_roche_temperature": binary & ~np.isfinite(tmin),
                "binary_tmin_below_50": binary & (tmin < 50),
                "binary_tmin_above_1500": binary & (tmin > 1500),
                "binary_with_zero_upper_limit_scatter": binary & np.any(up & (err == 0), axis=1)
            }
            count.update({name: int(mask.sum()) for name, mask in booleans.items()})
            count["systems_above_5sigma"] += len(d)
            if offset % (32 * BATCH) == 0:
                print(f"Processed {offset:,} parallax-selected sources", flush=True)
    finally:
        if writer is not None:
            writer.close()
        reader.close()
        con.close()
    assert offset and count["binary_sample"]
    temporary.replace(STAGE)
    write_json("sample_audit.json", {**count, "sample_seconds": perf_counter() - start,
                                    "mass_mc_seed_base": MASS_SEED})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["photosphere", "sample"])
    args = parser.parse_args()
    (calibrate if args.stage == "photosphere" else sample)()
