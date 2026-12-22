"""Validate the finished DR4 outputs and aggregate the paper and injection
counts into counts.txt and SUMMARY.md. Remove the completed bulk staging file.
"""

import json

import pandas as pd
import pyarrow.parquet as pq

from dysonindep2_catalogue import STAGE
from dysonindep2_evaluate import RESULT
from dysonindep2_injections import DRAW_SIZE
from dysonindep2_model import GRID, OUT

MODES = ("gaussian", "real_fixed", "real_allowed")
CSV_FILES = ("injections_gaussian", "injections_measured_18", "injections_measured_allowed")


def audit(name):
    return json.loads((OUT / f"{name}_audit.json").read_text())


def write(name, text):
    target = OUT / name
    tmp = target.with_suffix(".writing")
    tmp.write_text(text.rstrip() + "\n")
    tmp.replace(target)


def count_with_den(num, denom):
    return f"{num:,} / {denom:,}"


def main():
    photos, sample, tests = (audit(s) for s in ("photosphere", "sample", "evaluation"))
    inj = [audit(mode) for mode in MODES]
    p = pq.ParquetFile(RESULT)
    above = sample["systems_above_5sigma"]
    binary = sample["binary_sample"]
    clean = tests["clean_excess"]
    excluded = tests["excluded_every_allowed_T"]
    assert p.metadata.num_rows == tests["result_rows"] == above
    assert sample["binary_astrometric"] + sample["binary_sb1"] == binary
    assert tests["full"] + tests["partial"] + tests["clean_none"] == clean
    assert tests["only_below_Tmin"] <= tests["clean_none"]
    assert excluded <= tests["binary_testable_for_exclusion"] <= binary
    for t in GRID:
        for prefix in ("f_max", "chi2", "L_fit_over_L_MS_M2"):
            assert f"{prefix}_{t:04d}K" in p.schema_arrow.names
    assert inj[0]["sampling_pool_systems"] == sample["binary_allwise"]
    assert inj[2]["unique_system_counts"]["binary_systems"] == binary
    for j, (name, record) in enumerate(zip(CSV_FILES, inj)):
        frame = pd.read_csv(OUT / (name + ".csv"))
        assert len(frame) == (18 if j < 2 else len(GRID) + 2)
        rows = frame if j < 2 else frame.iloc[:-1]
        for key, value in record["counts"].items():
            assert int(rows[key].sum()) == value, (name, key, value)
        assert (rows.recovered_any == rows.recovered_full + rows.recovered_partial).all()
        assert (rows.wrong_every_allowed_T <= rows.allowed_range_testable).all()
        assert (rows.physical_wrong_at_injected_spectrum <= rows.physical_shape_testable).all()
        if j == 0:
            assert (rows.trials == DRAW_SIZE).all()
        if j == 1:
            assert (rows.trials == binary).all()
        if j == 2:
            assert (rows.wrong_every_allowed_T <= rows.wrong_at_injected_temperature).all()
            assert (rows.trials == rows.physical_trials).all()
    assert (OUT / "choices.md").exists()

    labels = {
        "systems_above_5sigma": (above, None),
        "binary_sample": (binary, above),
        "binary_astrometric": (sample["binary_astrometric"], binary),
        "binary_sb1": (sample["binary_sb1"], binary),
        "binary_allwise_match": (sample["binary_allwise"], binary),
        "binary_with_allowed_temperature": (tests["binary_with_allowed_temperature"], binary),
        "binary_testable_for_exclusion": (tests["binary_testable_for_exclusion"], binary),
        "excluded_every_allowed_T": (excluded, binary),
        "clean_excess": (clean, binary),
        "full": (tests["full"], clean),
        "partial": (tests["partial"], clean),
        "only_below_Tmin": (tests["only_below_Tmin"], clean),
        "T_min_gt_1500_K": (sample["binary_tmin_above_1500"], binary),
        "T_min_finite": (tests["T_min_finite"], binary),
        "fine_grid_reaches_fmax_0p8": (tests["fine_grid_excluded_reaches_0p8"], excluded),
        "fine_grid_reaches_fmax_1": (tests["fine_grid_excluded_reaches_1"], excluded),
        "multiple_solutions_above_5sigma": (sample["multiple_solutions_above_5sigma"], above),
        "binary_missing_A_G": (sample["binary_missing_ag"], binary),
        "binary_missing_photometric_bands": (sample["binary_has_no_usable_band"], binary),
        "binary_matched_missing_photometric_bands": (sample["binary_matched_no_usable_band"],
                                                   sample["binary_allwise"]),
        "control_eligible_matched": (photos["control_eligible_matched"], photos["control_input_rows"]),
        "W1_photosphere_calibration_stars": (photos["photosphere_w1_retained"],
                                           photos["photosphere_w1_parent"]),
        "W3_photosphere_calibration_stars": (photos["photosphere_w3_retained"],
                                           photos["photosphere_w3_parent"]),
    }
    counts = ["metric\tcount\tdenominator"]
    counts.extend(f"{key}\t{n}\t{den if den is not None else ''}" for key, (n, den) in labels.items())
    counts.append(f"median_T_min_K\t{tests['median_T_min_K']:.8f}\t{tests['T_min_finite']}")
    write("counts.txt", "\n".join(counts))

    offset = json.loads((OUT / "w3_w4_offset.json").read_text())
    summary = f"""# Independent DR4 dynamical Dyson-sphere test

The output contains **{above:,}** unique systems above 5σ in parallax and **{binary:,}** in the binary sample. The binary sample includes {sample["binary_astrometric"]:,} astrometric solutions, {sample["binary_sb1"]:,} SB1 solutions and {sample["binary_allwise"]:,} AllWISE matches.

- The paper's numerical rule excludes a complete sphere at every allowed temperature for **{count_with_den(excluded, binary)}** binaries. Of the {tests["binary_testable_for_exclusion"]:,} testable binaries, {excluded:,} meet that rule.
- **{count_with_den(clean, binary)}** binaries have a clean W3 or W4 excess. Among those, {tests["full"]:,} fit a full shell and {tests["partial"]:,} fit a partial shell at an allowed temperature of at least 70 K. A further {tests["only_below_Tmin"]:,} fit only below their Roche-lobe temperature.
- **{count_with_den(sample["binary_tmin_above_1500"], binary)}** binaries have a minimum temperature above 1500 K. The median is **{tests["median_T_min_K"]:.2f} K** over {tests["T_min_finite"]:,} finite values.
- On the 600-point check, {count_with_den(tests["fine_grid_excluded_reaches_0p8"], excluded)} coarse-grid exclusions reach \(f_\\mathrm{{max}}\\geq0.8\). Of these, {tests["fine_grid_excluded_reaches_1"]:,} reach unity.
- The W3–W4 offset is {offset["offset_mag"]:.4f} mag from {offset["n_stars"]:,} stars. The W1 and W3 calibrations use {photos["photosphere_w1_retained"]:,} and {photos["photosphere_w3_retained"]:,} stars in retained bins.

## Injection calibration

The table uses physically admissible trials for false-exclusion rates. Recovery counts use all attempted trials. The injected-spectrum statistic evaluates the actual composite spectrum for a multitemperature shell. The CSVs also contain all-trial false-exclusion numerators, physical recovery counts and testable denominators.

| Injections | Trials | Wrong at injected spectrum | Wrong at every allowed temperature | Recovered full | Recovered partial |
|---|---:|---:|---:|---:|---:|
"""
    names = ["Gaussian, 18 shell types", "Measured excess, 18 shell types",
             "Measured excess, every allowed temperature"]
    for label, item in zip(names, inj):
        c = item["counts"]
        summary += (f"| {label} | {c['trials']:,} | "
                    f"{count_with_den(c['physical_wrong_at_injected_spectrum'], c['physical_shape_testable'])} | "
                    f"{count_with_den(c['physical_wrong_every_allowed_T'], c['physical_allowed_range_testable'])} | "
                    f"{c['recovered_full']:,} | {c['recovered_partial']:,} |\n")
    totals = inj[2]["unique_system_counts"]
    false_count = sum(item["counts"]["physical_wrong_every_allowed_T"] for item in inj)
    summary += f"""
The own-excess temperature sweep recovered {count_with_den(totals["systems_recovered_any"], totals["systems_with_allowed_injection"])} distinct systems in at least one trial. Of those with an allowed injection, {totals["systems_with_testable_injection"]:,} had usable photometry. {totals["systems_wrong_at_any_injected_T"]:,} distinct systems had at least one false exclusion at the injected temperature, and {totals["systems_wrong_every_allowed_T_in_any_trial"]:,} had at least one false exclusion across the whole allowed range.
"""
    if false_count:
        summary += ("\nThe false closures fail the project's zero-false-closure calibration criterion. "
                    "The per-source exclusion flags report the paper's numerical rule.\n")
    else:
        summary += "\nThe calibration recorded zero false closures across the tested allowed ranges.\n"
    summary += """
## Files and runtimes

| Stage | Script | Outputs | Wall time |
|---|---|---|---:|
"""
    stages = [
        ("Photospheres", "dysonindep2_catalogue.py", "photosphere.csv, w3_w4_offset.json",
         photos["calibration_seconds"]),
        ("Sample and masses", "dysonindep2_catalogue.py", "sample_audit.json, staging Parquet",
         sample["sample_seconds"]),
        ("Exclusions and fits", "dysonindep2_evaluate.py", "indep_dr4.parquet, evaluation_audit.json",
         tests["evaluation_seconds"]),
        ("Gaussian injections", "dysonindep2_injections.py", "injections_gaussian.csv", inj[0]["seconds"]),
        ("Measured-excess shell types", "dysonindep2_injections.py", "injections_measured_18.csv",
         inj[1]["seconds"]),
        ("Measured-excess temperature sweep", "dysonindep2_injections.py", "injections_measured_allowed.csv",
         inj[2]["seconds"]),
    ]
    for stage, script, files, sec in stages:
        summary += f"| {stage} | `{script}` | {files} | {sec:.1f} s |\n"
    summary += """
`dysonindep2_model.py` implements the physical and statistical kernels, `dysonindep2_run.sbatch` runs each stage, and `dysonindep2_report.py` validates the output and writes this summary and `counts.txt`. The staged Parquet is removed after validation. The retained audit JSONs give denominators, seeds, timings and selection diagnostics. `choices.md` documents the interpretations.

`indep_dr4.parquet` is the per-source report. Its flags give the exclusion verdict and the clean-excess classification. In the names of the band columns, fluxes and flux errors are in Jy and magnitudes and their errors are in mag. Masses and main-sequence luminosities are in solar units and temperatures are in K. The fitted luminosity ratios are dimensionless. Nulls denote unavailable values.

The supplied control data lack tile identifiers or the tile list, so the tile count and sky area were unavailable. This run ends at the DR4 injection tests. DR3 comparison, attribution of excess to the target in images, and comparison with the existing pipeline were outside its scope.
"""
    write("SUMMARY.md", summary)
    STAGE.unlink(missing_ok=True)
    (OUT / "PENDING.md").unlink(missing_ok=True)
    tmp = OUT / ".duckdb_tmp"
    if tmp.exists() and not any(tmp.iterdir()):
        tmp.rmdir()


if __name__ == "__main__":
    main()
