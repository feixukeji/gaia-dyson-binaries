# gaia-dyson-binaries

Data and code for "Weighing hidden stars: limits on complete Dyson spheres from Gaia binary orbits and WISE" (X. Sun).

The orbit of a Gaia DR4 binary gives the mass of the unseen companion. If the companion were a main-sequence star inside a complete Dyson sphere, the sphere would have to emit the star's luminosity in the infrared. The paper compares this expected emission with AllWISE photometry for 1,615,706 binaries.

## data/binary_sample_limits.parquet

One row per system of the binary sample (1,615,706 rows).

| column | meaning |
|---|---|
| `source_id` | Gaia DR4 source identifier |
| `kind` | `astro` (astrometric orbit) or `sb1` (single-lined spectroscopic orbit, minimum masses) |
| `m2`, `m2_lo` | median and 16th percentile of the companion mass (solar masses) |
| `t_min` | lowest sphere temperature that fits inside the companion's Roche lobe (K) |
| `excluded_all_t` | a complete sphere is excluded at every allowed temperature up to 1500 K |
| `allwise` | AllWISE match within 1 arcsec |
| `below_photosphere` | the measured flux lies so far below the predicted photosphere that a sphere added to it would still be excluded; the predicted photosphere may be wrong |
| `fmax_100` ... `fmax_1000`, `fmax_tmin` | upper limit on the fraction of the luminosity of a main-sequence star of mass `m2_lo` that is re-emitted at 100 ... 1000 K and at `t_min`; empty without usable photometry. A complete sphere is excluded at that temperature if the value is below 0.8 |
| `allowed_100` ... `allowed_1000` | the Roche lobe can hold a sphere at that temperature |

## data/candidates.csv

The 4,976 candidates: systems with a W3 or W4 excess above 5 sigma that a complete or partial sphere could explain. Stars without a known companion show such excesses equally often.

| column | meaning |
|---|---|
| `source_id`, `dr3_source_id` | Gaia DR4 and DR3 identifiers |
| `ra`, `dec`, `l`, `b` | position at epoch 2017.5 (deg) |
| `g_mag`, `bp_rp`, `nss_solution_type`, `period_d` | Gaia photometry, type of orbital solution, period (days) |
| `m1`, `m2`, `m2_lo` | masses (solar masses) |
| `t_min`, `t_best` | lowest allowed and best-fitting sphere temperature (K) |
| `lfit_over_lms`, `chi2_best` | luminosity of the best fit relative to a main-sequence star of mass `m2`, and its chi-square |
| `fit` | `full` (ratio 1/3 to 3) or `partial` (0.03 to 1/3) |
| `z_w3`, `z_w4` | excess in units of its error |
| `excess` | `on_star` (1,773), `neighbours` (33), `neighbours_failed_check` (29; our fit also attributes some point sources added at the position of the binary to neighbours), `undetermined` (3,141) |
| `ls_verdict`, `unwise_verdict` | results from the Legacy Surveys catalogue and from our own fit to the unWISE images |
| `class_iii` | the orbit requires a dark companion |

## code/

* `analysis/` downloads the input tables and runs the analysis. `dysonv2_lib.py` holds the physical model and the tests; `dysonv2_prep.py`, `_phot`, `_core`, `_analyze`, `_inject`, `_control`, `_shuffle`, `_robust` and `_limits` are the steps; `dysonv2vet_*` measure whether the excess is on the star.
* `paper/` makes the numbers, figures and tables of the paper from the analysis results (`run_all.sh`).
* `independent/` is a second implementation written from the text of the paper alone.

The scripts are published as they were run on a SLURM cluster. Absolute paths are replaced by `/path/to/project` (scripts) and `/path/to/out` (data) and have to be set before running. Required: Python 3.11, numpy, scipy, pandas, pyarrow, astropy, astroquery, pyvo, numba, matplotlib, requests.

The code was written with the help of AI models (Claude by Anthropic and GPT by OpenAI).

## Licence

* Code: MIT (`LICENSE`).
* Data: CC BY-NC 4.0 (`data/LICENSE`). The tables contain Gaia data (ESA/Gaia/DPAC), which are distributed under CC BY-NC 3.0 IGO.
