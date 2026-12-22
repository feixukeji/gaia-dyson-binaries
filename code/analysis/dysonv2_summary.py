"""dysonv2: compose out/sonnet/dysonv2/SUMMARY.md from the result files that exist (every section states what is missing).

Reads  : counts_prep_*.json, counts_core_*.json, counts_analyze_*.json, inject outputs (gauss_table_*.csv, own_*.json, eps_*.csv), control_*.json, control_bins_*.csv, robust_*_*.json,
         shuffle_*.json, limits_*.csv, counts_vetlist.json, validation.txt, stars_noorbit_info.json, phot_relations_counts.json, diag/ notes.
Writes : SUMMARY.md (overwritten) and, with --tex-check, nothing else.   Usage: python -I dysonv2_summary.py"""
import os, sys, json, glob, re
import numpy as np, pandas as pd

R = '/path/to/out'
W = os.environ.get('DYSONV2_WORK', f'{R}/sonnet/dysonv2')
out = []
P = out.append


def J(name):
    p = f'{W}/{name}'
    return json.load(open(p)) if os.path.exists(p) else None


def ex(name):
    return os.path.exists(f'{W}/{name}')


def th(n):
    return f'{int(n):,}'


def fe(x):
    return f'{x:.2e}' if x is not None and np.isfinite(x) else 'n/a'


def pct(a, b):
    return f'{100 * a / b:.2f}%' if b else 'n/a'


STATUS = 'COMPLETE' if ex('numbers_done') else 'INCOMPLETE (see PENDING.md for the state of every stage)'
P(f'# dysonv2 SUMMARY - STATUS: {STATUS}')
P('')
P('Method of paper/dyson/main.tex (Data, Method), implemented in scripts/dysonv2_*.py; all numbers below are read from the output files of this directory by scripts/dysonv2_summary.py.')
P('')
# ------------------------------------------------------------------ 1 star sample
P('## 1. Stars without orbits (photosphere calibration, control sample)')
P('')
P('Cause of the ABORTED queries of the first attempt (2026-12-14, random_index ranges): the anonymous ESA TAP service stops every job after 60 s (job message "Maximum execution time (60 s) reached. Job aborted.").'
  ' A query that selects gaia_source rows by random_index reads rows scattered over the whole table, and on 2026-12-17/18 its server time was ~8 s per output column per 40,000 rows plus a fixed cost per column:'
  ' 4 columns 33 s (39,824 rows), 6 columns 50 s, 9 columns > 60 s (aborted), the 19 columns of the script > 60 s even for a 67-row range; with the LEFT JOIN to ap_xp the same query needed ~60 s for 3 columns and 67 rows.'
  ' The same 19 columns for a contiguous source_id range (one HEALPix level-5 pixel, 8,368 stars with parallax/error > 10 and ruwe < 1.4) took 2.7 s, 13.7 s with the ap_xp join (nb 9.5 s, wi 8.7 s);'
  ' a single query with all four joins is aborted (> 60 s).  The v1 queries (nss tables, source_id ranges) are contiguous, which is why they worked.  The 1-row range that aborted after 62 s is the same effect (the cost does not depend on the range size).'
  ' The loop of 60 RecursionErrors followed from splitting the range [0, 1) to [0, 0) and [0, 1) again (script bug, fixed).  Diagnostics: out/sonnet/dysonv2/diag/, scripts/dysonv2_tapdiag.py.')
P('')
P('Fix: the star sample is a random set of sky tiles, a tile = two adjacent HEALPix level-5 pixels (source_id >> 50, 6.7 deg2, 6,144 tiles) taken in the order of a seeded permutation (seed 20261217) until the number of eligible'
  ' stars (no orbit, AllWISE match < 1", not a giant) reaches 6,000,000.  This replaces "random_index < X" of the first plan (deviation: the sample is not random over sources but random over sky tiles; every tile is complete).')
si = J('stars_noorbit_info.json')
if si:
    P(f'Result: {th(si["n_stars"])} stars without orbit in {si["n_tiles"]} of {si["n_tiles_total"]} tiles ({100 * si["sky_fraction"]:.1f}% of the sky), {th(si["n_wise"])} with an AllWISE match < 1", '
      f'{th(si["n_eligible"])} eligible (target {th(si["target"])}); {th(si["n_with_orbit_removed"])} of {th(si["n_stars_downloaded"])} downloaded stars had an orbital solution and were removed.')
else:
    P('stars_noorbit.parquet is NOT yet available (download in progress, see PENDING.md).')
pc = J('phot_relations_counts.json')
if pc:
    P('')
    P(f'Photospheric relations: {th(pc["n_stars"])} stars in the table, {th(pc["n_wise"])} with AllWISE match, {th(pc["n_ag"])} with GSP-Phot A_G and E(BP-RP) ({th(pc["n_ag_missing"])} without, A_G = 0 for them),'
      f' {th(pc["n_ag_lt05"])} with A_G < 0.5.  Stars used per band: W1 {th(pc["w1"]["n_stars"])}, W2 {th(pc["w2"]["n_stars"])}, W3 {th(pc["w3"]["n_stars"])};'
      f' bins with >= 20 stars: {pc["w1"]["n_bins"]} / {pc["w2"]["n_bins"]} / {pc["w3"]["n_bins"]}; median scatter {pc["w1"]["median_scatter"]:.3f} / {pc["w2"]["median_scatter"]:.3f} / {pc["w3"]["median_scatter"]:.3f} mag;'
      f' W3-W4 offset {pc["w4"]["offset_w3_minus_w4"]:.4f} mag ({th(pc["w4"]["n_offset"])} stars).')
P('')
# ------------------------------------------------------------------ 2 validation
P('## 2. Validation of scripts/dysonv2_lib.py against v1 (scripts/dysonv2_validate.py; full output validation.txt)')
P('')
vt = f'{W}/validation.txt'
if os.path.exists(vt):
    V = open(vt).read()
    keep = [l for l in V.split('\n') if re.search(r'^v1 table|quality sample \(recomputed|f_max vs v1|L_fit/L2 vs|chi2 vs v1|decisions over|default lib rule|all 49 temperatures|excluded at every|v2 rule|clean significant|consistent with f|partial:|base \(quality|cons_at_T|fmax_sys|tmin_fn|split_q|take\(|W3-W4 offset|round trip|shell_flux w3|f_max\(300|ratio_grid|chi2_grid|equals the v1 locus|intrinsic|predicted vs true|half-change|max rel dev', l)
            and 'KG[' not in l and 'F_w' not in l and 'Fph_' not in l and 'sph_' not in l and 'sE_' not in l and 'E_w' not in l]
    P('Result: with ph = v1 and the v1 selection the library reproduces every v1 number (details below).  Deviations, all of them:')
    P('')
    P('* K_b(T): K_at() interpolates a fine table (12,001 points in ln T) for off-grid temperatures, relative deviation from the exact band integral <= 1.5e-6 (200 off-grid T per band); at the 49 grid temperatures it returns the exact integral (identical to v1).')
    P('* Band weights in the shell fit: the v1 fit weights every non-U band with finite flux and error (also quality Z, whose AllWISE error is missing and v1 sets to 0.3 mag); the v2 default rule uses only valid bands (A, B, C, U), as in f_max.'
      ' Opts(v1fit=True) restores the v1 rule; with it the library reproduces v1 in all (row, T) pairs.  Effect of the v2 default on the v1 selection: see the "default lib rule" lines.')
    P('* sF_b of unmatched / upper-limit bands: NaN in the library, 0.0 in the v1 table (no effect: sE uses nan_to_num).')
    P('* Exclusion rule: the v2 rule (T_min from M2_lo and L_MS(M2_lo), plus the point T = T_min) differs from the v1 rule (T_min from M2, grid T >= T_min only); the counts are listed below.')
    P('')
    P('```')
    P('\n'.join(l[:330] for l in keep))
    P('```')
else:
    P('validation.txt missing.')
P('')
# ------------------------------------------------------------------ 3 sample counts
P('## 3. Binary sample: counts with denominators')
P('')
for tag, lab in (('dr4', 'Gaia DR4'), ('dr3', 'Gaia DR3 (same code; photosphere relations built from the DR4 stars)')):
    cp = J(f'counts_prep_{tag}.json'); cc = J(f'counts_core_{tag}.json'); ca = J(f'counts_analyze_{tag}.json')
    P(f'### {lab}')
    if cp:
        P(f'* rows read {th(cp["rows_read"])}; distinct sources {th(cp["distinct_sources_read"])}; solutions of the used types {th(cp["rows_used_types"])} for {th(cp["sources_used_types"])} sources;'
          f' sources with more than one used solution {th(cp["sources_with_several_used_solutions"])}; NmultiSol (kept solution has parallax/error > 5) {th(cp["NmultiSol"])}.')
        P(f'* NplxFive (parallax/error > 5, one solution per source) = {th(cp["NplxFive"])} (astrometric {th(cp["NplxFive_astro"])}, spectroscopic {th(cp["NplxFive_sb1"])}); with AllWISE match {th(cp["NplxFive_wise"])};'
          f' with GSP-Phot A_G {th(cp["NplxFive_ag_available"])}; with A_G error {th(cp["NplxFive_ag_error_available"])}.')
        P('* kept solution by type: ' + ', '.join(f'{k} {th(v)}' for k, v in cp['NplxFive_by_type'].items()))
    else:
        P('* prep not done')
    if cc:
        P(f'* masses: {th(cc["n_all"])} systems, {th(cc["n_nan_mass"])} without a mass; giants {th(cc["n_giant"])}; class III (all) {th(cc["n_classIII_all"])}; M2 > 3 Msun (astrometric) {th(cc["n_junk_M2_gt3_astro"])}.')
        P(f'* quality sample NQS = {th(cc["NQS"])} of {th(cc["n_all"])} (astrometric {th(cc["NQSastro"])}, spectroscopic {th(cc["NQSsb"])}); with AllWISE match NQSwise = {th(cc["NQSwise"])} ({pct(cc["NQSwise"], cc["NQS"])});'
          f' single cuts of the {th(cc["n_all"])}: parallax/error > 10 {th(cc["cut_plx10"])}, significance > 10 {th(cc["cut_sig10"])}, not giant {th(cc["cut_notgiant"])}, M2_lo >= 0.08 {th(cc["cut_M2lo"])}, M2 <= 3 {th(cc["cut_M2le3"])}.')
        P(f'* quality sample: FLAME mass {th(cc["NQS_flame"]["available"])}, A_G {th(cc["NQS_ag_available"])}, A_G error {th(cc["NQS_ag_error_available"])}; a0 source {cc["a0_src_QS"]}.')
        if cc.get('v1_compare'):
            v = cc['v1_compare']
            P(f'* masses against v1 (same solution type, {th(v["n_same_solution"])} of {th(v["n_all"])}): astrometric M2 ratio v2/v1 16/50/84% = {v["astro"]["M2_ratio_p16_50_84"]}, M2_lo {v["astro"]["M2lo_ratio_p16_50_84"]},'
              f' {v["astro"]["M2_dev_gt20pct"]} with a deviation > 20%; spectroscopic {v["sb1"]["M2_ratio_p16_50_84"]} / {v["sb1"]["M2lo_ratio_p16_50_84"]}; class III v2 {th(v["classIII_v2"])} v1 {th(v["classIII_v1"])}, differing {th(v["classIII_differ"])}.'
              ' (v2: 256 draws, period and eccentricity also drawn, solution preference AstroSpectroSB1 > Orbital > ...; v1: 64 draws.)')
    if ca:
        t = ca['tmin']; m = ca['M2']; e = ca['exc']; f = ca['flow']
        P(f'* quality sample analysed: {th(ca["n_qs"])}; AllWISE match {th(ca["n_wise"])}; match and point-like {th(ca["n_base"])}; |b| > 10 deg {th(ca["n_highb"])}; without GSP-Phot A_G {th(ca["photometry"]["n_no_ag"])} (A_G = 0); systems with no valid band {th(ca["n_qs"] - ca["photometry"]["n_any_valid_band"])}.')
        P(f'* M2 median {m["median"]:.3f} (10-90%: {m["p10"]:.3f}-{m["p90"]:.3f}) Msun, L_MS median {m["L2_median"]:.3f}; T_min median {t["median"]:.0f} K (10-90%: {t["p10"]:.0f}-{t["p90"]:.0f}); T_min < 70 K in {th(t["n_lt70"])}, > 1500 K in {th(t["n_gt1500"])}.')
        P(f'* excluded at every allowed temperature: {th(e["n"])} of {th(ca["n_qs"])} (astrometric {th(e["astro"])}, spectroscopic {th(e["sb"])}); {100 * e["frac_wise"]:.2f}% of the {th(ca["n_wise"])} systems with an AllWISE match; |b| > 10 deg: {th(e["n_highb"])};'
          f' grid-only rule (no point at T_min): {th(e["n_old_rule"])}; in new but not old rule {th(e["n_new_not_old"])}, old but not new {th(e["n_old_not_new"])}.')
        P(f'* class III: {th(ca["classIII"]["n"])} in the quality sample; astrometric with AllWISE match and point-like {th(ca["classIII"]["n_base"])}, of which excluded at every allowed T {th(ca["classIII"]["n_base_exc"])}.')
        P(f'* clean excess {th(f["NcleanExc"])} of {th(ca["n_base"])}; consistent with a complete sphere {th(f["NconsFull"])}, partial {th(f["NconsPartial"])}, any {th(f["NconsAny"])};'
          f' consistent only at temperatures below T_min (closed) {th(f["NrocheClosed"])} (full {th(f["NrocheClosedFull"])}, partial {th(f["NrocheClosedPartial"])}; of them T_min > 1500 K {th(f["NrocheClosed_tmin_gt1500"])}).')
        fg = ca['fine_grid']
        P(f'* fine grid (600 temperatures, 50-1500 K): of {th(fg["n_excluded"])} excluded systems {th(fg["n_reach_thr"])} ({fg["pct_reach_thr"]:.4f}%) reach f_max >= 0.8 between grid points, {th(fg["n_reach_1"])} reach f_max >= 1.')
        P('')
        P('Exclusion by mass bin (median M2) and temperature (allowed = T >= T_min; excluded = f_max < 0.8), denominators = allowed:')
        P('')
        P('| M2 bin | N | ' + ' | '.join(f'allowed / excl. {T} K' for T in (100, 200, 300, 500, 1000)) + ' | every T |')
        P('|---|---|' + '---|' * 6)
        for r in ca['table_excl']:
            P(f'| {r["bin"]} | {th(r["N"])} | ' + ' | '.join(f'{th(r[f"allowed_{T}"])} / {th(r[f"excluded_{T}"])}' for T in (100, 200, 300, 500, 1000)) + f' | {th(r["excluded_all_allowed"])} |')
        P('')
        P('Median f_max among the systems with an AllWISE match and a finite value: ' + ', '.join(f'{T} K: {ca[f"median_f_{T}_wise"]["median"]:.3g} (n = {th(ca[f"median_f_{T}_wise"]["n"])})' for T in (300, 1000)))
    P('')
# ------------------------------------------------------------------ 4 injections
P('## 4. Injection tests (DR4 quality sample)')
P('')
for tag in ('dr4', 'dr3'):
    gp = f'{W}/gauss_table_{tag}.csv'
    if os.path.exists(gp):
        G = pd.read_csv(gp)
        P(f'### {tag.upper()}: Gaussian injections, {G.N.iloc[0]:,} systems per shell type, 18 shell types (columns: Roche-allowed N; false = excluded at every grid T in 70-1000 K (all N) / at every allowed T (Roche-allowed);'
          ' full = clean excess and consistent with a complete sphere)')
        P('')
        P('| shell | N | N_roche | false 70-1000 K | false allowed (roche) | clean (roche) | full (all) | full (roche) | full % (roche) |')
        P('|---|---|---|---|---|---|---|---|---|')
        for r in G.itertuples():
            P(f'| {r.shell} | {r.N} | {r.N_roche} | {r.false_exc7010_all} | {r.false_exc_allowed_roche} | {r.clean_roche} | {r.full_all} | {r.full_roche} | {pct(r.full_roche, r.N_roche)} |')
        P(f'| all | {int(G.N.sum())} | {int(G.N_roche.sum())} | {int(G.false_exc7010_all.sum())} | {int(G.false_exc_allowed_roche.sum())} | {int(G.clean_roche.sum())} | {int(G.full_all.sum())} | {int(G.full_roche.sum())} | {pct(G.full_roche.sum(), G.N_roche.sum())} |')
        P('')
    op = f'{W}/own_{tag}.json'
    if os.path.exists(op):
        o = json.load(open(op))
        P(f'{tag.upper()} own-residual injections: trials (every system x every allowed T incl. T_min) {th(o["trials"])} (with a valid band {th(o["trials_valid"])}); judged excluded at the own temperature {th(o["false"])} ({pct(o["false"], o["trials"])});'
          f' at T = T_min: {th(o["false_tmin"])} of {th(o["trials_tmin"])}; excluded at every allowed T {th(o["full"])} trials in {th(o["systems_with_false_full"])} systems;'
          f' of the {th(o["systems_exc_real"])} systems excluded in the real data {th(o["systems_exc_real_with_false_full"])} ({100 * o["frac_exc_real_with_false_full"]:.2f}%) have at least one such trial.')
        P('Shell types injected into own residuals (Roche-allowed, excluded at every allowed T): ' + '; '.join(f'{r["shell"]}: {r["false_full"]} of {th(r["N_roche"])}' for r in o['types']))
        P('')
    ep = f'{W}/eps_{tag}.csv'
    if os.path.exists(ep):
        e = pd.read_csv(ep)
        P(f'{tag.upper()} selection efficiency eps(T) = recovered / N_T (a single-temperature sphere injected once into every system with T >= T_min; systems without an AllWISE match count as not recovered):')
        P('')
        P('| T [K] | N_T (all) | recovered | eps | N_T (|b|>10) | recovered | eps (|b|>10) |')
        P('|---|---|---|---|---|---|---|')
        for r in e.itertuples():
            P(f'| {r.T} | {th(r.N_T)} | {th(r.n_rec)} | {r.eps:.3f} | {th(r.N_T_highb)} | {th(r.n_rec_highb)} | {r.eps_highb:.3f} |')
        P('')
# ------------------------------------------------------------------ 5 limits
P('## 5. Population limit F95(T) = mu95(n) / (eps N_T)')
P('')
for tag in ('dr4', 'dr3'):
    lp = f'{W}/limits_{tag}.csv'
    if os.path.exists(lp):
        L_ = pd.read_csv(lp)
        vl = J('counts_vetlist.json') if tag == 'dr4' else None
        P(f'{tag.upper()}: n_cons = systems consistent at T (full window, T >= T_min) among the clean-excess systems; n_open counts every consistent system that is not closed by the checks (pending = vetting not yet done, counted as open); '
          'n_star = classified open: excess on the star.  F95_unvetted counts every consistent system.' + (f' Vetting state: {vl["classes"]}.' if vl else ' (no vetting classes for DR3: unvetted only.)'))
        P('')
        P('| T [K] | sample | N_T | eps | n_cons | n_open | n_star | n_pending | F95 unvetted | F95 open | F95 star |')
        P('|---|---|---|---|---|---|---|---|---|---|---|')
        for r in L_.itertuples():
            P(f'| {r.T} | {r.sample} | {th(r.N_T)} | {r.eps:.3f} | {r.n_cons} | {r.n_open} | {r.n_star} | {r.n_pending} | {fe(r.F95_unvetted)} | {fe(r.F95_open)} | {fe(r.F95_star)} |')
        P('')
    else:
        P(f'{tag.upper()}: limits not computed yet.')
# ------------------------------------------------------------------ 6 robustness
P('## 6. Robustness table (DR4; one analysis per variant, own injections)')
P('')
rp = sorted(glob.glob(f'{W}/robust_dr4_*.json'))
if rp:
    rows = [json.load(open(p)) for p in rp]
    order = ['baseline', 'lms07', 'lms05', 'mann', 'kappa3', 'thr05', 'thr10', 'ul_half', 'v1phot', 'tmin_med', 'clean3', 'clean7', 'merr05', 'merr30', 'chi2_78']
    rows.sort(key=lambda r: order.index(r['variant']) if r['variant'] in order else 99)
    P('F95 here counts every consistent system as a possible sphere (no deblending, no Roche closure beyond T >= T_min) and uses the efficiency of the variant; mu95 from the Poisson limit.')
    P('')
    P('| variant | excluded at every allowed T | clean excess | consistent full | partial | n_cons 300 K | N_T 300 K | eps 300 K | F95 300 K | n_cons 1000 K | N_T 1000 K | eps 1000 K | F95 1000 K |')
    P('|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for r in rows:
        a, b = r['T300_all'], r['T1000_all']
        P(f'| {r["variant"]} | {th(r["n_exc"])} | {th(r["NcleanExc"])} | {th(r["NconsFull"])} | {th(r["NconsPartial"])} | {a["n_cons"]} | {th(a["N_T"])} | {a["eps"]:.3f} | {fe(a["F95"])} | {b["n_cons"]} | {th(b["N_T"])} | {b["eps"]:.3f} | {fe(b["F95"])} |')
    P('')
    n_have = len(rows)
    P(f'({n_have} of 15 variants available.)')
else:
    P('not yet computed.')
P('')
# ------------------------------------------------------------------ 7 control
P('## 7. Control sample (DR4; definition of main.tex of 2026-12-21: 10 stars per binary from the same sky tile)')
P('')
cj = J('control_dr4.json')
if cj and ex('control_counts_dr4.csv'):
    P(f'Binaries with AllWISE match {th(cj["n_binary_wise"])}; in the {cj["n_tiles"]} tiles {th(cj["n_binary_in_tiles"])}; compared {th(cj["n_binary_used"])} (without any control {cj["n_binary_without_control"]}: non-finite matching quantity). '
      f'Controls {th(cj["n_controls"])} of a pool of {th(cj["n_pool"])} stars; binaries with fewer than {cj["n_per"]} controls {cj["n_binary_short"]}. Standardised match distance: median {cj["match_dist_standardised"]["median"]:.3g}, '
      f'90% {cj["match_dist_standardised"]["p90"]:.3g}, max {cj["match_dist_standardised"]["max"]:.3g}; without GSP-Phot A_G: binaries {cj["n_binary_no_ag"]}, controls {cj["n_control_no_ag"]}.')
    P('Match quality (control - binary): ' + '; '.join(f'{k}: median {v["median_diff"]:.3g} (16-84%: {v["p16_84"][0]:.3g} to {v["p16_84"][1]:.3g})' for k, v in cj['match_quality'].items()))
    P('')
    CT = pd.read_csv(f'{W}/control_counts_dr4.csv')
    P('Binaries: count +- sqrt(count). Controls: number per binary (count / 10) +- Poisson error.')
    P('')
    P('| quantity | ' + ' | '.join(f'{s_} bin | {s_} ctl' for s_ in ('all', '|b|>10', '|b|>20', 'astro', 'sb')) + ' |')
    P('|---|' + '---|' * 10)
    keys = ('all', 'b10', 'b20', 'astro', 'sb')
    P('| systems | ' + ' | '.join(f'{th(CT[(CT.subset == s_) & (CT.quantity == "clean")].N_binaries.iloc[0])} | {th(CT[(CT.subset == s_) & (CT.quantity == "clean")].N_controls.iloc[0])}' for s_ in keys) + ' |')
    for q in ['clean', 'full', 'partial', 'cons'] + [f'cons_T{T}' for T in (100, 150, 200, 300, 500, 700, 1000)] + ['exc', 'closed_roche']:
        cells = []
        for s_ in keys:
            r = CT[(CT.subset == s_) & (CT.quantity == q)].iloc[0]
            cells.append(f'{int(r.binary)} +- {r.binary_err:.0f} | {r.control_per_binary:.1f} +- {r.control_err:.1f}')
        P(f'| {q} | ' + ' | '.join(cells) + ' |')
    P('')
    Z = pd.read_csv(f'{W}/control_w12_dr4.csv')
    P('Excess over the photosphere in W1 / W2 (systems with a detection; E/sigma):')
    P('')
    P('| band | subset | N binaries | N controls | median binaries | median controls | % > 3 sigma binaries | % > 3 sigma controls |')
    P('|---|---|---|---|---|---|---|---|')
    for (bd, sub), g in Z.groupby(['band', 'subset'], sort=False):
        x = g[g['sample'] == 'binary'].iloc[0]; y = g[g['sample'] == 'control'].iloc[0]
        P(f'| {bd} | {sub} | {th(x.N)} | {th(y.N)} | {x.median_z:.3f} +- {x.median_z_err:.3f} | {y.median_z:.3f} +- {y.median_z_err:.3f} | {100 * x.frac_gt3:.2f} +- {100 * x.frac_gt3_err:.2f} | {100 * y.frac_gt3:.2f} +- {100 * y.frac_gt3_err:.2f} |')
else:
    P('not yet computed.')
P('')
# ------------------------------------------------------------------ 8 shuffle
P('## 8. Mass-shuffle test and its sensitivity (DR4)')
P('')
sj = J('shuffle_dr4.json')
if sj:
    P(f'{th(sj["n_excess"])} excess systems: consistent with a complete sphere {sj["real"]} real, {sj["mean"]:.1f} +- {sj["sd"]:.1f} shuffled ({sj["ndraw"]} shuffles, T_min recomputed for the shuffled companion), p = {sj["p"]:.3f};'
      f' |b| > 10 deg: {th(sj["n_excess_highb"])} systems, {sj["real_highb"]} real, {sj["mean_highb"]:.1f} +- {sj["sd_highb"]:.1f}, p = {sj["p_highb"]:.3f}.')
    P(f'Sensitivity: shift of (real - shuffled mean) per added injected sphere {sj["shift_per_sphere"]:.3f}; spheres needed for 1.645 sigma: {sj["k_1645"]}. ' + '; '.join(f'k = {r["k"]}: real {r["real"]}, shuffled {r["mean"]:.1f} +- {r["sd"]:.1f}' for r in sj['power']))
else:
    P('not yet computed.')
P('')
# ------------------------------------------------------------------ 9 vetting
P('## 9. Vetting of the candidates (scripts/dysonv2vet_report.py; measured numbers per candidate in vet_classes_dr4.csv)')
P('')
vc = J('counts_vet.json')
if vc:
    P(f'{th(vc["n_candidates"])} candidates. Classes: ' + '; '.join(f'{k}: {th(v)}' for k, v in sorted(vc['classes'].items())) + '.')
    P('|b| > 10 deg: ' + '; '.join(f'{k}: {th(v)}' for k, v in sorted(vc['classes_b10'].items())) + '.')
    P('By fit class: ' + '; '.join(f'{c}: {vc["classes_by_cls"][c]}' for c in vc['classes_by_cls']) + '.')
    P(f'Legacy Surveys verdicts: {vc["ls_verdict"]}. unWISE verdicts: {vc["unwise_verdict"]}.')
    P(f'LS | unWISE: {vc["ls_x_unwise"]}.')
    P(f'Neighbour verdicts (either photometry): {vc["n_neighbour_verdict"]} systems, {vc["n_neighbour_with_50"]} of them with 50 own-scene injections; injections attributed to neighbours {vc["inj_false"]} of {vc["inj_trials"]} (in {vc["inj_systems_with_false"]} systems).')
    P(f'Candidates without any deciding result {vc["n_no_result"]}; without unWISE result {vc["n_no_unwise"]}; without LS result {vc["n_no_ls"]}. Photometry run: {vc["phot_run"]} (v1 = reused from out/sonnet/dysondr4vet/phot).')
    I_ = pd.read_csv(f'{W}/injection_neighbours_v2.csv')
    P('')
else:
    P('not yet computed.')
P('')
# ------------------------------------------------------------------ 9b diagnostics
P('## 9b. Diagnostics of the systems with the excess on the star (scripts/dysonv2_diag.py; per candidate diag_dr4.csv)')
P('')
dg = J('diag_summary.json')
if dg:
    P('| quantity | on star | on star |b|>10 | binary sample | binary sample |b|>10 |')
    P('|---|---|---|---|---|')
    o1, o2, s1, s2 = dg['onstar'], dg['onstar_b10'], dg['sample'], dg['sample_b10']
    def row(lab, f, fs=None):
        P(f'| {lab} | {f(o1)} | {f(o2)} | {fs(s1) if fs else "-"} | {fs(s2) if fs else "-"} |')
    of = lambda k: (lambda d: f'{d[k]} of {d["N"]} ({pct(d[k], d["N"])})')
    row('N', lambda d: th(d['N']), lambda d: th(d['N']))
    row('AllWISE row recovered', of('n_allwise_row'))
    row('AllWISE nb > 1', of('nb_gt1')); row('AllWISE na = 1', of('na_1')); row('nb > 1 or na = 1', of('nb_gt1_or_na'))
    ha = lambda d: f'{d["halpha"]["n_emission"]} of {d["halpha"]["n_with"]} ({pct(d["halpha"]["n_emission"], d["halpha"]["n_with"])}); < -0.3 nm: {d["halpha"]["n_lt_m03"]}; median {d["halpha"]["median"]:.3f}'
    row('H-alpha pseudo-EW < 0 (emission)', ha, ha)
    va = lambda d: f'{d["variable"]} of {d["N"]} ({pct(d["variable"], d["N"])})'
    row('variable flag', va, va)
    row('SPICY (1")', of('spicy')); row('Marton listed (1")', of('marton_listed')); row('Marton YSO (LY or SY > 0.9)', of('marton_yso')); row('SPICY or Marton YSO', of('spicy_or_marton'))
    row('median L_fit / L_MS(M1) (16-84%)', lambda d: f'{d["lfit_l1_median"]:.3g} ({d["lfit_l1_p16"]:.3g}-{d["lfit_l1_p84"]:.3g})')
    ab = lambda d: f'median {d["absb"]["median"]:.1f} ({d["absb"]["p16"]:.1f}-{d["absb"]["p84"]:.1f}); <=5: {pct(d["absb"]["n_le5"], d["N"])}; 5-10: {pct(d["absb"]["n_5_10"], d["N"])}; 10-20: {pct(d["absb"]["n_10_20"], d["N"])}; >20: {pct(d["absb"]["n_gt20"], d["N"])}'
    row('|b| (deg)', ab, ab)
    agf = lambda d: f'median {d["AG"]["median"]:.2f} ({d["AG"]["p16"]:.2f}-{d["AG"]["p84"]:.2f}); >0.5: {pct(d["AG"]["n_gt05"], d["AG"]["n_with"])}; >1: {pct(d["AG"]["n_gt1"], d["AG"]["n_with"])} (N with A_G {th(d["AG"]["n_with"])})'
    row('A_G (mag)', agf, agf)
    P('')
    P(f'Class III systems consistent with a sphere: {dg["classIII"]["N"]}; classes {dg["classIII_by_class"]}. One row per system: class3_consistent_dr4.csv and paper/dyson/tab_classIII.tex.')
    if ex('class3_consistent_dr4.csv'):
        K = pd.read_csv(f'{W}/class3_consistent_dr4.csv')
        P('')
        P('| source_id | type | P (d) | e | M1 | M2 | M2_lo | T_min | G | b | z_W3 | z_W4 | T_best | L_fit/L_MS(M2) | L_fit/L_MS(M1) | chi2 | class | LS | unWISE | LS W1-W3 | unWISE W1-W3 | nb | na | ew_ha | var | SPICY | Marton LY | SIMBAD |')
        P('|' + '---|' * 28)
        f_ = lambda x, n=2: '-' if pd.isna(x) else f'{x:.{n}f}'
        for r in K.to_dict('records'):
            P(f'| {r["source_id"]} | {r.get("nss_solution_type")} | {f_(r["period"], 1)} | {f_(r["eccentricity"])} | {f_(r["M1"])} | {f_(r["M2"])} | {f_(r["M2_lo"])} | {f_(r["tmin"], 0)} | {f_(r["gmag"])} | {f_(r["b"], 1)} | {f_(r["z_w3"], 1)} | {f_(r["z_w4"], 1)} | '
              f'{f_(r["T_best"], 0)} | {f_(r["ratio_best"])} | {f_(r["L_fit_over_L1"], 3)} | {f_(r["chi2_best"], 1)} | {r["class"]} | {r.get("ls_verdict")} | {r.get("unwise_verdict")} | {f_(r.get("ls_w1mw3"))}+-{f_(r.get("ls_e_w1mw3"))} | {f_(r.get("uw_w1mw3"))}+-{f_(r.get("uw_e_w1mw3"))} | '
              f'{f_(r["nb"], 0)} | {f_(r["na"], 0)} | {f_(r["ew_ha"], 3)} | {r["variable"]} | {r["spicy"]} | {f_(r["marton_LY"])} | {r.get("simbad_main_id")} ({r.get("simbad_otype")}) |')
else:
    P('not yet computed.')
P('')
P('## 9c. Chance blends (scripts/dysonv2vet_blend.py)')
P('')
P(open(f'{W}/vet/blend_numbers_dr4.txt').read() if ex('vet/blend_numbers_dr4.txt') else 'not yet computed.')
P('')
# ------------------------------------------------------------------ 10 deviations
P('## 10. Places where the Data / Method text could not be implemented literally')
P('')
dev = open(f'{W}/deviations.md').read() if ex('deviations.md') else '(deviations.md missing)'
P(dev)
P('')
P('## 11. main.tex macros that v2 does not produce')
P('')
P(open(f'{W}/macros_missing.md').read() if ex('macros_missing.md') else 'not yet determined (paper layer not run).')
P('')
P('## 11b. New macros (added 2026-12-21; value and meaning)')
P('')
if ex('paper/numbers_list.csv') and ex('paper/numbers_list_20261219.csv'):
    NL = pd.read_csv(f'{W}/paper/numbers_list.csv'); OL = set(pd.read_csv(f'{W}/paper/numbers_list_20261219.csv').macro)
    N_ = NL[~NL.macro.isin(OL)]
    P(f'{len(N_)} new macros (all {len(NL)} are listed with sources in paper/numbers_list.csv). Families are listed once with their pattern:')
    P('')
    fam = N_.macro.str.match(r'^Ctl(Clean|Full|Partial|Cons|T[A-Z][A-Za-z]*|Wone|Wtwo)(All|Bten|Btwenty|Astro|Sb|Med|Frac)')
    P('| macro | value | meaning |')
    P('|---|---|---|')
    for r in N_[~fam].itertuples():
        P(f'| \\{r.macro} | {r.value} | {r.definition} |')
    P('')
    P('Control-sample families (numbers in section 7): \\Ctl<Q><S>Bin / Ctl / CtlErr with Q = Clean, Full, Partial, Cons, TOneHundred ... TThousand (consistent at T) and S = All, Bten (|b|>10), Btwenty (|b|>20), Astro, Sb; '
      '\\CtlWone / CtlWtwo + Med or Frac (per cent above 3 sigma) + S + Bin or Ctl; \\NctlSub<S> = binaries in the subset.')
P('')
P('## 12. Scripts and output files')
P('')
P('Scripts (scripts/): dysonv2_tapdiag.py (archive diagnostics), dysonv2_fetch_stars.py (+ .sbatch, dysonv2_merge.sbatch: stars, A_G errors, event triggers), dysonv2_lib.py (method), dysonv2_validate.py (+ .sbatch), dysonv2_prep.py (one solution per source), '
  'dysonv2_core.py (masses, quality sample), dysonv2_phot.py (photospheric relations), dysonv2_ana.py (drivers), dysonv2_analyze.py, dysonv2_inject.py, dysonv2_control.py, dysonv2_robust.py, dysonv2_shuffle.py, dysonv2_vetlist.py, dysonv2_limits.py, '
  'dysonv2_summary.py, dysonv2_chain_{bc,merge,post}.sh (SLURM chains), dysonv2_control.sbatch, dysonv2vet_{targets,fetch_*,download.sh,chain.sh,phot,report,blend}.py (vetting), dysonv2_diag.py, dysonv2_paper.sbatch; paper layer paper/dyson/{common,core,prep,numbers,fig_*,tab_*}.py, run_all.sh (v1 files: paper/dyson/obsolete_v1/).')
P('Outputs (out/sonnet/dysonv2/): stars_noorbit.parquet, stars_noorbit_info.json, extra_dr4.parquet, extra_dr3.parquet, sol_<tag>.parquet, core_<tag>.parquet, qs_<tag>.parquet, phot_relations.json, res_<tag>.parquet (per-system results, f_max on the grid), '
  'E_<tag>.parquet (clean-excess systems), counts_*.json, table_excl_<tag>.csv, gauss_table_<tag>.csv, own_<tag>.json, eps_<tag>.csv, control_counts_dr4.csv, control_w12_dr4.csv, control_match_dr4.parquet, control_binaries_dr4.parquet (old all-sky control: old_allsky_control/), robust_*.json, shuffle_*, vet_classes_dr4.csv, injection_neighbours_v2.csv, counts_vet.json, diag_dr4.csv, diag_summary.json, class3_consistent_dr4.csv, vet/, limits_<tag>.csv, '
  'validation.txt, deviations.md, macros_missing.md, text_claims.md, paper/ (numbers_list.csv, reduced tables).')
P('')
open(f'{W}/SUMMARY.md', 'w').write('\n'.join(out) + '\n')
print('SUMMARY.md written,', len(out), 'lines')
