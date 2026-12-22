"""dysonv2 stage b: one orbital solution per source and the parallax cut (paper Data section 'Gaia orbits').

Inputs : DR4: out/sonnet/dysondr4/nss_wise_dr4.parquet (+ out/sonnet/dysonv2/extra_dr4.parquet: A_G and E(BP-RP) errors);
         DR3: out/dark/nss_wise.parquet (+ extra_dr3.parquet).
Rule   : used solution types, in order of preference
           DR4 astrometric AstroSpectroSB1, Orbital, OrbitalAlternative; spectroscopic SB1, EclipsingSpectroSB1;
           DR3 astrometric AstroSpectroSB1, Orbital, OrbitalAlternative, OrbitalAlternativeValidated, OrbitalTargetedSearch, OrbitalTargetedSearchValidated;
               spectroscopic SB1, SB1C, EclipsingSpectro   (DR3 types missing in DR4 are placed after their DR4 neighbour).
         A source with several solutions of the used types keeps the first in this order (the choice is made first, the parallax cut afterwards).
         Parallax and its error: astrometric solutions the parallax of the orbital solution, spectroscopic ones the parallax of the main catalogue.
         Cut: parallax / error > 5 and parallax > 0 (counted as NplxFive; the factor-of-two safety margin of the later 10 per cent cut).
Output : out/sonnet/dysonv2/sol_<tag>.parquet (one row per source, columns needed by dysonv2_core.py), counts_prep_<tag>.json
         (rows read, distinct sources, solutions per type, sources with several used solutions, NmultiSol = those whose kept solution has parallax/error > 5, NplxFive,
          astrometric / spectroscopic split, number with AllWISE match, A_G error available, ...).
Usage  : python -I dysonv2_prep.py dr4|dr3 [--noextra]   (--noextra: A_G errors set to NaN; test runs)"""
import os, sys, json, time
import numpy as np, pandas as pd, pyarrow.parquet as pq

R = '/path/to/out'
WORK = os.environ.get('DYSONV2_WORK', f'{R}/sonnet/dysonv2')
TYPES = {
    'dr4': dict(astro=['AstroSpectroSB1', 'Orbital', 'OrbitalAlternative'], sb1=['SB1', 'EclipsingSpectroSB1'], path=f'{R}/sonnet/dysondr4/nss_wise_dr4.parquet'),
    'dr3': dict(astro=['AstroSpectroSB1', 'Orbital', 'OrbitalAlternative', 'OrbitalAlternativeValidated', 'OrbitalTargetedSearch', 'OrbitalTargetedSearchValidated'],
                sb1=['SB1', 'SB1C', 'EclipsingSpectro'], path=f'{R}/dark/nss_wise.parquet'),
}
KEEP = ['source_id', 'nss_solution_type', 'plx_o', 'eplx_o', 'ta', 'eta', 'tb', 'etb', 'tf', 'etf', 'tg', 'etg', 'period', 'period_error', 'eccentricity', 'eccentricity_error',
        'k1', 'ek1', 'significance', 'ra', 'dec', 'l', 'b', 'parallax', 'parallax_error', 'ruwe', 'pmra', 'pmdec', 'gmag', 'bp_rp', 'phot_variable_flag', 'p_star', 'sma', 'esma',
        'mass_flame', 'teff_gspphot', 'logg_gspphot', 'ag_gspphot', 'ebpminrp_gspphot', 'ew_ha', 'dr3_source_id', 'dr3_sep',
        'wise_sep', 'wise_nn', 'w1mpro', 'w1mpro_error', 'w2mpro', 'w2mpro_error', 'w3mpro', 'w3mpro_error', 'w4mpro', 'w4mpro_error', 'cc_flags', 'ext_flag', 'ph_qual', 'var_flag']


def main(tag, noextra=False):
    """two passes over the input (memory: ~1.5 GB): (1) choice of one solution per source from (id, type, parallax); (2) the chosen rows with all columns, streamed to parquet"""
    import pyarrow as pa
    t0 = time.time(); T = TYPES[tag]
    allt = T['astro'] + T['sb1']
    PF = pq.ParquetFile(T['path'])
    names = PF.schema_arrow.names
    D = pq.read_table(T['path'], columns=['source_id', 'nss_solution_type', 'plx_o', 'eplx_o', 'parallax', 'parallax_error']).to_pandas()
    cnt = dict(tag=tag, rows_read=int(len(D)), distinct_sources_read=int(D.source_id.nunique()), solutions_by_type_read={k: int(v) for k, v in D.nss_solution_type.value_counts().items()})
    D = D.drop_duplicates(['source_id', 'nss_solution_type'])
    D = D[D.nss_solution_type.isin(allt)].copy()
    cnt['rows_used_types'] = int(len(D)); cnt['sources_used_types'] = int(D.source_id.nunique())
    D['rank'] = D.nss_solution_type.map({t: i for i, t in enumerate(allt)}).astype(int)
    D['n_sol'] = D.groupby('source_id').source_id.transform('size').astype(int)
    cnt['sources_with_several_used_solutions'] = int(D[D.n_sol > 1].source_id.nunique())
    D = D.sort_values(['source_id', 'rank']).drop_duplicates('source_id', keep='first').reset_index(drop=True)
    astro = D.nss_solution_type.isin(T['astro']).values
    plx = np.where(astro, D.plx_o, D.parallax).astype(float); eplx = np.where(astro, D.eplx_o, D.parallax_error).astype(float)
    cut = ((plx / eplx) > 5) & (plx > 0)
    cnt['sources_kept_solution'] = int(len(D)); cnt['NmultiSol'] = int(((D.n_sol.values > 1) & cut).sum())
    cnt['kept_solution_by_type_all'] = {k: int(v) for k, v in D.nss_solution_type.value_counts().items()}
    keys = pd.DataFrame({'source_id': D.source_id.values[cut], 'nss_solution_type': D.nss_solution_type.values[cut], '_k': 1})
    del D
    cnt['NplxFive'] = int(len(keys))
    ex = f'{WORK}/extra_{tag}.parquet'
    ecols = ['ag_gspphot_lower', 'ag_gspphot_upper', 'ebpminrp_gspphot_lower', 'ebpminrp_gspphot_upper']
    X = None
    if not noextra and os.path.exists(ex):
        X = pd.read_parquet(ex)
        ek = ['source_id', 'nss_solution_type'] if 'nss_solution_type' in X.columns else ['source_id']
        X = X.drop_duplicates(ek)[ek + ecols]
        cnt['extra'] = f'{ex}: {len(X):,} rows'
    else:
        cnt['extra'] = 'not available (A_G errors NaN)'
    cols = [c for c in KEEP if c in names]
    writer = None; kinds = {}; types = {}; nwise = 0; nag = 0; nage = 0; n_out = 0
    for g in range(PF.num_row_groups):
        C = PF.read_row_group(g, columns=cols).to_pandas()
        C = C.drop_duplicates(['source_id', 'nss_solution_type'])
        C = C.merge(keys, on=['source_id', 'nss_solution_type'], how='inner').drop(columns='_k')
        if len(C) == 0:
            continue
        C['kind'] = np.where(C.nss_solution_type.isin(T['astro']), 'astro', 'sb1')
        C['plx'] = np.where(C.kind == 'astro', C.plx_o, C.parallax).astype(float); C['eplx'] = np.where(C.kind == 'astro', C.eplx_o, C.parallax_error).astype(float)
        if X is not None:
            ek = ['source_id', 'nss_solution_type'] if 'nss_solution_type' in X.columns else ['source_id']
            C = C.merge(X, on=ek, how='left')
        else:
            for c in ecols:
                C[c] = np.float32(np.nan)
        for k, v in C.kind.value_counts().items():
            kinds[k] = kinds.get(k, 0) + int(v)
        for k, v in C.nss_solution_type.value_counts().items():
            types[k] = types.get(k, 0) + int(v)
        nwise += int((C.wise_sep < 1).sum()); nag += int(C.ag_gspphot.notna().sum()); nage += int(np.isfinite(C.ag_gspphot_lower.values.astype(float)).sum()); n_out += len(C)
        tb = pa.Table.from_pandas(C, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(f'{WORK}/sol_{tag}.parquet', tb.schema)
        writer.write_table(tb)
        print(f'row group {g}: {len(C):,} rows kept; {time.time() - t0:.0f} s', flush=True)
    writer.close()
    cnt.update(NplxFive_written=int(n_out), NplxFive_astro=kinds.get('astro', 0), NplxFive_sb1=kinds.get('sb1', 0), NplxFive_by_type=types, NplxFive_wise=nwise,
               NplxFive_ag_available=nag, NplxFive_ag_error_available=nage, seconds=round(time.time() - t0))
    json.dump(cnt, open(f'{WORK}/counts_prep_{tag}.json', 'w'), indent=1)
    print(json.dumps(cnt, indent=1))


if __name__ == '__main__':
    main(sys.argv[1], '--noextra' in sys.argv)
