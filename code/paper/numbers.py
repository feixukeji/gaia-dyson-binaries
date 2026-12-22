"""Every number of the paper, recomputed from the v2 analysis outputs (out/sonnet/dysonv2/, scripts/dysonv2_*.py).

Writes paper/dyson/numbers.tex (one \\newcommand per number; integers of 5+ digits with thin spaces; fractions and limits to 2 significant figures),
out/sonnet/dysonv2/paper/numbers_list.csv (macro, value, source, definition, methods_ref, latex, status), macros_missing.md (macros that v2 does not produce, with the reason),
text_claims.md (statements of main.tex that contain a hard-coded number or claim, with the v2 value) and checks_numbers.txt.
status: 'pending' = the input of the macro does not exist (yet); 'partial: ...' = computed from an incomplete stage (e.g. systems still to be vetted); '' = computed.
Run prep.py first.  Usage: python numbers.py   (test runs: DYSONV2_WORK=<dir>; the tex file is then written to <dir>/paper/tex/)"""
import sys, os
_HERE = os.path.dirname(os.path.abspath(__file__))
# this file is called numbers.py: the script directory must not shadow the standard-library module 'numbers' (numpy imports it)
sys.path[:] = [p for p in sys.path if os.path.abspath(p or '.') != _HERE]
import numbers, json, re
import numpy as np, pandas as pd
sys.path.append(_HERE)
from common import *
import core
from scipy.stats import chi2 as _chi2, wilcoxon

REG = Registry(); add = REG.add
CHK = []


def chk(s):
    CHK.append(s); print(s, flush=True)


J = core.jload
cp, cc, ca = J('counts_prep_dr4.json'), J('counts_core_dr4.json'), J('counts_analyze_dr4.json')
cp3, cc3, ca3 = J('counts_prep_dr3.json'), J('counts_core_dr3.json'), J('counts_analyze_dr3.json')
G4, G3 = core.gauss('dr4'), core.gauss('dr3')
O4, O3 = core.own('dr4'), core.own('dr3')
E4, E3 = core.eps('dr4'), core.eps('dr3')
L4, L3 = core.limits('dr4'), core.limits('dr3')
ZS = core.shuffle()
VL = J('counts_vetlist.json')
S_PREP, S_CORE, S_AN = 'counts_prep_dr4.json (dysonv2_prep.py)', 'counts_core_dr4.json (dysonv2_core.py)', 'counts_analyze_dr4.json (dysonv2_analyze.py)'
S_INJ, S_OWN, S_EPS = 'gauss_table_dr4.csv (dysonv2_inject.py)', 'own_dr4.json (dysonv2_inject.py)', 'eps_dr4.csv (dysonv2_inject.py)'
S_LIM = 'limits_dr4.csv (dysonv2_limits.py)'
MISSING = []                              # (macro, reason)


def A(macro, value, kind, source, definition, ref='', note=None, reason=None):
    add(macro, value, kind, source, definition, ref, note)
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        MISSING.append((macro, reason or f'input not available: {source}'))


def g(d, *keys, default=None):
    for k in keys:
        if d is None:
            return default
        d = d.get(k) if isinstance(d, dict) else None
    return d if d is not None else default


# ======================================================================== A. sample
ac = json.load(open(f'{DR4}/dl/counts.json'))
nt = ac['nss_two_body_orbit']
A('NsolAstroArchive', nt['Orbital'] + nt['AstroSpectroSB1'] + nt['OrbitalAlternative'], 'int', 'out/sonnet/dysondr4/dl/counts.json (nss_two_body_orbit by solution type)',
  'solutions of type Orbital, AstroSpectroSB1, OrbitalAlternative in the Gaia DR4 archive')
A('NsolSBArchive', nt['SB1'] + nt['EclipsingSpectroSB1'], 'int', 'out/sonnet/dysondr4/dl/counts.json', 'solutions of type SB1 and EclipsingSpectroSB1 in the archive')
A('NmultiSol', g(cp, 'NmultiSol'), 'int', S_PREP, 'sources with more than one solution of the used types whose kept solution has parallax/error > 5')
A('NplxFive', g(cp, 'NplxFive'), 'int', S_PREP, 'systems with parallax above 5 sigma (one solution per source)')
A('NQS', g(cc, 'NQS'), 'int', S_CORE, 'quality sample: M2_lo >= 0.08, M2 <= 3, parallax/error > 10, significance > 10, not giant')
A('NQSastro', g(cc, 'NQSastro'), 'int', S_CORE, 'quality sample, astrometric orbits')
A('NQSsb', g(cc, 'NQSsb'), 'int', S_CORE, 'quality sample, spectroscopic orbits')
A('NQSwise', g(cc, 'NQSwise'), 'int', S_CORE, 'quality sample with AllWISE match closer than 1 arcsec')
A('FQSwise', None if not cc else cc['NQSwise'] / cc['NQS'], 'sci', S_CORE, 'fraction of the quality sample with an AllWISE match')
A('TminMed', g(ca, 'tmin', 'median'), 'int', S_AN, 'median Roche-lobe minimum shell temperature T_min (K), quality sample')
A('TminLo', g(ca, 'tmin', 'p10'), 'int', S_AN, '10th percentile of T_min (K)')
A('TminHi', g(ca, 'tmin', 'p90'), 'int', S_AN, '90th percentile of T_min (K)')
A('NTminBelowSeventy', g(ca, 'tmin', 'n_lt70'), 'int', S_AN, 'quality-sample systems with T_min < 70 K')
A('NTminAboveFifteenHundred', g(ca, 'tmin', 'n_gt1500'), 'int', S_AN, 'quality-sample systems with T_min > 1500 K (no allowed temperature)')
A('MtwoMed', g(ca, 'M2', 'median'), 'f2', S_AN, 'median companion mass M2 (Msun)')
A('LmsMed', g(ca, 'M2', 'L2_median'), 'f3', S_AN, 'median main-sequence luminosity L_MS(M2) (Lsun)')
A('MtwoLo', g(ca, 'M2', 'p10'), 'f2', S_AN, '10th percentile of M2 (Msun)')
A('MtwoHi', g(ca, 'M2', 'p90'), 'f2', S_AN, '90th percentile of M2 (Msun)')
A('NclassIII', g(ca, 'classIII', 'n'), 'int', S_AN, 'class III (companion must be dark) systems in the quality sample')
A('NclassIIIbase', g(ca, 'classIII', 'n_base'), 'int', S_AN, 'class III astrometric systems with AllWISE match and point-like profile')
A('NclassIIIexcBase', g(ca, 'classIII', 'n_base_exc'), 'int', S_AN, 'of these, excluded at every allowed T')

# ======================================================================== B. exclusion
A('NexcNew', g(ca, 'exc', 'n'), 'int', S_AN, 'systems excluded at every allowed T (T_min and grid T in [T_min, 1500 K]; f_max < 0.8)')
A('NexcNewAstro', g(ca, 'exc', 'astro'), 'int', S_AN, 'of which astrometric')
A('NexcNewSB', g(ca, 'exc', 'sb'), 'int', S_AN, 'of which spectroscopic')
A('FexcNewWisePct', g(ca, 'exc', 'frac_wise'), 'pct1', S_AN, 'excluded at every allowed T / systems with AllWISE match, per cent')
pT = {r['T']: r for r in ca['per_T']} if ca else {}
A('NallowThreeHundred', g(pT, 300, 'allowed'), 'int', S_AN, 'systems for which a sphere at 300 K fits inside the Roche lobe (T_min <= 300 K)')
A('NexcTThreeHundred', g(pT, 300, 'excluded'), 'int', S_AN, 'of these, excluded at 300 K (f_max < 0.8)')
A('MedFThreeHundred', g(ca, 'median_f_300_wise', 'median'), 'sci', S_AN, 'median f_max at 300 K over the quality-sample systems with an AllWISE match and a finite value')
A('MedFThousand', g(ca, 'median_f_1000_wise', 'median'), 'sci', S_AN, 'median f_max at 1000 K, same set')
A('FineGridPct', g(ca, 'fine_grid', 'pct_reach_thr'), 'sci', S_AN, 'per cent of the excluded systems whose f_max reaches 0.8 between grid points on a grid of 600 temperatures (50-1500 K)')

# ======================================================================== C. injections
if G4 is not None:
    single = G4[G4['kind'] == 'single']; dbl = G4[G4['shell'] == '150+400_50'].iloc[0]
    A('NinjPerType', int(G4.N.iloc[0]), 'int', S_INJ, 'systems injected per shell type')
    A('GaussNAll', int(G4.N.sum()), 'int', S_INJ, 'injected systems, all 18 shell types')
    A('GaussNrocheAll', int(G4.N_roche.sum()), 'int', S_INJ, 'injections for which the shell fits in the Roche lobe (T_min <= coldest temperature of the shell), all types')
    A('GaussNrocheSingle', int(single.N_roche.sum()), 'int', S_INJ, 'Roche-allowed injections of the three single-temperature shells (120, 250, 600 K)')
    A('GaussNrocheDouble', int(dbl.N_roche), 'int', S_INJ, 'Roche-allowed injections of the 150 + 400 K shell with half of the luminosity in the cold component')
    A('GaussFalseNewDouble', int(dbl.false_exc_allowed_roche), 'int', S_INJ, 'of these, excluded at every allowed temperature')
    for nm, sh in (('OneTwenty', '120'), ('TwoFifty', '250'), ('SixHundred', '600'), ('Double', '150+400_50')):
        r = G4[G4['shell'] == sh].iloc[0]
        A('GaussFullFracPct' + nm, r.full_roche / r.N_roche, 'pct1', S_INJ, f'per cent of the Roche-allowed injections of shell {sh} that pass the full selection (clean excess and consistent with a complete sphere)')
    A('NrocheFalseDen', int(G4.full_roche.sum()), 'int', S_INJ, 'Roche-allowed injections passing the full selection (consistency is evaluated at allowed temperatures only, so none is closed by the Roche step)')
    A('GaussFalseSeventyAll', int(G4.false_exc7010_all.sum()), 'int', S_INJ, 'injections (all types, all systems) excluded at every grid T from 70 to 1000 K (main.tex states none)')
    A('GaussFalseNewSingle', int(single.false_exc_allowed_roche.sum()), 'int', S_INJ, 'Roche-allowed single-temperature injections excluded at every allowed T (main.tex states 0)')
else:
    for m_ in ('NinjPerType', 'GaussNAll', 'GaussNrocheAll', 'GaussNrocheSingle', 'GaussNrocheDouble', 'GaussFalseNewDouble', 'GaussFullFracPctOneTwenty', 'GaussFullFracPctTwoFifty',
               'GaussFullFracPctSixHundred', 'GaussFullFracPctDouble', 'NrocheFalseDen'):
        A(m_, None, 'int', S_INJ, 'injection table missing')
if O4:
    A('NownTrials', O4['trials'], 'int', S_OWN, 'own-residual trials: every quality-sample system x every allowed temperature (grid T >= T_min and T = T_min)')
    A('NownFalse', O4['false'], 'int', S_OWN, 'injected spheres judged excluded at their own temperature')
    A('FownFalse', O4['false'] / O4['trials'], 'sci', S_OWN, 'false-exclusion fraction per trial')
    A('FownFalsePct', 100 * O4['false'] / O4['trials'], 'f2', S_OWN, 'same in per cent')
    A('FownCoverPct', 100 * (1 - O4['false'] / O4['trials']), 'f1', S_OWN, 'coverage of the exclusion at one temperature, per cent')
    A('NownFull', O4['full'], 'int', S_OWN, 'trials in which the injected sphere is excluded at every allowed temperature')
    A('FownFull', O4['full'] / O4['trials'], 'sci', S_OWN, 'false full-claim fraction per trial')
    A('NownFullSys', O4['systems_with_false_full'], 'int', S_OWN, 'systems with at least one false full claim')
else:
    for m_ in ('NownTrials', 'NownFalse', 'FownFalse', 'FownFalsePct', 'FownCoverPct', 'NownFull', 'FownFull', 'NownFullSys'):
        A(m_, None, 'int', S_OWN, 'own-residual file missing')
e4 = E4.set_index('T') if E4 is not None else None
for T in (100, 300, 1000):
    A('Eps' + tw(T), None if e4 is None else float(e4.loc[T, 'eps']), 'sci', S_EPS, f'selection efficiency eps at {T} K: recovered / systems with T >= T_min (all systems, one injection each)')
A('EpsLimOneHundred', None if e4 is None else float(e4.loc[100, 'eps']), 'sci', S_EPS, 'efficiency eps(T) used in the limit at 100 K')
A('EpsDRthreeThreeHundred', None if E3 is None else float(E3.set_index('T').loc[300, 'eps']), 'sci', 'eps_dr3.csv (dysonv2_inject.py)', 'DR3 efficiency at 300 K')

# ======================================================================== D. consistent systems, flow
fl = g(ca, 'flow') or {}
A('NcleanExc', fl.get('NcleanExc'), 'int', S_AN, 'systems with a clean excess above 5 sigma in W3 or W4 (quality A/B, no artefact, point-like, AllWISE match < 1 arcsec)')
A('NconsFull', fl.get('NconsFull'), 'int', S_AN, 'clean-excess systems consistent with a complete sphere at an allowed temperature >= 70 K')
A('NconsPartial', fl.get('NconsPartial'), 'int', S_AN, 'clean-excess systems consistent only with a partial sphere (0.03 < L_fit/L_MS < 1/3)')
A('NconsAny', fl.get('NconsAny'), 'int', S_AN, 'full plus partial (consistent at an allowed temperature)')
A('NrocheClosed', fl.get('NrocheClosed'), 'int', S_AN, 'clean-excess systems consistent at some T >= 70 K only below T_min (closed by the Roche lobe)')
A('NrocheRemaining', fl.get('NrocheRemaining'), 'int', S_AN, 'systems passed on to the deblending step (= NconsAny)')
if ZS:
    j = ZS['j']
    A('ShuffleReal', ZS['real'], 'int', 'shuffle_dr4.json (dysonv2_shuffle.py)', 'excess systems consistent with a complete sphere in the real sample')
    A('ShuffleMean', ZS['draws'].mean(), 'f1', 'shuffle_dr4.json', 'mean of the shuffled counts')
    A('ShuffleSd', ZS['draws'].std(), 'f1', 'shuffle_dr4.json', 'standard deviation of the shuffled counts')
    A('ShuffleP', float((ZS['draws'] >= ZS['real']).mean()), 'sci', 'shuffle_dr4.json', 'fraction of shuffled counts >= the real count')
    A('ShuffleNdraw', len(ZS['draws']), 'int', 'shuffle_dr4.json', 'number of shuffles')
    A('ShuffleBtenMean', ZS['draws_b10'].mean(), 'f1', 'shuffle_dr4.json', '|b| > 10 deg: mean of the shuffled counts')
    A('ShuffleBtenSd', ZS['draws_b10'].std(), 'f1', 'shuffle_dr4.json', '|b| > 10 deg: standard deviation')
    A('ShuffleBtenReal', ZS['real_b10'], 'int', 'shuffle_dr4.json', '|b| > 10 deg: real count')
else:
    for m_ in ('ShuffleReal', 'ShuffleMean', 'ShuffleSd', 'ShuffleP', 'ShuffleNdraw', 'ShuffleBtenMean', 'ShuffleBtenSd', 'ShuffleBtenReal'):
        A(m_, None, 'int', 'shuffle_dr4.json', 'shuffle result missing')

# ======================================================================== E. vetting (scripts/dysonv2vet_report.py)
E = core.load_E() if core.exists('E_dr4.parquet') else None
cand = E[E.cand] if E is not None else None
VC = pd.read_csv(f'{W}/vet_classes_dr4.csv', low_memory=False) if core.exists('vet_classes_dr4.csv') else None
have_v = VC is not None and 'inj_n' in VC.columns and not VC['class'].astype(str).str.startswith('pending').any()
S_V = 'vet_classes_dr4.csv (dysonv2vet_report.py)'
VMAC = ('NdeblendLS', 'NdeblendUW', 'LSStar', 'LSNb', 'LSUnclear', 'NnbClosed', 'NfinalClosedNb', 'NopenOther', 'Nundet', 'NonStar', 'NonStarFull', 'NonStarPartial', 'NonStarLowB',
        'NonStarUW', 'NundetUW', 'NclassIIIonStar', 'NsimbadMatch', 'SimbadStar', 'SimbadEmStar', 'SimbadSBStar', 'NinjTrialsDRfour', 'NinjFalseDRfour')
if have_v:
    C = VC
    cls = C['class'].astype(str)
    ls_cov = C.ls_verdict.notna() & (C.ls_verdict != 'not covered')
    A('NdeblendLS', int(ls_cov.sum()), 'int', S_V, 'candidates with a Legacy Surveys result (inside the footprint; includes "no LS match")')
    A('NdeblendUW', int((C.deciding_source == 'unWISE').sum()), 'int', S_V, 'candidates decided by the unWISE photometry (outside the footprint)')
    A('LSStar', int((C.ls_verdict == 'excess on the star').sum()), 'int', S_V, 'Legacy Surveys verdict "excess on the star"')
    A('LSNb', int((C.ls_verdict == 'excess from neighbours').sum()), 'int', S_V, 'Legacy Surveys verdict "excess from neighbours"')
    A('LSUnclear', int(C.ls_verdict.isin(['unclear', 'no LS match']).sum()), 'int', S_V, 'Legacy Surveys verdict "unclear" or "no LS match"')
    A('NlsNoMatch', int((C.ls_verdict == 'no LS match').sum()), 'int', S_V, 'of which: no Legacy Surveys source within 1.5 arcsec of the star (undetermined)')
    os_ = C[cls == 'open: excess on the star']
    A('NnbClosed', int((cls == 'closed (neighbours, calibrated)').sum()), 'int', S_V, 'closed as neighbour cases (unWISE neighbours, LS not on the star, 0 of 50 injections misattributed)')
    A('NfinalClosedNb', int((cls == 'closed (neighbours, calibrated)').sum()), 'int', S_V, 'final class: closed, excess from neighbours')
    A('NopenOther', int((cls == 'open: neighbours, not calibrated').sum()), 'int', S_V, 'open: neighbour verdict, closure rule not met')
    A('Nundet', int((cls == 'open: undeterminable').sum()), 'int', S_V, 'open: excess cannot be placed')
    A('NonStar', len(os_), 'int', S_V, 'open: excess on the star')
    A('NonStarFull', int((os_.cls == 'full').sum()), 'int', S_V, 'on-star systems consistent with a complete sphere')
    A('NonStarPartial', int((os_.cls == 'partial').sum()), 'int', S_V, 'on-star systems partly consistent')
    A('NonStarLowB', int((os_.b.abs() <= 5).sum()), 'int', S_V, 'on-star systems with |b| <= 5 deg')
    A('NonStarBten', int((os_.b.abs() > 10).sum()), 'int', S_V, 'on-star systems with |b| > 10 deg')
    A('NonStarUW', int((os_.deciding_source == 'unWISE').sum()), 'int', S_V, 'on-star systems decided by unWISE photometry')
    A('NundetUW', int(((cls == 'open: undeterminable') & (C.deciding_source == 'unWISE')).sum()), 'int', S_V, 'undetermined, decided by unWISE')
    A('NclassIIIonStar', int((os_.classIII.astype(bool)).sum()), 'int', S_V, 'on-star systems that are also class III')
    ot = os_.simbad_otype.fillna('')
    nq = int((~os_.simbad_queried.astype(bool)).sum())
    note_s = f'partial: {nq} on-star systems without a SIMBAD query (service unavailable)' if nq else None
    A('NsimbadNotQueried', nq, 'int', S_V, 'on-star systems for which no SIMBAD answer exists')
    A('NsimbadMatch', int((ot != '').sum()), 'int', S_V, 'on-star systems with a SIMBAD source within 3 arcsec', note=note_s)
    A('SimbadStar', int((ot == '*').sum()), 'int', S_V, 'SIMBAD type "*" (star)', note=note_s)
    A('SimbadEmStar', int((ot == 'Em*').sum()), 'int', S_V, 'SIMBAD type "Em*"', note=note_s)
    A('SimbadSBStar', int((ot == 'SB*').sum()), 'int', S_V, 'SIMBAD type "SB*"', note=note_s)
    nbv = (C.ls_verdict == 'excess from neighbours') | (C.unwise_verdict == 'excess from neighbours')
    A('NnbVerdict', int(nbv.sum()), 'int', S_V, 'candidates with a neighbour verdict from either photometry (all injected 50 times)')
    A('NinjTrialsDRfour', int(C[nbv].inj_n.sum()), 'int', S_V, 'own-scene injection trials of the systems with a neighbour verdict')
    A('NinjFalseDRfour', int(C[nbv].inj_false_calls.sum()), 'int', S_V, 'injections attributed to neighbours in those trials')
    A('NinjSysFalse', int((nbv & (C.inj_false_calls > 0)).sum()), 'int', S_V, 'systems with at least one injection attributed to neighbours')
else:
    for m_ in VMAC:
        A(m_, None, 'int', S_V, 'vetting classes not computed', reason='needs vet_classes_dr4.csv from dysonv2vet_report.py')
# blends (stage h)
BDp, BCp = f'{W}/vet/blend_dr4.csv', f'{W}/vet/blend_control_dr4.csv'
if os.path.exists(BDp) and os.path.exists(BCp):
    BD = pd.read_csv(BDp); BC = pd.read_csv(BCp)
    SB = 'vet/blend_dr4.csv, vet/blend_control_dr4.csv'
    A('BlendN', len(BD), 'int', SB, 'on-star systems with a W3 magnitude and excess (blend estimate set)')
    A('BlendMu', BD.mu.sum(), 'f2', SB, 'expected number of chance blends: sum of mu_i')
    A('BlendMuLS', BD[BD.r_arcsec == 1.0].mu.sum(), 'f3', SB, 'same, inside the Legacy Surveys footprint (r = 1.0 arcsec)')
    A('BlendMuUW', BD[BD.r_arcsec == 2.5].mu.sum(), 'f2', SB, 'same, outside it (r = 2.5 arcsec)')
    A('BlendMuCtl', BC.mu.sum(), 'f2', SB, 'expected blends for the control sample matched in |b| and W3 magnitude')
    A('BlendDensRatio', BD.N_ann.sum() / BC.N_ann.sum(), 'f2', SB, 'density ratio of W3 sources around the set / control')
    dd = (BD.set_index('source_id').n_per_deg2 - BC.set_index('matched_to').n_per_deg2.reindex(BD.source_id.values)).values
    A('BlendWilcoxP', wilcoxon(dd[np.isfinite(dd)]).pvalue, 'sci', SB, 'Wilcoxon signed-rank p of the paired density difference')
else:
    for m_ in ('BlendN', 'BlendMu', 'BlendMuLS', 'BlendMuUW', 'BlendMuCtl', 'BlendDensRatio', 'BlendWilcoxP'):
        A(m_, None, 'int', 'vet/blend_dr4.csv, vet/blend_control_dr4.csv', 'blend estimate not yet computed', reason='stage h (AllWISE neighbour counts from IRSA / VizieR) not run: needs the on-star set')

# ======================================================================== F. limits
note_v = None if have_v else 'vetting incomplete'
FL = {'OneHundred': 100, 'TwoHundred': 200, 'ThreeHundred': 300, 'FiveHundred': 500, 'SevenHundred': 700, 'Thousand': 1000}
if L4 is not None:
    a = L4[L4['sample'] == 'all'].set_index('T'); h = L4[L4['sample'] == 'highb'].set_index('T')
    for nm, T in FL.items():
        if T in a.index:
            A('FlimAll' + nm, float(a.loc[T, 'F95_open']), 'sci', S_LIM, f'upper limit F95 at {T} K, every open system counted as a possible sphere (pending systems counted as open)', note=note_v)
            A('FlimAllBten' + nm, float(h.loc[T, 'F95_open']), 'sci', S_LIM, f'same, |b| > 10 deg (not used in main.tex)', note=note_v)
        if T in a.index and T >= 300:
            A('FlimStar' + nm, float(a.loc[T, 'F95_star']), 'sci', S_LIM, f'upper limit F95 at {T} K, only the systems with the excess on the star', note=note_v)
    A('NopenTThreeHundred', int(a.loc[300, 'n_open']), 'int', S_LIM, 'open systems consistent at 300 K', note=note_v)
    A('NTlimThreeHundred', int(a.loc[300, 'N_T']), 'int', S_LIM, 'N_T at 300 K: quality-sample systems with T_min <= 300 K')
    A('NTlimOneHundred', int(a.loc[100, 'N_T']), 'int', S_LIM, 'N_T at 100 K')
else:
    for nm, T in FL.items():
        A('FlimAll' + nm, None, 'sci', S_LIM, 'limits not computed')
        if T >= 300:
            A('FlimStar' + nm, None, 'sci', S_LIM, 'limits not computed')
    for m_ in ('NopenTThreeHundred', 'NTlimThreeHundred', 'NTlimOneHundred'):
        A(m_, None, 'int', S_LIM, 'limits not computed')

# ======================================================================== G. DR3 comparison
Q4 = core.load_qs('dr4', ['source_id', 'gmag', 'plx', 'M2', 'exc_new', 'dr3_source_id', 'dr3_sep', 'full', 'partial']) if core.exists('paper/qs_dr4.parquet') else None
Q3 = core.load_qs('dr3', ['source_id', 'gmag', 'plx', 'M2', 'exc_new', 'full', 'partial']) if core.exists('paper/qs_dr3.parquet') else None
S_D3 = 'paper/qs_dr3.parquet, counts_analyze_dr3.json (same code on the DR3 orbits)'
if Q4 is not None:
    A('GmedDRfour', float(np.median(Q4.gmag)), 'f1', 'paper/qs_dr4.parquet', 'median G of the DR4 quality sample')
    A('DmedDRfour', float(np.median(1000 / Q4.plx)), 'int', 'paper/qs_dr4.parquet', 'median distance 1/parallax (pc), DR4 quality sample')
else:
    A('GmedDRfour', None, 'f1', 'paper/qs_dr4.parquet', 'prep.py not run'); A('DmedDRfour', None, 'int', 'paper/qs_dr4.parquet', 'prep.py not run')
if Q3 is not None:
    A('NDRthreeQS', len(Q3), 'int', S_D3, 'DR3 quality sample')
    A('GmedDRthree', float(np.median(Q3.gmag)), 'f1', S_D3, 'median G, DR3 quality sample')
    A('DmedDRthree', float(np.median(1000 / Q3.plx)), 'int', S_D3, 'median distance (pc), DR3 quality sample')
    A('NDRthreeExcNew', int(Q3.exc_new.sum()), 'int', S_D3, 'DR3 systems excluded at every allowed T')
    A('NTlimDRthreeThreeHundred', None if E3 is None else int(E3.set_index('T').loc[300, 'N_T']), 'int', 'eps_dr3.csv', 'DR3 N_T at 300 K')
    if Q4 is not None:
        d4 = Q4[Q4.dr3_source_id.notna()].copy(); d4['dr3_source_id'] = d4.dr3_source_id.astype('int64')
        d4 = d4.sort_values(['dr3_source_id', 'dr3_sep']).drop_duplicates('dr3_source_id')
        X = d4.merge(Q3[['source_id', 'M2', 'full', 'partial']].rename(columns={'source_id': 'dr3_source_id', 'M2': 'M2_dr3', 'full': 'full3', 'partial': 'partial3'}), on='dr3_source_id')
        A('NpairQS', len(X), 'int', 'paper/qs_dr4.parquet + qs_dr3.parquet', 'systems in both quality samples (DR4 system matched to its closest DR3 counterpart, one pair per DR3 source)')
        r = (X.M2 / X.M2_dr3).values
        A('MtwoRatioMed', float(np.median(r)), 'f3', 'as above', 'median M2(DR4) / M2(DR3) for the paired systems')
        A('MtwoRatioLo', float(np.percentile(r, 10)), 'f2', 'as above', '10th percentile of the ratio')
        A('MtwoRatioHi', float(np.percentile(r, 90)), 'f2', 'as above', '90th percentile of the ratio')
        c3 = (Q3.full | Q3.partial)
        A('NDRthreeCand', int(c3.sum()), 'int', S_D3, 'DR3 systems consistent with a complete or partial sphere (same code and thresholds)')
        ids3 = set(Q3.source_id[c3])
        inq = d4[d4.dr3_source_id.isin(ids3)]
        A('NDRthreeCandInQSfour', len(inq), 'int', 'as above', 'DR3 candidates whose closest DR4 counterpart is in the DR4 quality sample')
        A('NDRthreeCandStill', int((inq.full | inq.partial).sum()), 'int', 'as above', 'of these, consistent again with the DR4 orbits')
    else:
        for m_ in ('NpairQS', 'MtwoRatioMed', 'MtwoRatioLo', 'MtwoRatioHi', 'NDRthreeCand', 'NDRthreeCandInQSfour', 'NDRthreeCandStill'):
            A(m_, None, 'int', 'paper/qs_dr4.parquet', 'prep.py not run')
else:
    for m_ in ('NDRthreeQS', 'GmedDRthree', 'DmedDRthree', 'NDRthreeExcNew', 'NTlimDRthreeThreeHundred', 'NpairQS', 'MtwoRatioMed', 'MtwoRatioLo', 'MtwoRatioHi', 'NDRthreeCand', 'NDRthreeCandInQSfour', 'NDRthreeCandStill'):
        A(m_, None, 'int', S_D3, 'DR3 analysis not available')
for m_, k in (('NDRthreeOnStar', 'int'), ('FlimDRthreeThreeHundred', 'sci'), ('FlimDRthreeFiveHundred', 'sci'), ('FlimDRthreeSevenHundred', 'sci'), ('FlimDRthreeThousand', 'sci'),
              ('NopenDRthreeTThreeHundred', 'int')):
    A(m_, None, k, 'none', 'DR3 vetting and DR3 limits (task: not part of v2)', reason='DR3 vetting (deblending, own-scene injections) and the DR3 limit were excluded from the v2 task')

# ======================================================================== H. stars without orbits and extinction
si = J('stars_noorbit_info.json'); pr = J('phot_relations_counts.json')
A('NstarTiles', si['n_tiles'], 'int', 'stars_noorbit_info.json', 'sky tiles (two adjacent level-5 HEALPix pixels) of the stars without orbits')
A('StarSkyPct', 100 * si['sky_fraction'], 'f1', 'stars_noorbit_info.json', 'per cent of the sky covered by these tiles')
A('NstarElig', si['n_eligible'], 'int', 'stars_noorbit_info.json', 'stars without orbits passing the cuts (parallax/error > 10, RUWE < 1.4, main sequence) with an AllWISE match within 1 arcsec')
qa = pd.read_parquet(f'{W}/qs_dr4.parquet', columns=['ag_gspphot', 'ebpminrp_gspphot'])
A('NnoAG', int((~(np.isfinite(qa.ag_gspphot.astype(float)) & np.isfinite(qa.ebpminrp_gspphot.astype(float)))).sum()), 'int', 'qs_dr4.parquet', 'binary-sample systems without GSP-Phot extinction / reddening (A_G = 0 used)')
A('NphotWone', pr['w1']['n_stars'], 'int', 'phot_relations_counts.json (dysonv2_phot.py)', 'stars used for the photospheric relation in W1')
A('NphotWtwo', pr['w2']['n_stars'], 'int', 'phot_relations_counts.json', 'stars used for the relation in W2')
A('NphotWthree', pr['w3']['n_stars'], 'int', 'phot_relations_counts.json', 'stars used for the relation in W3')
A('FineGridNreachOne', g(ca, 'fine_grid', 'n_reach_1'), 'int', S_AN, 'excluded systems whose f_max reaches 1 between grid points')

# ======================================================================== I. control sample (dysonv2_control.py)
ctl = J('control_dr4.json')
S_CT = 'control_counts_dr4.csv (dysonv2_control.py)'
SUBS = {'all': 'All', 'b10': 'Bten', 'b20': 'Btwenty', 'astro': 'Astro', 'sb': 'Sb'}
QUANT = {'clean': 'Clean', 'full': 'Full', 'partial': 'Partial', 'cons': 'Cons'}
QUANT.update({f'cons_T{T}': 'T' + tw(T) for T in TLIST})
if ctl is not None and core.exists('control_counts_dr4.csv'):
    A('NctlBin', ctl['n_binary_used'], 'int', 'control_dr4.json', 'binary-sample systems with an AllWISE match in the sky tiles that are compared (those with finite matching quantities)')
    A('NctlPer', ctl['n_per'], 'int', 'control_dr4.json', 'stars without an orbit matched to each binary')
    A('NctlTot', ctl['n_controls'], 'int', 'control_dr4.json', 'control stars')
    A('NctlInTiles', ctl['n_binary_in_tiles'], 'int', 'control_dr4.json', 'binary-sample systems with an AllWISE match in the sky tiles')
    A('NctlShort', ctl['n_binary_short'], 'int', 'control_dr4.json', 'binaries with fewer than 10 controls (weights 1/n)')
    CT = pd.read_csv(f'{W}/control_counts_dr4.csv').set_index(['subset', 'quantity'])
    for sk, sn in SUBS.items():
        A('NctlSub' + sn, int(CT.loc[(sk, 'clean'), 'N_binaries']), 'int', S_CT, f'binaries compared, subset {sk}')
        for qk, qn in QUANT.items():
            r = CT.loc[(sk, qk)]
            d = f'{qk} systems, subset {sk}'
            A('Ctl' + qn + sn + 'Bin', int(r.binary), 'int', S_CT, d + ': binaries')
            A('Ctl' + qn + sn + 'Ctl', float(r.control_per_binary), 'f1', S_CT, d + ': controls per binary (weighted)')
            A('Ctl' + qn + sn + 'CtlErr', float(r.control_err), 'f1', S_CT, d + ': Poisson error of the control number')
    W12 = pd.read_csv(f'{W}/control_w12_dr4.csv').set_index(['band', 'subset', 'sample'])
    for bk, bn in (('w1', 'Wone'), ('w2', 'Wtwo')):
        for sk, sn in SUBS.items():
            for smp, mn in (('binary', 'Bin'), ('control', 'Ctl')):
                r = W12.loc[(bk, sk, smp)]
                A(f'Ctl{bn}Med{sn}{mn}', float(r.median_z), 'f2', 'control_w12_dr4.csv', f'{bk} excess: median E/sigma, {smp}, subset {sk}')
                A(f'Ctl{bn}Frac{sn}{mn}', 100 * float(r.frac_gt3), 'f2', 'control_w12_dr4.csv', f'{bk} excess: per cent above 3 sigma, {smp}, subset {sk}')
else:
    A('NctlBin', None, 'int', 'control_dr4.json', 'control sample not run'); A('NctlPer', None, 'int', 'control_dr4.json', 'control sample not run')

# ======================================================================== J. diagnostics (dysonv2_diag.py)
dg = J('diag_summary.json')
S_DG = 'diag_summary.json (dysonv2_diag.py)'
if dg is not None:
    for sk, sn in (('', ''), ('_b10', 'Bten')):
        o_, s_ = dg['onstar' + sk], dg['sample' + sk]
        lab = 'on-star systems' + (' at |b| > 10 deg' if sk else '')
        A('DiagN' + sn, o_['N'], 'int', S_DG, lab)
        for key, mac, txt in (('nb_gt1', 'DiagNbMulti', 'AllWISE nb > 1'), ('na_1', 'DiagNa', 'AllWISE na = 1'), ('nb_gt1_or_na', 'DiagDeblend', 'AllWISE nb > 1 or na = 1'),
                              ('variable', 'DiagVar', 'phot_variable_flag VARIABLE'), ('spicy', 'DiagSpicy', 'in SPICY within 1 arcsec'), ('marton_listed', 'DiagMartonListed', 'listed in Marton et al. within 1 arcsec'),
                              ('marton_yso', 'DiagMarton', 'Marton et al. YSO probability (LY or SY) > 0.9'), ('spicy_or_marton', 'DiagYso', 'SPICY or Marton YSO'), ('n_allwise_row', 'DiagAllwiseRow', 'AllWISE row recovered')):
            A(mac + sn, o_[key], 'int', S_DG, f'{lab}: {txt}')
        A('DiagHalphaN' + sn, o_['halpha']['n_with'], 'int', S_DG, lab + ': with an H-alpha pseudo-equivalent width')
        A('DiagHalphaEm' + sn, o_['halpha']['n_emission'], 'int', S_DG, lab + ': pseudo-equivalent width < 0 (emission)')
        A('DiagHalphaStrong' + sn, o_['halpha']['n_lt_m03'], 'int', S_DG, lab + ': pseudo-equivalent width < -0.3 nm')
        A('DiagHalphaEmPct' + sn, 100 * o_['halpha']['n_emission'] / o_['halpha']['n_with'], 'f1', S_DG, lab + ': per cent with emission')
        A('DiagSampleHalphaEmPct' + sn, 100 * s_['halpha']['n_emission'] / s_['halpha']['n_with'], 'f1', S_DG, 'binary sample: per cent with emission')
        A('DiagSampleHalphaStrongPct' + sn, 100 * s_['halpha']['n_lt_m03'] / s_['halpha']['n_with'], 'f2', S_DG, 'binary sample: per cent with pseudo-EW < -0.3 nm')
        A('DiagHalphaStrongPct' + sn, 100 * o_['halpha']['n_lt_m03'] / o_['halpha']['n_with'], 'f1', S_DG, lab + ': per cent with pseudo-EW < -0.3 nm')
        A('DiagVarPct' + sn, 100 * o_['variable'] / o_['N'], 'f1', S_DG, lab + ': per cent variable')
        A('DiagSampleVarPct' + sn, 100 * s_['variable'] / s_['N'], 'f1', S_DG, 'binary sample: per cent variable')
        A('DiagLfitLone' + sn, o_['lfit_l1_median'], 'sci', S_DG, lab + ': median L_fit / L_MS(M1)')
        A('DiagLfitLoneLo' + sn, o_['lfit_l1_p16'], 'sci', S_DG, lab + ': 16th percentile of L_fit / L_MS(M1)')
        A('DiagLfitLoneHi' + sn, o_['lfit_l1_p84'], 'sci', S_DG, lab + ': 84th percentile of L_fit / L_MS(M1)')
        for k_, mn, fmt in (('absb', 'Absb', 'f1'), ('AG', 'AG', 'f2')):
            A(f'DiagMed{mn}{sn}', o_[k_]['median'], fmt, S_DG, lab + f': median {"|b| (deg)" if k_ == "absb" else "A_G (mag)"}')
            A(f'DiagSampleMed{mn}{sn}', s_[k_]['median'], fmt, S_DG, f'binary sample: median {"|b| (deg)" if k_ == "absb" else "A_G (mag)"}')
        A('DiagAbsbFivePct' + sn, 100 * o_['absb']['n_le5'] / o_['N'], 'f1', S_DG, lab + ': per cent with |b| <= 5 deg')
        A('DiagSampleAbsbFivePct' + sn, 100 * s_['absb']['n_le5'] / s_['N'], 'f1', S_DG, 'binary sample: per cent with |b| <= 5 deg')
        A('DiagAGOnePct' + sn, 100 * o_['AG']['n_gt1'] / o_['AG']['n_with'], 'f1', S_DG, lab + ': per cent with A_G > 1')
        A('DiagSampleAGOnePct' + sn, 100 * s_['AG']['n_gt1'] / s_['AG']['n_with'], 'f1', S_DG, 'binary sample: per cent with A_G > 1')
    A('NclassIIICons', dg['classIII']['N'], 'int', S_DG, 'class III systems consistent with a complete or partial sphere')
    for k_, mn in (('closed (neighbours, calibrated)', 'Closed'), ('open: undeterminable', 'Undet'), ('open: neighbours, not calibrated', 'NotCal'), ('open: excess on the star', 'OnStar')):
        A('NclassIIICons' + mn, dg['classIII_by_class'].get(k_, 0), 'int', S_DG, f'of these, class "{k_}"')
else:
    A('DiagN', None, 'int', S_DG, 'diagnostics not run')
# chance-blend sensitivity
if os.path.exists(BDp):
    AREA = np.pi * (180.0 ** 2 - 30.0 ** 2)
    BD = pd.read_csv(BDp)
    A('BlendMuRone', BD['mu_r1.0'].sum(), 'f2', 'vet/blend_dr4.csv', 'expected blends with r = 1.0 arcsec for every system')
    A('BlendMuRtwo', BD['mu_r2.5'].sum(), 'f2', 'vet/blend_dr4.csv', 'expected blends with r = 2.5 arcsec for every system')
    A('BlendMuNoFloor', (BD.N_ann_snr3 / AREA * np.pi * BD.r_arcsec ** 2).sum(), 'f2', 'vet/blend_dr4.csv', 'expected blends counting every AllWISE source with W3 S/N >= 3 (no flux floor)')
    A('BlendNexcluded', int(sum(1 for _ in open(f'{W}/vet/blend_excluded.csv')) - 1), 'int', 'vet/blend_excluded.csv', 'on-star systems without a W3 magnitude or W3 excess (not in the blend estimate)')

# ======================================================================== K. robustness (dysonv2_robust.py)
ROB = ['baseline', 'lms07', 'lms05', 'mann', 'kappa3', 'thr05', 'thr10', 'ul_half', 'v1phot', 'tmin_med', 'clean3', 'clean7', 'merr05', 'merr30', 'chi2_78']
RJ = {v: J(f'robust_dr4_{v}.json') for v in ROB}
if all(RJ.values()):
    S_RB = 'robust_dr4_<variant>.json (dysonv2_robust.py)'
    A('RobNvar', len(ROB) - 1, 'int', S_RB, 'variants besides the baseline')
    for key, mac, kind, txt in ((lambda r: r['n_exc'], 'RobNexc', 'int', 'excluded at every allowed T'), (lambda r: r['NcleanExc'], 'RobNclean', 'int', 'clean-excess systems'),
                                (lambda r: r['NconsAny'], 'RobNcons', 'int', 'systems consistent with a complete or partial sphere'),
                                (lambda r: r['T300_all']['F95'], 'RobFlimThreeHundred', 'sci', 'unvetted F95 at 300 K'), (lambda r: r['T1000_all']['F95'], 'RobFlimThousand', 'sci', 'unvetted F95 at 1000 K'),
                                (lambda r: r['T300_highb']['F95'], 'RobFlimBtenThreeHundred', 'sci', 'unvetted F95 at 300 K, |b| > 10 deg'),
                                (lambda r: r['T1000_highb']['F95'], 'RobFlimBtenThousand', 'sci', 'unvetted F95 at 1000 K, |b| > 10 deg')):
        v_ = [key(RJ[v]) for v in ROB]
        A(mac + 'Base', v_[0], kind, S_RB, txt + ': baseline')
        A(mac + 'Min', min(v_), kind, S_RB, txt + ': smallest over the variants')
        A(mac + 'Max', max(v_), kind, S_RB, txt + ': largest over the variants')
else:
    A('RobNvar', None, 'int', 'robust_dr4_*.json', 'robustness variants missing')

# ======================================================================== write
tex = f'{TEXDIR}/numbers.tex'
df = REG.write(tex, f'{OUT}/numbers_list.csv')
used = set(re.findall(r'\\([A-Za-z]+)', open(f'{PAPER}/main.tex').read()))
need = sorted(m for m in used if m[0].isupper() and len(m) > 2 and m not in ('Msun', 'Lsun', 'Lms'))
produced = set(df.macro)
notmade = [m for m in need if m not in produced and m not in ('TeX', 'LaTeX', 'BibTeX')]
miss = [f'* `{m}`: {r}' for m, r in MISSING]
open(f'{W}/macros_missing.md', 'w').write(
    'Macros of main.tex that v2 produces only as a placeholder (value pending / not computable):\n\n' + ('\n'.join(miss) if miss else '(none)') +
    '\n\nCapitalised commands of main.tex that numbers.py does not define at all (check whether they are LaTeX or class commands): ' + (', '.join(notmade) if notmade else '(none)') + '\n') if PROD else None
open(f'{OUT}/macros_missing.md', 'w').write('\n'.join(miss) + '\n')
open(f'{OUT}/checks_numbers.txt', 'w').write('\n'.join(CHK) + '\n')
print(f'{len(df)} macros written to {tex}; placeholders: {len(MISSING)}; used in main.tex but not defined: {notmade}')

# ======================================================================== text claims (hard-coded statements of main.tex against the v2 values)
T = ['Statements of main.tex that contain a number or a claim not produced by a macro, with the v2 value (check the text against them):', '']
V_ = {r['macro']: r['value'] for r in REG.rows}
def val(m):
    v = V_.get(m)
    return 'pending' if v is None or (isinstance(v, float) and not np.isfinite(v)) else v
T.append(f'* "none was wrongly excluded at every temperature between 70 and 1000 K": injections excluded at every grid T in 70-1000 K = {val("GaussFalseSeventyAll")} of {val("GaussNAll")}')
T.append(f'* "a single-temperature sphere was never wrongly excluded at every allowed temperature (0 of NrocheSingle)": {val("GaussFalseNewSingle")} of {val("GaussNrocheSingle")}')
T.append(f'* "about six in ten thousand would be wrongly reported as excluded": false full claims per trial {val("FownFull")}; systems with at least one false full claim / quality sample = '
         + (f'{O4["systems_with_false_full"] / ca["n_qs"]:.2e}' if (O4 and ca) else 'pending'))
T.append(f'* "the DR3 sample is ten times smaller": NQS / NDRthreeQS = ' + (f'{cc["NQS"] / val("NDRthreeQS"):.1f}' if (cc and val("NDRthreeQS") != 'pending') else 'pending'))
T.append(f'* "The spectroscopic orbits are tighter ... spheres would have to be hotter": median T_min astrometric {g(ca, "tmin", "median_astro")}, spectroscopic {g(ca, "tmin", "median_sb")}')
T.append('* "A complete sphere at 300 K or at the system\'s own T_min would make it about eight times brighter in W3 than the AllWISE upper limit": see fig_sed_numbers.txt (W3 flux of photosphere + sphere / AllWISE W3 limit)')
T.append(f'* "The limits are set by the open systems and not by the sensitivity": n_open at 300 K {val("NopenTThreeHundred")} of N_T {val("NTlimThreeHundred")}, eps(300 K) {val("EpsThreeHundred")}')
T.append(f'* "Half of the companions have M2 < MtwoMed": median M2 = {val("MtwoMed")}')
T.append(f'* flow table: NcleanExc {val("NcleanExc")} -> NconsAny {val("NconsAny")} (+ NrocheClosed {val("NrocheClosed")} consistent only below T_min) -> NrocheRemaining {val("NrocheRemaining")}; text: "For the remaining NrocheRemaining systems we measured the star\'s own W3 flux"')
T.append(f'* "A complete sphere at 300 K or at the system\'s own T_min ... about eight times brighter in W3": (photosphere + sphere) / measured W3 of the example system is in fig_sed_numbers.txt')
T.append(f'* "none reach 1" (fine grid): excluded systems whose f_max reaches 1 between grid points = {val("FineGridNreachOne")}')
T.append(f'* Method "Control sample" / Introduction: the comparison is within {val("NstarTiles")} tiles; clean excess binaries {val("CtlCleanAllBin")} vs controls per binary {val("CtlCleanAllCtl")}; consistent {val("CtlConsAllBin")} vs {val("CtlConsAllCtl")}; consistent at 700 K {val("CtlTSevenHundredAllBin")} vs {val("CtlTSevenHundredAllCtl")}')
T.append(f'* Abstract "half of the systems with the excess on the star lie within 5 deg of the plane": NonStarLowB {val("NonStarLowB")} of NonStar {val("NonStar")}')
T.append(f'* Abstract "the number consistent does not change when the masses are shuffled": real {val("ShuffleReal")}, shuffled {val("ShuffleMean")} +- {val("ShuffleSd")}, p {val("ShuffleP")}')
T.append(f'* "Chance blends ... explain only a few of these systems": BlendMu {val("BlendMu")} of BlendN {val("BlendN")}; control {val("BlendMuCtl")}')
T.append(f'* "The other NopenOther remain open" / "closes NnbClosed": {val("NopenOther")}, {val("NnbClosed")}; injections attributed to neighbours {val("NinjFalseDRfour")} of {val("NinjTrialsDRfour")}')
open(f'{OUT}/text_claims.md', 'w').write('\n'.join(T) + '\n')
if PROD:
    open(f'{W}/text_claims.md', 'w').write('\n'.join(T) + '\n')
print('\n'.join(T))
