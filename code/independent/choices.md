# Implementation choices

This analysis uses the DR4 input catalogues and the physical and photometric relations specified in the task. The result Parquet represents the parallax-selected parent sample. The binary and clean-excess flags identify the nested samples used for decisions and injections.

## Catalogue and masses

| Choice | Implementation and reason |
|---|---|
| Sources retained | Retain every unique source in the five named solution types with parallax/error strictly above 5, including systems that fail the binary cuts. This gives the selection flag a parent-sample denominator. |
| Duplicate solutions | Apply the specified solution priority before the parallax and quality cuts. Within a type, use highest reported orbit significance, then input row order. For repeated ancillary keys, use input row order. Count sources with multiple eligible-type rows whose selected parallax passes 5σ. |
| Parallax and distance | Use orbital parallax for the three astrometric types and main-catalogue parallax for both SB1 types. Use that same nominal parallax for distance, absolute G and sample selection. Positive finite uncertainties are required for a parallax-significance cut. |
| Photocentre axis | Use DR4 `sma` and `esma` for all three astrometric types, including OrbitalAlternative. These are the direct catalogue inputs for the Gaussian on the photocentre axis in the text. |
| Orbit significance | Apply the binary threshold to the catalogue `significance` column for each type. |
| Primary sample cuts | Use observed BP–RP in the giant cut, as written, and extinction-corrected absolute G. A missing log g contributes no veto. If photometry is missing, a colour–magnitude pass requires one measured coordinate that by itself places the source outside the rejected region. |
| Primary mass | Treat a finite positive FLAME mass as the centre of the primary prior. Otherwise interpolate log mass against absolute G in the tabulated range and use the nearest tabulated endpoint outside it. At duplicate abscissae use the median logarithmic value. |
| Primary distribution | Interpret a 10% log-normal width as σ(ln M) = 0.10 and take the assigned primary mass as its median. |
| Invalid orbit draws | Attempt exactly 256 draws per selected system. Discard nonphysical values of sampled axes, parallaxes, amplitudes, periods and eccentricities. Compute the median and linearly interpolated 16th percentile of the valid draws, even if fewer than half survive. Missing required uncertainties or a complete lack of valid draws yield unavailable masses. Use the catalogue errors as supplied, including very large finite errors, and audit very large values and rejected draws. Draw eccentricity and K only for SB1, where they enter the mass function. |
| Monte Carlo reproducibility | Seed each system with 4309200 plus its zero-based position in increasing source ID order. The result is independent of catalogue batch boundaries and Numba worker count. |
| Companion luminosities | Interpolate log luminosity in log companion mass because both span large ranges. Use unavailable luminosity outside the tabulated mass domain. Use the lower companion luminosity for exclusion, Roche temperature and injected full-shell scale, and the median companion luminosity for fit ratios. |
| Roche geometry | Use the catalogue period and assigned primary mass in Eggleton’s formula at the relative semimajor axis. Use 365.25 days per year, IAU nominal solar luminosity, and SI values of the astronomical unit and radiation constants. |

## AllWISE and photospheres

| Choice | Implementation and reason |
|---|---|
| Cross-match quality | Use the supplied closest DR3 counterpart. Apply the strict one-arcsec condition to `wise_sep`, the AllWISE best-neighbour separation. A retained AllWISE match can have zero usable bands. Sources with no AllWISE match remain in the parent and binary sample. |
| Control population | Use all supplied no-orbit rows and reapply RUWE, parallax, main-sequence and AllWISE cuts. The input already encodes the sky sample and the no-orbit status. |
| Missing extinction and reddening | Set missing A_G and reddening to zero for predictions and set missing A_G to zero for the main-sequence cut. Training a relation requires measured extinction and reddening because the text asks for individual dereddening. |
| WISE band quality | Interpret a clean artefact flag as the character `0` in that band and point-like as `ext_flag = 0`. ABC detections require a magnitude and positive uncertainty. U requires a limiting magnitude and uses the prescribed photospheric scatter. Artefact and profile cuts apply to the calibrators and clean excess, while the exclusion and fit use all bands with valid photometry. |
| Colour bins | Use fixed half-open 0.05 mag bins anchored at zero. Record medians, MAD scatters and counts even for bins with fewer than 20 stars. Use the median and scatter of each retained bin at its centre. Interpolate linearly, including across discarded interior bins. Restrict predictions to the outer bin edges, with constant values between each outermost centre and its edge. |
| Control counts | Report the parent number entering each band’s bin statistics and the number in bins with at least 20 stars. The latter is the number used to define the relation. |
| W3–W4 offset | Use the observed W3–W4 median for the control stars with A in both bands, clear artefact flags in both, point-like profiles, measured reddening and A_G below 0.5 mag. Requiring both clean bands ties this offset to the photosphere population. The equal W3 and W4 extinction coefficients make the observed colour equal to its dereddened value under the model. |
| W4 relation | Add W3–W4 to the intrinsic G–W3 median to get G–W4. Use the same training counts as W3 and add 0.05 mag in quadrature as an extra scatter. The offset’s own sample count is in `w3_w4_offset.json`. |
| Extinction errors | Interpret half the upper–lower interval as one σ in A_G and in E(BP–RP). Shift both in the same direction, as both describe dust, and use the larger absolute magnitude shift from the two paired perturbations. Hold an unavailable uncertainty at zero. Clamp only perturbed colours outside the relation to its endpoint so the nominal prediction remains usable. |
| Uncertainty propagation | Combine independent terms in quadrature and convert a magnitude error into a local flux error via \(\sigma_F=(\ln 10/2.5)F\sigma_m\). Parquet photospheric magnitude errors include relation scatter and the extinction/reddening shift. Detection flux errors also include the AllWISE measurement error. The U-band excess error uses only intrinsic relation scatter. |
| WISE response | Integrate the photon-counting weights \(R(\lambda)/\lambda\) against \(F_\nu\) with trapezoid quadrature. Normalize to the stated \(\nu^{-2}\) reference at the nominal wavelengths 3.4, 4.6, 12 and 22 μm because the specification supplies these reference wavelengths. Convert to Jy and apply the provided Vega zero points to catalogue magnitudes. |
| Shell extinction and exact temperatures | Apply the written geometric dilution formula to shell flux. For row-specific temperatures, evaluate a cubic interpolation of log response versus log T with a relative check against direct integration below \(10^{-5}\); integrate directly outside the interpolation range. The 49 fixed grid values and the 600-point check use direct quadrature. |

## Exclusions and fits

| Choice | Implementation and reason |
|---|---|
| Exclusion range | Evaluate the exact Roche temperature and each grid point strictly above it through 1500 K. Test exact T_min below 50 K too, since the physical-temperature section explicitly includes that endpoint. A source with T_min above 1500 K has an empty decision range. Report f_max at T_min and on the grid wherever computable in the parent sample. Exclusion flags apply to binary-sample rows. |
| Missing photometry and limits | A band with no excess/error estimate contributes no bound. Fewer than one usable band yields unavailable f_max. A band with vanishing shell flux has no constraining power. Keep negative excess to compute fits and use the written max(E,0) in bounds. |
| Fine-grid check | Use 600 geometrically spaced points from 50 to 1500 K plus the already tested exact endpoint. Count original exclusions that reach 0.8 or unity at a fine-grid allowed point. |
| Fit objective | Fit nonnegative shell luminosity by minimizing the summed χ² with the 15% model term within each band’s variance. Use a one-sided squared residual for U when the shell exceeds the signed photosphere-subtracted limiting flux. Preserve negative limits because the measured total-flux limit can lie below the model photosphere. |
| Fit minimization | Bracket candidate minima over the feasible χ² < 16 interval, then refine numerically. For higher χ², search across positive residual and error scales, including zero and the asymptotic limit. An asymptotic minimum has an infinite luminosity ratio. Injection classification can skip tests when a per-band necessary inequality rules out the classification or proves the threshold-passing fit lies entirely in one class. |
| Excess classes | Use strict luminosity-ratio bounds for full and partial, with full taking precedence when distinct allowed temperatures give both fits. Compute fit statistics at every grid point and at T_min for clean-excess rows. Count only-below-T_min when any grid fit at least 70 K satisfies either class below T_min and the system has neither allowed class. |
| Nulls and flags | A null statistic indicates insufficient data or stellar-model support. A false exclusion or clean-excess flag indicates the numerical rule did not select the source, including rows outside the binary sample. `cls=none` includes both clean systems without an allowed fit and rows outside the clean-excess analysis. |

## Injections

| Choice | Implementation and reason |
|---|---|
| Injected luminosity | Inject one lower-mass companion luminosity, the same luminosity defining a complete shell for f_max. For fits, retain the median-mass companion luminosity in the denominator. |
| Random trials | Sample 10,000 distinct matched binaries independently for each Gaussian shell type, using seed 716418. A system can appear in different shell types. Keep rows with missing photometry in the trial denominator and count testable rows separately. |
| Composite spectra | Sum the supplied luminosity-weighted components. For each broad shell, normalize a 64-point Gauss–Legendre quadrature in ln T with weights proportional to T^p on 100–1000 K. |
| Gaussian detections | Add shell flux to catalogue detections and keep the pre-injection measurement errors. This preserves the real detection residuals specified in the text. |
| Gaussian upper limits | Draw independent flux noise with σ equal to half the original limiting flux, around photosphere plus shell. If the draw is above twice σ, convert the band to a detection and add the photosphere prediction error in quadrature. Allow the promoted band to meet the clean-detection quality requirement at ≥3σ, retaining its original artefact and profile checks. Keep the original limiting flux and scatter for unpromoted bands. |
| Measured excess | Add shell flux to every usable measured excess, including the excess computed from U limits, and retain flags and errors. Attempt each of the 18 shapes on every binary, and each single-temperature shell at all analysis-allowed points, including exact T_min. A binary without usable data contributes attempted trials and no exclusions or recoveries. |
| Physical injection denominator | For an injected shell to be physically allowed under the specified test, its coldest component must be at or above the system’s T_min. Report separate numerators and denominators for the physically allowed subsets. Exclusion at the injected shape uses its corresponding flux vector, so a composite shell has an injected spectrum and no single injected temperature. |
| Recovery | After injection, apply the original clean-excess gate and the original fit classification at allowed temperatures. Count full and partial separately and also give total recovery. The temperature sweep reports trial pairs as well as unique systems with at least one recovered trial. |

## Ambiguities and apparent inconsistencies in the text

- The sample paragraph says the match must be within 1 arcsec without identifying the cross-match leg. The implementation uses the AllWISE separation. The input gives the selected DR3 counterpart and omits the alternate counterparts.
- The catalogue may omit a primary’s extinction, reddening, errors or surface gravity. The text prescribes a zero for A_G only. The choices above govern the other missing values and the audits count cases.
- The paper’s 50 K grid boundary and its specified physical range from exact T_min can differ. Exact T_min is tested even when colder than 50 K. The grid contains no points in the gap in this case.
- The 0.8 exclusion threshold and the full-fit luminosity window beginning at 1/3 can select the same source. The output records each rule’s result and the evaluation audit gives their intersection.
- A clipped Gaussian excess bound does not have a single coverage probability at all true fluxes. Taking the minimum of several bands also changes the coverage. The injection outputs measure these rules as written.
- The Gaussian paragraph calls the tests Gaussian even though detections retain their original photometric residuals. In the written algorithm, only upper-limit bands get newly drawn Gaussian noise.
- An AllWISE limit described as 95% and the Gaussian shortcut of half that limit for σ are approximate conventions. The implementation uses each where specified.
- The text describes measured-excess injections as recomputing f_max. The deliverable also requests recovery, so the code applies the same clean-excess and fitting rule and reports its recovery separately.
- The supplied control parquet omits the selected tile list, tile IDs and tile geometry. It supports direct measurement of the eligible and calibrator counts. The number of 6.7-square-degree tiles and sky fraction are unavailable from these inputs.
