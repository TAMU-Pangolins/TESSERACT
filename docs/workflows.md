# Workflows

This page outlines common end-to-end flows in the project. Unlike
[Examples](examples.md), the emphasis here is on prerequisites and where each
step fits into the larger TESSERACT process.

## Full pipeline: 22Mg(a,p)25Al

The runnable configuration lives in
[`examples/22Mg_ap_25Al.in`](https://github.com/TAMU-Pangolins/TESSERACT/blob/main/examples/22Mg_ap_25Al.in).
It runs resonance sampling, optional RatesMC execution, cross-section integration,
and TALYS fitting for ten reproducible realisations. Edit that file to change
parameters; the configuration is maintained there rather than copied into this page.

First complete the
[installation instructions](https://github.com/TAMU-Pangolins/TESSERACT#installation-guide):
install the Python dependencies and HFB tables, make TALYS available on `PATH`,
and configure a RatesMC 2.3.0 executable if you want its reference rates
(built with `patches/ratesmc_seed.patch` for reproducible runs; see
[Reproducible RatesMC runs](configuration.md#reproducible-ratesmc-runs)). If RatesMC cannot be found, its step is skipped; the other stages still run.

From the repository root, start with one realisation:

```bash
uv run python tesseract.py --input examples/22Mg_ap_25Al.in --run-idx 0
```

Then run all ten:

```bash
uv run python tesseract.py --input examples/22Mg_ap_25Al.in
```

Existing output files are reused. When changing parameters, use a fresh output
location or remove the affected generated outputs before rerunning, so old results
are not reused with the new configuration.

All example outputs are under `outputs/example_22Mg_ap_25Al/`:

| Stage | Output relative to that directory |
| --- | --- |
| Resonance sampling | `resonances/22Mg(a,p)25Al/RUN_j/22Mg(a,p)25Al.in` |
| RatesMC, when available | `resonances/22Mg(a,p)25Al/RUN_j/22Mg(a,p)25Al.out` |
| Cross-section integration | `cross_sections/22Mg_ap_25Al_integrated_xs_dE_0.2_runj.csv` |
| Unintegrated cross sections | `cross_sections/22Mg(a,p)25Al_xs_unintegrated_parallel_runj.txt` |
| TALYS fitting | `talys/RUN_j/talys_results_*.npz` |

Here `j` is the run index, from 0 through 9. The configuration uses one bin width
and a limited least-squares optimiser. Even a single realisation can take time:
Coulomb penetrability calculations and repeated external TALYS calls dominate the
work. To shorten an initial check, narrow the energy window or temporarily remove
`[talys]` and its contents to run only the earlier stages. The `samples` setting
controls density-grid resolution, not the number of sampled resonances.

### TALYS reaction-output selection

The optimizer reads cross sections for the configured projectile and ejectile.
It checks, in order, `[talys] talys_xs_file` when specified,
`<projectile><ejectile>.tot`, and the exclusive-channel file
`xsNNNNNN.tot`. The six digits count emitted neutrons, protons, deuterons,
tritons, helium-3 nuclei, and alpha particles. For example, `(a,p)` uses
`xs010000.tot`, while `(p,g)` uses `xs000000.tot`. Enable `channels = y`
and `filechannels = y` in `[talys]` to request exclusive output files.

The first existing file is used. An absent explicit override produces a warning
before checking the standard channel files; an invalid selected file is reported
as a failure. Cross sections retain TALYS's millibarn units and the configured
experimental energy frame.

With `fit_observable = binary` the cross section is read from `binary.tot` instead
(see below). Rates are read only from `astrorate.<ejectile>`, such as `astrorate.g` for
radiative capture or `astrorate.p` for a proton exit. Temperatures remain in GK
and rates in cm³ mol⁻¹ s⁻¹. A missing channel output is reported; the optimizer
does not substitute another ejectile's rate. This selection does not cause TALYS
to generate rate files that the installed version does not support.

### Exclusive versus binary observable

A TESSERACT truth's σ(α,p) counts every first-emitted proton (the binary cross
section). By default the fitter compares it with TALYS's `ap.tot`, the exclusive
(α,p) channel, which loses the protons that feed residual states that emit a
second proton, giving (α,2p). Above E_cm ≈ 3–4.5 MeV that loss grows to ×4.5–8
near 10 MeV. The fit then distorts the residual level density, or under an
evaluator box other parameters, to make it up. TALYS's `astrorate.p` is
residual production, which is also the exclusive rate: ×0.84 of binary for 22Mg
at T9 3.

For fit-versus-truth studies set

```ini
[talys]
fit_observable = binary
# fit_rate_source = astrorate_binary_corrected   (the default with binary)
xseps = 1.e-20
```

The fit then reads the `proton` column of `binary.tot`, chosen by header name.
The primary rate is TALYS's astrorate × ⟨σv⟩_binary/⟨σv⟩_excl, from one extra TALYS
run at the best fit. `fit_rate_source = integrate` instead integrates the fitted
cross section directly. It reproduces astrorate to < 1 % at T9 ≥ 0.5, but it is
low by 2–5 % at T9 0.15–0.3 and worse below. The default
(`fit_observable = exclusive`, `fit_rate_source = astrorate`) is unchanged. A
proton-detecting experiment is not automatically binary: inclusive detection
measures proton production, and gated detection measures partial cross
sections. Details and the saved fields are in
[configuration](configuration.md#talys).

### TALYS fit objective, priors and diagnostics

The default fit minimises chi^2 in ln σ, which follows the local geometric mean of
fluctuating resonant data, while the rate needs the arithmetic mean. For fit-versus-truth
studies, set `fit_objective = gamma_deviance`. It is the Gamma-GLM deviance, which is
unbiased for the arithmetic mean and independent of the starting parameters.

`quasi_likelihood` is unbiased only when the model can follow the data. Its per-bin scale is
fixed at TALYS(x0), so where TALYS has the wrong energy dependence the weighting, and hence
the result, depends on x0.

- `fit_constraints = evaluator`, or `prior=`/`prior_abs=`/`box=`/`box_abs=` on `\opt`
  lines, restricts the parameters to evaluator-style ranges with their own prior widths.
- On a fixed TALYS grid, bins are averaged over 20 Gauss-Legendre nodes by default.
- Each npz records the objective, the scale, chi^2 per bin, bound flags and distances, and
  the final Jacobian. least_squares saves the Jacobian always; Powell and Nelder-Mead save it
  with `final_jacobian = y`.

Details are in [configuration](configuration.md#talys).

## Fit-versus-truth study analysis

`post_processing/study_analysis/` turns a study (one directory per arm, each holding
`<tag>/resonances/<reaction>/RUN_j/` truths and `<tag>/talys_opt/<setting>/RUN_j/*.npz` fits)
into tables. Run from the repository root:

```bash
# 1. one sequential read-only pass -> truth.csv, states.csv, fits.csv
python -m post_processing.study_analysis.extract --out ANALYSIS \
    --arm ld1_cl0=STUDY/study_sf_ld1_cl0 --arm ld1_cl2=STUDY/study_sf_ld1_cl2 --arm ref_cl0=STUDY/study_cl0
# 2. tables with bootstrap CIs -> completion, fit_truth, truth_spread, cluster_effect,
#    arm_comparisons (.csv) and summary.md
python -m post_processing.study_analysis.analyse --in ANALYSIS --out ANALYSIS/tables \
    --pool 18Ne 22Mg 26Si 30S 34Ar --headline dE0.2_Emin0_Emaxnone_sig1e-2
# 3. check that arms assumed to share ladders really do (exit status 1 on any mismatch)
python -m post_processing.study_analysis.check_pairing STUDY/study_sf_ld1_cl0 STUDY/study_sf_ld1_cl2
# 4. the rate against the data sensitivity floor, one family of settings
python -m post_processing.study_analysis.floor --table ANALYSIS/tables/floor_systematics.csv \
    --arm ld1_cl0 --family dE0.2_Emin0_Emaxnone --out ANALYSIS/tables/floor_ld1_cl0_dE0.2.png
```

`analyse --x0 X0.csv` adds the no-fit TALYS baseline, i.e. TALYS at the `\opt` x0, to
`fit_truth.csv` and `floor_systematics.csv`. The CSV has one row per target, with a `target`
column and an `x0_<T9>` column per temperature (rate in cm³ mol⁻¹ s⁻¹). Because the `[talys]`
block is the same in every arm, one baseline per target serves all arms. `fit_truth.csv` also
gives `frac_at_bound`, the fraction of fits with a parameter at a bound, for npz files that
record bound flags. `fits.csv` carries `sigma_floor`, `objective` and `n_at_bound` from each
npz; older npz files leave these as NaN or `log`.

**Sensitivity floor.** `exp_sigma_floor` stands in for an experiment's sensitivity. That
depends on the apparatus and the beam intensity, so no single value is right; the analysis
reports how the rate depends on it instead.

- A *family* is a set of settings that differ only in their `_sig<floor>` token. A setting
  without the token has the fitter's default floor, 1e-10 mb.
- `floor_systematics.csv` has one row per target (and pooled), arm, family, T9 and floor. Each
  row gives, with bootstrap 68 % CIs:
  - fit/truth (16/50/84 %) and skill;
  - x0/truth, with `--x0`;
  - `fit_vs_ref`: the paired per-run ratio of the fitted rate to the same run's fit at the
    family's lowest floor, with its 16–84 % run spread. This is the direct systematic.
- `summary.md` lists the pooled rows.
- The `floor` command draws one column per T9:
  - top row: fit/truth with x0/truth dashed;
  - bottom row: `fit_vs_ref`.

RatesMC.out is read by its header (2.11 and 2.2+ layouts); any other layout aborts the
extraction. All ratios are factors, quoted as the median with the 16–84 % run spread, and
every summary number carries a bootstrap 68 % CI (runs resampled with replacement, within
each target, jointly across paired arms).

| Quantity | Definition |
| --- | --- |
| fit/truth | exp of the 16/50/84 % percentiles of ln(fit/truth) over runs |
| x0/truth | the same for the no-fit TALYS baseline (`--x0`): a fit adds information only where it beats this |
| skill | $1 - \mathrm{Var}[\ln(\mathrm{fit}/\mathrm{truth})] / \mathrm{Var}[\ln \mathrm{truth}]$; 1 = follows the run-to-run truth (up to a constant bias), 0 = no better than a constant, < 0 = worse |
| corr | correlation of ln fit with ln truth (NaN when the fit is the same in every run) |
| captured share | slope of $\ln(\mathrm{fit}_2/\mathrm{fit}_0)$ on $\ln(\mathrm{truth}_2/\mathrm{truth}_0)$ through the origin, over paired runs; 0 = the fit does not move, 1 = full capture. Runs whose truth does not move carry no weight, so it is stable in the `all` group, where most runs have no cluster contribution |
| `captured_share_median` | $\mathrm{median}\,\ln(\mathrm{fit}_2/\mathrm{fit}_0) / \mathrm{median}\,\ln(\mathrm{truth}_2/\mathrm{truth}_0)$; NaN unless the median truth shift is at least ×1.1 either way (it blows up as that median nears 1). Quote it for dominant-cluster runs only |
| `legacy_ratio_share` | median of $(\mathrm{fit}_2/\mathrm{fit}_0)/(\mathrm{truth}_2/\mathrm{truth}_0)$, the old definition, which scores a static fit as 1/truth shift |
| `share_flag` | `truth_shift_ci_includes_1` or `few_runs` (< 5 paired runs): do not quote the share of the row. `median_share_withheld` (median truth shift < ×1.1) and `median_share_disagrees_with_slope` (median share outside the slope CI by more than the larger of one slope-CI width and 25 % of the slope) concern the secondary median share only. `*_boot_finite` columns give the fraction of bootstrap replicates in which a statistic was defined |
| completion flag | `complete` (≥ 95 % of truth runs have a fit), else `selected` if failed and completed runs differ in ln truth, top-component share or the dominant-cluster flag (two-sample KS, p < 0.05 divided by the number of properties tested; Mann–Whitney p is kept as a secondary column), `underpowered` if fewer than 10 runs failed (too few for the test), `random_failures` if not, `untested` if nothing could be compared, `no_fits` if no run has a fit. `:missing_or_crashed` is appended when some failed runs have no npz: a run not yet done and a crash without output cannot be told apart from the files (an unreadable npz is counted separately). A truncated RatesMC.out is a failed truth (`n_truth_truncated`), not a run |

In pooled rows every share, skill and corr is the equal-weight mean over targets of the
per-target value, and every shift factor the geometric mean, so each target counts once whatever
its number of runs (a target with many runs, such as 14O, cannot set the pooled share). The CI is
the run bootstrap stratified by target, i.e. conditional on these targets; `*_target_min` and
`*_target_max` give the spread over targets, which is the honest statement of target-to-target
variation. Per-target rows remain the primary result. A median over targets is not used (with
4–7 targets its percentile CI can miss the estimate), nor a precision-weighted mean (a target
whose fit never moves, like 14O, would take all the weight).
`skill_runweighted`/`corr_runweighted` keep the within-target
pooled form (values centred per target, then pooled), in which a target weighs by its truth
variance times its run count. Pooled fit/truth quantiles are over all runs.

Default comparisons are every pair of arms with the same cl token, plus every arm without one
(e.g. `study_emp_ld1`) against all others, so emp is compared with sf cl0 and cl2 on its ladder.

**Pairing rule.** Arms are *paired* only if they share ladders, i.e. use the same level
density (the `ld1`/`ld2`/`hfb`/`ref` token in the arm name) with the same seeds: cl0 vs cl2,
and sf vs emp at the same ld. ld1 vs ld2, and the old reference (`ref`, constant θ² + HFB)
vs any new-model arm, draw different ladders from the same seed and are *unpaired*: they are
compared as a ratio of medians with an independent bootstrap, never as a per-run ratio.
Every comparison row says `paired` or `unpaired`.

## A. Generate a Spectrum from HFB Densities

The complete HFB level-density dataset is downloaded and cached automatically
on first use. Create a `HFBSamplerConfig` and synthesize a spectrum.

```bash
uv run -- python - <<'PY'
from nucres.generator import HFBSamplerConfig, synthesize_sigma_from_hfb

cfg = HFBSamplerConfig(Z=12, A=24, J=1.0, pi=+1)
spec = synthesize_sigma_from_hfb(cfg)
print("grid points:", spec.energy_MeV.size)
print("resonances:", len(spec.resonances))
PY
```

## B. Compute a Reaction Rate Table

`HFBRateRequest` uses the same automatic HFB data cache as the generator layer.

```bash
uv run -- python - <<'PY'
import numpy as np
from nucres.model import HFBRateRequest, compute_rate_table

req = HFBRateRequest(Z=12, A=24, J=1.0, pi=+1)
temps = np.linspace(0.1, 2.0, 5)  # GK
result = compute_rate_table(req, temps, temperature_unit="GK")
print(result.temperature)
print(result.na_sigma_v)
PY
```

## C. Diagnostic Plot for a Reaction Input

This workflow does not depend on HFB density tables.

```bash
uv run -- python scripts/diagnostic_plot.py --input 'input/22Mg(a,p)25Al.txt' --no-show
```

The [configuration reference](configuration.md) documents the controls, defaults,
output retention, numerical cutoffs, and optional final-state models.
