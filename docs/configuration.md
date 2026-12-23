# Configuration (`tesseract.in`)

`tesseract.py --input tesseract.in` reads a sectioned `key = value` file
(`#` starts a comment). `[basics]` is required; each other section runs its
step when present and is skipped otherwise, in which case that step's
outputs must already exist:

| Section | Step | Script |
| --- | --- | --- |
| `[resonance]` | 1: sample resonances, write `RUN_j/<reaction>.in` | `build_ratesmc_input.py` |
| `[ratesmc]` | 1b: run RatesMC on each `RUN_j` (optional) | RatesMC executable |
| `[integration]` | 2: true and bin-averaged cross sections | `generate_cross_sections_vectorized.py` |
| `[talys]` | 3: fit TALYS to each bin-averaged file | `talys_opt_with_unc.py` |

Resonance, integration, and TALYS steps reuse existing outputs, run by run. RatesMC reuses only outputs with valid rate rows. Use fresh output locations when changing inputs; cached output validity does not establish that it matches changed inputs.
`--run-idx j` processes a single run (e.g. `$(Process)` in a condor job).

Outputs are written to a temporary file and renamed into place, so an
interrupted job never leaves a partial file under the final name. A TALYS
fit is reused only if its `.npz` reads back complete; an empty or truncated
one is renamed `*.incomplete` and the fit is redone. Exit status: 0 when
every step succeeded; 3 when every step ran but one or more `[talys]` fits
failed (the other fits still run); 1 for any other error.

## [basics]

| Key | Default | Meaning |
| --- | --- | --- |
| `reaction` | required | e.g. `22Mg(a,p)25Al`; the template is `<input_dir>/<reaction>.txt`. |
| `E_min_mev`, `E_max_mev` | `0.1`, `10.0` | Centre-of-mass energy range (MeV) for resonance sampling and step 2. |
| `python_exec` | current interpreter | Python used for the sub-steps (useful under condor). |
| `projectile_Z`, `projectile_A`, `target_Z`, `target_A`, `ejectile_Z`, `ejectile_A`, `residual_Z`, `residual_A` | required by `[talys]` | Nuclear identity written to `talys.inp`, and the masses for the CM/lab conversion. |
| `require_clean_code` | `false` | Refuse to run unless the code's commit is known and its tracked files are unchanged: a git checkout with no uncommitted tracked changes, or a deployed copy that matches its `MANIFEST` (use for production studies). Untracked files are not checked. |

Every invocation records its code provenance in `<output_dir>/<reaction>/<reaction>_meta.json`
under `provenance`: per run and step, the commit, a `dirty` flag, where the commit came from
(`git`, a `COMMIT` file, or `unknown`), the Python/numpy/scipy/pandas/mpmath versions, host,
time and the sha256 of the resolved configuration; each resolved configuration (the parsed
input file, its path and the Python executable) is stored once under `provenance.configs`.
Git-less copies (the cluster `code_*` directories) take the commit from a `COMMIT` file next
to `tesseract.py`; create such a copy with `scripts/deploy_commit.sh DEST [COMMIT-ISH]`
(`git archive` of that commit plus `COMMIT` and a `MANIFEST` of blob hashes; uncommitted
changes are not deployed). The copy is checked against `MANIFEST` at every run, so a file
patched in place afterwards makes it `dirty`; a copy with a `COMMIT` file but no `MANIFEST`
records `dirty = null`. Git is trusted only when `tesseract.py` is tracked in the work tree
it sits at the top of. Copy a deployment to a fresh directory, or with
`rsync -a --delete DEST/ host:/path/code_x/`, so no stale files survive.

## [resonance]

Step 1 samples resonances from HFB level densities and writes them into the
template's Resonant Contribution table, once per run.

| Key | Default | Meaning |
| --- | --- | --- |
| `input_dir` | `input/` | Template directory. |
| `output_dir` | `outputs/` | Writes `<output_dir>/<reaction>/RUN_j/<reaction>.in`. |
| `runs` | `1` | Number of independent resonance ladders (`RUN_0` ... `RUN_{runs-1}`). |
| `seed` | unset | Base seed (an integer); run `j` uses `seed + j`. Unset: each run takes fresh OS entropy, so it cannot be reproduced. |
| `samples` | `5000` | Grid points for the level-density interpolation. |
| `delta_E_mev` | `0.05` | Bin width (MeV) for placing levels. |
| `spacing_model` | `poisson` | `poisson` or `wigner` (Wigner-surmise repulsion within each J^pi ladder). |
| `U_offset_mev` | projectile separation energy (AME2020) | Excitation offset added to E for the density lookup. |
| `level_density_source` | `hfb` | Level densities used everywhere the code needs one: the compound ladder and its J^π spacings (`unitarity_limit`), and the final-nucleus continuum of the summed exit model (the residual for particle exits, the compound for γ exits). `hfb`: the RIPL-3 HFB tables, with `hfb_corrections`, `hfb_correction` and `level_density_jpi`. `talys_ld1`: TALYS 1.95 `ldmodel 1`, constant temperature below the matching energy and Fermi gas above (Gilbert–Cameron). `talys_ld2`: `ldmodel 2`, back-shifted Fermi gas. Both use TALYS's default global parameters and its own J^π split: equal parities and the spin-cutoff P(J; σ²), with σ² the discrete-level value at low energy rising to the Fermi-gas value. The tables are indexed by the excitation energy E_x (TALYS applies the back-shift or E0 internally) in levels/MeV per J and parity, like the HFB tables, so `U_offset_mev` keeps its meaning. A benchmark against ENSDF levels above S_α and the α-particle sequences of Pogrebnyak et al. (A = 22–45) gives a scatter of ×1.3–1.4 in level counts for both TALYS models, against ×3 for the corrected HFB tables, whose J^π split inflates 0⁺ near the α threshold and loses natural-parity negative-parity levels. With a TALYS source, `hfb_corrections` is ignored (it is on by default); setting `hfb_correction` or `level_density_jpi = equilibrated` stops the run with an error. The RIPL-3 `.cor` file is still read, if present, for the `n_high` of the discrete final states. The run metadata records the source and the table file (`level_density_source`, `level_density_table`, and `final_state_level_density` for the summed model). |
| `talys_ld_dir` | `data/densities` | Directory of the TALYS tables: `<dir>/talys-ld<N>/nldZZZAAA.tab` (or `<dir>/nldZZZAAA.tab`), Z and A zero-padded to three digits, the files TALYS writes with `filedensity y`. The banner's `ldmodel` must match the source. Tables for the compound and residual nuclei of the XRB (α,p), STARLIB α-induced and EXFOR-analogue reactions are checked in; `scripts/make_talys_ld_tables.py` makes more (see below). |
| `hfb_corrections` | `true` | Renormalise the HFB densities with the RIPL-3 `.cor` (ctable, ptable) entry, rho(U) = exp(ctable sqrt(U - ptable)) rho_HFB(U - ptable), as TALYS does. Isotopes without an entry keep the raw table. The raw tables give ~6x more natural-parity levels than the observed α-particle level sequences of Pogrebnyak et al., PRC 88, 015808 (2013), in A = 28–40 (corrected for missed levels); the corrected tables give ~1.4x. Set `false` for the raw tables. |
| `hfb_correction` | unset | `ctable, ptable` for the compound nucleus, used instead of its RIPL-3 `.cor` entry and applied even when `hfb_corrections` is false. For isotopes the `.cor` file does not list, e.g. ³⁰S (²⁶Si+α), where the mean ptable of the even-even neighbours ²⁶Si, ²⁸Si, ³²S and ³⁴Ar is 2.468 MeV (ctable 0). Exit-channel (residual) densities are unaffected. |
| `level_density_jpi` | `hfb` | J^π split of every HFB density the code uses (compound ladder, the J^π spacings of `unitarity_limit`, and the residual/compound continuum of the summed exit model). `hfb`: the table's own ρ(U, J, π). `equilibrated`: ρ(U, J, π) = ½ ρ_tot(U) P(J; σ²(U)), with ρ_tot the table total summed over J and π (after `hfb_corrections`/`hfb_correction`, so the level count is unchanged), equal parities, and P(J) = (2J+1)/(2σ²) exp(−(J+½)²/(2σ²)) normalised over the integer or half-integer spin grid. σ² is the RIPL-3 back-shifted Fermi-gas spin cutoff σ² = 0.0146 A^{5/3} (1 + √(1 + 4aU*))/(2a) (Capote et al., Nucl. Data Sheets 110, 3107 (2009); von Egidy & Bucurescu, PRC 72, 044311 (2005)), with U* = U − χ·12/√A (χ = 2, 1, 0 for even-even, odd-A, odd-odd) and a = 0.0722 A + 0.195 A^{2/3} MeV⁻¹ (TALYS global systematics, Koning et al., NPA 810, 13 (2008)). For ²⁸Si at the α threshold σ² ≈ 5.0. The ptable shift of the corrections makes the code read the HFB tables at low U, where their J^π split is lumpy (e.g. no 0⁺ or 1⁻ levels within 1.6 MeV of the α threshold in ²⁸Si, strongly suppressed negative parity in ²⁶Si); `equilibrated` removes that structure. The run metadata records σ² used and the table's own ⟨(J+½)²⟩/2 at the bottom and middle of the energy window. |
| `spin_cutoff_sigma2` | unset | Constant σ² for `level_density_jpi = equilibrated`, instead of the systematic. |
| `pi` | `0` | Compound parity to sample: `0` both (default), `1` or `-1` one parity. |
| `target_parity`, `projectile_parity` | NUBASE2020 ground state (`data/nubase_3.mas20`) | Intrinsic parities (`1`/`-1`). The run stops if NUBASE gives no definite parity and none is set. |
| `drop_forbidden` | `true` | Drop J^pi sequences the entrance channel cannot form (no l with \|J - S\| <= l <= J + S and pi = pi_p pi_t (-1)^l). `false` keeps them. |
| `sample_J` | `true` | Sample J from the HFB rho_J; `false` uses a fixed J. |
| `auto_l1` | `true` | L1 = smallest allowed entrance l per resonance; `false` uses `l1`. |
| `l1` | `0` | Entrance l when `auto_l1 = false`. |
| `exit_width_model` | `ground-state` | `summed` (explicit opt-in): the exit width is the sum of one Porter-Thomas draw per open final state (discrete levels, then the HFB continuum); RatesMC gets the sum with the l/L and E_xf of the largest contribution. `ground-state`: one width to the ground state (or to `final_spin`/`final_parity`). Resonances with no open final state are dropped. |
| `levels_dir` | `$TALYS_LEVELS`, else `structure/levels/final` next to `talys` on `PATH` | TALYS/RIPL discrete-level files, needed by the summed model. Levels are used up to the level where the scheme is complete (`n_high` in the RIPL `.cor` file, else the last level from the ground state with measured J^pi). |
| `continuum_dU` | `0.1` | Bin width (MeV) of the HFB continuum of final states (summed model). |
| `third_channel` | `none` | Third decay channel, RatesMC's G3 column (see "Third decay channel" below). `none`: no third channel; the generated `.in` files are byte-identical to those of commit b838ed8. `auto`: the competing particle (n, p or α other than the projectile and ejectile) open anywhere in the window, i.e. at `E_max_mev`, with the largest s-wave penetrability there; with none, γ decay for a particle exit and no third channel for a γ exit. With `E_max_mev = 10`: protons for ²²Ne, ²⁵Mg, ²⁶Mg and ¹⁸O(α,n) (thresholds 3.53, 1.21, 2.87, 5.60 MeV); neutrons for ²²Mg and ²⁶Si(α,p) (9.87, 9.69 MeV), which then need the patched RatesMC; γ for ¹⁴O, ¹⁸Ne, ³⁰S, ³⁴Ar and ³⁸Ca(α,p) (neutrons at 14.1, 11.2, 10.3, 10.9, 12.0 MeV). Below a particle's threshold each resonance keeps γ competition (see below). `gamma` keeps any reaction native. `gamma`, `p`, `n`, `a`: that channel; the projectile itself (e.g. `a` for an α-induced reaction) means inelastic scattering to excited states of the target. Needs `exit_width_model = summed`. A particle third channel of a particle exit (e.g. neutrons in ²³Na(α,p)) needs RatesMC built with `patches/ratesmc_ch3.patch` ([ratesmc]). |
| `g3_theta2_mean` | `mean_o` (particle exits); required for γ exits | Mean θ² of a particle third channel per final state, times its own Wigner limit ħ²/(μR²) (the `mean_o` convention of the exit channel). For a γ exit `mean_o` is not a particle θ², so a spectator particle needs this key. |
| `g3_unitarity_limit` | `unitarity_limit` | Unitarity cap of each third-channel particle final state. |
| `g3_lump_gamma` | `true` | With a particle third channel of a particle exit, add the γ width to G3 (RatesMC has three channels only); above the particle's threshold it follows the particle's energy dependence, below it G3 is the γ width alone with γ energy dependence. |
| `gamma_width_scale` | `1.0` | Factor on every γ width of the summed model: the summed γ exit (G2 of (α,γ)-type reactions), a γ third channel (`third_channel = gamma`) and the γ width lumped into a particle G3 (`g3_lump_gamma`). Particle widths are unchanged. `1.0` leaves the generated `.in` files and the run metadata byte-identical; another value is recorded in the run metadata, a set key in the provenance, and a run with no summed-model γ width warns that it has no effect. Truth v2: `0.414938` = 1/2.41, a data-based rescaling to the RIPL-3 (Mughabghab) ⟨Γ_γ⟩: 2.41 is the geometric mean of model (`talys_ld1`) / RIPL-3 ⟨Γ_γ⟩ over 17 entries ²⁸Al–⁴¹Ca, whose 16–84 % range of per-entry factors, ×1.19 to ×5.70, is carried as a systematic. |
| `exit_channel_model` | `theta2` | Particle widths of the summed exit model and of a particle third channel (see "Exit-channel model" below); γ widths never change. `theta2`: one channel per final state (the lowest allowed l), mean θ² = `mean_o` (`g3_theta2_mean` for G3), `unitarity_limit` per final state; the generated `.in` files and the run metadata are byte-identical to those without the key. `hf`: every (l, s) channel with l ≤ l_min + 4, the same θ² per channel, the cap per channel. `hfsf`: the same channel sum with a constant nucleon strength function, ⟨γ_c²⟩ = S_x γ_W² D_Jπ, cap per channel. A non-default value is recorded in the run metadata (`exit_channel_model`: model, l window, S values and their source) and, when set, in the provenance; a run with no summed-model particle width warns that it has no effect. |
| `exit_S_p`, `exit_S_n` | per `level_density_source` (table below) | Proton and neutron strength functions S (MeV⁻¹) of `exit_channel_model = hfsf`; only with `hfsf` (another model stops with an error). The defaults exist for `talys_ld1`, `talys_ld2` and corrected `hfb` (`hfb_corrections` or an explicit `hfb_correction`, `level_density_jpi = hfb`); otherwise give the value. Other ejectiles (α) have no strength function and stop the run, including an α third channel picked by `third_channel = auto`; use `hf` or another `third_channel` there. |
| `truth_model_version` | unset | Label of the truth preset (e.g. `2`), recorded in the provenance of every run with `third_channel`. A label only: it switches nothing, every key it stands for must be set explicitly. |
| `auto_l2` | `true` | Ground-state model: lowest exit l (particle) or multipolarity (gamma) allowed by the resonance, ejectile and final-state J^pi; resonances that cannot decay are dropped. `false` uses the fixed `l2` (ground-state model only; the summed model needs it `true`). |
| `l2`, `l3` | `1`, `0` | Fixed exit l (with `auto_l2 = false`) and spectator l. |
| `final_spin`, `final_parity` | NUBASE ground state of the residual (compound for gamma exits) | Final state for the ground-state model. |
| `mean_i` | `0.018` | `entrance_width_model = theta2` only (also the cluster/θ² convention). Mean entrance reduced width as a fraction of the Wigner limit γ_W² = ħ²/(μR²) of projectile + target (template masses in u and R0), the convention of Pogrebnyak et al. (eq. 1) and RatesMC. 0.018 ± 0.002 is the mean α-particle reduced width of Pogrebnyak et al., PRC 88, 015808 (2013), for A = 28–40, nearly independent of A and J^π (strong α-cluster states excluded); the earlier default 0.010 was the preliminary value of Longland et al. (2010). |
| `entrance_width_model` | `theta2` | Mean of the Porter–Thomas entrance reduced width. `theta2` (default, unchanged behaviour): ⟨γ²⟩ = `mean_i` γ_W² for every level. `strength_function`: ⟨γ²⟩_Jπ(E_r) = `s_alpha` · D_Jπ(E_r), with D_Jπ = 1/ρ_Jπ the spacing of the level's own J^π sequence from the active `level_density_source`, so the average transmission 2π⟨Γ⟩/D = 4π s P_l no longer grows with the level density. Opt-in until validated with RatesMC; see *Entrance-width model* below. |
| `s_alpha` | unset (required by `strength_function`) | Entrance strength function s = ⟨γ²⟩/D (dimensionless; γ² with R = 1.25 (A₁^⅓ + A₂^⅓) fm as for `mean_i`). Recommended for α: `0.09` (Pogrebnyak et al. α sequences, A = 28–40; see below). |
| `entrance_sum_l` | `auto` | `true`: a J^π that several entrance l can form (target spin ≠ 0, e.g. ²³Na, ²⁷Al, ³⁹K 3/2⁺ or 5/2⁺) gets its statistical mean reduced width multiplied by Σ_l P_l(E_r)/P_lmin(E_r), so the width written with the lowest l (L1, the only one RatesMC takes) carries the transmission of all allowed l at the resonance energy, and `unitarity_limit` is applied per l. `auto` (default): on with `strength_function`, off with `theta2`. No effect for 0⁺ targets (l = J unique). |
| `entrance_theta2_max` | unset | Optional ceiling on the per-level mean θ² = s D/γ_W² of the strength-function model, for sequences so sparse that s·D exceeds the Wigner limit. Off by default: for the α systems checked it never changes the average cross section. With `entrance_theta2_distribution = empirical` it caps the mean of the χ² draw after both log-normal factors, so a value below ~0.1 clips the empirical tail (a warning is printed); use it there only as a Wigner-type sanity limit (≳ 0.5). |
| `entrance_theta2_distribution` | `porter_thomas` | Distribution of each level's entrance reduced width about its mean. `porter_thomas` (default, unchanged behaviour): the χ²₁ draw alone. `empirical`: θ² = μ(J, E) · M · m · y, y ~ χ²₁, with two mean-preserving log-normal factors fitted to measured α widths — an envelope M shared by every level of a J^π sequence in an energy block and a per-level m. Works with both `entrance_width_model`s; exit widths and `cluster_*` states are not rescaled. An alternative to the explicit cluster component, not an addition: see *Empirical θ² distribution* below. |
| `empirical_sigma_w` | `0.8` | Per-level factor: ln m ~ N(−σ_w²/2, σ_w²). |
| `empirical_tau` | `0.6` | Envelope factor: ln M ~ N(−τ²/2, τ²), one draw per J^π per block. 0.6 for the sd-shell (A = 28–40); 0.85 for light/mirror systems. |
| `empirical_block_mev` | `2.5` | Length (MeV) of the envelope blocks, block = ⌊(E_r − `E_min_mev`)/length⌋. Not constrained by the data. |
| `mean_o` | `0.0045` | Particle exits: mean exit reduced width as a fraction of the Wigner limit ħ²/(μR²) of ejectile + residual (one value for every final state in the summed model). Gamma exits: the mean gamma width in eV in the ground-state model; unused in the summed model, where gamma widths come from strength functions (E1/M1/E2) and the HFB density. |
| `unitarity_limit` | unset | Keep each particle channel's transmission 2π⟨Γ⟩/D at or below this value (e.g. `1`), with D the spacing of the resonance's own J^π sequence from the HFB density. Where `mean_i`/`mean_o` would exceed it, the mean reduced width becomes T·D/(4πP_l); each sampled width is scaled by the same factor, so its fluctuation is kept. Below the crossover (low energies, small P_l, large D) the input mean is unchanged. With `entrance_width_model = strength_function` the entrance mean is the level's own s·D_Jπ (times the `entrance_sum_l` factor), so T = 4π s P_l and the cap acts only above the barrier (4π s P_l > 1); with `entrance_sum_l` each allowed l is capped separately, so a J^π formed by n open l can reach n. Without it, a fixed fraction of the Wigner limit puts more strength into every level as the level density rises, and the summed Breit-Wigner cross section can exceed the unitarity limit at higher energies. Summed exit model: applied to each final state (`exit_channel_model = theta2`) or to each (l, s) channel (`hf`, `hfsf`). |
| `cluster_density` | `0` (off) | α-cluster component on top of the Porter-Thomas entrance widths: strong-α states per MeV. N ~ Poisson(density × window) states, each with an energy uniform in the window, an entrance l drawn with `cluster_l_weights` from the lowest l of the formable natural-parity J^π sequences, and θ² from a truncated log-normal; the nearest level of such a sequence (each level at most once) gets its entrance reduced width raised to max(current, θ² γ_W²), γ_W² = ħ²/(μR²). The level count is unchanged, and `unitarity_limit` still applies. A separate random stream (from `seed`) keeps the levels and Porter-Thomas widths identical with clusters on or off. The boosted levels (E, J^π, l, θ²) are recorded in the run metadata. Calibration from evaluated α widths, A = 18–40: about 1–3 per MeV within 3–4 MeV of the α threshold. Use it with the Porter–Thomas distribution, not with `entrance_theta2_distribution = empirical`, whose tail already contains the cluster states. |
| `cluster_window_mev` | `4` | Cluster states lie between threshold and this energy (MeV), intersected with [`E_min_mev`, `E_max_mev`]. |
| `cluster_theta2_median`, `cluster_sigma_ln`, `cluster_theta2_max` | `0.45`, `0.9`, `2` | Log-normal of the cluster θ² (median, log width), truncated above at the maximum. |
| `cluster_l_weights` | equal | Relative weights of entrance l = 0, 1, 2, … (comma-separated, e.g. `1, 1, 0.3, 0.1, 0.05`); l beyond the list get weight 0. |
| `Gamma_i_dof` | `1` | chi^2 degrees of freedom of the entrance-width fluctuation (1 = Porter-Thomas). |
| `Gamma_o_dof` | `1` for every exit | chi^2 degrees of freedom of the exit-width fluctuation; `inf` for none. Ground-state model only: the summed model draws one Porter-Thomas width per final state. |
| `n_random_samples` | `1` | Overrides the template's number of RatesMC samples. 1 on purpose: the sampled resonances are treated as perfectly known, so there is no experimental uncertainty to sample. |
| `default_frac_unc` | `0.001` | Fractional uncertainty written for Ecm and widths. DEcm is capped at one tenth of the resonance's exit energy (E_r + Q - E_xf, from the template's separation energies), since RatesMC samples Ecm from a Gaussian and a sample that closes the exit channel makes it write a zero rate at every temperature. |
| `int_flag` | `1` | RatesMC integration flag (0 analytic, 1 numerical). |
| `int_width_cutoff` | unset | Set the flag per resonance instead, by the hybrid rule: numerical (Int = 1) where Γ_tot/E_r exceeds this value, or the entrance θ² is at least `int_theta2_min`, or the resonance is among the `int_lowest_n` lowest-energy ones; analytic otherwise. Overrides `int_flag` for positive-energy resonances. Numerically integrating many narrow resonances is what makes RatesMC slow (integrating all of them takes days per run for ²⁶Si or ³⁸Ca); the rule is a heuristic, not an error bound. With the width criterion alone, narrow resonances lose their low-energy tails and the rate below T9 ≈ 0.06–0.07 comes out too low; the missing tails belong to the lowest resonances and to narrow cluster-like states with large θ², which the other two criteria catch. Native comparison on a small two-resonance fixture of the width rule differed from all-numerical rates by up to 1.41% over 0.1–3 GK; establish an error budget on the intended workload before using it. |
| `int_theta2_min` | `0.1` | With `int_width_cutoff`: integrate numerically every resonance whose entrance dimensionless reduced width θ² = γ²/γ_W², γ_W² = ħ²/(μR²) as for `mean_i`, is at least this. θ² is that of the width written to RatesMC (after any `unitarity_limit` scaling). Catches the `cluster_density` states and the upper Porter–Thomas tail (θ² ≥ 0.1 is 5.6 × `mean_i` at the default, about 2% of the draws). `inf` disables it. |
| `int_lowest_n` | `20` | With `int_width_cutoff`: integrate numerically the N lowest-energy (positive-energy) resonances, which set the rate at the lowest temperatures. `0` disables it; with `int_theta2_min = inf` as well, the rule is the width/energy cutoff alone, as before. The number of rows with Int = 1 is printed and recorded in the run metadata (`n_int_numerical`). |
| `int_min_width_ratio` | `1e-12` | With `int_width_cutoff`: the `int_theta2_min` and `int_lowest_n` criteria only apply to resonances with Γ_tot/E_r at least this. RatesMC's numerical integration does not finish for extremely narrow peaks (a J = 10 state with Γ ≈ 3×10⁻¹⁴ eV at 0.7 MeV ran more than 12 h), and their low-energy tails are negligible. `0` removes the floor. |
| `precision` | `3` | Mantissa digits of the non-Ecm columns. |
| `n_sigma_points` | `4000` | Grid of the generator's own diagnostic sigma (not used downstream). |
| `use_strength` | `false` | Also write omega-gamma; the widths are written either way. |

### Entrance-width model: constant strength function

With the default `theta2` model every level gets the same mean entrance
reduced width, θ² γ_W² with θ² = `mean_i` = 0.018. The average transmission
of a J^π sequence is then T = 2π⟨Γ⟩/D = 4π θ² γ_W² ρ_Jπ(E) P_l, i.e. the
strength function s = ⟨γ²⟩/D = θ² γ_W² ρ_Jπ grows with the level density,
by 10–100× between threshold and 10 MeV for α + A ≈ 20–40. TALYS's
optical-model α transmission coefficients, read with the same P_l and R,
imply instead s = T_l/(4π P_l) ≈ 0.03–0.12, nearly constant over seven
systems (²²Ne, ²²Mg, ²³Na, ²⁸Si, ³⁰S, ³⁹K, ⁴⁰Ca + α), l = 0–6 and
E_cm = 1.5–8 MeV. As a result the compound-formation cross section of the
`theta2` model ranged from 0.2× (²⁸Si+α) to 15× (³⁹K+α) of TALYS's
reaction cross section σ_R, while the radius, penetrabilities and cap were
consistent. `entrance_width_model = strength_function` sets
⟨γ²⟩_Jπ(E_r) = s · D_Jπ(E_r) for each level instead, which makes the mean
T = 4π s P_l independent of the level density, as in the optical model.

Order of operations per level: (1) the statistical Porter–Thomas width is
drawn with mean s·D_Jπ(E_r) (times the `entrance_sum_l` factor for
multi-l J^π); (2) the `cluster_*` component raises chosen levels to
max(statistical draw, θ²_cluster γ_W²), θ²_cluster being an absolute value
that the strength function does not rescale; (3) `unitarity_limit` scales
each level by the factor computed from its statistical mean (cluster
levels by their level's factor, as before). The `int_theta2_min` criterion
sees the θ² actually written (after the cap). The exit width (`mean_o`) is
unchanged.

**Calibration of `s_alpha`, independent of TALYS.** Pogrebnyak et al.,
PRC 88, 015808 (2013), Table I gives eleven α-particle level sequences in
²⁸Si, ³²S, ³⁶Ar and ⁴⁰Ca (Ex ≈ 10–14.5 MeV, E_cm ≈ 3–5 MeV above the α
threshold) with ⟨θ²⟩ (combined 0.018 ± 0.002). With their γ_W² convention
(R = 1.25 (4^⅓ + A_t^⅓) fm, integer masses, the same as here) and the
observed density of each sequence, ρ = N_true/ΔEx with N_true corrected for
Porter–Thomas levels below θ²_min, s = ⟨θ²⟩ γ_W² ρ ranges from 0.045 to
0.18 per sequence; the inverse-variance mean is 0.077 ± 0.009, the
log-weighted (geometric) mean 0.105 (±10%), the unweighted mean
0.099 ± 0.012 (s.d. 0.041, a sequence-to-sequence scatter of about ×1.5,
χ²/dof ≈ 1.7). With the TALYS `ldmodel 1`/`2` densities instead of the
observed ones s = 0.094/0.103 (inverse-variance) and 0.106/0.105
(unweighted). The recommended value is **s_alpha = 0.09 ± 0.015** (the
spread of these estimators; ±0.01 statistical). It lies inside the
TALYS-implied 0.03–0.12, an independent consistency check. With it the
expected σ_CN (the mean T per J^π, cap applied per l) is 0.9–1.3× TALYS σ_R
for all seven systems at 1.5–10 MeV with `alphaomp 1`, and 0.9–1.9× with
the default `alphaomp 6` except ³⁹K+α and ⁴⁰Ca+α below 3 MeV (2.5–2.7×),
where the two TALYS α potentials themselves differ by 2.1–2.9×. With a
constant s the expectation does not depend on the level density (`ld1` and
`ld2` give the same mean σ_CN).

**Targets with spin ≠ 0 (`entrance_sum_l`).** For ²³Na or ³⁹K (3/2⁺) a J^π
is formed by two l (e.g. 3/2⁺ by l = 0 and 2). RatesMC takes one L1 per
row, so writing only the lowest l undershoots TALYS by 0.6–0.8× above the
barrier. `entrance_sum_l` keeps L1 = lowest l and multiplies its mean
reduced width by Σ_l P_l(E_r)/P_lmin(E_r), so the mean partial width at
E_r is 2 s D Σ_l P_l, the summed transmission; the cap is then applied per
l, Σ_l min(T_l, T_max). This was preferred over drawing one l per level
with probability ∝ P_l: that choice keeps neither the mean (it gives
Σ P_l²/Σ P_l) nor the l that RatesMC needs for the energy dependence of a
broad level, whereas scaling preserves the mean exactly and keeps the most
penetrable l for the off-resonance energy dependence. The one-degree-of-freedom
Porter–Thomas draw of the scaled width overstates the fluctuation of a sum
over independent l channels (χ² with more degrees of freedom); the
average cross section is unaffected.

### Empirical θ² distribution

**Source.** A fit of 539 measured α-width levels in 46 sequences (A = 18–40,
cluster states included; the parallel RMT study, `NOTES_RMT_alpha.md`
step 7b) with each θ² normalised to the TESSERACT strength-function mean
μ = s D_J(Ex)/γ_W² (`s_alpha` = 0.09, TALYS `ldmodel 1`). The mean is
right on average (fitted scale 1.03), but the per-level distribution is not
Porter–Thomas (ΔAIC = +122 against the best fit): it is Porter–Thomas
folded with a log-normal of total width σ_ln ≈ 1.0–1.15. That width splits
into a local strength envelope (between-sequence spread τ ≈ 0.6 for
A = 28–40, 0.85 for light/mirror systems; it includes the ≈ ×1.4 per-J^π
error of the level density) and a within-window excess σ_w ≈ 0.8.
`entrance_theta2_distribution = empirical` draws

θ² = μ(J, E) · M_block · m · y, y ~ χ²₁ (the usual draw),
ln m ~ N(−σ_w²/2, σ_w²) per level,
ln M ~ N(−τ²/2, τ²) per (J^π, block of `empirical_block_mev`).

Both factors have mean 1, so `s_alpha` (and `mean_i`) keep their meaning.
In the toy rate study the mean rate is conserved (0.92–1.2), the median
falls (to 0.6–0.85 of the Porter–Thomas mean for the sd-shell) and the
realisation-to-realisation 16–84% band widens (e.g. ²²Mg+α at T9 = 1:
[0.69, 1.31] → [0.37, 1.44]).

**Implementation.** M is part of the level's local mean (the
`Gamma_i_mean` that `unitarity_limit` uses); m, like y, is a fluctuation
about it, so the unitarity cap does not clip individual strong levels. The
factors come from their own random streams (from `seed`): a run with
`empirical` has the same levels, J^π, l, exit widths and χ² draws as the
`porter_thomas` run with the same seed, which allows paired comparisons. M
depends only on the seed, J^π and block, not on the ladder. The settings
are recorded in the run metadata (`entrance_theta2_empirical`).

**Choose one of two structures.** The fitted tail already contains the
cluster states, so the empirical distribution replaces the explicit cluster
component rather than adding to it:

- (a) Porter–Thomas, `entrance_theta2_max` ≈ 0.03 on the statistical
  draws, plus the explicit `cluster_*` component (which the ceiling does
  not touch), e.g. `s_alpha = 0.09`, `entrance_theta2_max = 0.03`,
  `cluster_density = 0` or `2`.
- (b) `entrance_theta2_distribution = empirical`, `entrance_theta2_max`
  raised to ≈ 0.5 (or unset) and `cluster_density = 0`.

Mixing them either clips the tail or double-counts the cluster strength. A
ceiling below 0.1 clips the log-normal tail and biases the mean low (×0.70–0.88
for the α systems at 0.03), and `cluster_density > 0` partly counts the
cluster strength twice; both combinations print a warning.

**Light systems.** The fitted marginal width is σ ≈ 1.0 for the sd-shell
(A = 28–40) but ≈ 1.6 for the light mirror systems (¹⁸O, ²⁰Ne, ²²Ne). For
A_CN ≲ 22 nearly all α strength sits in a few cluster states, which a
per-level log-normal describes poorly; there structure (a), with a per-MeV
cluster density, is more physical. The defaults (σ_w = 0.8, τ = 0.6,
marginal √(τ² + σ_w²) ≈ 1.0) are the sd-shell values; σ_w ≈ 1.3 with
τ ≈ 0.85 (marginal ≈ 1.6) mimics the light-system fits.

### Third decay channel (G3)

RatesMC takes three channels per resonance: entrance (G1), exit (G2) and a
third channel (G3) that competes in the total width but is not the measured
reaction. Without it, every resonance decays only by the exit channel, which
overestimates (α,n) and (α,p) cross sections wherever γ rays or a second
particle compete (γ near the (α,n) threshold of ²²Ne, ¹⁷O, ¹⁸O, ²⁶Mg; protons in
²³Na, ²⁵Mg, ²⁶Mg(α,n) and ³⁸Ar; neutrons in ²³Na(α,p)). `third_channel` adds it
with the conventions of the summed exit model:

* a particle: one Porter–Thomas draw per open final state of its residual
  (the discrete levels up to `n_high`, then the `level_density_source`
  continuum), mean ⟨Γ_f⟩ = 2 θ²₃ γ_W² P_l(E_r + S_proj − S₃ − E_x,f) at the
  lowest allowed l, each capped at T·D/2π (`g3_unitarity_limit`); L3 is the l
  of the largest contribution. S₃ and the particle mass come from AME2020;
  G3 = 0 for a resonance below the particle's threshold.
* γ rays: the Hauser–Feshbach strength-function sum of the γ exit model on
  the compound nucleus (E1, M1, E2 to its discrete levels and continuum),
  with D from the compound level density; L3 is the multipolarity of the
  largest contribution.

The widths come from their own random stream (`seed` with salt 4177), drawn
after everything else, so the ladder, G1, G2, L1, L2, Exf and the cluster
draws are identical with and without the third channel, and runs pair seed
for seed. Rows can still differ in `DEcm` (capped so that the sampled energy
cannot cross the third channel's threshold, as for the exit channel) and in
`Int` (G3 adds to the width of the integration rule).

How RatesMC is told depends on the reaction:

| reaction | G3 | RatesMC |
| --- | --- | --- |
| (α,p) or (α,n), template "Gamma-ray channel number" 3 | γ | native |
| (α,γ), channel number 2 | particle | native: the header's exit particle is the spectator; its lines (`Zexitparticle`, `Aexitparticle`, `Jexitparticle`, exit separation energy) are rewritten in the `.in` when they name another particle, and used as they are when they name this one |
| (α,p) or (α,n), channel number 3 | the other particle plus the γ width (`g3_lump_gamma`) for resonances above that particle's threshold, the γ width alone below it | patched RatesMC, `RATESMC_CH3_PARTICLE` |

Each run with a third channel gets `RUN_j/<reaction>.ch3.json` (what G3 is,
Z₃, M₃, S₃, the mode and the `RATESMC_CH3_PARTICLE` value), which [ratesmc]
and [integration] read; the run metadata records the same under
`third_channel` (common) and the per-run counts of open, closed and zero G3
(run). Data checks of the width scales, θ²₃ = `mean_o` against measured
neutron strength functions and proton widths, and the γ model against
measured Γ_γ, are reported as factors only; the conventions are not tuned to
them.

Approximations: RatesMC's third channel has no excitation energy, so a summed
particle G3 carries the ground-state energy dependence of the residual (it
matters only for numerically integrated resonances), and a lumped γ width
takes the particle's energy dependence (just above a threshold this inflates
it in the high-energy tail of a numerically integrated resonance). The type
of a resonance's channel 3 (particle or γ) is fixed by its own E_r, so the
tail of a resonance just above the threshold loses its γ width below the
threshold, and that of one just below it gains no particle width above it.
A resonance exactly at the threshold as written gets G3 = 0. Interfering
resonances and `--keep-upper-limits` cannot be combined with a particle
third channel.

The template's upper-limit resonances (every *Upper Limits of Resonances*
section) are removed from the generated inputs, since TESSERACT treats its
sampled resonances as the complete set; `build_ratesmc_input.py
--keep-upper-limits` keeps them (not a `tesseract.in` key).
`build_ratesmc_input.py --help` lists further options for standalone use
(e.g. `--exf-kev`, which then requires `--final-spin`/`--final-parity`).

### Exit-channel model

`exit_channel_model` sets how a resonance's particle width to one final state
f (J_f^π_f, at E_x,f, decay energy E_f = E_r + S_proj − S_exit − E_x,f) is
built, for the summed exit (G2) and a particle third channel (G3):

| model | channels per final state | mean width per channel | cap |
| --- | --- | --- | --- |
| `theta2` (default) | one, the lowest allowed l | 2 P_l(E_f) θ² γ_W² | T·D/2π per final state |
| `hf` | every (l, s) with l ≤ l_min + 4 | 2 P_l(E_f) θ² γ_W² | T·D/2π per channel |
| `hfsf` | every (l, s) with l ≤ l_min + 4 | 2 P_l(E_f) S_x γ_W² D | T·D/2π per channel |

θ² is `mean_o` (or `g3_theta2_mean`), γ_W² = ħ²/(μR²) of the ejectile and
residual, T the `unitarity_limit` (`g3_unitarity_limit`) and D (MeV in the
width, eV in the cap) the spacing of the resonance's own J^π sequence in the
compound nucleus (`level_density_source`). The channel spin s runs from
|J_f − s_e| to J_f + s_e (s_e = 1/2 for nucleons), l from |J − s| to J + s with
parity π = π_f π_e (−1)^l, and l ≤ 8; l_min is the lowest such l (the l of
`theta2`). With `hfsf` the transmission per channel is T_c = 2π⟨Γ_c⟩/D =
4π P_l γ_W² S_x, independent of the compound density, so the width no longer
grows with ρ_CN as a constant θ² does. `hfsf` needs D for every resonance,
also without `unitarity_limit`; a resonance whose J^π density is zero or
unknown at E_r stops the run with an error rather than getting a zero or
infinite width. The cap is a guard on each channel (a final state with n
open channels can reach n·T).

Porter–Thomas: each channel of a discrete level gets its own χ²₁ draw, each
channel of a continuum bin of N states a χ²_N draw (the exit width is the sum
over the channels). L2 (L3) and E_xf are those of the largest single draw.
`hf` and `hfsf` therefore consume a different number of draws from the exit
stream ([`seed`, 1]) and from the third-channel stream ([`seed`, 4177]) than
`theta2`; the ladder, G1, the cluster draws and the other streams are
unchanged, so `hf`/`hfsf` runs pair seed for seed with `theta2` runs.
`FinalStateModel.partial_mean_widths` returns the mean width per final state
(after the caps, before the draws) with the same code path, for analysis.

The strength functions are data only (`scripts/derive_nucleon_strength.py`,
the frozen rule of the exit-channel preregistration). S_p is the geometric
mean of the measured ⟨θ_p²⟩ ρ_Jπ(CN, E_x) over the 12 (p,p) resonance sequences
of ³⁶Ar, ⁴⁰Ca, ⁴³Sc and ⁴⁵Sc of Pogrebnyak et al., PRC 88, 015808 (2013),
Table II (R0 = 1.25 fm, E_x the middle of each sequence). S_n is the geometric
mean of θ²_eq ρ̄_Jπ(CN, S_n) over the RIPL-3 s-wave strength functions S0 of
²⁵Mg, ²⁷Al, ²⁸Si, ³¹P, ³²S, ³⁵Cl, ³⁹K and ⁴⁰Ca, θ²_eq = S0 D0 / (2 k(1 eV) R ⟨g⟩ γ_W²),
k(1 eV) the neutron wave number at 1 eV, R = 1.25 (1 + A^{1/3}) fm, ρ̄ the mean over the s-wave J. ρ is the compound
density of the run's own `level_density_source`, so S follows the source;
the scatter (geometric standard deviation over the sequences or targets) is a
systematic of S, not a fit uncertainty:

| `level_density_source` | S_p (MeV⁻¹) | n | scatter | S_n (MeV⁻¹) | n | scatter |
| --- | --- | --- | --- | --- | --- | --- |
| `talys_ld1` | 0.0659 | 12 | ×1.99 | 0.0304 | 8 | ×2.63 |
| `talys_ld2` | 0.0734 | 12 | ×2.18 | 0.0276 | 8 | ×2.70 |
| `hfb` (corrected) | 0.0677 | 12 | ×3.23 | 0.0475 | 8 | ×2.71 |

The data reject a constant θ² for nucleon widths: log θ² falls with log ρ_CN
(slope about −0.6 with the HFB density, −0.9 to −1.2 with the observed
density, against 0 for a constant θ² and −1 for a constant S).

## [ratesmc]

Optional step 1b. For each run it copies `RUN_j/<reaction>.in` to
`RUN_j/RatesMC.in`, links `mass_1.mas20` and `nubase_3.mas20` into `RUN_j`,
runs RatesMC there with no arguments (no release accepts an input path), and
copies `RatesMC.out` to `<reaction>.out`. A run succeeds when `RatesMC.out`
contains finite, nonnegative, ordered rate rows, not all zero; the exit code is ignored (the verified 2.3.0 release returns 1 on
success). Console output goes to `RUN_j/RatesMC.stdout`, since RatesMC writes
its own `RatesMC.log`. Nothing downstream reads RatesMC's output, so if no
executable is found the step is skipped with a warning, and by default
RatesMC runs in the background while `[integration]` and `[talys]` proceed
(give a condor job two CPUs). The driver waits for it before finishing.

| Key | Default | Meaning |
| --- | --- | --- |
| `ratesmc_bin` | `$RATESMC_BIN`, else `RatesMC`/`ratesmc` on `PATH` | Executable (path or command name). |
| `mass_dir` | beside the executable, else one level up (upstream `build/`) | Directory holding `mass_1.mas20` and `nubase_3.mas20`. |
| `concurrent` | `true` | Run RatesMC alongside the later steps; `false` runs it before them. |
| `keep_integrand` | `false` | Retain the native integrand diagnostic. Otherwise redirect it to `/dev/null`; an existing regular file is archived as `.previous` (or a numbered variant) before suppression. |
| `keep_sfactor` | `false` | Retain native S-factor samples. Otherwise suppress new writes while archiving any existing regular output. No downstream TESSERACT step reads this diagnostic. |
| `ratesmc_seed` | `auto` | Seed of RatesMC's random number generator (see below). `auto`: run `j` uses the `[resonance]` `seed` + `j`, or runs unseeded if that `seed` is unset. An integer `n`: run `j` uses `n + j`. `none`: unseeded, RatesMC seeds itself from `/dev/random` or the clock. Seeds are taken modulo 2³². |

Native verification uses RatesMC 2.3.0 from [rlongland/RatesMC](https://github.com/rlongland/RatesMC). The executable is called without arguments in each run directory, with `RatesMC.in` and its support files there. Console output is `RatesMC.stdout`; the program writes its own `RatesMC.log`. Successful RatesMC 2.3.0 calculations return status 1, so finite nonnegative ordered rate rows establish success. A failed requested calculation makes the pipeline or batch runner fail. All 64 templates pass current-format checks; native verification covers the documented integration cases, not every evaluation in the dataset.

### Reproducible RatesMC runs

Each truth uses a single RatesMC sample, so RatesMC's own random draws move a
single run's rate: unseeded, identical `.in` files gave rates scattered by
×0.73–1.05 (16–84 %) at T9 = 0.5, although the medians over runs agreed to
0.3 %. Upstream RatesMC seeds from `/dev/random` or the clock and has no seed
option. `patches/ratesmc_seed.patch` (against rlongland/RatesMC commit
`3649f24`) adds one: with `RATESMC_SEED` set, RatesMC seeds its GSL generator
with it and writes `with seed N` in place of the date on line 2 of
`RatesMC.out`, `RatesMC.full` and `RatesMC.samp`, so the same input and seed
give byte-identical output. Without the variable it behaves as before. Build it
with

```bash
git clone https://github.com/rlongland/RatesMC && cd RatesMC
git checkout 3649f24
git apply /path/to/TESSERACT/patches/ratesmc_seed.patch
mkdir build && cd build && cmake .. && make
```

and point `ratesmc_bin` or `$RATESMC_BIN` at `build/RatesMC`.

`tesseract.py` sets `RATESMC_SEED` for each seeded run and removes it (never
inherits it) for an unseeded one; a seeded run also clears `GSL_RNG_TYPE` and
`GSL_RNG_SEED`, so RatesMC uses its default mt19937 generator. The run's entry
under `ratesmc.runs.<j>` in `<reaction>_meta.json` records `seed` (null when
unseeded), `seed_source` (how it was derived) and `seed_applied` (whether the
output header confirms the seed); `ratesmc.common.seed_mode` records the
setting. An unpatched executable ignores the variable: with `auto` the run
continues unseeded, with a warning and `seed_applied = false`; with an
explicit integer the run fails and keeps no `<reaction>.out`. Runs that
already have a valid `<reaction>.out` are not rerun, so seeding applies only to
new RatesMC runs.

Studies run before this option (all studies up to and including the HFB
regeneration of December 2026) ran RatesMC unseeded; their meta files have no
`seed` entry under `ratesmc`, and their truth rates cannot be reproduced run by
run, only in distribution.

### Particle third channel

Upstream RatesMC's third channel is γ rays (channel number 3) or the
header's exit particle (channel number 2). `patches/ratesmc_ch3.patch`,
applied after `ratesmc_seed.patch`, adds a particle of its own: with
`RATESMC_CH3_PARTICLE = "Z3 M3 S3"` (charge, mass in u, separation energy in
keV) and channel number 3, the G3 width of each resonance with
E_r + S_entrance − S3 > 0 scales with that particle's penetration factor
P_L3(E + S_entrance − S3), its own residual and channel radius, to the
residual's ground state; for a resonance below that threshold channel 3
stays γ rays, as upstream. RatesMC then writes
`Channel 3 particle: Z=… M=… u S=… keV (RATESMC_CH3_PARTICLE)` after line 2
of `RatesMC.out`. Without the variable the output is bit-identical to the
seeded build. Build it with

```bash
git clone https://github.com/rlongland/RatesMC && cd RatesMC
git checkout 3649f24
git apply /path/to/TESSERACT/patches/ratesmc_seed.patch
git apply /path/to/TESSERACT/patches/ratesmc_ch3.patch
mkdir build && cd build && cmake .. && make
```

`tesseract.py` sets `RATESMC_CH3_PARTICLE` from `RUN_j/<reaction>.ch3.json`
when it names this mode and removes it otherwise (never inherited). Because
an unpatched executable ignores the variable and would treat G3 as γ rays, a
run whose `RatesMC.out` lacks the matching `Channel 3 particle` line fails
and keeps no `<reaction>.out` (its table is moved to `RUN_j/RatesMC.out.rejected`,
as is one rejected for an ignored explicit `ratesmc_seed`); `ratesmc.runs.<j>` records `ch3_particle` and
`ch3_applied`. Interfering resonances stop the patched RatesMC in this mode.

## [integration]

Step 2 builds the cross section from the generated RatesMC input with
RatesMC's own integrand (energy-dependent entrance, exit and spectator
widths, template masses, spins and R0) and writes one bin-averaged file per
run and bin width,
`<output_dir>/<target>_<proj><ejec>_<residual>_integrated_xs_dE_<dE>_<tag>_run<j>.csv`
(e.g. `22Mg_ap_25Al_...`). Bin averages use per-resonance numerical
quadrature over bins of exactly `dE`.

| Key | Default | Meaning |
| --- | --- | --- |
| `dE` | required | Bin width(s) in MeV, comma-separated (e.g. `0.1,0.2,0.5`). |
| `n_grid_points` | `10000` | Points of the unintegrated file. That file is a plotting grid only (resonances narrower than its spacing are not resolved); the bins do not depend on it. |
| `tag` | empty | Label inserted in the output names. |
| `output_dir` | `.` | Directory of the integrated files. |
| `unint_output_dir` | parent of `output_dir` | Directory of `<reaction>_xs_unintegrated_parallel_<tag>_run<j>.txt`. |
| `also_channel3` | `false` | Also write the bin-averaged cross section into the third channel (G3), `<stem>_integrated_xs_ch3_dE_<dE>_<tag>_run<j>.csv`, for branching tests. |

A third channel (`third_channel` in [resonance]) enters every cross section
through the total width. For a particle third channel run by the patched
RatesMC, the cross section reads `RUN_j/<reaction>.ch3.json` and gives G3
that particle's energy dependence, as RatesMC does.

The entrance-width penetrability model (`--penetrability-model coulomb |
jwkb_real_omp`, with `--omp-model`, `--jwkb-npts`, `--jwkb-radial-npts`) is an
option of `generate_cross_sections_vectorized.py` only; `tesseract.py` does
not pass it, so the pipeline uses the default `coulomb`.

## [talys]

Step 3 fits TALYS to each integrated file. Keys listed below are read by
`talys_opt_with_unc.py`; **every other key is written to `talys.inp`
verbatim** as `key value` (e.g. `channels = y`, `ldmodel = 5`). The
parameters to fit go between two `\opt` lines, one per line as
`keyword [qualifiers] x0 lo hi [option=value ...]`.

The objective is chi^2 + prior (not divided by dof, so it is the
log-posterior up to a constant); chi^2/dof is reported and written as
`Min reduced chi-square`. The prior is Gaussian about x0 with width
`prior_rel_std * max(|x0|, prior_abs_floor)` per parameter, unless the
parameter's line or `fit_constraints` sets its own width (below).

**Fitted observable (`fit_observable`) and rate (`fit_rate_source`).**

TALYS writes two different (α,p) cross sections, and a RatesMC truth matches
only one of them:

- `ap.tot` (and `xs010000.tot`) is the **exclusive** (α,p) channel: one proton
  followed only by γ rays.
- `binary.tot` (column `proton`) is the **binary** cross section: every
  first-emitted proton, whatever the residual nucleus does next. For the
  2026-12-15 22Mg, 18Ne and 30S runs, ap.tot plus the (α,2p) channel
  (`xs020000.tot`) equals binary to 1 %.

A TESSERACT truth sums the proton width over every residual final state,
including states above the residual's own proton threshold, so its σ(α,p) is
the binary cross section. Protons that feed the residual continuum are
re-emitted as (α,2p) and drop out of ap.tot. Above E_cm ≈ 3 MeV (22Mg),
4 MeV (18Ne) and 4.5 MeV (30S) the exclusive/binary ratio falls, to 0.13–0.24 at
10 MeV. Truth/ap.tot therefore reaches ×4.5–8.3 near 10 MeV, while truth/binary
stays ×0.86–1.25 from 3 to 10 MeV. Fitted against ap.tot, the fit can raise
ap.tot only by switching (α,2p) off. It does that by lowering the residual
level density (T_res pinned at its bound), or, inside an evaluator box, by
moving other parameters.

`fit_observable = exclusive` (the default, unchanged) reads the exclusive file
described under `talys_xs_file`. `fit_observable = binary` reads the column of
`binary.tot` named for the ejectile (`proton`, `alpha`, `gamma`, ...), found by
its header and not by position. Column 2 of binary.tot is γ, so
`talys_xs_file = binary.tot` is rejected: it would silently fit (α,γ). The fitter
adds `filetotal y` to talys.inp unless `[talys]` sets `filetotal`, because
TALYS writes binary.tot only with that flag. A missing binary.tot or column
stops the fit with an error. The TALYS energies, frame conversion and bin
averaging are the same for both observables.

Binary is the quantity a RatesMC first-emission truth, and Hauser–Feshbach
rate libraries, mean. A proton-detecting measurement is not automatically
binary: inclusive detection gives proton production (two protons per (α,2p)
event), and p0/p1 gating gives partial cross sections.

TALYS's `astrorate.p` is computed from residual production (25Al for
α + 22Mg), which is the exclusive rate. `fit_rate_source` selects the rate
saved as the primary best-fit rate:

- `astrorate`: astrorate.<ejectile> as written. This is the default with
  `fit_observable = exclusive`.
- `astrorate_binary_corrected`: astrorate × ⟨σv⟩_binary / ⟨σv⟩_excl. Both ⟨σv⟩
  are integrated the same way from binary.tot and ap.tot of one extra TALYS run
  at the best fit, starting at the first energy where both σ are positive and
  scaled by exp(E_lo/kT), so the integration error at low T9 cancels in the
  ratio, the ratio cannot underflow, and TALYS's own low-T rate is kept. If the
  factor is not finite, or binary.tot is missing from that run, the fit is saved
  with an empty primary rate and a warning; `--fix-missing-rates` recovers it.
  `filetotal n` is rejected with this source too. This is the default with
  `fit_observable = binary`. For 22Mg at x0 the factor is ×1.00 at T9 ≤ 0.5,
  ×1.01 at T9 1, ×1.08 at T9 2 and ×1.19 at T9 3.
- `integrate`: the Maxwellian integral of the fitted observable from that
  same run, N_A⟨σv⟩ = 3.7318e10 / sqrt(μ T9³) ∫ E σ exp(−11.6045 E/T9) dE
  (E c.m. in MeV, σ in b, μ in u, target in its ground state like `astrogs y`).
  ln σ is interpolated linearly in E onto 20000 points and integrated with the
  trapezoid rule, the convention of the round-1A closure check. For the
  production 22Mg x0 run, astrorate / integral of ap.tot is 1.008 at T9 0.5
  and within 0.4 % at T9 0.6–10. At low T9 this inherits TALYS's self-closure
  failure: the ratio is 1.012 at T9 0.4, 1.019 at 0.3, 1.037 at 0.2 and
  1.05 at 0.15, and larger (×1.8–8) at T9 ≤ 0.1.

The integration run uses the fitted TALYS grid extended down to
`rate_integrate_emin`. Nothing below the first positive σ is added, so the
integral is low wherever the Gamow window reaches below the grid or below the
energy where TALYS sets σ to zero (σ < `xseps`). For α + 22Mg with
`xseps = 1.e-20` that is 0.42 MeV, whatever `rate_integrate_emin`. Cutting σ
at 0.5 MeV instead lowers the integral by ×0.96 at T9 0.3, ×0.87 at 0.25 and
×0.59 at 0.2. Cutting it at 0.7 MeV lowers it by ×0.83 at T9 0.4 and ×0.96 at
0.5. The binary-corrected rate is much less sensitive, because the cut-off
affects both integrals alike and the factor is 1 at low T9. Set `xseps = 1.e-20`;
the fitter warns with `integrate` or `astrorate_binary_corrected` when xseps is
larger than 1e-15.

Recommended for comparison with RatesMC truths: `fit_observable = binary`,
which makes `astrorate_binary_corrected` the rate. Use `integrate` as a
cross-check, at T9 ≥ 0.5 only. Every rate that a mode computes is saved (see the
npz fields below). `astrorate` mode needs no extra TALYS run.

**Data term (`fit_objective`).**

- `log` (default, unchanged): chi^2 = Σ [(ln y − ln m)/r]², with y the data,
  m the TALYS bin average and r the relative uncertainty. Its minimum is the
  local *geometric* mean of the data. For resonant data, which fluctuate from
  bin to bin, that lies below the arithmetic mean that the rate integrates:
  ×0.70 in the Gamow window at dE 0.01 MeV, ×0.88 at dE 0.2 MeV in the
  fit-versus-truth study.
- `quasi_likelihood`: chi^2 = Σ [(y − m)/(r s)]², where s is fixed per bin at
  the TALYS bin average at the `\opt` x0. It is computed once with one extra
  TALYS run; where TALYS fails or gives s ≤ 0, s falls back to the data value.
  Because s does not move with the parameters, the estimating equation
  Σ (y − m)/s² ∂m/∂θ = 0 has zero mean when E[y] = m, so the fit follows the
  *arithmetic* mean.
  - Weighting by the data (σ = r y) would be biased low, dominated by the
    inter-resonance minima.
  - Weighting by the model (σ = r m) would be biased high.
  - Expect a larger run-to-run spread at fine binning: resonance peaks now
    carry weight. That spread is honest variance, not bias.
  - Each bin's weight relative to a relative-residual fit is (m/s)². Where
    TALYS(x0) has the wrong energy dependence the weighting follows TALYS, not
    the data. In the study TALYS(x0) is too flat, so the Gamow window is
    weighted ×0.05–0.12 relative to E > 5 MeV. The prior's weight relative to
    chi^2 changes by the same factor.
- `gamma_deviance` (also `gamma`): chi^2 = Σ 2[u − 1 − ln u]/r² with u = y/m,
  the deviance of a Gamma GLM, ≈ Σ [(y − m)/(r m)]² near the fit. Its
  estimating equation Σ (y − m)/(r m)² ∂m/∂θ = 0 also has zero mean when
  E[y] = m. It is the quasi-likelihood with s refreshed to m until it stops
  moving (IRLS), so it needs no x0 run and does not depend on TALYS(x0).
  chi^2 is in squared relative standard deviations, as for `log`, so the
  prior keeps its meaning. This is the recommended unbiased objective.

**Per-parameter priors and bounds.** Options after `x0 lo hi` apply to that
parameter only. Lines without options parse exactly as before.

| Option | Meaning |
| --- | --- |
| `prior=<r>` | Prior width r · max(\|x0\|, `prior_abs_floor`); `0` or `none` = no prior on this parameter. |
| `prior_abs=<w>` | Prior width `w` in the parameter's units, e.g. MeV for `E0`. Use it for parameters near zero, where a relative width freezes them: 10 % of an E0 of −0.04 MeV is 0.004 MeV. |
| `box=<r>` | Narrow the bounds to x0 ∓ r·\|x0\|. |
| `box_abs=<w>` | Narrow the bounds to x0 ∓ w. |

A box only narrows: `lo hi` remain hard limits. A box around an x0 outside `lo hi` is refused.

`fit_constraints = evaluator` applies an evaluator-style preset, keyed by the
TALYS keyword. Options written on a line take precedence over the preset, and
keywords the preset does not list keep their line's bounds and prior (a
message names them).

| Keyword | Bounds | Prior (1σ) |
| --- | --- | --- |
| OMP geometry: `rvadjust`, `avadjust`, `rwadjust`, `awadjust`, `rvdadjust`, `avdadjust`, `rwdadjust`, `awdadjust`, `rvsoadjust`, `avsoadjust`, `rwsoadjust`, `awsoadjust`, `rcadjust` | x0 ∓ 15 % | 10 % |
| Level density `a`, `T` (x0 are the TALYS/RIPL defaults) | x0 ∓ 20 % | 10 % (half the box) |
| Level density `E0` | x0 ∓ 1 MeV | 0.5 MeV (absolute) |

The same constraints written out on the lines, for an (a,p) fit on 22Mg:

```
fit_constraints = none        # or evaluator, and drop the options below
\opt
rvadjust a   1.0     0.5  10.0   box=0.15  prior=0.10
avadjust a   1.0     0.5  10.0   box=0.15  prior=0.10
T  13 25     2.167   0.1  10.0   box=0.20  prior=0.10
a  13 25     3.844   1.0  10.0   box=0.20  prior=0.10
E0 13 25    -1.328  -5.0   5.0   box_abs=1.0  prior_abs=0.5
\opt
```

| Key | Default | Meaning |
| --- | --- | --- |
| `exp_file` | from `[integration]` | File to fit when `[integration]` is absent; `{run}` is replaced by the run index. |
| `talys_output_dir` | `talys_opt` | Output root; results go to `RUN_j/`, the shared log to `talys_optimization.out`. |
| `exp_energy_frame` | `cm` | Frame of the data energies. `cm`: converted to projectile lab energies for TALYS (AME2020 masses) and back. `lab`: no conversion. |
| `talys_points_per_bin` | `20` with `talys_grid_step`, else `3` | Gauss-Legendre energies per bin; TALYS is averaged over the same bins as the data. `1` = bin centres. With `talys_grid_step` the nodes are interpolated from the fixed grid, so 20 nodes cost no extra TALYS energies (the grid only spans the slightly wider node range). They average a 2 MeV sub-barrier bin to better than 0.1 %. 3 nodes were low by ×0.40–0.92 for a first bin of 0.1–2.1 MeV, and the fit pushed its curve up to match. Without a grid, every node is a TALYS energy, so the default stays 3 there. **Changed from 3 to 20 (grid runs) on 2026-12-06.** This alters results for dE ≥ 0.5 MeV, not for dE ≤ 0.2 MeV. On saved dE 2.0 fits at T9 = 1, the Gamow-weighted bin averages at fixed parameters rise by ×1.08 (18Ne) to ×2.5 (38Ca). They are unchanged to 0.1 % at dE ≤ 0.2. Set `talys_points_per_bin = 3` to reproduce older runs. |
| `talys_grid_step` | unset | Run TALYS once per evaluation on a fixed grid of this spacing (MeV) across the data range, instead of at `talys_points_per_bin` energies in every bin. Its cross section is interpolated (ln σ linear in E^-1/2) to each bin's `talys_points_per_bin` Gauss-Legendre nodes and averaged with the same weights, so narrow bins no longer multiply the number of TALYS energies. For a Gamow-shaped cross section (α on A ≈ 20-40, 0.2-10 MeV) a 0.05 MeV step (about 200 energies) reproduces the per-bin averages to 0.04% from 0.5 MeV up and 0.25% from 0.2 MeV, for bins from 0.01 to 1 MeV; structure that the interpolation cannot follow, such as a channel threshold, needs a finer step there. TALYS accepts a limited number of incident energies, so keep the grid to a few hundred points. Unset: the per-bin energies, as before. |
| `exp_bin_width` | from the file | Bin width (MeV); else the `dE=` in the file header, the `_dE_<w>` in its name, or the median spacing. |
| `e_fit_min` | `2.0` | Only bins with E >= e_fit_min (MeV) enter chi^2. |
| `e_fit_max` | unset | Only bins with E <= e_fit_max (MeV) enter chi^2, e.g. to leave out energies where the sampled resonances overlap strongly. Unset: no upper limit. |
| `exp_sigma_floor` | `1e-10` | Only bins whose data cross section exceeds this value (mb) enter chi^2, standing in for an experiment's sensitivity: lower bins are treated as unmeasured and TALYS extrapolates through them. Combines with `e_fit_min`/`e_fit_max`. The default only drops empty bins. |
| `exp_rel_err` | `0.10` | Relative uncertainty of points without one (the data file's third column, an absolute uncertainty, is used where present). |
| `fit_objective` | `log` | Data term: `log` (chi^2 in ln σ), `quasi_likelihood` (also `ql`): linear residual with a fixed per-bin scale, or `gamma_deviance` (also `gamma`): Gamma-GLM deviance, the quasi-likelihood with s = m (no x0 run). See above. |
| `fit_constraints` | `none` | `evaluator`: preset bounds and priors per TALYS keyword. See above. |
| `prior_rel_std` | `0.15` | Relative prior width for parameters without their own; `0` disables it. |
| `prior_abs_floor` | `0.01` | Floor on \|x0\| in the prior width. |
| `talys_xs_file` | unset | Exclusive-channel TALYS output file to read (with `fit_observable = exclusive` only; `binary.tot` is rejected). Otherwise `<proj><ejec>.tot` (e.g. `ap.tot`), then the exclusive-channel `xsNNNNNN.tot` (e.g. `xs010000.tot` for (a,p), requested with `channels = y` and `filechannels = y`). The TALYS rate is read from `astrorate.<ejectile>`. |
| `fit_observable` | `exclusive` | `exclusive`: the channel file above. `binary`: the ejectile's column of `binary.tot` (first emission). Use `binary` against RatesMC truths. See above. |
| `fit_rate_source` | `astrorate` (`astrorate_binary_corrected` with `fit_observable = binary`) | Primary best-fit rate: `astrorate` (TALYS, exclusive), `astrorate_binary_corrected` (TALYS × ⟨σv⟩_binary/⟨σv⟩_excl), or `integrate` (Maxwellian integral of the fitted observable). The last two cost one more TALYS run. See above. |
| `rate_integrate_emin` | `0.1` | Lowest energy (MeV, exp_file frame) of the integration run. |
| `rate_integrate_emax` | top of the fitted grid | Highest energy (MeV, exp_file frame) of the integration run. `fit_rate_integrated_tail` records how much σ above it could add. |
| `rate_integrate_step` | `talys_grid_step`, else `0.05` | Spacing (MeV, exp_file frame) of the integration run. It is widened if needed to stay within 500 energies, below TALYS's limit of 600. |
| `method` | `Powell` | `Powell`, `Nelder-Mead` (scipy `minimize`), or `least_squares` (also `lsq`, `trf`). |
| `maxiter` | `250` | Iteration (minimize) or evaluation (least_squares) limit. |
| `xtol`, `ftol` | `1e-3`, `1e-3` | Tolerances; Nelder-Mead uses `xatol`/`fatol` (default: `xtol`/`ftol`). |
| `final_jacobian` | `n` | `y`: after a Powell or Nelder-Mead fit, compute the forward-difference Jacobian at the optimum (steps `lsq_diff_step`) and save it. least_squares always saves its own. |
| `gtol`, `lsq_diff_step`, `lsq_workers` | `1e-8`, `1e-2`, `1` | least_squares only: gradient tolerance, relative finite-difference step, parallel TALYS runs for the Jacobian. |
| `debug_every` | `10` | Print every n-th evaluation. |
| `rates_mc_file` | `RatesMC.out` | RatesMC table drawn on the rate plot. |
| `rate_xmin`, `rate_xmax`, `plot_log_y_xs`, `plot_log_y_rate` | `0.0`, `2.0`, `true`, `true` | Plot settings. |
| `output_file` | | Reserved (not passed to TALYS). |

Set TALYS's numerical cut-offs low for the sub-millibarn cross sections of
astrophysical reactions: `xseps = 1.e-20`, `transeps = 1.e-20`,
`popeps = 1.e-20`. The fit runs TALYS without `astro`, where the defaults
are `xseps = 1e-7`, `transeps = 1e-8` and `popeps = 1e-3` mb; with the
default `popeps` the (a,p) cross section drops several-fold below
1e-3 mb, a step in the fitted curve. (The rate run uses `astro y`, whose
defaults are already low.) These values are guidance from the development investigation, not a universal precision guarantee. Repeat cutoff-convergence checks for the reaction and energy range being fitted; the broader investigation remains tracked in [issue #6](https://github.com/TAMU-Pangolins/TESSERACT/issues/6).

`RUN_j/checkpoint.json` holds one entry per fit (keyed by the data file), the
best point so far, and `RUN_j/evals_<data file>.jsonl` logs every successful TALYS
evaluation of that fit. An evicted fit restarts the optimiser from x0 and
answers each point already in the log from it, without running TALYS; the
optimisers are deterministic, so the resumed fit retraces the interrupted
path and ends exactly where an uninterrupted fit would, provided TALYS gives
identical output for identical input on every host (same binary and libm;
its output files carry 5–6 significant figures, which absorbs most but not
all last-bit differences). A log written under a different configuration,
data file, energy grid, fitter code or TALYS executable is not replayed,
and a failed point is not logged (it runs TALYS again on resume). `maxiter`
is not part of that check, so raising it continues a stopped fit from its
log. A
finished fit removes its checkpoint entry and its log; a failed fit keeps
both. The npz records `resumed_from_checkpoint`, `checkpoint_nfev`
(evaluations done before the resume, 0 for a fresh start) and
`replayed_evaluations` (points answered from the log).

A TALYS run killed by SIGTERM, SIGKILL, SIGHUP or SIGINT (the host's memory
or process policy, an operator) says nothing about the parameters, so it is
not scored as a failed point. It is retried after 10 s, 60 s and 300 s; if
it is still killed — in the fit, the best-fit or rate run, `final_jacobian`
or the quasi-likelihood scale — the fit stops with exit status 75
(EX_TEMPFAIL), keeping its checkpoint and log, and `tesseract.py` exits 75
when every failed fit stopped this way. A crash signal (SIGSEGV, SIGFPE,
SIGABRT, ...) is TALYS failing at those parameters and is scored as a
failed point. A condor submit file can requeue exit 75 a bounded number of
times, recording the hosts each attempt used:

```
max_retries       = 3
retry_until       = ExitCode =!= 75
job_machine_attrs = Machine
job_machine_attrs_history_length = 4
```

Never use a bare `on_exit_remove = ExitCode =!= 75`: on a host that keeps
killing TALYS it requeues for ever.

`talys_opt_with_unc.py --debug-talys` runs TALYS once at x0 and prints the
output it finds.

A host or file-system failure is treated like a kill (retried after 10 s,
60 s and 300 s, then exit 75), never scored as a failed point:

- TALYS cannot be started with EIO, ESTALE, ENOMEM, EAGAIN or ENFILE (an
  NFS fault, 2026-12-18: `[Errno 5] Input/output error: 'talys'`), or with
  ENOENT, EACCES, ENOEXEC or ETXTBSY after TALYS has run successfully in
  this process or the fit has a replayed evaluation log. Before that, those
  four mean a broken installation, and the points fail as before.
- An EIO, ESTALE, ENOMEM, EAGAIN or ENFILE OSError elsewhere in the fitter
  (reading TALYS output or the checkpoint, the rate run), in `tesseract.py`
  (starting a step) or in `build_ratesmc_input.py` and
  `generate_cross_sections_vectorized.py` stops with exit 75 at once, and
  `tesseract.py` passes the 75 on. RatesMC itself is not covered. Disk full
  (ENOSPC, EDQUOT) is not retried: it lasts until someone frees space.
- After 10 failed TALYS runs in a row (`CANARY_AFTER_FAILURES`) the fit
  reruns TALYS at its best point so far, where it succeeded before; if it
  fails there too, the host is broken: exit 75. The check is not an
  evaluation (not counted, logged or scored), so the fit's path does not
  change. Replayed successes reset the count, as successes do.
- If the best-fit run fails at a point that succeeded during the fit, the
  host broke late in the fit: exit 75.
- Before any run has succeeded, 10 crashes in a row with the same signal,
  each under 1 s (`INSTANT_CRASH_SECONDS`), mean the same; so do at least 3
  (`CRASH_BURST_MIN`) when every run of the fit crashed so. On the cluster
  (C1 34Ar, 2026-12-18 and -20) such bursts were 25, 28 and 54 SIGSEGVs,
  each within about 1 s; a real TALYS run takes tens of seconds. Each host
  that stops a fit on a burst is recorded in `RUN_j/host_bursts_<data
  file>.json`; a burst after one on another host follows the parameters
  (TALYS crashing at x0, say), so it is scored as failed points as before.
  Crashes at some parameters, with successes elsewhere, stay failed points.

Since failed points are never logged, the retried fit re-evaluates them and
ends where an uninterrupted fit would. The npz records `n_failed_evals`
(TALYS evaluations of the fit that failed and were scored 1e99; a warning
is printed when it is not 0) and `ended_on_failed_point`: when the optimiser
reports a failed point (Powell can step onto one after a line search whose
points all failed), the best point seen is the fit.

A fit npz without a rate table (the best-fit rate run failed; the fit is
kept) is not a finished fit for `tesseract.py`: the fit counts as failed
(exit 3, which is not requeued), and the next invocation runs
`talys_opt_with_unc.py --fix-missing-rates` for it, which reruns only the
rate step from the saved best-fit parameters and patches the npz. If the
rate still fails the fit stays failed and is kept; it is never refitted.
If the npz was saved with another `\opt` block or `fit_observable` /
`fit_rate_source`, the rate cannot be recomputed: the fitter says so and
exits 1.

The job wrapper should also exit 75 when the node itself is broken. The
check must run the tools (bash answers `command -v` from its hash table even
after the file is gone), must not hang on a dead NFS mount, and needs
`talys` on the wrapper's `PATH` (`run_job_r5.sh` exports it; drop that test
otherwise, or every failure becomes a retry). Do not use `set -e` around it:

```bash
rc=0
"$REGEN/code/.venv/bin/python" "$REGEN/code_r5/tesseract.py" --input "$1" --run-idx "$2" || rc=$?
if [ "$rc" -ne 0 ] && [ "$rc" -ne 75 ]; then
  if ! timeout 60 date >/dev/null 2>&1 || ! timeout 60 rm --version >/dev/null 2>&1 ||
     ! timeout 60 sh -c 't=$(command -v talys) && head -c1 "$t" >/dev/null' 2>/dev/null; then
    echo "host check failed after exit $rc: exit 75" >&2; rc=75
  fi
fi
echo "end $(date -Is 2>/dev/null)  exit $rc"
exit "$rc"
```

## Templates

The 64 templates in `input/` are in the current RatesMC format (that of
`input/22Mg(a,p)25Al.txt`), converted by `scripts/convert_ratesmc_templates.py`.
The seven (a,p) templates `14O`, `18Ne`, `22Mg`, `26Si`, `30S`, `34Ar`,
`38Ca(a,p)` have empty resonance tables (commented placeholder rows); step 1
fills the Resonant Contribution section.

## Model validation and data paths

The default remains the ground-state exit model with one-degree-of-freedom
Porter–Thomas fluctuations. `exit_width_model = summed` is an explicit model
choice. The summed model combines discrete final states and an HFB continuum,
and exports the total width with the excitation energy and angular momentum of
the dominant contribution. That single-channel representation is an approximation.
The continuum grid and sampling tests establish implementation properties;
physical calibration of gamma widths and reaction-rate changes remains under
[issue #20](https://github.com/TAMU-Pangolins/TESSERACT/issues/20).

`TALYS_STRUCPATH` selects a TALYS structure database at runtime and overrides a
`strucpath` entry in `[talys]`. When unset or empty, the explicit configuration
is retained. Supply a complete database compatible with the installed TALYS
version. The hook does not copy, trim, or manage the database; general staging
and memory/storage controls remain under
[issue #25](https://github.com/TAMU-Pangolins/TESSERACT/issues/25).

Saved fit archives include `y_xs_binned`, `objective`, `chi2`, `chi2_red`,
`prior`, `dof`, `e_fit_min`, `bin_width`, and `talys_points_per_bin`.
Since 2026-12-06 they also include:

- `fit_objective` (`log`, `quasi_likelihood` or `gamma_deviance`).
- `fit_scale`: s per bin. NaN for `log` and `gamma_deviance`.
- `fit_mask`: the bins in chi^2.
- `chi2_residuals`: per bin, NaN outside the fit. Their squares sum to `chi2`.
- `prior_residuals` and `prior_sigma` per parameter. `prior_sigma` is inf where a
  parameter has no prior.
- `param_x0`, `param_lo` and `param_hi`: the bounds used.
- `at_lower_bound` and `at_upper_bound`: within 1 % of the range.
- `bound_distance`: the distance to the nearer bound as a fraction of the range.

Since 2026-12-15 they also include:

- `fit_observable` (`exclusive` or `binary`), `fit_rate_source`, and
  `fit_rate_primary`. The last names the npz key of the primary rate, which is
  also stored in `x_rate` / `y_best_rate`, so older readers get it unchanged.
- `x_rate_astro` and `fit_rate_astro`: TALYS's astrorate (exclusive), in every
  mode.
- With `integrate` or `astrorate_binary_corrected`, on the `x_rate`
  temperatures: `fit_rate_integrated` and `fit_rate_integrated_tail`,
  `fit_rate_binary_factor`, `fit_rate_binary_factor_tail` (the larger part of
  either integral missing above the grid; the factor is truncated there, about
  0.5 % at T9 3 with a 5 MeV top and negligible on production grids up to
  10 MeV, so use the factor at T9 ≤ 3), `fit_rate_binary_factor_ok` (False when
  the factor is not finite at some T9; then no corrected rate is saved),
  `fit_rate_binary_corrected`, `rate_integrate_emin`
  and `rate_integrate_emax` (c.m. MeV), and the integration run's cross
  sections `x_xs_integrate`, `y_xs_integrate` (fitted observable),
  `y_xs_integrate_exclusive` and `y_xs_integrate_binary`.

`talys_optimization.out` gains `Observable` and `Rate source` lines. Its rate
table is the primary rate. The study-analysis readers (`readers.read_fit`) and
`plot_talys_results_new.py` use the key named by `fit_rate_primary`, then
`fit_rate_integrated`, then `y_best_rate`. Files written before these fields
existed are read as exclusive / astrorate. `fits.csv` gains `observable` and
`rate_source` columns.
- `jacobian`: the final Jacobian of the residual vector. Its rows are the fit
  bins in mask order, then one prior row per parameter when there is a prior.
  A covariance follows as (JᵀJ)⁻¹.
  - least_squares: always saved.
  - Powell and Nelder-Mead: saved with `final_jacobian = y`, which costs one
    TALYS run per parameter plus one. A column whose run failed is NaN.
    Otherwise it is an empty (0, n) array.

Readers of older archives see none of these keys.
These values describe the saved parameter vector and predictions.
`optimizer_objective` retains the solver's reported objective for comparison.
Energy and bin-width quantities use the configured experimental energy frame
in MeV; cross sections are in mb. Older archives remain usable for replotting.
