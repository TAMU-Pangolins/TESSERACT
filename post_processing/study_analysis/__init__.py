"""
Fit-versus-truth study analysis for TESSERACT ensembles.

Modules
-------
stats    Log-space ensemble statistics: quantiles, skill, captured share,
         bootstrap CIs and the failure-versus-physics test (pure numpy/scipy).
pairing  Which arms share resonance ladders (truly paired) and which do not.
readers  Header-based readers for RatesMC.out, RatesMC.cont.top, the RatesMC
         input resonance table and the TALYS fit npz.
extract  One sequential, read-only pass over study directories -> compact CSVs.
analyse  CSVs -> summary tables (completion, fit/truth, cluster effect, arm
         comparisons) with bootstrap CIs.
check_pairing  Verify that two study directories share (E_r, J) ladders.
floor    Rate against the data sensitivity floor (exp_sigma_floor): table and plot.

See docs/workflows.md ("Fit-versus-truth study analysis") for the definitions.
"""
