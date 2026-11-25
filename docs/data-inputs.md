# Data & Inputs

This section documents the inputs expected by the project and their units.

## RatesMC Templates (`input/*.txt`)

These text files define reactions in a RatesMC-compatible format.
Key points from the headers:

- `Ecm`, `Exf` are in **keV**
- `wg`, `G1`, `G2`, `G3` are in **eV**
- `S(keVb)` is in **keV·b** (nonresonant contribution)

The main resonant block is labeled:

```
Resonant Contribution
```

Followed by a header row starting with `Ecm`.

## Generated Inputs (`outputs/.../*.in`)

Generated `.in` files reuse the same format as templates.
The diagnostic script can read either templates or generated files.

## HFB Level Density Tables

HFB-driven synthesis uses the RIPL-3 `zXXX.tab` and `zXXX.cor` level-density
tables. On first use, the complete hosted dataset is downloaded automatically
from [`TAMU-Pangolins/TESSERACT-data`](https://github.com/TAMU-Pangolins/TESSERACT-data).
The checksum-verified ZIP archive is roughly 76 MB and extracts to roughly 488 MB.

Source checkouts with `data/densities/level-densities-hfb` use that existing
directory. Installed packages default to
`~/.cache/nucres/densities/level-densities-hfb`.

To prefetch the hosted dataset:

```bash
uv run python download_data.py
```

Set the data root when files should live somewhere else:

```bash
export NUCRES_DATA_ROOT="/path/to/level-densities-hfb"
```

`NUCRES_DATA_BASE_URL` can override the hosted source for mirrors or offline
test environments.

## TALYS Level Density Tables

`level_density_source = talys_ld1` or `talys_ld2` reads the tables TALYS 1.95
writes with `filedensity y` for `ldmodel 1` (constant temperature + Fermi
gas) and `ldmodel 2` (back-shifted Fermi gas), with TALYS's default global
parameters. They are checked in under

```text
data/densities/talys-ld1/nldZZZAAA.tab   # spin- and parity-resolved table
data/densities/talys-ld1/ldZZZAAA.tot    # TALYS parameter summary (a, sigma, E0, T, ...)
data/densities/talys-ld2/...
```

(Z and A zero-padded to three digits, e.g. `nld012022.tab` for ²²Mg). Each
table has the RIPL-3 layout of one isotope: a positive- and a
negative-parity block of rows `U T NCUMUL RHOOBS RHOTOT rho_J...`, where `U`
is the excitation energy (0.25–200 MeV) and `rho_J` the level density per
MeV of each spin (J = 0, 1, ... or 1/2, 3/2, ...; 30 columns, zero-padded to
the code's 50). The two models are parity-equilibrated, and below the
matching energy (ldmodel 1) the J^π split is the spin-cutoff distribution
with TALYS's discrete-level σ.

Tables exist for the compound and residual nuclei of the XRB (α,p) reactions
on ¹⁴O–³⁸Ca, the STARLIB α-induced reactions on ¹⁴C–²⁴Mg, the EXFOR
analogues, and the level-density benchmark nuclei: ¹⁷F, ¹⁸O, ¹⁸F, ¹⁹F,
¹⁸Ne, ¹⁹Ne, ²⁰Ne, ²¹Ne, ²²Ne, ²¹Na, ²²Na, ²³Na, ²²Mg, ²⁴Mg, ²⁵Mg, ²⁶Mg,
²⁵Al, ²⁶Al, ²⁷Al, ²⁶Si, ²⁸Si, ³⁰Si, ²⁹P, ³⁰P, ³¹P, ³⁰S, ³²S, ³⁴S, ³³Cl,
³⁴Ar, ³⁶Ar, ³⁷Ar, ³⁸Ar, ³⁷K, ³⁸Ca, ⁴⁰Ca, ⁴²Ca, ⁴¹Sc, ⁴³Sc, ⁴⁴Sc, ⁴⁵Sc,
⁴²Ti and ⁴⁴Ti. For other nuclei, run TALYS with

```bash
python scripts/make_talys_ld_tables.py --talys /path/to/talys \
    --ldmodel 1 2 --nuclei 46Ti 47V --workdir /dev/shm/ld_tables
```

which runs TALYS once per nucleus and model, with the nucleus as the target
of a 1 MeV neutron reaction, and copies its `nld` and `ld` files to
`<out>/talys-ld<N>/` (default `--out data/densities`; `--workdir` is the
scratch directory, default `$TMPDIR`). A nucleus's tables do not depend on
the reaction it is part of: the compound-nucleus tables of an α-induced run
are byte-identical. Point `talys_ld_dir` at another directory to use tables
kept elsewhere.

## AME Mass Data

Q-value utilities use `data/ame20.csv`.

## Units Summary

- Energies in the resonance API are **eV**
- `penetrability_P_l_mev` uses **MeV**
- Cross sections are **barns**
- Rate outputs are **cm^3/mol/s** by default
