# Changelog

## 1.1.1 — nitrogen bases up to 56 functions, December 27, 2026

- **N_Pvec_check** reproduces six nitrogen bases of [ECG_V2_Deposits] (A. Chancé, ECG V2 reproducibility deposits, version
  1.3.0, Zenodo (2026), doi:10.5281/zenodo.25669716) as published, of 8, 16, 32, 40, 48 and 56 functions, with a CHECK, one
  folder per basis; nothing is optimized. The basis of 32 functions is lower than that of 1.1.0: −54.451954996 hartree,
  6.346 mHa below the published energy with as many functions. With 56 functions: −54.511165037 hartree. The six energies agree
  with those of the record to its nine decimals, and with the values of its `VALIDATION.txt`, printed with more digits, to
  within 1.5e-12 hartree.
- `tools/project_checks.sh` checks the new basis of 32 functions.
- Paper: Table 1 gives the energies of the new bases; Fig. 1 shows the nitrogen energy against the number of functions up to 56.
- **HD+_CGL0** gives the 1500-function reference energy it is compared with as −0.597897968588 hartree; the difference it
  prints is unchanged.
- No code changes: the engine is that of 1.1.0.

## 1.1.0 — new release, December 7, 2026

### Corrected results
- **Lithium examples (`Li_RGL0`, `Li_CGL0`).** The `SYMMETRY` field numbers *all particles, with the nucleus as 1*;
  the examples now give the ²S projector in that numbering, `(1-P24)(1+P23)` (it was written in electron labels, in
  which the field reads an exchange of the nucleus with an electron). Their `TargetEnergy` is a tripwire 1 hartree
  below the exact energy instead of the reference value, and their results are recomputed.
  `Li_RGL0` starts from one function and grows its basis one function at a time to 120.
- **N_C_Pvec example.** Its `NonlinParam.txt` now holds the basis of the example run (3 functions, E = −52.638710294), whose imaginary block B is zero since the example uses
  `all_real = "T"` (B is ignored then: the same energy with or without it).
- **H₃⁺ example.** The operator `(1+P12)(1+P13+P23)(1+P45)` is totally symmetric in the three protons; the notebook now
  compares the result with the corresponding five-particle (non-Born–Oppenheimer) reference instead of a clamped-nuclei value.

### New checks
- **Overlap-conditioning floors** (`param0.enl_draw_lambda_min_floor`, `param0.opt_lambda_min_floor`, default 1e-4).
  A basis enlargement refuses an energy-lowering candidate when the smallest eigenvalue λ_min of the normalized
  overlap matrix of the enlarged basis is at or below `enl_draw_lambda_min_floor`, and an optimization cycle refuses a
  step that leaves λ_min below `opt_lambda_min_floor`. `overlap_threshold` tests pairs of functions and `condition_max`
  bounds the ratio of the energy eigenvalues, so neither sees a collective linear dependence. A value of 0 switches a
  floor off. The state of both floors is printed at the start of every run.
- **State-weight floor** (`param0.min_state_weight`, default 1e-12). The weight of function i in the state is
  w_i = |c_i (S c)_i|, with c the eigenvector of the lowest root normalized by c†Sc = 1. A basis enlargement refuses an
  energy-lowering candidate when a drawn function's weight is below `min_state_weight`, and an optimization cycle refuses a
  step that leaves the weight of the optimized function below it: the state does not use such a function. Every `CHECK`
  and every enlargement print the lightest function and its weight (`State weights:`), marked as a dead function when the
  weight is below the floor. A value of 0 switches the guard off; the status line still marks weights below 1e-12.
- **Stall stop** (`param0.stall_stop`, default on). A run stops when a basis enlargement ends short of its target size
  (no candidate both lowered the energy and passed the checks, or λ_min of the current basis is already at or below
  `enl_draw_lambda_min_floor`, which no enlarged basis can exceed), or when an optimization cycle that starts below
  `opt_lambda_min_floor` accepts no step. The remaining actions are skipped, `NonlinParam.txt` and `inout_1.txt` are
  written for the basis reached, a `STALL` report gives the reason, and `run_ecg` exits with code 43 (a notebook kernel
  is not ended: `ECG.LAST_STALL[]` holds the reason). `stall_stop = false` lets the remaining actions run on the basis
  reached.
- At start-up the symmetry operator is checked: every term must permute only particles of equal mass and charge.
  An operator that does not is refused, with a message explaining the labelling convention.

### Input files
- `#` starts a comment in `inout.txt` and in `NonlinParam.txt` (whole lines and the end of a line).
- `inout.txt`: a basis row of 5 or 6 fields (two pseudoparticles with a ZIndex column) is no longer mistaken for a
  history entry; basis rows are read only after the last `====` separator; a row of the wrong width, or fewer rows than the basis
  size when the file states a basis (a `BASIS_SIZE` line or basis rows), stops the run with a message (an inout.txt with
  neither, e.g. empty, still takes the basis from `NonlinParam.txt`) (before, the run continued silently on `NonlinParam.txt`, or on history
  entries read as basis rows, and could overwrite `NonlinParam.txt`).
- Half-width (real-only) rows with a ZIndex column for complex models are read correctly; every basis row must have
  the layout of the first one.
- A run from `NonlinParam.txt` alone (no `inout.txt`) works; it was refused even with valid data.
- An input the run cannot use stops it with one `ERROR:` message and `run_ecg` returns `false`, instead of a stack trace.
- A `SYMMETRY` line without a value is treated as absent (the operator then comes from the `Y*.txt` files).
- `GENERATOR_PARAM` values in `inout.txt` are now used by the trial-function generator.
- `inout_1.txt` round-trips: an action without a seed is written `No_seed` (and `No seed`, as 1.0.0 wrote it, is read),
  and `BASIS_REPL` is written in the field order it is read in.
- `NonlinParam.txt` without a ZIndex column for a model that uses ZIndex prints a warning.
- `FULL_OPT1` (simultaneous optimization of all functions) is read from `inout.txt` or `ecg_config.json` but is not
  implemented in this version: the run now prints `FULL_OPT1 is not implemented in ECG_Julia 1.1.0; this action is
  skipped` (console and trace) and goes on with the other actions; before, it was skipped silently.
- Settings in `ecg_config.json` that this version does not implement, and actions whose name it does not know, are
  reported and ignored; a gradient setting it does not know turns on its analytic gradient (`analytic_grad = true`:
  ForwardDiff derivatives in the nitrogen models; the other models fall back to finite differences, with a warning).

### Solver "I" (inverse iteration)
- `GSEPSolutionMethod = "I"` now solves by inverse iteration (`GSEPIIS`): it was never called, and its Bunch–Kaufman
  solve ignored the pivoting permutation. The new `GSEPIIS` factorizes H − σS once (Cholesky, or pivoted Bunch–Kaufman
  with the root's rank certified by the inertia), iterates from the previous eigenvector, and falls back to the dense
  generalized eigensolver when it cannot certify the lowest root. H is stored unshifted for both solvers.
- With solver "G" and `verbose1`, `do_GSEPIIS = true` runs the inverse iteration from the dense root as an independent check.
- A negative `EIGVAL_TOLERANCE` keeps its sign: inverse iteration then stops when the change stops falling below its
  size (as in ATOM-MOL-nonBO); every other use of the tolerance takes its absolute value.
- With solver "I", a basis enlargement of a complex model (`CGL0`, `N_C_Pvec`) no longer stops when it accepts a
  function: `Evectors_real.txt` is written from the single computed eigenvector (it assumed a square matrix).

### Added
- **Installation check** (`tools/env_check.sh`, `tools/project_checks.sh`). From the tree root, `bash tools/env_check.sh 8`
  checks the Julia version against `ECG_Julia/Manifest.toml`, instantiates the tree's environment, and recomputes four
  bases of the examples (nitrogen K = 8 and 32, D₃⁺ K = 178, H₃⁺ K = 100) to within 1e-9 hartree of the energies the
  tree records; see the README, "Checking an installation".
- **Row-only update of H and S in `OPT_CYCLE`** (`param0.row_update`, default `true`). While a function is optimized,
  each energy evaluation rebuilds only that function's row and column of H and S: O(K) matrix elements instead of
  O(K²). The other elements keep their values, which are those of a full build. The matrices equal a full build
  bit for bit, so the optimization results are unchanged.
  - The whole matrices are still built at the start of each `OPT_CYCLE`, at every evaluation under the symmetry-term
    truncation (`coeff_threshold` > 0), and with `compute_H_S_method = "symmetry terms"`.
  - At the end of each `OPT_CYCLE`, and in a `CHECK` of a run that made row-only updates, `full_rebuild_check`
    rebuilds H and S in full, compares them with the stored matrices, and prints the largest element difference. If
    they differ, it keeps the full build and solves again, and it prints a WARNING when the energy moves by more than
    1e-10·|E|.
  - `row_update = false` rebuilds the whole matrices at every evaluation.
- **A warning when a basis parameter nears `nlp_threshold`** (`param0.nlp_cap_warn_frac`, default 0.98).
  - When the largest magnitude of a parameter reaches that fraction of `nlp_threshold`, the status print and the end of
    each `OPT_CYCLE` cycle print `WARNING: max|param| X (function k) is Y% of nlp_threshold Z; enlargement candidates
    above nlp_threshold are refused`.
  - A basis enlargement refuses every candidate function above `nlp_threshold`. An optimization cycle does not apply
    that cap, so it can take a function past it (Y > 100%), and the warning shows when that happens. To let the basis
    keep growing, raise `nlp_threshold` well above the largest parameter, not just above it.
  - 0 turns the warning off, and so does `nlp_threshold = 0`. It changes no energy and no basis.

### Optimization and numerics
- A failed energy evaluation in `OPT_CYCLE` now gives the loss `Inf`, and a failed evaluation at the minimizer rejects
  the step. A failure is a matrix element that cannot be stored, an eigenproblem that is not solved, or an energy
  that is not finite. Before, the loss was the energy of the previous evaluation.
- A rejected optimization step now restores the saved basis exactly (the saved state was shared with the working copy).
- The random scale factor of the trial generator is uniform in [0.8, 1.2) (it was always 0.8).
- `BASIS_ENL` / `BASIS_REPL` with `ntrials` > 1: a trial that finds no lower energy ends the trials and keeps what the
  earlier trials found (before, it restored the basis of before the action, and the records no longer matched it);
  only a first trial that finds nothing fails the action.
- The trial generators no longer build a candidate from an empty template row or from a slot being filled (with a zero
  template the candidate was an all-zero function); the draw moves on to the next usable row.
- `NonlinParam.txt`, `H.txt` and `S.txt` are written after every action, so they match the basis after `OPT_CYCLE`.
- The analytic gradient falls back to the general eigensolver when the overlap matrix of a trial step is not positive
  definite, and handles real-only rows of complex models.
- The basis-enlargement parameter cap applies to the candidate function only; the zero-norm counter is per call.
- The basis-enlargement overlap test (`overlap_threshold`) looks only at the overlaps of the candidate function(s): a
  pair of existing functions above the threshold (an optimization does not apply it) refused every candidate, so the
  basis silently stopped growing. The number of energy-lowering candidates the threshold refuses is now reported.
- One-function bases no longer fail in the overlap and distance diagnostics.
- The history plot (`history_plot`) labels its curve "Energy": it plots the energy, but was labelled "Target energy"
  with the value of `TargetEnergy`.
- Complex Gaussians (`CGL0`, `N_C_Pvec` with `all_real = "F"`): the overlap factor det(C)^(-3/2) is taken on the branch
  continuous from real widths (the product of the pivots' roots). The principal root of the whole determinant, used
  before, has the opposite sign when the pivots' arguments add up past π, which large imaginary widths make possible;
  such a term's overlap, kinetic and potential elements then all had the wrong sign, and an optimization could follow
  the error to unphysical energies. Terms that do not cross are unchanged, bit for bit; no example basis has a crossing
  term, so no example's number changes.
- `RGL1` matrix elements no longer divide by τ₃ (NaN when τ₃ = 0 exactly); the result is algebraically identical otherwise.
- `overlap_Skl = false`: the unnormalized overlap is π^{3n/2} det^{-3/2} (the exponent was −1/2).
- `data_init` records its own success; reading parameters from `Param.txt` works again; two diagnostic messages
  referred to undefined names.

### Examples
- **D₃⁺ reproduces the deposited bases.** The example reads the CGL0 bases of 98 and 178 functions of
  [ECG_V2_Deposits] (A. Chancé, ECG V2 reproducibility deposits, Zenodo (2026), doi:10.5281/zenodo.24719019) as
  published, from `D3+_CGL0/record_1/`, and recomputes their energies with a CHECK, one folder per basis
  (`K98`, `K178`); nothing is optimized. The two energies agree with the record to within 2e-14 hartree; with 178
  functions, −1.317996800 hartree. The 70-function growth that 1.0.0 shipped is no longer an example.
- **N_Pvec_check** (new) reproduces the nitrogen bases of 8, 16 and 32 functions of [ECG_V2_Deposits] as published,
  from `N_Pvec_check/record_1/`, with a CHECK, one folder per basis (`K8`, `K16`, `K32`); nothing is optimized. The
  three energies agree with the record to within 1.4e-12 hartree.
- **N_Pvec** starts from the basis of 8 functions of [ECG_V2_Deposits] (`nitrogen_K8_basis.txt`, E = −54.061634
  hartree, in its `inout.txt`) and grows it one function at a time to 16, with an optimization cycle over all functions
  after each enlargement: E = −54.226767 hartree.
- **N_C_Pvec** draws the candidates for its 3 functions around the templates of `NonlinParam_db.txt`, the basis of 3
  functions of [ECG_V2_Deposits] (`nitrogen_K3_basis.txt`) as published.
- **He_RGL0** builds a basis of 25 functions (30 in 1.0.0): E = −2.902930899 hartree, 0.374 mHa above the reference.
- **HD⁺ and H₃⁺ grow their bases.** After the 10-function run, each notebook grows the basis in stages of five
  functions (five enlargements, one `OPT_CYCLE` over all functions, a CHECK), each stage in its own Julia process, with
  solver "I", the row-only update and `optim_time_limit = 1e9` s. Every stage is kept in `grow_K60/` (HD⁺) and
  `grow_K40/` (H₃⁺).
  - HD⁺: K = 60, E = −0.597662237 hartree, 0.236 mHa above the 1500-function energy −0.597897969 of Bubin and
    Adamowicz.
  - H₃⁺ (the N = 0 state): K = 40, E = −1.298212802 hartree, 25.225 mHa above the derived five-particle reference
    −1.323438.
  - H₃⁺ continued to K = 100 by `grow_K100/run.sh`: enlargements by ten functions with the overlap-conditioning floors
    (1e-4) and the state-weight floor (1e-12) on, optimization cycles until a cycle gains less than 1 mHa, then a deep
    stage at K = 100; E = −1.307633276 hartree, 15.805 mHa above the reference; the notebook prints the record of the
    run (`grow_K100/results.csv`) and checks the final basis.
  - Checks of each final basis: solvers "G" and "I" agree to 1e-15; a dense generalized eigensolve outside the engine
    gives the same energy, with residual max|(H − ES)c| below 4e-15; S is well conditioned (λ_min 6.9e-4 and 1.9e-3,
    condition number 2.7e4 and 1.0e4). For H₃⁺, relabelling the basis by each of the 12 permutations of the symmetry
    group leaves the energy unchanged to 2e-14, and no term crosses the branch of det(C)^(−3/2) at any stage.
- **H₃⁺ 10-function run: −1.222229 hartree.** With the row-only update, every BFGS search of its optimization cycle
  finishes within the `optim_time_limit` of the example (10 s per search, wall clock). With full rebuilds and no time
  limit, the cycle gives the same basis, bit for bit.

### Documentation
- Notebooks no longer state that functions of an external package are used (they are not).
- Notebook headers give version 1.1.0, December 7, 2026 (with the date each was first written).
- Helium reference: the `He_RGL0` and `He_CGL0` notebooks compare their energies with the nonrelativistic
  finite-nuclear-mass energy of ⁴He, −2.903304558 Hartree (Korobov and Yelkhovsky, Phys. Rev. Lett. 87, 193003
  (2001)). The [HeliumAtom] reference of the notebooks, the README and the paper now cites that paper.
  - Before, `He_RGL0` quoted no reference.
  - `He_CGL0` compared its energy with an experimental total energy, which includes relativistic and QED effects and
    lies below the nonrelativistic limit, so it is no bound for these energies.
  - [HeliumAtom] was a placeholder pointing to "the `He` notebook" and Wikipedia.
- Paper: a section "What is new in version 1.1.0" with a table pointing to the sections that describe each addition;
  Table 1 gives the energy of every example and its difference from the published value; Fig. 1 shows the nitrogen
  energy against the number of functions, 3 to 32, of the bases of the ECG V2 nitrogen chain, three of which
  `N_Pvec_check` reproduces; the gradient check of Appendix B quotes the values it measured.
