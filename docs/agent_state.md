# Waveform comparison

Compare glitch reconstruction and merger preservation on a single detector.
Use the measured glitch phase recipe in README.md for the current experiment.
Keep the catalogue, injections, checkpoints and reports local. Calibration
and test remain reserved until the model and evaluation protocol are frozen.

## Reproduction

- Use `GlitchDataset` in `antiglitch/cvnn/catalogue.py` for grouped splits.
  Check the manifest and event order on replay. Regenerate injections with
  `scripts/simulate_mergers.py` when the catalogue changes.
- Use `WaveformCNN` in `antiglitch/cvnn/es_cvnn_models.py` and
  `_compare_waveforms` in `scripts/compare_models.py` for matched training and
  scoring. Keep the paired loss, noise pairs, broad training bank, optimiser
  steps and seeds 123–127 fixed across the measured-phase controls.
- Keep `waveform_examples` in `scripts/eval_static.py` fixed. Compare ordinary
  and amplified pulses, held-out chirps, quiet backgrounds and real triggers.
  Validate injection identity and paired response with `load_injections` and
  `signal_response`. Subtract only the glitch head.
- Use `simulate` with seeds 20261229–20261231 for the original, lighter
  (12–20 and 8–12 solar masses) and heavier (65–95 and 25–45) populations.
  Scale each spectrum by 0.5, 1 and 2. For repeated draws at norm 12 use
  seeds 20270101–20270108, alternating original and heavy masses.
- Average draws within each trigger before paired resampling. Weight single
  and double synthetic cases equally. Resample seeds and groups together
  across models using the README procedure and percentile intervals.
  Refit each subtraction fraction without any copies of its held-out group.

## Earlier comparisons

- Use `--match_reference` for preservation on synthetic overlaps. For real
  triggers, use `power512` and `fit_power512` for the residual quadratic.
  The earlier Bayesian comparison matched the joint bank's mean residual
  on other loud triggers with subtraction capped at one.
- `fit_bank` in `scripts/eval_static.py` covers conventional fits. Check input
  and residual power before using catalogue estimates. Resolve mismatches
  before expanding the archive comparison. Keep wavelet weights in double
  precision. The joint Bayesian mean was checked against a covariance solve.
- The inspiral study used disjoint windows and the broad bank with no
  context, matched context and shuffled context. The phase evolution study
  compared curvature, magnitude features and the original inputs. Both
  feature controls retain the complex central bin.

## Snapshot checks

Preserve predictions while simplifying training and replay. Shared the
activation logic between `WaveformCNN` and `PhaseBenchmarkCNN` and kept phase
rotations outside the learned spectral model. Consolidated energy calculations
and separated option and checkpoint checks from scoring in the comparison
script. Added legacy replay and invalid option tests in
`tests/es/test_compare_models.py` and the training command in README.md.

Checked archived hashes and replayed the README comparison for seed 123 on
CPU against the saved GPU scores. CPU predictions, phase probes and short
training runs matched the pre-refactor versions exactly. Ran the CPU suite
with `python -m pytest -q` in two batches and `ruff check --select E9,F` on
the package, commands and tests. CUDA and optional historical fixtures were
skipped. Next examine Koi Fish residuals and freeze the evaluation protocol
before model selection.
