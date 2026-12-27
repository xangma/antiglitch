# Waveform comparison

The goal is to compare real and complex waveform estimators on known injected
glitches and measure how subtraction affects overlapping signals.

- Reuse `GlitchDataset` in `antiglitch/cvnn/catalogue.py` for grouped splits,
  `WaveformCNN` in `antiglitch/cvnn/es_cvnn_models.py` for matched networks
  and `_compare_waveforms` in `scripts/compare_models.py` for paired scoring.
- Keep the original four-second observations and experiment products local.
- Updated package exports, catalogue loaders, training scripts and smoke tests.
  The latter share synthetic fixtures with child processes. Use
  `python -m pytest -q` and `ruff check --select E9,F antiglitch bin scripts tests`.
  Replayed saved waveform predictions with the public package.
- Ran the README waveform comparison with and without independent training
  signals from `scripts/simulate_mergers.py`. Kept optimizer updates fixed.
  Checked input order and signal transfer with `load_injections` and
  `signal_response` in `scripts/eval_static.py`. Ran the comparison and CUDA
  loader tests and replayed saved models on CPU against the same events.
- Average single and double errors equally per event. For paired intervals,
  resample both training seeds and event groups with replacement using shared
  draws across methods. Use 20,000 draws and the 2.5th and 97.5th percentiles.
  Reserve calibration and final testing for frozen model choices.

## Matching signal preservation

Reuse `_compare_waveforms` and `signal_response` to compare archived estimates
at fixed mean gain or distortion. Replaying frozen weights keeps model selection
separate from the new injections. Vary the mass ranges in
`scripts/simulate_mergers.py` to check transfer beyond the training population.
The radial control in `WaveformCNN` retains magnitude gating and removes
biases while allowing unconstrained real filters. The replay and group holdout
tests in `tests/es/test_compare_models.py` check scale selection and identity.
Run the README replay on the original validation injections first. Keep the
resulting fractions fixed for new mergers and report the achieved response.
Checked the comparison, parity, transformer and loader suites with pytest,
Ruff E9/F and the simulator with lighter and heavier binary masses.

Ran the README comparison with mixed training for the radial control. Replayed
all three architectures on validation. For transfer, call `simulate` with seeds
20261229–20261231 for the original, lighter (12–20 and 8–12 solar masses) and
heavier (65–95 and 25–45) populations. Scale each spectrum by 0.5, 1 and 2.
Used `--match_reference` for all nine cases and checked explicit subtraction on
CPU for the first seed. Refit strengths within each paired bootstrap draw,
excluding all copies of the held-out group. Next, evaluate preservation across
signal strengths during training before considering a final model.

## Real glitches

Compare frozen models with archived and refitted estimators on validation.
Reused `fit_bank` and `torch_fglitch_from_sample` in `scripts/eval_static.py`
with `_compare_waveforms` in `scripts/compare_models.py` for shared inputs.
Ran pytest on the comparison and parity tests, Ruff E9/F and the README replay.
Use double precision for wavelet weights after checking CPU and GPU agreement.
Repeat with merger seed 20261229. For real triggers estimate the fraction a
as in distortion10 using reference `distortion` in place of `overlap_distortion`.
Score (1−a) P_input + a P_clean − a(1−a) P_fit using `power512` and `fit_power512`.
Resolve archive mismatches before expanding the sample. Reserve the final split.

## Joint estimation

Preserve mergers on loud triggers. Extended `WaveformCNN` and `_train_waveform`
with two heads and a paired penalty checked against `signal_response`.
Ran the README joint comparison on CUDA with seeds 123–127. Replayed fresh
validation mergers, checked scores and waveform examples on CPU and refit
matched strengths within bootstrap draws. Calibration and test remain reserved.
Reused `waveform_examples` in `_joint_loss` for noisy targets. Ran comparison
and parity pytest suites and Ruff E9/F. Submitted the same run with `--noise_pair`.
Verified exit, hashes, CPU replay, noise diagnostics and class/strength comparisons.

## Inspiral context

Protect mergers on loud triggers (initial power > 2). Reused `simulate` in
`scripts/simulate_mergers.py` and `antiglitch/utils.py` for disjoint windows.
Training noise motivated adaptive weighting in `scripts/eval_static.py`.
Ran the README joint comparison with noise pairs, with and without broad
training. Replayed frozen models in all three modes using the broad bank.
Checked `tests/es/test_compare_models.py`, parity, Ruff E9/F, hashes and CPU
replay. Repeat at norm 12 with seeds 20270101–20270108 alternating original
and heavy masses. Average draws per trigger before paired resampling.

## Single-detector phase evolution

Extend `WaveformCNN` in `antiglitch/cvnn/es_cvnn_models.py` to isolate phase
curvature with a magnitude control. Keep `_joint_loss` in `scripts/compare_models.py`
fixed. Reuse `fit_bank` in `scripts/eval_static.py` for a joint Bayesian baseline.
Checked linear phase, chirps, silence and gradients with joint and reconstruction
pytest cases in `tests/es/test_compare_models.py` and Ruff E9/F. Repeated broad
noise-pair training for both README feature choices and replayed the original.
Compared `_joint_mean` with a direct covariance solve and verified the CLI
with the comparison and parity suites. Ran both Bayesian fits on the same
validation crops using the broad training bank. Verified hashes, CPU replay,
background removal and the repeated mass comparisons above. For matched
power, solve the residual quadratic on the other loud groups for the smallest
fraction reaching mean joint Bayesian residual power, capped at one. Refit
within paired bootstrap draws. Next, investigate glitch shape errors on Koi
Fish before model selection. Reserve calibration and test.

## Measured glitch phase

Test whether complex weight tying helps at fixed updates and fewer real triggers.
Extended `WaveformCNN` in `antiglitch/cvnn/es_cvnn_models.py` and `_train_waveform`
in `scripts/compare_models.py`. Kept `waveform_examples` in `scripts/eval_static.py`
fixed for paired comparisons. Reused radial as the widely linear control.
Checked `tests/es/test_compare_models.py`, deterministic parity and Ruff E9/F.
Ran the README phase controls with broad training. Checked random draws
across training settings and checked the matched power formula in README.md
against independent numerical roots. Verified CUDA exits, hashes, paired CPU
replay and common versus per-bin rotations. Compared the repeated validation
draws above at matched removal. Keep calibration and test reserved.
