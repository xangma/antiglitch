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
  Check broader signal families before using the reserved calibration and test
  partitions.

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
