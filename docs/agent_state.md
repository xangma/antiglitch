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
