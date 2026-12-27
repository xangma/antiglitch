# Waveform comparison

The goal is to compare real and complex waveform estimators on known injected
glitches and measure how subtraction affects overlapping signals.

- Reuse `GlitchDataset` in `antiglitch/cvnn/catalogue.py` for grouped splits,
  `WaveformCNN` in `antiglitch/cvnn/es_cvnn_models.py` for matched networks
  and `_compare_waveforms` in `scripts/compare_models.py` for paired scoring.
- The source distribution includes the package, scripts, tests, package
  metadata and documentation. The README describes local inputs and commands.
  Keep experiment products and the original four-second observations local.
- Updated package exports, catalogue loaders, training scripts and smoke tests.
  The latter share synthetic fixtures with child processes. Use
  `python -m pytest -q` and `ruff check --select E9,F antiglitch bin scripts tests`.
  Replayed saved waveform predictions with the public package.
- Follow the README waveform command with paired validation injections.
  Reserve calibration and test for frozen choices. The next experiment should
  address signal preservation.
