# antiglitch

Estimate and subtract a short detector glitch from a whitened strain window. The
parameter model fits amplitude, phase, central frequency, lognormal width and arrival time.
The catalogue fits are noisy reference estimates. A good parameter score alone
does not establish safe subtraction.

## Setup

From the repository root, create a CPU environment with Python 3.12 and uv.

```sh
uv venv --python 3.12
uv pip install --torch-backend cpu -e '.[cvnn,test]'
source .venv/bin/activate
python -m pytest -q tests/es/test_compare_models.py
```

The tests above use generated fixtures. For detector experiments, provide the four-second strain and PSD snippets in `data/`, named like
`H1-blip-0001.npz`, alongside `all_PE_v3.json` and the Gravity Spy mapping
`key2gspy.pkl`. Use trusted local catalogue files. Without GPS metadata the
loader warns and can only identify duplicate strain by content.
Run `python scripts/audit_catalogue.py --tiny` before training on a new catalogue.

The loader deduplicates strain and keeps shared source IDs and overlapping
four-second GPS windows together across detectors. A deterministic group order
gives approximately 70/10/10/10 percent for training, validation, uncertainty
calibration and final testing. Optimizer seeds leave the partitions fixed.
Changing the catalogue can move groups and invalidates old checkpoints.

## Phase comparison

The research default for `train_cvnn.py` is `phase_equivariant`. A common phase
rotation should rotate the reconstructed glitch by the same angle and leave
its amplitude, central frequency, width and arrival time unchanged. This
symmetry applies to the interior Fourier bins. An arrival-time shift introduces
a frequency-dependent phase ramp, which the model still needs to learn.

| Primary comparison | What the model does |
| --- | --- |
| `phase_equivariant` | Learns phase with complex convolutions, magnitude gates and a rotating phase head |
| `phase_hybrid` | Learns frequency, width and time, then fits complex amplitude by least squares using the measured inverse ASD |
| `phase_real` | Learns from real and imaginary channels with unconstrained real convolutions |

```sh
python scripts/train_cvnn.py --outdir reports/equivariant
python scripts/eval_static.py --ckpt reports/equivariant/checkpoint/sgd_best.pt --output reports/equivariant/validation.json
python scripts/compare_models.py --phase_comparison primary --seed 123 --outdir reports/primary123
```

Use `--model_name phase_hybrid` or `--model_name phase_real` to train a comparator
on its own. The comparison runner trains each model from scratch. The original
`--phase_comparison` flag, also written `--phase_comparison all`, adds four controls.

| Additional control | Input and constraint |
| --- | --- |
| `phase_magnitude` | Magnitude only, discarding common phase |
| `phase_time` | Real inverse FFT of the scaled spectrum |
| `phase_complex` | Complex convolutions with separate real and imaginary activations |
| `param_transformer` | Larger real attention reference with Fourier quadratures |

The six CNNs have similar real parameter counts. The comparison with
`phase_real` tests whether the imposed symmetry helps beyond providing both
quadratures. The hybrid tests the combined model and analytic fit.

Use separate output directories for different seeds. The primary comparison
selects checkpoints by validation parameter loss. Evaluate subtraction separately
against unchanged strain and the analytic fit. The reported delta is the median
paired energy ratio difference from `phase_real`. Negative favors the candidate.
The 95% bootstrap interval
resamples whole overlap groups within a seed and excludes optimizer variability.
For multiple seeds, average the paired differences per event before taking the
median. Resample both seeds and groups, keeping the same draws for each model.
Reserve `--split test` for a frozen choice. The legacy ES report key `test_eval`
denotes validation during fitting. Check its split and manifest before comparing
historical runs.

## Waveform recovery

```sh
python scripts/compare_models.py --waveform_seeds 123 124 125 126 127 --sgd_epochs 24 --train_batch_size 128 --device cuda --outdir runs/waveforms
```

The four CNNs predict the interior Fourier bins directly or correct the same
analytic fit. Each source contributes four off-centre background windows.
Train on single and double synthetic pulses in these measured backgrounds.
All networks see the same inputs, rotations and batch order within a seed.
Use the final epoch. In `waveforms.json`, single, double and curved report
squared waveform error divided by target energy. Curved adds a quadratic phase
absent from training. Background measures the energy removed by the estimator
relative to input energy. Real measures remaining energy on the original trigger.
Pass `--injections` as below for signal preservation on those triggers.

Generate independent merger injections locally with LALSuite.

```sh
uv pip install lalsuite
python -m scripts.simulate_mergers validation validation.npz
python -m scripts.simulate_mergers train training.npz
```

Add `--injections validation.npz` to the waveform command. Repeat in a new output
directory with `--train_injections training.npz` as well. Each background cycles
through noise, glitch, merger and overlap over four epochs, keeping updates fixed.
The target is the glitch alone. For zero targets, divide error by the paired
merger energy. Each merger has whitened time-domain norm 12. `overlap` measures
glitch error with a merger present. Check `overlap_gain` and `overlap_distortion`
on those mixtures separately from `gain` and `distortion` on real triggers.

### Joint glitch and merger estimation

Add `--joint_weight 1 --waveform_models complex radial real` to mixed training.
Repeat with weight zero to isolate the penalty. Use fresh directories for
each run and the same model flags for replay. Subtract only the glitch G.
Its time taper preserves ±11.7 ms and falls to zero by ±31.25 ms before
projection back onto positive frequencies. The merger head is auxiliary.

Compare x and x+s with a random training merger s whitened for the recipient
and scaled to norm 6–24 with independent phase. Cycle through ordinary and
amplified (2–12 times) synthetic glitches, backgrounds and real triggers.
Combine supervised glitch error, merger error (weight 0.2) and `joint_weight`
times ‖G(x+s)−G(x)‖²/‖s‖². On real triggers supervise the change in merger
prediction using s. Check `power512` too since zero subtraction preserves s.

Optionally add `--noise_pair` to train and replay. For a real trigger x and
off-centre background b from the same recording, train G((x+b)/√2) towards
(x−b)/√2. Divide mean squared bin error by input RMS floored at one. If the
two noise windows are exchangeable given the glitch, their difference has
zero conditional mean given the sum. Trigger selection and changing detector
noise can bias this [noisy target](https://proceedings.mlr.press/v80/lehtinen18a.html).

### Measured glitch phase

Compare waveform recovery and merger preservation in a single detector.
Use the validation injections above and generate a separate training bank
covering the original, lighter and heavier binary populations.

```sh
python -m scripts.simulate_mergers train broad-training.npz --broad
python scripts/compare_models.py --device cuda --outdir runs/natural-phase \
  --waveform_seeds 123 124 125 126 127 --sgd_epochs 24 --train_batch_size 128 \
  --train_injections broad-training.npz --injections validation.npz \
  --joint_weight 1 --noise_pair --natural_phase \
  --waveform_models real cartesian complex split radial mask blind
```

| Model | How it uses phase |
| --- | --- |
| `real` | Real filters mix both quadratures freely, with biases |
| `cartesian` | Same real filters without biases |
| `split` | Complex filters couple the quadratures, then apply SiLU to each separately |
| `complex` | Complex filters with a shared magnitude gate preserve common rotations |
| `radial` | Free paired real filters implement Wz + V conj(z) with the same magnitude gate |
| `mask` | Predict amplitudes from magnitudes, then attach the observed phase |
| `blind` | Predict complex spectra from magnitudes alone |

Keep merger phases random. Omit `--natural_phase` to rotate each real trigger
and its paired background together. Use `--trigger_fraction 0.125` to reduce
the number of real triggers at fixed updates. Each seed samples whole groups
by detector, class and initial power relative to two. Synthetic examples and
the merger bank stay fixed. Use a fresh output directory for each run.
To replay, replace `--train_injections broad-training.npz` with
`--replay_dir runs/natural-phase` and keep the other model and sampling flags.

To probe frozen models, pass the same unit phasors as `rotation` to both
paired calls. Draw eight common and eight independent per-bin rotations per
event (Torch seed 926). `WaveformCNN` undoes the rotation on both predictions
before tapering. Skip this probe for `blind`.

For a matched comparison, use triggers with initial central power P above two.
Let Q be power after full subtraction and F the power of the predicted glitch.
At fraction a, residual power is (1−a)P + aQ − a(1−a)F. For each seed choose
the smallest a in [0,1] removing 90% of mean P−1 on the other loud groups.
If unreachable, flag the miss and minimise residual power on those groups.
Apply a to both members of the held-out pair. Average injections per trigger
by mass range, then resample groups and seeds together across models. Refit
a in each of 20,000 resamples (NumPy seed 723), excluding every copy of the
held-out group. Repeat at 80% to check sensitivity to unreachable targets.

### Single-detector phase evolution

Train and replay the joint models except `mask` and `blind` with `--phase_evolution curvature` and
`--phase_evolution magnitude` in separate directories. Each adds two channels
to the original strain. For neighbours one or three bins away, multiply
their values after scaling each z by 1/√(1+|z|²). Multiply that product by
the conjugated central bin. The added phase relative to the centre is the
second difference, unchanged by a common rotation or arrival delay. The
magnitude control uses the same amplitudes and retains the central phase.

Add `--joint_bank training.npz` for local Bayesian controls. Use the training
archive from the same experiment. Both fits mix over 96 lognormal shapes
and 163 sample delays, uniform over grid points. The joint fit also mixes
over training mergers. Each component has independent prior probability
½ of being present. Whiten and normalise each atom for the event. Integrate
circular Gaussian amplitudes jointly with RMS time-domain norms 20 and 12
for glitch and merger and unit complex noise per interior bin. Subtract
only the posterior mean glitch. This finite bank approximates continuous
inference and assumes independent noise bins.

### Predicting the merger from earlier strain

Regenerate both injection archives above. Add `--broad` to the training
simulation to alternate the original, lighter and heavier populations.
Use that training archive for joint training. Replay frozen weights without
context, with `--context_bank training.npz`, and with that flag plus
`--shuffle_context` in separate directories. The last control shifts both
predictions together by one validation event. Match the flags for each replay.

For real triggers only, use 30–255 Hz from one second ending 15.625 ms
before the 125 ms crop. Each simulated inspiral and crop share one scale.
Average training-template continuations using complex Gaussian amplitude
marginalisation (RMS local norm 12), with equal prior odds for noise alone.
Weight each bin by inverse mean whitened power over nine adjacent bins,
flooring power at one for each observation. This approximate likelihood
also downweights strong signals. Clean as x − G(x − h) for each estimator G
with the same predicted merger h. Compare gain, distortion and power,
including `injected_power512` after removing the known injection from the
cleaned observation. Synthetic overlap scores still use local data alone.

### Comparing at the same signal preservation

Replay a training directory with its original seeds and a fresh output path.

```sh
python scripts/compare_models.py --waveform_seeds 123 124 125 126 127 --device cuda --replay_dir runs/waveforms --injections validation.npz --outdir runs/reference
```

For each model and seed, `matched` gives two ways to scale the predicted glitch
before subtraction. On synthetic overlaps, `gain90` targets 90% mean gain and
`distortion10` targets 10% mean relative distortion. The subtraction fraction
is 0.1 divided by mean lost gain or distortion, capped at one. Each event
uses the other validation groups, with equal weight per group. These targets
describe averages. Inspect achieved values and individual losses.

For new injections on the same events, repeat the replay in a fresh directory
with `--match_reference runs/reference/waveforms.json` to keep those fractions
fixed. The command verifies event order, identity and checkpoint hashes.

### Real glitch benchmark

Add `--real_benchmark` to the replay command above with both `all_PE_mle.json`
and `all_PE_v3.json` in the snippet directory. In `waveforms.json`, `power512`
measures [Antiglitch §V](https://arxiv.org/abs/2309.06594) residual power in
the central 512 whitened samples. Compare the fraction above two by class,
the distribution around one, background removal and paired merger distortion.
Use `sources` for detector, class and number. Restrict archive comparisons to
the same non-null rows. Null means input or replayed residual power disagreed
with the catalogue. The MLE template is normalized. The v3 waveform uses
posterior mean parameters. Neither archive can score a new injection.

`refined` optimizes the lognormal fit continuously from the grid maximum.
`wavelet` selects one sine-Gaussian. `wavelet_bayes` averages over the same grid
with equal prior odds for noise alone and a single wavelet. Its complex
coefficient prior gives RMS whitened time-domain norm 20. Full BayesWave
allows a variable number of wavelets and requires a separate comparison.

## Subtraction and signal preservation

The native spectrum has 513 bins at 8 Hz spacing. A shared training RMS per bin
preserves the angle of both quadratures. The phase label stays in radians. Undo
the RMS scale and apply each event's inverse ASD once to the analytic template.
Score the interior bins. DC and Nyquist have no continuous phase.

`scripts/eval_static.py` works without a checkpoint and compares unchanged strain
with a grid search over shape and delay. Both the grid search and the hybrid
project the whitened data onto a unit-amplitude template. An energy ratio of 1
means unchanged energy. A smaller ratio can also mean lost astrophysical signal.

To check preservation, pass `--injections signals.npz` containing `event_ids` in
the selected split's order and complex `strain_fd` of shape `(N, 513)`. Supply
unwhitened signal templates in the same units and centred orthonormal FFT
convention as `antiglitch.utils.to_fd`. The evaluator subtracts with and without
the injection. Ideal paired signal gain is 1 and fractional distortion is 0.
Use realistic injections and independent clean windows before deployment.

For uncertainty-enabled transformer checkpoints, `scripts/calibrate_uncertainty.py`
fits scales on calibration and reports coverage on test. It accesses the final
split.
