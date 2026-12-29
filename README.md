# RF phase probing

Can a short fragment of a filtered, noisy I/Q response distinguish a known
radio-frequency behavioral model from independently fitted alternatives?
This repository implements phase-only probe design, receiver-side verification
and a six-capture evaluation. The probe changes Fourier phases while keeping
the sampled spectral magnitude and bounding the time-domain peak.

The default receiver observes one of four 48-sample slots. It fits a five-tap
filter independently to the reference and to the mean of ten background models.
Its score is the log ratio of background to reference residual energy. A large
score favors the reference. The detector compares each score against 79
calibration models, counting ties against attribution.

## Quick start

Use a clean 64-bit little-endian CPython 3.12 environment. The numerical
reference used Python 3.12.1 and the five direct dependencies pinned below.
Run these commands from the repository root.

```sh
python -B audit.py
python -m pip install -r requirements.txt
python -B run.py check
```

The check uses only generated arrays and in-memory archives. It checks complex
gradients, phase and peak constraints, convolution, eleven scores, rank ties,
timing, decision radii, model serialization and rejection of an altered archive.
It finishes with `All synthetic checks passed.` No measurements or trained
weights are needed. Keep Python assertions enabled.

## Reproduce the evaluation

Review the data terms below before using `fetch`. This is the only command that
downloads data. Each command accepts `--work PATH` or reads `RF_PROBE_WORK`.
Keep the same working directory throughout. The default is `work/` beside
`run.py`. The CPU implementation uses two worker processes with one numerical
library thread each. Reserve several gigabytes of local space for the archives,
model banks and per-trial arrays.

```sh
python -B run.py fetch
python -B run.py prepare
python -B run.py validate
python -B run.py primary
python -B run.py ablation
python -B run.py receiver
python -B run.py analyze
```

Preparation and the three computational stages require fresh output paths.
Use a new working directory for another evaluation. Both extensions consume
the checked primary bank and can run in either order. To analyze only the
primary stage, run `python -B run.py summarize`. Both reporting commands rebuild
derived CSVs in `results/` and leave the score arrays untouched.

### Inputs and third-party terms

For offline execution, place the following three ZIP archives under `work/data/`
or the corresponding custom workspace and skip `fetch`. Keep each archive intact.

| Archive | Captures | Origin |
| --- | --- | --- |
| [OpenDPD.zip](https://codeload.github.com/lab-emi/OpenDPD/zip/52c21c2a139fe2c26b7ae456b3f83bdf3153d6fc) | D200, D160, A200, B200 | [OpenDPD](https://github.com/lab-emi/OpenDPD/tree/52c21c2a139fe2c26b7ae456b3f83bdf3153d6fc/datasets) |
| [fdnn.zip](https://codeload.github.com/abalatsoukas/fdnn/zip/7b880c27faa781d551025f31a3a61f42c8048b15) | FD10 | [fdnn](https://github.com/abalatsoukas/fdnn/tree/7b880c27faa781d551025f31a3a61f42c8048b15/data) |
| [CSI.zip](https://codeload.github.com/abalatsoukas/CSI-full-duplex/zip/3968fa82f60c4ba100be33a6658f0a9077b93a0a) | FD20 | [CSI-full-duplex](https://github.com/abalatsoukas/CSI-full-duplex/tree/3968fa82f60c4ba100be33a6658f0a9077b93a0a/Datasets) |

OpenDPD publishes an [Apache 2.0 repository license](https://github.com/lab-emi/OpenDPD/blob/52c21c2a139fe2c26b7ae456b3f83bdf3153d6fc/LICENSE).
The two full-duplex snapshots lack an explicit license file. Confirm permitted
use with each provider. No datasets, fitted weights, scores or upstream code
are distributed here.

[inputs.json](inputs.json) pins the three revisions, original ZIP SHA-256
values, digests for the 30 consumed members and hashes for 36 parsed arrays.
ZIP container bytes may vary. A different container digest is reported and
accepted only if the commit and every consumed member match. Preparation
records the actual archive identities in `data/manifest.json`. Validation
compares each split size and array digest against the lock.

For the power-amplifier captures keep the original CSV splits. The respective
folders are `DPA_200MHz`, `DPA_160MHz`, `APA_200MHz` and `APA_200MHz_b`.
For FD10 and FD20 pair transmit samples with analog residuals shifted forward
by seven and five samples, respectively. Split off 12,288 training pairs,
4,096 validation pairs and use the rest for testing. Fit with up to 12,000
training pairs and training-only normalization. Candidate probes use test
inputs, with 12 model-history samples and four filter-history samples.

### Protocol and outputs

Capture index `t` follows the table order above, starting at zero. Reference
index `i` also starts at zero.

- **Primary.** Each capture uses 189 consecutive seeds from `110000 + 1000t`
  for 10 background, 20 reference, 79 calibration and 80 independent test
  models. Channel and noise seeds are `750000 + 1000t + i`. Fine-tuning pairs
  the model seed with 90210. In each `primary/<capture>/trialNN.npz`, `scores`
  has shape `(102, 11, 239)`. The trailing axis contains 79 calibration,
  80 independent and 80 copy scores. Slots 0–3 are partial. Slot 4 denotes
  the entire burst. The default pair is `soft` and `ratio`. Keep both digest
  files per capture, including the one for timing-dependent outputs.
- **Ablation.** The first eight references per capture test alternative angle
  objectives, matched transformations, off-grid windows, fixed noise and
  changes in the independent model population. The alternate architecture
  uses 80 seeds from `900000 + 100t`. Lengths 32 and 96 use draw seeds
  `128000 + 1500t + 100i + N`. See `ablation/<capture>/addNN.npz`.
- **Receiver.** All 20 references test a balanced objective, 44-sample
  windows, timing errors of one or two samples in either direction and
  five- or eight-tap fits. Offset seeds are `1940000 + 1000t + i`. For the
  first eight references, alternate calibration uses 79 seeds from
  `2100000 + 100t`. A200 and B200 also exchange calibration pools.
  See `receiver/<capture>/robustNN.npz`.
- **Analysis.** The checks recompute AUC, rank decisions, spectral constraints
  and geometry. Expect 134,640 primary score rows and 41,280 receiver rows.
  `results/replicates.csv` includes each reference’s minimum slot AUC.
  `intervals.csv` uses seed 133777 for 999 crossed draws and 5,000 owner-only
  draws. `radii.csv`, `moments.csv`, `extras.csv`, `robust.csv` and
  `guard.csv` cover geometric, noise, ablation, timing and calibration
  diagnostics. `results/figures/` contains plot data. Compare numerical
  summaries with tolerance across math libraries. Timings vary by machine.

### Reading the code

| Module | Purpose |
| --- | --- |
| `datasets.py`, `rf.py` | Input integrity, split preparation, baseband features, convolution and subspaces |
| `mlp.py`, `probe.py` | Residual networks, alternative random features, phase gradients and constrained ascent |
| `primary.py`, `comparisons.py` | Paired observations, six signal scores and five waveform adaptations |
| `ablation.py`, `receiver.py` | Changes in objectives, model populations, filters and timing |
| `results.py`, `radii.py` | Independent numerical checks and summaries |
| `run.py`, `smoke.py`, `audit.py` | Command interface, synthetic tests and source inspection |

Design keys `base`, `alltap`, `allsoft`, `raw`, `tap` and `soft` map to Seed,
Global-1, Global, Raw, Local-1 and Local. The SAC, ModelDiff, REEF-CKA, Zest
and DoLoS comparisons adapt their respective features to one aligned waveform.

## Scope

The captures are measurements. The readout filters and noise are simulated.
A weakest-slot improvement need not improve every condition or the full burst.
Changes in model family or capture can increase false positives. The nominal
5% rank test requires exchangeability with the calibration population.
Combining populations by the maximum p-value can reduce power. The protocol
measures behavioral agreement under these assumptions. It cannot establish
legal ownership or identify a physical transmitter.

## Citation

Cite this software as *RF phase probing*, with the repository URL and exact
commit used. Credit the measurement providers separately.

## License

No software license has been granted for this repository. Third-party data
and dependencies retain their own terms. See [SECURITY.md](SECURITY.md) for
reporting guidance.

To check a clean checkout including all locally fetched refs, use
`python -B audit.py --history`. The source check requires the listed files,
excludes generated outputs and fails if additional files are present.
