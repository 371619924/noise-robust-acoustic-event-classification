# Noise-Robust Acoustic Event Features

A reproducible benchmark for classifying short noisy tones using three feature representations and logistic regression. The generator produces all audio locally. The results include the original fixed-noise experiment and a controlled signal-to-noise ratio (SNR) sweep.

## Quick start

Use Python 3.12 and run the commands from the extracted project directory.

**Windows CMD**

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe run.py --output replay
```

**Linux or macOS**

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run.py --output replay
```

Open [the included results report](results/noise_sweep/report.html) or `replay/noise_sweep/report.html` from the new run. Keep the report alongside its plots and audio files so the relative links open locally.

## Experiment design

Each clip contains 256 samples at 2,048 Hz, giving a 125 ms window. Classes 0, 1, and 2 use tone centers of 170, 380, and 655 Hz. Each clip receives a Gaussian frequency offset with standard deviation 25 Hz, a uniform amplitude between 0.38 and 1.0, and additive Gaussian noise.

### Fixed-noise reference

The original seed draws 520 training clips followed by 230 separate held-out clips. Additive noise has standard deviation 0.7 for every clip. The RMS and log-band-energy branches use the same clips and logistic regression defaults. The reference macro-F1 values are **0.2009** for RMS and **0.9822** for log band energy.

### Controlled noise sweep

- The default run uses five seeds. Each seed spawns independent training and test random streams.
- Each training set has 600 clips, with 40 per class at each of −10, −5, 0, 5, and 10 dB. Each test set has 240 clips, with 80 per class.
- The same held-out clean tones and noise draws are reused across the six test levels from −15 to 10 dB. The noise amplitude is scaled per clip to meet the target SNR. All three models receive the same noisy clips at each level.
- Each model is fit once per seed. Macro-F1 gives the three classes equal weight. The reported uncertainty is the sample standard deviation across seeds.

| Representation | Features per clip | Calculation |
| --- | ---: | --- |
| RMS amplitude | 1 | Square root of the mean squared waveform |
| Log band energy | 3 | Hann-windowed FFT power summed over 80–270, 270–510, and 510–840 Hz, then transformed with `log1p` |
| Relative band energy | 3 | Each of the three power sums divided by their total |

The FFT bands include their lower edges and exclude their upper edges. Relative band energy preserves the distribution of energy across bands when the entire waveform is scaled by a common gain.

## Default benchmark results

Mean macro-F1 across five seeds.

| Test SNR (dB) | RMS amplitude | Log band energy | Relative band energy |
| ---: | ---: | ---: | ---: |
| −15 | 0.1667 | 0.5021 | 0.5005 |
| −10 | 0.1682 | 0.7578 | 0.7563 |
| −5 | 0.2782 | 0.9900 | 0.9925 |
| 0 | 0.2466 | 1.0000 | 1.0000 |
| 5 | 0.1667 | 1.0000 | 1.0000 |
| 10 | 0.1667 | 1.0000 | 1.0000 |

Both band-energy representations perform similarly. The −15 dB condition is below the training range and shows a substantial drop. The reported results apply to frequency-defined synthetic tones at these settings. Performance on recorded environmental sounds remains unmeasured.

## Outputs

| File under the output directory | Contents |
| --- | --- |
| `summary.json` and `acoustic_features.csv` | Original fixed-noise metrics and 230 held-out observations, with their existing schema |
| `noise_sweep/report.html` | Offline report with the metric table, plots, and playable waveforms |
| `noise_sweep/summary.json` | Experiment settings, mean and standard deviation by test level, and pooled confusion matrices |
| `noise_sweep/metrics.csv` | Accuracy and macro-F1 for every seed, level, and feature representation |
| `noise_sweep/predictions.csv` | True labels and all three predictions for each held-out clip and test level |
| `noise_sweep/noise_sweep.png` | Mean macro-F1 across SNR levels |
| `noise_sweep/confusion_matrices.png` | True-by-predicted counts at the test level closest to −10 dB |
| `noise_sweep/examples/` | Three mono PCM WAVs at the test level closest to 0 dB, plus a manifest |

The included `results/` directory contains a full default run. The three listening examples are resampled to 16 kHz for playback and share one gain before conversion to 16-bit PCM. All features and scores use the original 2,048 Hz clips.

## Other runs

Use the Python executable from the virtual environment in these examples.

```sh
python run.py --output replay-reference --reference-only
python run.py --output replay-custom --seeds 7 8 --snr-db -12 -6 0 6
python -m unittest discover -s tests -v
```

The tests cover band selection, gain invariance, silent inputs, exact SNR scaling, the original predictions, paired holdouts, and the report and WAV outputs from the CLI.

## Source map

- `experiment.py` defines the signal generator, features, training, and evaluation.
- `reporting.py` writes the metrics, predictions, audio examples, plots, and HTML report.
- `run.py` exposes the command line and writes the output directory.

