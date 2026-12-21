"""Generate noisy tones, compare features, and evaluate held-out clips."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


SAMPLE_RATE = 2048
SAMPLES = 256
CLASS_CENTERS = np.array([170, 380, 655])
CLASSES = tuple(range(len(CLASS_CENTERS)))
BANDS = ((80, 270), (270, 510), (510, 840))
TIME = np.arange(SAMPLES) / SAMPLE_RATE
WINDOW = np.hanning(SAMPLES)
FREQUENCIES = np.fft.rfftfreq(SAMPLES, 1 / SAMPLE_RATE)
BAND_MASKS = tuple((FREQUENCIES >= low) & (FREQUENCIES < high) for low, high in BANDS)

TRAIN_SNR_DB = (-10, -5, 0, 5, 10)
TRAIN_PER_CLASS_PER_LEVEL = 40
TEST_PER_CLASS = 80
DEFAULT_SEEDS = (0, 1, 2, 3, 4)
DEFAULT_TEST_SNR_DB = (-15, -10, -5, 0, 5, 10)
MODELS = ("rms", "log_band_energy", "relative_band_energy")


def tones(rng, labels):
    """Draw a frequency and an amplitude for every label."""
    frequencies = CLASS_CENTERS[labels] + rng.normal(0, 25, len(labels))
    amplitudes = rng.uniform(0.38, 1.0, len(labels))
    waveforms = amplitudes[:, None] * np.sin(2 * np.pi * frequencies[:, None] * TIME)
    return waveforms, frequencies


def feature_sets(waveforms):
    """Return one RMS value and two three-band representations per clip."""
    rms = np.sqrt(np.mean(waveforms**2, axis=1))[:, None]
    power = np.abs(np.fft.rfft(waveforms * WINDOW, axis=1))**2
    energies = np.column_stack([power[:, mask].sum(axis=1) for mask in BAND_MASKS])
    total = energies.sum(axis=1, keepdims=True)
    relative = np.divide(energies, total, out=np.zeros_like(energies), where=total > 0)
    return {
        "rms": rms,
        "log_band_energy": np.log1p(energies),
        "relative_band_energy": relative,
    }


def acoustic_features(rng):
    """Reproduce the original single-seed, fixed-noise experiment."""
    def dataset(count):
        labels = rng.integers(0, len(CLASSES), count)
        clean, _ = tones(rng, labels)
        clean += rng.normal(0, 0.7, clean.shape)
        return feature_sets(clean), labels

    train, train_labels = dataset(520)
    test, test_labels = dataset(230)
    rms_prediction = LogisticRegression().fit(train["rms"], train_labels).predict(test["rms"])
    fft_prediction = (
        LogisticRegression().fit(train["log_band_energy"], train_labels).predict(test["log_band_energy"])
    )
    rows = [
        {"clip": i, "label": int(label), "rms_pred": int(rms), "fft_pred": int(fft)}
        for i, (label, rms, fft) in enumerate(zip(test_labels, rms_prediction, fft_prediction))
    ]
    return {
        "cases": len(rows),
        "base": f1_score(test_labels, rms_prediction, average="macro"),
        "value": f1_score(test_labels, fft_prediction, average="macro"),
    }, rows


def mix_at_snr(clean, noise, snr_db):
    """Scale each noise vector to the requested clip-level SNR in dB."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        ratios = np.power(10.0, -np.asarray(snr_db, dtype=float) / 20.0)
        clean_rms = np.sqrt(np.mean(clean**2, axis=1))
        noise_rms = np.sqrt(np.mean(noise**2, axis=1))
        if np.any(noise_rms == 0) or np.any(clean_rms == 0):
            raise ValueError("SNR requires positive signal and noise energy")
        scaled_noise = noise * ((clean_rms / noise_rms) * ratios)[:, None]
        mixed = clean + scaled_noise
    if not np.all(np.isfinite(mixed)) or np.any(~np.isfinite(ratios)) or np.any(ratios == 0):
        raise ValueError("SNR is outside the supported numerical range")
    return mixed


@dataclass
class SweepResult:
    metrics: list
    predictions: list
    confusion: dict
    confusion_snr: float
    example_seed: int
    example_snr: float
    examples: list


def noise_sweep(seeds, levels):
    """Train once per seed and compare the models across paired SNR conditions."""
    seeds = tuple(seeds)
    levels = tuple(sorted(levels))
    if not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise ValueError("Seeds must be distinct nonnegative integers")
    if not levels or len(set(levels)) != len(levels) or not all(isfinite(level) for level in levels):
        raise ValueError("SNR levels must be distinct finite numbers")
    confusion_snr = min(levels, key=lambda level: (abs(level - min(TRAIN_SNR_DB)), level))
    example_snr = min(levels, key=lambda level: (abs(level), level))
    result = SweepResult(
        metrics=[],
        predictions=[],
        confusion={name: np.zeros((len(CLASSES), len(CLASSES)), dtype=int) for name in MODELS},
        confusion_snr=confusion_snr,
        example_seed=seeds[0],
        example_snr=example_snr,
        examples=[],
    )
    for seed in seeds:
        train_sequence, test_sequence = np.random.SeedSequence(seed).spawn(2)
        train_rng = np.random.default_rng(train_sequence)
        test_rng = np.random.default_rng(test_sequence)

        train_y = np.repeat(CLASSES, len(TRAIN_SNR_DB) * TRAIN_PER_CLASS_PER_LEVEL)
        train_levels = np.tile(np.repeat(TRAIN_SNR_DB, TRAIN_PER_CLASS_PER_LEVEL), len(CLASSES))
        order = train_rng.permutation(len(train_y))
        train_y, train_levels = train_y[order], train_levels[order]
        train_clean, _ = tones(train_rng, train_y)
        train_noise = train_rng.standard_normal(train_clean.shape)
        train_features = feature_sets(mix_at_snr(train_clean, train_noise, train_levels))
        classifiers = {
            name: LogisticRegression().fit(train_features[name], train_y) for name in MODELS
        }

        test_y = test_rng.permutation(np.repeat(CLASSES, TEST_PER_CLASS))
        test_clean, frequencies = tones(test_rng, test_y)
        test_noise = test_rng.standard_normal(test_clean.shape)
        for level in levels:
            test_audio = mix_at_snr(test_clean, test_noise, level)
            features = feature_sets(test_audio)
            predictions = {name: classifiers[name].predict(features[name]) for name in MODELS}
            for name, predicted in predictions.items():
                result.metrics.append({
                    "seed": seed,
                    "snr_db": level,
                    "model": name,
                    "clips": len(test_y),
                    "accuracy": accuracy_score(test_y, predicted),
                    "macro_f1": f1_score(test_y, predicted, labels=CLASSES, average="macro", zero_division=0),
                })
                if level == result.confusion_snr:
                    result.confusion[name] += confusion_matrix(test_y, predicted, labels=CLASSES)

            for clip, label in enumerate(test_y):
                result.predictions.append({
                    "seed": seed,
                    "snr_db": level,
                    "clip": clip,
                    "label": int(label),
                    **{name: int(values[clip]) for name, values in predictions.items()},
                })

            if seed == result.example_seed and level == example_snr:
                for label in CLASSES:
                    clip = np.flatnonzero(test_y == label)[0]
                    result.examples.append(
                        (label, int(clip), float(frequencies[clip]), test_audio[clip].copy())
                    )
    return result
