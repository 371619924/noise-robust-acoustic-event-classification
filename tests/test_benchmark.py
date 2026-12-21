import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
import wave

import numpy as np
from threadpoolctl import threadpool_limits

from experiment import (
    CLASS_CENTERS,
    CLASSES,
    MODELS,
    SAMPLES,
    TEST_PER_CLASS,
    TIME,
    acoustic_features,
    feature_sets,
    mix_at_snr,
    noise_sweep,
)
from run import SEED


ROOT = Path(__file__).resolve().parents[1]


class FeatureTests(unittest.TestCase):
    def test_each_class_tone_peaks_in_its_frequency_band(self):
        clean = np.sin(2 * np.pi * CLASS_CENTERS[:, None] * TIME)
        features = feature_sets(clean)
        for name in ("log_band_energy", "relative_band_energy"):
            np.testing.assert_array_equal(features[name].argmax(axis=1), CLASSES)
        np.testing.assert_allclose(
            features["relative_band_energy"], feature_sets(clean * 0.25)["relative_band_energy"]
        )

    def test_silence_produces_zero_finite_features(self):
        for features in feature_sets(np.zeros((1, SAMPLES))).values():
            self.assertTrue(np.isfinite(features).all())
            self.assertEqual(np.count_nonzero(features), 0)

    def test_noise_scaling_matches_requested_snr_per_clip(self):
        random = np.random.default_rng(3)
        clean = random.normal(size=(3, SAMPLES))
        noise = random.normal(size=clean.shape)
        expected = np.array([-15, 0, 10])
        mixed = mix_at_snr(clean, noise, expected)
        observed = 10 * np.log10((clean**2).sum(axis=1) / ((mixed - clean)**2).sum(axis=1))
        np.testing.assert_allclose(observed, expected, atol=1e-12)


class ExperimentTests(unittest.TestCase):
    def test_original_reference_predictions_and_scores(self):
        with threadpool_limits(limits=1):
            metrics, predictions = acoustic_features(np.random.default_rng(SEED))
        self.assertEqual(metrics["cases"], 230)
        with (ROOT / "results" / "acoustic_features.csv").open(newline="") as handle:
            reference_rows = [{key: int(value) for key, value in row.items()} for row in csv.DictReader(handle)]
        self.assertEqual(predictions, reference_rows)
        self.assertAlmostEqual(metrics["base"], 0.20089044792228816, places=12)
        self.assertAlmostEqual(metrics["value"], 0.9822236408631642, places=12)

    def test_noise_sweep_pairs_clips_and_keeps_conditions_complete(self):
        with threadpool_limits(limits=1):
            result = noise_sweep((7, 8), (-10, 0))
        self.assertEqual(len(result.metrics), 2 * 2 * len(MODELS))
        self.assertEqual(len(result.predictions), 2 * 2 * TEST_PER_CLASS * len(CLASSES))
        for seed in (7, 8):
            by_level = [
                {r["clip"]: r["label"] for r in result.predictions if r["seed"] == seed and r["snr_db"] == level}
                for level in (-10, 0)
            ]
            self.assertEqual(*by_level)
            self.assertEqual(
                np.bincount(list(by_level[0].values())).tolist(), [TEST_PER_CLASS] * len(CLASSES)
            )
        for matrix in result.confusion.values():
            self.assertEqual(int(matrix.sum()), 2 * TEST_PER_CLASS * len(CLASSES))

    def test_cli_writes_one_seed_report_and_playable_examples(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "replay"
            result = subprocess.run(
                [sys.executable, "run.py", "--output", str(output), "--seeds", "7", "--snr-db", "-10", "0"],
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
            )
            reference = json.loads(result.stdout)
            self.assertEqual(reference, json.loads((output / "summary.json").read_text()))
            sweep = output / "noise_sweep"
            summary = json.loads((sweep / "summary.json").read_text())
            self.assertEqual(summary["configuration"]["confusion_snr_db"], -10)
            self.assertEqual(summary["configuration"]["audio_example_snr_db"], 0)
            self.assertTrue(all(row["macro_f1_sd"] is None for row in summary["aggregate"]))
            with (sweep / "predictions.csv").open(newline="") as handle:
                self.assertEqual(sum(1 for _ in csv.DictReader(handle)), 2 * TEST_PER_CLASS * len(CLASSES))
            for name in ("report.html", "noise_sweep.png", "confusion_matrices.png"):
                self.assertTrue((sweep / name).is_file())
            for label in CLASSES:
                path = sweep / "examples" / f"class_{label}.wav"
                with wave.open(str(path)) as audio:
                    self.assertEqual(audio.getparams()[:4], (1, 2, 16000, 2000))


if __name__ == "__main__":
    unittest.main()
