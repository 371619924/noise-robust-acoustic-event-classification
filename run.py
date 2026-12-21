"""Run the fixed-noise reference and controlled-noise benchmark."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from experiment import (
    BANDS,
    CLASSES,
    CLASS_CENTERS,
    DEFAULT_SEEDS,
    DEFAULT_TEST_SNR_DB,
    SAMPLE_RATE,
    SAMPLES,
    TEST_PER_CLASS,
    TRAIN_PER_CLASS_PER_LEVEL,
    TRAIN_SNR_DB,
    acoustic_features,
    noise_sweep,
)
from reporting import write_csv, write_sweep


EXPERIMENT = "acoustic_features"
SEED = 20261319
DEPENDENCIES = ("numpy", "scipy", "scikit-learn", "threadpoolctl")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--snr-db", type=float, nargs="+", default=DEFAULT_TEST_SNR_DB)
    parser.add_argument("--reference-only", action="store_true")
    args = parser.parse_args(argv)

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    environment = {**{package: version(package) for package in DEPENDENCIES}, "threads": 1}

    with threadpool_limits(limits=1):
        reference, rows = acoustic_features(np.random.default_rng(SEED))
        try:
            result = None if args.reference_only else noise_sweep(args.seeds, args.snr_db)
        except ValueError as error:
            parser.error(str(error))

    original = {
        "environment": environment,
        "experiments": {EXPERIMENT: {"seed": SEED, **reference}},
    }
    serialized = json.dumps(original, indent=2, allow_nan=False) + "\n"

    with TemporaryDirectory(dir=output.parent, prefix=".acoustic-") as temporary:
        stage = Path(temporary)
        write_csv(stage / f"{EXPERIMENT}.csv", rows)
        (stage / "summary.json").write_text(serialized, encoding="utf-8")
        if result is not None:
            configuration = {
                "seeds": list(args.seeds),
                "training_snr_db": list(TRAIN_SNR_DB),
                "test_snr_db": sorted(args.snr_db),
                "training_clips_per_seed": len(CLASSES) * len(TRAIN_SNR_DB) * TRAIN_PER_CLASS_PER_LEVEL,
                "test_clips_per_seed": len(CLASSES) * TEST_PER_CLASS,
                "sample_rate_hz": SAMPLE_RATE,
                "samples_per_clip": SAMPLES,
                "class_centers_hz": CLASS_CENTERS.tolist(),
                "frequency_bands_hz": BANDS,
                "confusion_snr_db": result.confusion_snr,
                "audio_example_seed": result.example_seed,
                "audio_example_snr_db": result.example_snr,
            }
            write_sweep(
                stage / "noise_sweep", result, reference, configuration,
                {**environment, "matplotlib": version("matplotlib")},
            )
        for source in sorted(stage.rglob("*")):
            if source.is_file():
                target = output / source.relative_to(stage)
                target.parent.mkdir(parents=True, exist_ok=True)
                source.replace(target)

    print(serialized, end="")
    if result is not None:
        print(f"Noise sweep report saved to {output / 'noise_sweep' / 'report.html'}", file=sys.stderr)


if __name__ == "__main__":
    main()
