"""Write the benchmark's data files, plots, and offline report."""

import csv
from html import escape
import json
from math import gcd
from statistics import mean, stdev

import numpy as np

from experiment import CLASSES, CLASS_CENTERS, MODELS, SAMPLE_RATE


MODEL_NAMES = {
    "rms": "RMS amplitude",
    "log_band_energy": "Log band energy",
    "relative_band_energy": "Relative band energy",
}
MODEL_COLORS = {
    "rms": "#617182",
    "log_band_energy": "#13786d",
    "relative_band_energy": "#b14b2d",
}
PLAYBACK_SAMPLE_RATE = 16000


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def aggregate(metrics):
    groups = {}
    for row in metrics:
        groups.setdefault((row["snr_db"], row["model"]), []).append(row)
    return [
        {
            "snr_db": snr,
            "model": model,
            "runs": len(rows),
            "accuracy_mean": mean(row["accuracy"] for row in rows),
            "macro_f1_mean": mean(row["macro_f1"] for row in rows),
            "macro_f1_sd": stdev(row["macro_f1"] for row in rows) if len(rows) > 1 else None,
        }
        for (snr, model), rows in sorted(groups.items(), key=lambda item: (item[0][0], MODELS.index(item[0][1])))
    ]


def write_audio(directory, result):
    from scipy.io.wavfile import write
    from scipy.signal import resample_poly

    examples = directory / "examples"
    examples.mkdir()
    divisor = gcd(PLAYBACK_SAMPLE_RATE, SAMPLE_RATE)
    clips = [
        (label, clip, frequency, resample_poly(audio, PLAYBACK_SAMPLE_RATE // divisor, SAMPLE_RATE // divisor))
        for label, clip, frequency, audio in result.examples
    ]
    peak = max(float(np.max(np.abs(audio))) for _, _, _, audio in clips)
    manifest = []
    for label, clip, frequency, audio in clips:
        filename = f"class_{label}.wav"
        samples = np.round(audio / peak * 32767).astype(np.int16)
        write(examples / filename, PLAYBACK_SAMPLE_RATE, samples)
        manifest.append({
            "file": filename,
            "seed": result.example_seed,
            "snr_db": result.example_snr,
            "clip": clip,
            "label": label,
            "center_hz": int(CLASS_CENTERS[label]),
            "tone_hz": round(frequency, 3),
            "sample_rate_hz": PLAYBACK_SAMPLE_RATE,
        })
    write_csv(examples / "manifest.csv", manifest)
    return manifest


def write_figures(directory, result, aggregate_rows):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": "#243645",
        "text.color": "#243645",
    })
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    for model in MODELS:
        rows = [row for row in aggregate_rows if row["model"] == model]
        levels = np.array([row["snr_db"] for row in rows])
        means = np.array([row["macro_f1_mean"] for row in rows])
        relative = model == "relative_band_energy"
        ax.plot(
            levels, means, color=MODEL_COLORS[model], label=MODEL_NAMES[model],
            linewidth=2, linestyle="--" if relative else "-", marker="s" if relative else "o",
            markerfacecolor="none" if relative else MODEL_COLORS[model], markersize=7 if relative else 5,
        )
        if rows[0]["macro_f1_sd"] is not None:
            sd = np.array([row["macro_f1_sd"] for row in rows])
            ax.fill_between(
                levels, np.maximum(0, means - sd), np.minimum(1, means + sd),
                color=MODEL_COLORS[model], alpha=0.12,
            )
    ax.set(title="Held-out performance across noise levels", xlabel="Test SNR (dB)", ylabel="Macro-F1", ylim=(0, 1.03))
    ax.set_xticks(sorted({row["snr_db"] for row in aggregate_rows}))
    ax.grid(axis="y", color="#e3e9ed")
    ax.set_axisbelow(True)
    fig.legend(loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(directory / "noise_sweep.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(MODELS), figsize=(9, 3.85), layout="constrained")
    upper = max(int(matrix.max()) for matrix in result.confusion.values())
    for ax, model in zip(axes, MODELS):
        matrix = result.confusion[model]
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=upper)
        ax.set(title=MODEL_NAMES[model], xlabel="Predicted class", xticks=CLASSES, yticks=CLASSES)
        for i in CLASSES:
            for j in CLASSES:
                count = matrix[i, j]
                ax.text(j, i, count, ha="center", va="center", color="white" if count > upper * 0.55 else "#243645")
    axes[0].set_ylabel("True class")
    fig.suptitle(f"Pooled confusion matrices at {result.confusion_snr:g} dB")
    fig.savefig(directory / "confusion_matrices.png", dpi=160)
    plt.close(fig)


def write_report(directory, reference, summary, manifest):
    aggregate_rows = summary["aggregate"]
    config = summary["configuration"]
    levels = config["test_snr_db"]
    seeds = config["seeds"]
    plot_caption = (
        "Shading represents one standard deviation across seeds, bounded by the metric range."
        if len(seeds) > 1 else "Each point comes from one train-test split."
    )
    reference_f1 = f'{reference["base"]:.4f} &rarr; {reference["value"]:.4f}'
    table_rows = []
    for level in levels:
        cells = []
        for model in MODELS:
            row = next(item for item in aggregate_rows if item["snr_db"] == level and item["model"] == model)
            cell = f'{row["macro_f1_mean"]:.4f}'
            if row["macro_f1_sd"] is not None:
                cell += f' &plusmn; {row["macro_f1_sd"]:.4f}'
            cells.append(f"<td>{cell}</td>")
        table_rows.append(f"<tr><th scope='row'>{level:g}</th>{''.join(cells)}</tr>")
    table_body = "\n".join(table_rows)
    audio_entries = "\n".join(
        f'<li>Class {item["label"]} &middot; {item["tone_hz"]:.1f} Hz '
        f'<audio controls preload="none" src="examples/{escape(item["file"])}"></audio></li>'
        for item in manifest
    )
    number_conditions = len(levels)
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Acoustic Event Features Benchmark</title>
<style>
body {{ margin: 2.5rem auto; padding: 0 1.25rem; max-width: 850px;
  color: #243645; background: #fafaf8; font: 16px/1.6 system-ui, sans-serif; }}
h1, h2 {{ line-height: 1.2; }}
h1 {{ margin-bottom: .5rem; }}
h2 {{ margin-top: 2rem; font-size: 1.2rem; }}
small, figcaption {{ color: #536777; }}
table {{ width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }}
th, td {{ padding: .55rem; border-bottom: 1px solid #dae2e7; text-align: right; }}
th:first-child {{ text-align: left; }}
thead {{ background: #edf2f3; }}
figure {{ margin: 1rem 0; }}
img {{ width: 100%; height: auto; }}
audio {{ display: block; margin: .3rem 0 .7rem; max-width: 100%; }}
a {{ color: #116554; }}
</style>
</head>
<body>
<h1>Acoustic Event Features Benchmark</h1>
<p>Held-out classification of three synthetic tone categories under additive Gaussian noise.</p>
<p><strong>Reference run</strong> &middot; {reference_f1} macro-F1, RMS to log band energy, on {reference["cases"]} clips.</p>
<h2>Noise sweep</h2>
<p>{len(seeds)} independently seeded splits and {number_conditions} test SNR levels.
Each split uses {config["test_clips_per_seed"]} held-out clips per level.
Each table cell shows mean macro-F1 and sample standard deviation when more than one seed is available.</p>
<table>
<thead><tr><th scope="col">Test SNR (dB)</th><th scope="col">RMS amplitude</th>
<th scope="col">Log band energy</th><th scope="col">Relative band energy</th></tr></thead>
<tbody>{table_body}</tbody>
</table>
<figure><img src="noise_sweep.png" alt="Macro-F1 by test SNR for all three feature representations">
<figcaption>{plot_caption}</figcaption></figure>
<h2>Per-class errors</h2>
<figure><img src="confusion_matrices.png" alt="True-class by predicted-class count matrices for all three models">
<figcaption>Counts are pooled across seeds at {config["confusion_snr_db"]:g} dB.</figcaption></figure>
<h2>Listen to three held-out clips</h2>
<p>One clip per class from seed {config["audio_example_seed"]} at {config["audio_example_snr_db"]:g} dB.</p>
<ul>{audio_entries}</ul>
<h2>Data files</h2>
<p><a href="summary.json">Summary</a> &middot; <a href="metrics.csv">Per-seed metrics</a> &middot;
<a href="predictions.csv">Per-clip predictions</a> &middot; <a href="examples/manifest.csv">Audio manifest</a></p>
<p><small>Classes are defined by tone frequency. These data support comparisons on the synthetic generator.</small></p>
</body>
</html>
"""
    (directory / "report.html").write_text(html, encoding="utf-8")


def write_sweep(directory, result, reference, configuration, environment):
    directory.mkdir()
    aggregate_rows = aggregate(result.metrics)
    summary = {
        "configuration": configuration,
        "environment": environment,
        "aggregate": aggregate_rows,
        "confusion_matrices": {name: matrix.tolist() for name, matrix in result.confusion.items()},
    }
    write_json(directory / "summary.json", summary)
    write_csv(directory / "metrics.csv", result.metrics)
    write_csv(directory / "predictions.csv", result.predictions)
    manifest = write_audio(directory, result)
    write_figures(directory, result, aggregate_rows)
    write_report(directory, reference, summary, manifest)
