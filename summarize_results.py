"""Aggregate a complete set of five textures and three independent training runs."""

import argparse
import csv
import json
import statistics
from pathlib import Path

TEXTURES = ("carpet", "grid", "leather", "tile", "wood")
SCORES = ("pixel", "gradient", "features", "combined")


def summarize(folder):
    observations = {}
    for seed in range(3):
        for category in TEXTURES:
            single = folder / f"{category}_seed{seed}.json"
            combined = folder / f"seed{seed}.json"
            path = combined if combined.is_file() else single
            record = json.loads(path.read_text(encoding="utf-8"))["categories"][category]
            for region, entry in record["regions"].items():
                for score in SCORES:
                    result = entry["scores"][score]["multi"]
                    for metric in ("image_auroc", "pixel_auroc"):
                        observations[seed, category, int(region), score, metric] = result[metric]
    rows = []
    for region in sorted({k[2] for k in observations}):
        for score in SCORES:
            for metric in ("image_auroc", "pixel_auroc"):
                seed_means = [
                    statistics.mean(observations[seed, cat, region, score, metric] for cat in TEXTURES)
                    for seed in range(3)
                ]
                rows.append(
                    dict(
                        region=region,
                        score=score,
                        metric=metric,
                        seed0=seed_means[0],
                        seed1=seed_means[1],
                        seed2=seed_means[2],
                        mean=statistics.mean(seed_means),
                        sample_sd=statistics.stdev(seed_means),
                    )
                )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/scoring"))
    parser.add_argument("--output", type=Path, default=Path("results/summary.csv"))
    args = parser.parse_args()
    rows = summarize(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
