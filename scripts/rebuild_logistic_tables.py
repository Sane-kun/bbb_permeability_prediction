"""Rebuild the logistic training curves and paired validation summary from saved records."""
import argparse
import csv
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "results/training"
ITERATION = re.compile(r"At iterate\s+(\d+)\s+f=\s*(\S+)\s+\|proj g\|=\s*(\S+)")


def write_tsv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def rebuild(directory):
    with (TRAINING / "logistic_candidates.tsv").open() as handle:
        candidates = list(csv.DictReader(handle, delimiter="\t"))
    expected = {(r["split"], r["variant"], float(r["C"])): int(r["n_iter"]) + 1 for r in candidates}
    counts, curves = Counter(), []
    for line in (ROOT / "logs/logistic_train.log").read_text().splitlines():
        if line.startswith("FIT "):
            _, split, variant, c = line.split()
            key = split, variant, float(c[2:])
        match = ITERATION.match(line)
        if match:
            step, objective, gradient = match.groups()
            if int(step) != counts[key]:
                raise ValueError(f"Missing or duplicate iteration for {key}")
            counts[key] += 1
            curves.append((*key, step, float(objective.replace("D", "e")), float(gradient.replace("D", "e"))))
    if counts != expected:
        raise ValueError("Optimizer log and candidate table disagree")
    selected = {}
    for r in candidates:
        if r["selected"] == "True":
            pair = (r["split"], r["variant"])
            if pair in selected:
                raise ValueError(f"Duplicate selected candidate for {pair}")
            selected[pair] = r
    summary = []
    for split in sorted({r["split"] for r in candidates}):
        base, morgan = selected[split, "base"], selected[split, "morgan"]
        if base["n_validation"] != morgan["n_validation"]:
            raise ValueError(f"Validation counts differ in {split}")
        delta = float(morgan["val_auc"]) - float(base["val_auc"])
        summary.append((split, base["n_validation"], base["C"], morgan["C"], base["val_auc"], morgan["val_auc"], delta))
    directory.mkdir(parents=True, exist_ok=True)
    write_tsv(directory / "logistic_curves.tsv",
              ["split", "variant", "C", "iteration", "training_objective", "gradient_inf"], curves)
    write_tsv(directory / "logistic_summary.tsv",
              ["split", "n_validation", "base_C", "morgan_C", "base_val_auc", "morgan_val_auc", "delta_val_auc"], summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="destination directory for the two derived TSV files")
    rebuild(parser.parse_args().output_dir)
