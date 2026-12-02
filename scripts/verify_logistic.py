"""Reload the selected logistic models and verify their validation predictions."""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/training"
PROPERTIES = ["MW", "cLogP", "TPSA", "HBD", "HBA", "rotatable"]
GRID = [0.01, 0.1, 1.0, 10.0]
SPLITS = ["split_1", "split_2", "split_3"]
VARIANTS = ["base", "morgan"]
SEED = 11


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_table(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def selected(value):
    require(value.lower() in {"true", "false", "1", "0"}, f"Invalid selected value {value!r}")
    return value.lower() in {"true", "1"}


def auc(y, p):
    """Mann–Whitney AUC with average ranks for tied scores."""
    n1 = int(y.sum())
    n0 = len(y) - n1
    require(n1 > 0 and n0 > 0, "AUC requires both classes")
    return float((sum(rankdata(p, method="average")[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0))


def verify():
    frozen = ROOT / "data/molecules_and_splits.tsv"
    cached = ROOT / "cache/fp.npz"
    candidates_path = OUT / "logistic_candidates.tsv"
    validation_path = OUT / "logistic_validation.tsv"
    data = read_table(frozen)
    candidates = read_table(candidates_path)
    validation = read_table(validation_path)
    props = np.array([[float(row[k]) for k in PROPERTIES] for row in data])
    ids = np.array([int(row["source_id"]) for row in data])
    labels = np.array([{"BBB+": 1, "BBB-": 0}[row["label"]] for row in data])
    scaffolds = np.array([row["scaffold"] for row in data])
    with np.load(cached, allow_pickle=False) as cache:
        require(np.array_equal(ids, cache["source_id"]), "Fingerprint source IDs differ")
        fp = cache["fp"]
    require(fp.shape == (len(data), 2048) and fp.dtype == np.uint8 and (fp <= 1).all(),
            "Incorrect fingerprint shape, dtype or values")
    require(len(np.unique(ids)) == len(ids) and np.isfinite(props).all(), "Invalid frozen rows")
    groups = {(s, v) for s in SPLITS for v in VARIANTS}
    for rows in (candidates, validation):
        require({(r["split"], r["variant"]) for r in rows} == groups, "Unexpected run groups")
        require({int(r["seed"]) for r in rows} == {SEED}, "Unexpected seed")
    report = {"input_sha256": digest(frozen), "fingerprints_sha256": digest(cached),
              "candidates_sha256": digest(candidates_path), "validation_sha256": digest(validation_path),
              "candidate_rows": len(candidates), "validation_rows": len(validation),
              "positive_label": "BBB+", "properties": PROPERTIES, "models": []}

    for split in SPLITS:
        train = np.array([r[split] == "train" for r in data])
        val = np.array([r[split] == "validation" for r in data])
        train_props = props[train]
        train_mean, train_var = train_props.mean(axis=0), train_props.var(axis=0, ddof=0)
        train_std = np.sqrt(train_var)
        require(np.all(train_std > 0), "Unexpected constant training descriptor")
        require(set(scaffolds[val]).isdisjoint(scaffolds[train]), "Train/validation scaffold overlap")
        for variant in VARIANTS:
            run = f"{split}_{variant}"
            grid = [r for r in candidates if (r["split"], r["variant"]) == (split, variant)]
            require(sorted(float(r["C"]) for r in grid) == GRID, f"{run}: Incorrect C grid")
            for r in grid:
                require(all(0 <= float(r[k]) <= 1 for k in ("train_auc", "val_auc")),
                        f"{run}: Invalid candidate score")
                require(int(r["n_iter"]) > 0 and math.isfinite(float(r["gradient_inf"]))
                        and float(r["gradient_inf"]) >= 0, f"{run}: Invalid convergence diagnostic")
            best = max(grid, key=lambda r: (float(r["val_auc"]), -float(r["C"])))
            require([r for r in grid if selected(r["selected"])] == [best],
                    f"{run}: Selected row differs from best validation score/tie rule")

            path = ROOT / "models/logistic_regression" / f"{run}.joblib"
            bundle = joblib.load(path)
            require(list(bundle["properties"]) == PROPERTIES and bundle["split"] == split
                    and bundle["variant"] == variant and int(bundle["seed"]) == SEED,
                    f"{run}: Artifact metadata differ")
            scaler, estimator = bundle["scaler"], bundle["model"]
            require(isinstance(scaler, StandardScaler) and scaler.with_mean and scaler.with_std
                    and int(scaler.n_features_in_) == 6 and np.all(scaler.n_samples_seen_ == train.sum()),
                    f"{run}: Incorrect scaler configuration/sample count")
            for expected, seen in ((train_mean, scaler.mean_), (train_var, scaler.var_),
                                   (train_std, scaler.scale_)):
                np.testing.assert_allclose(expected, seen, atol=1e-12, rtol=1e-12, err_msg=run)
            dimensions = 6 if variant == "base" else 2054
            require(isinstance(estimator, LogisticRegression) and estimator.solver == "lbfgs"
                    and estimator.penalty == "l2" and estimator.fit_intercept and estimator.class_weight is None
                    and np.array_equal(estimator.classes_, [0, 1]) and estimator.n_features_in_ == dimensions
                    and estimator.coef_.shape == (1, dimensions)
                    and estimator.intercept_.shape == (1,) and estimator.C == float(best["C"]),
                    f"{run}: Incorrect estimator or coefficient metadata")
            require(int(estimator.n_iter_[0]) == int(best["n_iter"]), f"{run}: Iteration count differs")

            rows = [r for r in validation if (r["split"], r["variant"]) == (split, variant)]
            require(np.array_equal(ids[val], [int(r["source_id"]) for r in rows])
                    and np.array_equal(labels[val], [int(r["y"]) for r in rows])
                    and np.array_equal(scaffolds[val], [r["scaffold"] for r in rows]),
                    f"{run}: Validation IDs, roles, scaffolds, order or labels differ")
            saved = np.array([float(r["prob"]) for r in rows])
            require(np.isfinite(saved).all() and ((saved >= 0) & (saved <= 1)).all(),
                    f"{run}: Invalid validation probabilities")
            if hasattr(scaler, "feature_names_in_"):
                require(list(scaler.feature_names_in_) == PROPERTIES, f"{run}: Scaler column names differ")
                scaler_input = pd.DataFrame(props[val], columns=PROPERTIES)
            else:
                scaler_input = props[val]
            z = scaler.transform(scaler_input)
            independent_z = (props[val] - train_mean) / train_std
            np.testing.assert_allclose(z, independent_z, atol=1e-12, rtol=1e-12, err_msg=run)
            matrix = z if variant == "base" else np.column_stack([z, fp[val]])
            predicted = estimator.predict_proba(csr_matrix(matrix))[:, 1]
            manual_logit = independent_z @ estimator.coef_[0, :6] + estimator.intercept_[0]
            if variant == "morgan":
                manual_logit += fp[val] @ estimator.coef_[0, 6:]
            manual = expit(manual_logit)
            np.testing.assert_allclose(predicted, saved, atol=1e-12, rtol=1e-12, err_msg=run)
            np.testing.assert_allclose(manual, saved, atol=1e-12, rtol=1e-12, err_msg=run)
            stored_auc, reload_auc = auc(labels[val], saved), auc(labels[val], predicted)
            np.testing.assert_allclose([stored_auc, reload_auc], float(best["val_auc"]),
                                       atol=1e-12, rtol=0, err_msg=run)
            report["models"].append(dict(split=split, variant=variant, seed=SEED, C=estimator.C,
                sha256=digest(path), n_features=dimensions, train_rows=int(train.sum()),
                validation_rows=int(val.sum()), validation_positive=int(labels[val].sum()),
                candidate_iterations=[int(r["n_iter"]) for r in sorted(grid, key=lambda r: float(r["C"]))],
                reloaded_auc=reload_auc, saved_predictions_auc=stored_auc,
                reload_max_abs_error=float(np.max(np.abs(predicted - saved))),
                manual_max_abs_error=float(np.max(np.abs(manual - saved)))))
    return report


if __name__ == "__main__":
    started = time.perf_counter()
    report = {"python": sys.executable}
    try:
        report.update(verify())
        report["status"] = "PASS"
    except Exception as exc:
        report.update(status="FAIL", error=repr(exc))
        raise
    finally:
        report["elapsed_seconds"] = round(time.perf_counter() - started, 4)
        output = json.dumps(report, indent=2, ensure_ascii=False)
        (OUT / "logistic_verification.json").write_text(output + "\n", encoding="utf-8")
        print(output)
