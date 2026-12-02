"""Audit all RF validation estimates from independently reopened model artifacts."""
from itertools import product
import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier

from verify_logistic import PROPERTIES, ROOT, OUT, SPLITS, VARIANTS, SEED, digest, require

RULES = ["sqrt", "fraction30"]
LEAVES = [1, 5]
KEY = ["split", "variant", "rule", "leaf"]
TREES = 500


def as_auc(labels, scores):
    require(len(labels) == len(scores) and np.isfinite(scores).all(), "Invalid AUC input")
    npos = labels.sum()
    nneg = len(labels) - npos
    require(npos > 0 and nneg > 0, "Both validation classes required")
    ranks = rankdata(scores, method="average")
    return float((ranks[labels == 1].sum() - npos * (npos + 1) / 2) / npos / nneg)


def load_tsv(path):
    return pd.read_csv(path, sep="\t", keep_default_na=False, float_precision="round_trip")


def assert_score(actual, expected, label):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12, err_msg=label)


def choose(grid):
    ordered = grid.assign(sampling_priority=grid["rule"].map({"sqrt": 0, "fraction30": 1}))
    return ordered.sort_values(["val_auc", "sampling_priority", "leaf"],
                               ascending=[False, True, False]).iloc[0]


def check_summary(rows, split, candidates, rule=None):
    group = rows.loc[rows["split"] == split]
    subset = candidates.loc[candidates["split"] == split]
    if rule is not None:
        group = group.loc[group["rule"] == rule]
        subset = subset.loc[subset["rule"] == rule]
    require(len(group) == 1, f"{split} {rule}: summary row missing/duplicated")
    saved = group.iloc[0]
    best = {v: choose(subset.loc[subset["variant"] == v]) for v in VARIANTS}
    for v in VARIANTS:
        assert_score(saved[f"{v}_val_auc"], best[v]["val_auc"], v)
        require(int(saved[f"{v}_leaf"]) == int(best[v]["leaf"]), f"{split} {rule} {v}: leaf choice")
        require(saved[f"{v}_rule"] == best[v]["rule"] and
                saved[f"{v}_model_path"] == best[v]["model_path"] and
                saved["n_validation"] == best[v]["n_validation"], f"{split} {v}: winner metadata")
    delta = best["morgan"]["val_auc"] - best["base"]["val_auc"]
    assert_score(saved["delta_val_auc"], delta, f"{split} {rule}: delta")
    return dict(split=split, rule=rule or "selected", base_leaf=int(best["base"]["leaf"]),
                morgan_leaf=int(best["morgan"]["leaf"]), base_rule=best["base"]["rule"],
                morgan_rule=best["morgan"]["rule"], delta_val_auc=float(delta))


def verify():
    table = ROOT / "data/molecules_and_splits.tsv"
    cache = ROOT / "cache/fp.npz"
    config = ROOT / "config/random_forest.json"
    hashes = dict(table_sha256=digest(table), cache_sha256=digest(cache),
                  config_sha256=digest(config))
    data = load_tsv(table)
    require(data.source_id.is_unique and set(data.label) == {"BBB+", "BBB-"}, "Invalid frozen IDs/labels")
    with np.load(cache, allow_pickle=False) as cached:
        require(np.array_equal(data.source_id, cached["source_id"]), "Fingerprint source IDs differ")
        fp = cached["fp"]
    require(fp.shape == (len(data), 2048) and fp.dtype == np.uint8 and (fp <= 1).all(),
            "Invalid cached fingerprint representation")
    filenames = ["forest_candidates", "forest_validation", "forest_summary", "forest_sensitivity"]
    files = [OUT / f"{f}.tsv" for f in filenames]
    candidates, predictions, summary, sensitivity = [load_tsv(f) for f in files]
    expected_grid = set(product(SPLITS, VARIANTS, RULES, LEAVES))
    require(len(candidates) == 24 and len(summary) == 3 and len(sensitivity) == 6, "Grid or summary size")
    require(candidates.selected.dtype == np.bool_, "Expected boolean selection indicator")
    indexed = candidates.set_index(KEY)
    require(indexed.index.is_unique, "Duplicated candidate")
    grouped = predictions.groupby(KEY, sort=False)
    require(set(indexed.index) == set(grouped.groups) == expected_grid, "Unexpected candidate combinations")
    require(set(candidates.seed) == {SEED} and set(predictions.seed) == {SEED}, "Unexpected seed")
    artifact_dir = ROOT / "models/random_forest"
    expected_seeds = np.random.RandomState(SEED).randint(np.iinfo(np.int32).max, size=TREES)
    models = []
    for split in SPLITS:
        train, valid = data[split].eq("train"), data[split].eq("validation")
        train_ids = data.loc[train, "source_id"].to_numpy()
        val_data = data.loc[valid].reset_index(drop=True)
        require(set(train_ids).isdisjoint(val_data.source_id) and
                set(data.loc[train, "scaffold"]).isdisjoint(val_data.scaffold),
                f"{split}: train and validation overlap")
        y = val_data.label.map({"BBB+": 1, "BBB-": 0}).to_numpy()
        descriptors = val_data[PROPERTIES].to_numpy(dtype=np.float32)
        matrix = {"base": descriptors, "morgan": hstack((csr_matrix(descriptors),
                    csr_matrix(fp[valid.to_numpy()], dtype=np.float32)), format="csr")}
        for variant, rule, leaf in product(VARIANTS, RULES, LEAVES):
            key = (split, variant, rule, leaf)
            candidate = indexed.loc[key]
            dimensions = 6 if variant == "base" else 2054
            max_features = int(np.sqrt(dimensions)) if rule == "sqrt" else int(0.3 * dimensions)
            require((candidate.n_features, candidate.max_features_int, candidate.n_trees,
                    candidate.n_train, candidate.n_validation) ==
                    (dimensions, max_features, TREES, len(train_ids), len(y)), f"{key}: training metadata")
            require(0 <= candidate.train_auc <= 1, f"{key}: training score outside range")
            artifact = artifact_dir / f"{split}_{variant}_{rule}_leaf{leaf}.joblib"
            require((ROOT / candidate.model_path).resolve() == artifact.resolve(), f"{key}: artifact path")
            bundle = joblib.load(artifact)
            require(tuple(bundle[k] for k in KEY) == key and bundle["seed"] == SEED
                    and bundle["positive_label"] == "BBB+" and list(bundle["properties"]) == PROPERTIES and
                    np.array_equal(bundle["train_ids"], train_ids), f"{key}: model metadata or training IDs")
            require(all(bundle[k] == val for k, val in hashes.items()), f"{key}: input/config hash")
            model = bundle["model"]
            require(isinstance(model, RandomForestClassifier) and model.n_estimators == TREES
                    and len(model.estimators_) == TREES and np.array_equal(model.classes_, [0, 1])
                    and model.n_features_in_ == dimensions and model.min_samples_leaf == leaf
                    and model.random_state == SEED and model.bootstrap and model.class_weight is None
                    and model.criterion == "gini" and model.max_depth is None and model.max_samples is None
                    and model.n_jobs == 1
                    and model.max_features == ("sqrt" if rule == "sqrt" else 0.3),
                    f"{key}: forest parameters")
            require(all(tree.max_features_ == max_features and tree.min_samples_leaf == leaf and
                        tree.n_features_in_ == dimensions and tree.random_state == tree_seed and
                        tree.tree_.weighted_n_node_samples[0] == len(train_ids)
                        for tree, tree_seed in zip(model.estimators_, expected_seeds)),
                    f"{key}: tree settings, root weights or random state")
            pred = grouped.get_group(key)
            require(np.array_equal(val_data.source_id, pred.source_id)
                    and np.array_equal(val_data.scaffold, pred.scaffold) and np.array_equal(y, pred.y),
                    f"{key}: validation IDs, role, order or labels")
            saved = pred.prob.to_numpy()
            require(np.isfinite(saved).all() and (saved >= 0).all() and (saved <= 1).all(),
                    f"{key}: invalid saved probabilities")
            reloaded = model.predict_proba(matrix[variant])[:, 1]
            np.testing.assert_allclose(reloaded, saved, atol=1e-14, rtol=0, err_msg=str(key))
            stored_auc = as_auc(y, saved)
            reload_auc = as_auc(y, reloaded)
            assert_score([stored_auc, reload_auc], candidate.val_auc, str(key))
            models.append(dict(split=split, variant=variant, rule=rule, leaf=leaf,
                               effective_max_features=max_features, model_sha256=digest(artifact),
                               training_rows=len(train_ids), validation_rows=len(y), rank_auc=reload_auc,
                               max_probability_error=float(np.abs(reloaded - saved).max())))
    for (split, variant), group in candidates.groupby(["split", "variant"]):
        best = choose(group)
        require(np.array_equal(group.loc[group.selected].index, [best.name]),
                f"{split}, {variant}: selected candidate differs")
    summaries = [check_summary(summary, s, candidates) for s in SPLITS]
    sensitivities = [check_summary(sensitivity, s, candidates, r) for s, r in product(SPLITS, RULES)]
    return dict(hashes=hashes, table_hashes={p.name: digest(p) for p in files}, models=models,
                selected=summaries, rule_sensitivity=sensitivities, validation_rows=len(predictions),
                verified_forests=len(models), verified_trees=len(models)*TREES)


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
        report["seconds"] = round(time.perf_counter() - started, 3)
        (OUT / "forest_verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print({k: report[k] for k in ("status", "seconds", "verified_forests", "verified_trees",
                                      "validation_rows", "error") if k in report})
