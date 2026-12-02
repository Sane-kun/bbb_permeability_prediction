"""Fit and select paired random forests on the prespecified development roles."""
import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.sparse import hstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from train_logistic import digest, load_inputs

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/random_forest.json"
OUT = ROOT / "results/training"
MODELS = ROOT / "models/random_forest"


def paired_summary(candidates, rules):
    rows = []
    for split, group in candidates.groupby("split", sort=False):
        for rule in rules:
            subset = group if rule == "overall" else group[group.rule == rule]
            b, m = [winner(subset[subset.variant == v]) for v in ("base", "morgan")]
            rows.append(dict(split=split, rule=rule, n_validation=b.n_validation,
                base_rule=b.rule, base_leaf=b.leaf, morgan_rule=m.rule, morgan_leaf=m.leaf,
                base_val_auc=b.val_auc, morgan_val_auc=m.val_auc, delta_val_auc=m.val_auc-b.val_auc,
                base_model_path=b.model_path, morgan_model_path=m.model_path))
    return pd.DataFrame(rows)


def winner(rows):
    return rows.sort_values(["val_auc", "rule", "leaf"], ascending=[False, False, False]).iloc[0]


def score_trajectory(model, inputs, targets, checkpoints):
    """Average the first k trees in order; the final forest always has the configured size."""
    accum = [np.zeros(len(y), dtype=np.float64) for y in targets]
    records = []
    for k, tree in enumerate(model.estimators_, 1):
        for total, features in zip(accum, inputs):
            total += tree.predict_proba(features, check_input=False)[:, 1]
        if k in checkpoints:
            p, pv = [s / k for s in accum]
            records.append(dict(n_trees=k, train_auc=roc_auc_score(targets[0], p),
                                val_auc=roc_auc_score(targets[1], pv),
                                train_log_loss=log_loss(targets[0], p),
                                val_log_loss=log_loss(targets[1], pv)))
    saved = model.predict_proba(inputs[1])[:, 1]
    np.testing.assert_array_equal(saved, accum[1] / len(model.estimators_))
    return saved, records


def write_table(rows, path):
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)


def run(stage):
    start = time.perf_counter()
    cfg = json.loads(CONFIG.read_text())
    data, bits, audit = load_inputs(cfg)
    props = cfg["properties"]
    small = stage == "smoke"
    splits = [cfg["short_test"]["split"]] if small else cfg["splits"]
    leaves = [cfg["short_test"]["leaf"]] if small else cfg["min_samples_leaf"]
    ntrees = cfg["short_test"]["n_estimators"] if small else cfg["n_estimators"]
    checkpoints = [ntrees] if small else cfg["curve_trees"]
    candidates, curves, predictions = [], [], []
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT) as staging, threadpool_limits(limits=1):
        tmp = Path(staging)
        for split in splits:
            train, valid = [np.flatnonzero(data[split].eq(role)) for role in ("train", "validation")]
            tr, va = data.iloc[train], data.iloc[valid]
            raw = [np.ascontiguousarray(frame[props].to_numpy(), dtype=np.float32) for frame in (tr, va)]
            y, yv = [frame.label.eq(cfg["positive_label"]).to_numpy(dtype=np.int8) for frame in (tr, va)]
            for variant in cfg["variants"]:
                inputs = raw
                if variant == "morgan":
                    inputs = [hstack([x, bits[idx]], format="csr", dtype=np.float32)
                              for x, idx in zip(raw, (train, valid))]
                x, xv = inputs
                fit_x = x.tocsc() if variant == "morgan" else x
                for rule, max_features in cfg["max_features"].items():
                    for leaf in leaves:
                        tags = dict(split=split, variant=variant, rule=rule, leaf=leaf, seed=cfg["seed"])
                        model = RandomForestClassifier(n_estimators=ntrees, criterion=cfg["criterion"],
                            max_features=max_features, min_samples_leaf=leaf, max_depth=cfg["max_depth"],
                            bootstrap=cfg["bootstrap"], class_weight=cfg["class_weight"],
                            random_state=cfg["seed"], n_jobs=cfg["fit_jobs"])
                        print("Fitting", tags, flush=True)
                        before = time.perf_counter()
                        model.fit(fit_x, y)
                        fit_seconds = time.perf_counter() - before
                        model.n_jobs = cfg["predict_jobs"]
                        n_features = x.shape[1]
                        k_features = math.isqrt(n_features) if rule == "sqrt" else max(1, int(0.3*n_features))
                        if (model.classes_.tolist() != [0, 1] or len(model.estimators_) != ntrees
                                or any(t.max_features_ != k_features for t in model.estimators_)):
                            raise ValueError(f"Unexpected forest configuration: {tags}")
                        pv, trajectory = score_trajectory(model, inputs, [y, yv], checkpoints)
                        if pv.shape != yv.shape or not np.isfinite(pv).all() or np.any((pv<0) | (pv>1)):
                            raise ValueError("Invalid validation predictions")
                        model_name = f"{split}_{variant}_{rule}_leaf{leaf}.joblib"
                        path = (MODELS/model_name).relative_to(ROOT).as_posix() if not small else ""
                        stats = dict(**tags, n_features=n_features, max_features_int=k_features,
                            n_train=len(y), n_validation=len(yv), **trajectory[-1],
                            fit_seconds=fit_seconds, model_path=path)
                        candidates.append(stats)
                        curves.extend(dict(**tags, **point) for point in trajectory)
                        print(f"Completed {model_name} fit_seconds={fit_seconds:.3f} val_auc={stats['val_auc']:.8f}", flush=True)
                        if not small:
                            joblib.dump(dict(**tags, model=model, properties=props, train_ids=tr.source_id.to_numpy(),
                                positive_label=cfg["positive_label"], table_sha256=audit["formal_input_sha256"],
                                cache_sha256=audit["cache_sha256"], config_sha256=digest(CONFIG)), tmp/model_name, compress=1)
                            predictions.append(pd.DataFrame(dict(**tags, source_id=va.source_id,
                                scaffold=va.scaffold, y=yv, prob=pv)))
        candidates = pd.DataFrame(candidates)
        if small:
            write_table(candidates, tmp/"forest_smoke.tsv")
        else:
            summary = paired_summary(candidates, ["overall"])
            selected = set(summary.base_model_path) | set(summary.morgan_model_path)
            candidates["selected"] = candidates.model_path.isin(selected)
            write_table(summary.drop(columns="rule"), tmp/"forest_summary.tsv")
            write_table(paired_summary(candidates, cfg["max_features"]), tmp/"forest_sensitivity.tsv")
            write_table(candidates, tmp/"forest_candidates.tsv")
            write_table(curves, tmp/"forest_curves.tsv")
            write_table(pd.concat(predictions, ignore_index=True), tmp/"forest_validation.tsv")
        meta = dict(stage=stage, fits=len(candidates), trees=int(candidates.n_trees.sum()),
                    seconds=time.perf_counter()-start, python=platform.python_version(), executable=sys.executable,
                    sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
                    joblib=joblib.__version__, fit_jobs=cfg["fit_jobs"], predict_jobs=cfg["predict_jobs"],
                    config_sha256=digest(CONFIG), script_sha256=digest(Path(__file__)))
        (tmp/f"forest_{stage}.json").write_text(json.dumps(meta, indent=2)+"\n")
        for artifact in tmp.iterdir():
            artifact.replace((MODELS if artifact.suffix == ".joblib" else OUT)/artifact.name)
    print("Completed stage", json.dumps(meta), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["smoke", "train"])
    run(cli.parse_args().stage)
