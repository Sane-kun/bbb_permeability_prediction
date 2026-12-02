"""Fit paired L2 logistic regressions using only the train and validation roles."""
import argparse
import hashlib
import json
import platform
import sys
import time
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.sparse import csr_matrix, hstack
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/logistic_regression.json"
OUT = ROOT / "results/training"
MODELS = ROOT / "models/logistic_regression"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_inputs(cfg):
    audit = json.loads((ROOT / "results/data_audit/audit.json").read_text())
    table = ROOT / "data/molecules_and_splits.tsv"
    cache = ROOT / "cache/fp.npz"
    if digest(table) != audit["formal_input_sha256"] or digest(cache) != audit["cache_sha256"]:
        raise ValueError("Frozen table or fingerprint digest mismatch")
    data = pd.read_csv(table, sep="\t", usecols=[
        "source_id", "scaffold", "label", *cfg["properties"], *cfg["splits"]
    ], keep_default_na=False, float_precision="round_trip")
    with np.load(cache, allow_pickle=False) as saved:
        if not np.array_equal(saved["source_id"], data.source_id):
            raise ValueError("Fingerprint IDs differ from the frozen row order")
        bits = csr_matrix(saved["fp"])
    if set(data.label) != {"BBB+", "BBB-"} or not data.source_id.is_unique:
        raise ValueError("Invalid labels or duplicate IDs")
    return data, bits, audit


def fit_candidate(x, y, xval, yval, cfg, c):
    model = LogisticRegression(C=c, penalty=cfg["penalty"], solver=cfg["solver"],
                               tol=cfg["tol"], max_iter=cfg["max_iter"], verbose=2,
                               class_weight=cfg["class_weight"], random_state=cfg["seed"],
                               fit_intercept=cfg["fit_intercept"])
    start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(x, y)
    fit_seconds = time.perf_counter() - start
    p = model.predict_proba(x)[:, 1]
    pv = model.predict_proba(xval)[:, 1]
    if model.classes_.tolist() != [0, 1] or pv.shape != yval.shape:
        raise ValueError("Misaligned probabilities or positive class")
    if not np.isfinite(pv).all() or np.any((pv < 0) | (pv > 1)):
        raise ValueError("Invalid validation probabilities")
    w = model.coef_[0]
    residual = p - y
    grad = (np.asarray(x.T @ residual).ravel() + w / c) / len(y)
    gradient_inf = max(np.abs(grad).max(), abs(residual.mean()))
    n_iter = int(model.n_iter_[0])
    if n_iter >= cfg["max_iter"] or not np.isfinite(gradient_inf):
        raise RuntimeError("Invalid termination")
    stats = dict(C=c, train_auc=roc_auc_score(y, p), val_auc=roc_auc_score(yval, pv),
                 train_log_loss=log_loss(y, p), val_log_loss=log_loss(yval, pv),
                 objective=log_loss(y, p) + (w @ w) / (2 * c * len(y)),
                 gradient_inf=gradient_inf, n_iter=n_iter, fit_seconds=fit_seconds,
                 n_train=len(y), n_validation=len(yval), n_features=x.shape[1])
    return model, pv, stats


def run(stage):
    start = time.perf_counter()
    cfg = json.loads(CONFIG.read_text())
    data, bits, audit = load_inputs(cfg)
    props = cfg["properties"]
    short = stage == "smoke"
    splits = [cfg["short_test"]["split"]] if short else cfg["splits"]
    c_values = [cfg["short_test"]["C"]] if short else sorted(cfg["C"])
    rows, probabilities, models = [], [], {}
    with threadpool_limits(limits=cfg["cpu_threads"]):
        for split in splits:
            train = np.flatnonzero(data[split].eq("train"))
            valid = np.flatnonzero(data[split].eq("validation"))
            train_data, val_data = data.iloc[train], data.iloc[valid]
            scaler = StandardScaler().fit(train_data[props])
            z_train = csr_matrix(scaler.transform(train_data[props]))
            z_val = csr_matrix(scaler.transform(val_data[props]))
            y = train_data.label.eq(cfg["positive_label"]).to_numpy(dtype=int)
            yval = val_data.label.eq(cfg["positive_label"]).to_numpy(dtype=int)
            for variant in cfg["variants"]:
                x, xval = z_train, z_val
                if variant == "morgan":
                    x = hstack([x, bits[train]], format="csr")
                    xval = hstack([xval, bits[valid]], format="csr")
                group = []
                for c in c_values:
                    print(f"FIT {split} {variant} C={c}", flush=True)
                    model, pv, stats = fit_candidate(x, y, xval, yval, cfg, c)
                    row = dict(split=split, variant=variant, seed=cfg["seed"], **stats)
                    group.append((row, model, pv))
                best, best_model, best_p = max(group, key=lambda item: (item[0]["val_auc"], -item[0]["C"]))
                for row, _, _ in group:
                    row["selected"] = row is best
                    rows.append(row)
                if not short:
                    bundle = dict(model=best_model, scaler=scaler, properties=props, split=split,
                                  variant=variant, seed=cfg["seed"], positive_label=cfg["positive_label"],
                                  config_sha256=digest(CONFIG), cache_sha256=audit["cache_sha256"],
                                  table_sha256=audit["formal_input_sha256"])
                    models[f"{split}_{variant}.joblib"] = bundle
                    probabilities.append(pd.DataFrame(dict(split=split, variant=variant, seed=cfg["seed"],
                        source_id=val_data.source_id, scaffold=val_data.scaffold, y=yval, prob=best_p)))
    meta = dict(stage=stage, seconds=time.perf_counter()-start, python=platform.python_version(),
                executable=sys.executable, sklearn=sklearn.__version__, scipy=scipy.__version__,
                numpy=np.__version__, pandas=pd.__version__, joblib=joblib.__version__,
                config_sha256=digest(CONFIG), script_sha256=digest(Path(__file__)), fits=len(rows))
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT) as temp:
        dest = Path(temp)
        name = "logistic_smoke" if short else "logistic_candidates"
        pd.DataFrame(rows).to_csv(dest / (name + ".tsv"), sep="\t", index=False)
        (dest / ("logistic_" + stage + ".json")).write_text(json.dumps(meta, indent=2)+"\n")
        for name, bundle in models.items():
            joblib.dump(bundle, dest/name, compress=3)
        if probabilities:
            pd.concat(probabilities, ignore_index=True).to_csv(dest/"logistic_validation.tsv", sep="\t", index=False)
        for file in dest.iterdir():
            file.replace((MODELS if file.suffix == ".joblib" else OUT) / file.name)
    print("COMPLETED", json.dumps(meta), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["smoke", "train"])
    run(parser.parse_args().stage)
