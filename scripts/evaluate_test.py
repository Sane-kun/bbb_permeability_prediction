"""Paired held-out comparisons with a shared, scaffold-cluster percentile bootstrap."""
import hashlib
from itertools import combinations
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/evaluation"
PREDICTIONS = ROOT / "results/predictions"
MODELS = ("LR", "RF", "D-MPNN")
VARIANTS = ("base", "morgan")
SPLITS = ("split_1", "split_2", "split_3")
RULES = ("sqrt", "fraction30")


def seeds(split, model):
    return (11, 22, 33) if (split, model) == ("split_1", "D-MPNN") else (11,)


def read_table(path):
    return pd.read_csv(path, sep="\t", float_precision="round_trip", keep_default_na=False)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def aligned_pairs(table, expected, keys, tests):
    """Validate all run groups against the frozen test IDs and put them in frozen order."""
    groups = table.groupby(keys + ["variant"], sort=False)
    require(set(groups.groups) == {k + (v,) for k in expected for v in VARIANTS},
            "Missing or extra prediction groups")
    pairs = {}
    for key in expected:
        test = tests[key[0]]
        probs = []
        for version in VARIANTS:
            group = groups.get_group(key + (version,)).set_index("source_id")
            require(group.index.is_unique and len(group) == len(test)
                    and set(group.index) == set(test.source_id), f"Invalid test IDs: {key}/{version}")
            group = group.loc[test.source_id]
            np.testing.assert_array_equal(group.y, test.y, err_msg=str(key))
            np.testing.assert_array_equal(group.scaffold, test.scaffold, err_msg=str(key))
            p = group.prob.to_numpy(dtype=float)
            require(np.isfinite(p).all() and np.all((p >= 0) & (p <= 1)), f"Invalid probabilities: {key}")
            probs.append(p)
        pairs[key] = tuple(probs)
    return pairs


def metrics(test, probs, threshold):
    labels = test.y.to_numpy()
    base, morgan = probs
    cb, cm = (base >= threshold) == labels, (morgan >= threshold) == labels
    corrected, spoiled = ~cb & cm, cb & ~cm
    n, n_b, n_m = len(labels), int(cb.sum()), int(cm.sum())
    w2r, r2w = int(corrected.sum()), int(spoiled.sum())
    require(n_m - n_b == w2r - r2w, "Net transitions do not equal difference in correct counts")
    auc_b, auc_m = (float(roc_auc_score(labels, p)) for p in probs)
    row = dict(n_test=n, n_scaffolds=test.scaffold.nunique(), base_auc=auc_b, morgan_auc=auc_m,
               delta_auc=auc_m - auc_b, base_correct=n_b, morgan_correct=n_m,
               base_accuracy=n_b/n, morgan_accuracy=n_m/n, wrong_to_right=w2r, right_to_wrong=r2w,
               net_correct=w2r-r2w, net_per_100=100*(w2r-r2w)/n)
    class_rows = []
    for y, label in ((1, "BBB+"), (0, "BBB-")):
        mask = labels == y
        fixed, lost, count = int(corrected[mask].sum()), int(spoiled[mask].sum()), int(mask.sum())
        class_rows.append(dict(label=label, n_class=count, wrong_to_right=fixed, right_to_wrong=lost,
                               net_correct=fixed-lost, net_per_100_in_class=100*(fixed-lost)/count))
    return row, class_rows


def weighted_auc(bins, y, weight):
    """Weighted U statistic. Bins group exactly tied scores in ascending order."""
    neg = np.bincount(bins, weights=weight * (1-y))
    pos = np.bincount(bins, weights=weight * y)
    concordant = pos @ (np.cumsum(neg) - 0.5*neg)
    return float(concordant / (pos.sum() * neg.sum()))


def bootstrap(test, pairs, cfg, points):
    split = cfg["primary_split"]
    y = test.y.to_numpy()
    # np.unique sorts scaffold strings as required by the prespecified RNG protocol.
    scaffolds, group = np.unique(test.scaffold.to_numpy(dtype=str), return_inverse=True)
    bins = {(model, seed): tuple(np.unique(p, return_inverse=True)[1] for p in probs)
            for (s, model, seed), probs in pairs.items() if s == split}
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    n_draws = cfg["bootstrap_replicates"]
    rejected = 0
    records = []
    draw_hash = hashlib.sha256()
    while len(records) < n_draws:
        sampled = rng.integers(0, len(scaffolds), size=len(scaffolds))
        weights = np.bincount(sampled, minlength=len(scaffolds))[group]
        if not (weights[y == 0].sum() and weights[y == 1].sum()):
            rejected += 1
            continue
        draw_hash.update(sampled.astype("<i8").tobytes())
        record = dict(replicate=len(records)+1, n_test_drawn=int(weights.sum()),
                      n_distinct_scaffolds=len(np.unique(sampled)))
        for model in MODELS:
            differences = []
            for seed in seeds(split, model):
                base_bins, morgan_bins = bins[model, seed]
                delta = weighted_auc(morgan_bins, y, weights) - weighted_auc(base_bins, y, weights)
                record[f"{model}_seed{seed}"] = delta
                differences.append(delta)
                if not records:
                    # Explicit duplication independently checks multiplicities and score ties.
                    p0, p1 = pairs[split, model, seed]
                    ii = np.repeat(np.arange(len(y)), weights)
                    direct = roc_auc_score(y[ii], p1[ii]) - roc_auc_score(y[ii], p0[ii])
                    np.testing.assert_allclose(delta, direct, rtol=0, atol=1e-13)
            record[model] = float(np.mean(differences))
        for a, b in combinations(MODELS, 2):
            record[f"{a}_minus_{b}"] = record[a] - record[b]
        records.append(record)
    draws = pd.DataFrame(records)
    interval_rows = []
    for a, b in [(m, "") for m in MODELS] + list(combinations(MODELS, 2)):
        col = f"{a}_minus_{b}" if b else a
        lo, hi = np.quantile(draws[col], [0.025, 0.975], method="linear")
        estimate = points[a] - points[b] if b else points[a]
        interval_rows.append(dict(split=split, kind="gain_difference" if b else "model_gain",
                                  model=a, comparator=b, estimate=estimate, ci_low=lo, ci_high=hi))
    meta = dict(split=split, seed=cfg["bootstrap_seed"], valid=n_draws, single_class_rejected=rejected,
                total_draws=n_draws+rejected, unique_scaffolds=len(scaffolds), n_test=len(y),
                sampling=cfg["bootstrap"], seed_aggregation=cfg["seed_aggregation"],
                accepted_scaffold_draws_sha256_le_int64=draw_hash.hexdigest(),
                check="First accepted draw cross-checked by explicitly replicating molecules.")
    return draws, pd.DataFrame(interval_rows), meta


def evaluate():
    started = time.perf_counter()
    cfg_path = ROOT / "config/test_evaluation.json"
    cfg = json.loads(cfg_path.read_text())
    frozen = ROOT / "data/molecules_and_splits.tsv"
    require(sha(frozen) == cfg["source_table_sha256"], "Frozen test table hash differs")
    require(cfg["primary_split"] == "split_1" and cfg["positive_label"] == "BBB+" and
            cfg["threshold"] == 0.5, "Unexpected test protocol")
    data = read_table(frozen)
    data["y"] = data.label.map({"BBB+": 1, "BBB-": 0})
    require(data.y.notna().all() and data.source_id.is_unique, "Invalid frozen IDs or labels")
    tests = {s: data.loc[data[s].eq("test")] for s in SPLITS}
    primary_path = PREDICTIONS / "test_primary.tsv"
    primary = read_table(primary_path)
    expected = [(s, m, k) for s in SPLITS for m in MODELS for k in seeds(s, m)]
    pairs = aligned_pairs(primary, expected, ["split", "model", "seed"], tests)
    run_rows, flip_rows = [], []
    for (s, m, k), pair in pairs.items():
        vals, classes = metrics(tests[s], pair, cfg["threshold"])
        run_rows.append(dict(split=s, model=m, seed=k, **vals))
        flip_rows.extend(dict(split=s, model=m, seed=k, **v) for v in classes)
    by_seed = pd.DataFrame(run_rows)
    keys = ["split", "model"]
    used = by_seed.groupby(keys, sort=False)
    summary = used[by_seed.columns.difference(keys+["seed"], sort=False)].mean().reset_index()
    summary["n_seeds"] = used.size().to_numpy()
    summary[["n_test", "n_scaffolds"]] = summary[["n_test", "n_scaffolds"]].astype(int)
    by_class = pd.DataFrame(flip_rows)
    vals = ["n_class", "wrong_to_right", "right_to_wrong", "net_correct", "net_per_100_in_class"]
    class_means = by_class.groupby(keys+["label"], sort=False)[vals].mean().reset_index()
    class_means["n_class"] = class_means["n_class"].astype(int)
    class_means["seed"] = pd.NA
    class_flips = pd.concat([by_class.assign(aggregation="per_seed"),
                             class_means.assign(aggregation="seed_mean")], ignore_index=True)
    class_flips["seed"] = class_flips["seed"].astype("Int64")

    supplemental_path = PREDICTIONS / "test_rf_sensitivity.tsv"
    rf = read_table(supplemental_path)
    require(set(rf.model) == {"RF"} and set(rf.seed) == {11}, "Invalid sensitivity model or seed")
    supplemental = aligned_pairs(rf, [(s,r) for s in SPLITS for r in RULES], ["split","rule"], tests)
    dev_path = ROOT / "results/training/forest_sensitivity.tsv"
    winners_path = ROOT / "results/training/forest_summary.tsv"
    dev, winners = read_table(dev_path).set_index(["split", "rule"]), read_table(winners_path).set_index("split")
    require(dev.index.is_unique and set(dev.index) == set(supplemental)
            and winners.index.is_unique and set(winners.index) == set(SPLITS), "Invalid RF selections")
    rf_rows = []
    for (s, r), pair in supplemental.items():
        choice = dev.loc[(s,r)]
        vals, _ = metrics(tests[s], pair, cfg["threshold"])
        selected = {}
        for j, v in enumerate(VARIANTS):
            require(choice[f"{v}_rule"] == r, "Unexpected frozen RF rule")
            selected[f"{v}_leaf"] = int(choice[f"{v}_leaf"])
            if choice[f"{v}_model_path"] == winners.loc[s, f"{v}_model_path"]:
                np.testing.assert_array_equal(pair[j], pairs[s, "RF", 11][j])
        rf_rows.append(dict(split=s, model="RF", rule=r, seed=11, **selected, **vals))
    rf_results = pd.DataFrame(rf_rows)
    main = summary.loc[summary.split == cfg["primary_split"]].set_index("model")
    draws, intervals, meta = bootstrap(tests[cfg["primary_split"]], pairs, cfg, main.delta_auc.to_dict())
    ci = intervals.loc[intervals.kind.eq("model_gain"), keys+["ci_low", "ci_high"]]
    summary = summary.merge(ci, how="left", on=keys, validate="one_to_one")
    meta.update(primary_rows=len(primary), rf_sensitivity_rows=len(rf), numpy=np.__version__,
                threshold=cfg["threshold"], validation_selection_sha256={p.name: sha(p) for p in (dev_path, winners_path)},
                input_sha256={p.name: sha(p) for p in (cfg_path, frozen, primary_path, supplemental_path)},
                script_sha256=sha(Path(__file__)), elapsed_seconds=round(time.perf_counter()-started,4))
    OUT.mkdir(parents=True, exist_ok=True)
    tables = dict(by_seed=by_seed, summary=summary, class_flips=class_flips,
                  rf_sensitivity=rf_results, bootstrap_draws=draws, bootstrap_intervals=intervals)
    with tempfile.TemporaryDirectory(dir=OUT) as stage:
        stage = Path(stage)
        for name, table in tables.items():
            table.to_csv(stage/f"{name}.tsv", sep="\t", index=False)
        (stage/"bootstrap_metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False)+"\n")
        for path in stage.iterdir():
            path.replace(OUT/path.name)
    print(summary.to_string(index=False))
    print(intervals.to_string(index=False))
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    evaluate()
