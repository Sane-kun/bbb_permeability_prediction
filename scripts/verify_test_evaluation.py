"""Independent checks against the frozen split table, saved models, and test predictions.

Run from any directory using the training environment. Only verification.json is
written. The bootstrap uses literal copies of molecules in the sampled scaffolds.
"""
from pathlib import Path
import hashlib
import json
import sys
import time
from fractions import Fraction
from itertools import combinations

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from scipy.stats import rankdata

from dmpnn import DMPNN, batch_graphs, make_graph

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/evaluation"
PREDICTIONS = ROOT / "results/predictions"
PROPS = ["MW", "cLogP", "TPSA", "HBD", "HBA", "rotatable"]
SPLITS = ["split_1", "split_2", "split_3"]
MODELS = ["D-MPNN", "LR", "RF"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def table(path):
    return pd.read_csv(path, sep="\t", keep_default_na=False, float_precision="round_trip")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(actual, expected, label, tolerance=2e-12):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=tolerance, err_msg=label)


def inputs():
    cfg = json.loads((ROOT / "config/test_evaluation.json").read_text())
    paths = [("manifest_sha256", ROOT / "logs/prescore_model_manifest.tsv"),
             ("source_table_sha256", ROOT / "data/molecules_and_splits.tsv"),
             ("fingerprint_sha256", ROOT / "cache/fp.npz")]
    for field, path in paths:
        require(digest(path) == cfg[field], f"Frozen digest mismatch: {path}")
    manifest = table(paths[0][1])
    data = table(paths[1][1])
    require(data.source_id.is_unique and set(data.label) == {"BBB+", "BBB-"}, "Unexpected frozen data")
    with np.load(paths[2][1]) as cache:
        np.testing.assert_array_equal(cache["source_id"], data.source_id)
        fp = cache["fp"]
    all_test_scaffolds = set()
    for split in SPLITS:
        test = data.loc[data[split].eq("test")]
        require(set(test.scaffold).isdisjoint(data.loc[~data[split].eq("test"), "scaffold"]), split)
        require(all_test_scaffolds.isdisjoint(test.scaffold), "Test scaffolds overlap across splits")
        all_test_scaffolds.update(test.scaffold)
    require(len(manifest) == manifest.model_path.nunique() == 28, "Expected 28 unique selected weights")
    for row in manifest.itertuples():
        require(digest(ROOT / row.model_path) == row.sha256, f"Changed weights: {row.model_path}")
    return data, fp, manifest, cfg


def validate_rows(pred, expected):
    require(len(pred) == len(expected) and pred.source_id.is_unique, "Duplicate/missing test molecules")
    aligned = pred.set_index("source_id").sort_index()
    frozen = expected.set_index("source_id").sort_index()
    np.testing.assert_array_equal(aligned.index, frozen.index)
    np.testing.assert_array_equal(aligned.y, frozen.label.eq("BBB+").astype(int))
    np.testing.assert_array_equal(aligned.scaffold, frozen.scaffold)
    require(np.isfinite(aligned.prob).all() and aligned.prob.between(0, 1).all(), "Invalid BBB+ probability")
    return aligned


def sample_ids(test):
    # Cover both labels and the full range of numeric source IDs deterministically.
    return sorted({int(ids[i]) for _, group in test.groupby("label")
                   for ids in [np.sort(group.source_id)] for i in np.linspace(0, len(ids)-1, 4, dtype=int)})


def reload_sample(data, fp, meta, ids):
    subset = data.set_index("source_id", drop=False).loc[ids]
    rows = data.reset_index().set_index("source_id").loc[ids, "index"].to_numpy()
    train = data[data[meta.split].eq("train")]
    x = subset[PROPS].to_numpy()
    train_x = train[PROPS].to_numpy()
    centered = (x - train_x.mean(axis=0)) / train_x.std(axis=0)
    if meta.model == "D-MPNN":
        bundle = torch.load(ROOT / meta.model_path, map_location="cpu", weights_only=True)
    else:
        bundle = joblib.load(ROOT / meta.model_path)
    require((bundle["split"], bundle["variant"], bundle["seed"]) == (meta.split, meta.variant, meta.seed)
            and list(bundle["properties"]) == PROPS, "Incorrect model metadata")
    if "train_ids" in bundle:
        np.testing.assert_array_equal(bundle["train_ids"], train.source_id)
    if "validation_ids" in bundle:
        np.testing.assert_array_equal(bundle["validation_ids"], data.loc[data[meta.split].eq("validation"), "source_id"])
    if meta.model == "RF":
        features = x if meta.variant == "base" else np.column_stack((x, fp[rows]))
        forest = bundle["model"]
        np.testing.assert_array_equal(forest.classes_, [0, 1])
        # Predict with the constituent trees, independent of the forest prediction routine.
        p = np.mean([tree.predict_proba(features)[:, 1] for tree in forest.estimators_], axis=0)
    elif meta.model == "LR":
        estimator = bundle["model"]
        np.testing.assert_array_equal(estimator.classes_, [0, 1])
        features = centered if meta.variant == "base" else np.column_stack((centered, fp[rows]))
        p = expit(features @ estimator.coef_[0] + estimator.intercept_[0])
    else:
        features = centered if meta.variant == "base" else np.column_stack((centered, fp[rows]))
        net = DMPNN(features.shape[1], bundle["hidden"], bundle["depth"])
        net.load_state_dict(bundle["state_dict"], strict=True)
        net.eval()
        # Use single-molecule inference, differing from batch inference during scoring.
        with torch.inference_mode():
            p = [torch.sigmoid(net(batch_graphs([make_graph(s)]), torch.tensor(v[None], dtype=torch.float32))).item()
                 for s, v in zip(subset.parent, features)]
    return np.array(p)


def model_checks(data, fp, manifest, primary, sensitivity):
    keys = ["model", "split", "variant", "seed"]
    tables = {"primary": primary.groupby(keys), "sensitivity": sensitivity.groupby(keys + ["rule"])}
    expected_primary = set()
    expected_sensitive = set()
    errors = {}
    for row in manifest.itertuples():
        roles = row.roles.split(",")
        key = tuple(getattr(row, k) for k in keys)
        expected = data[data[row.split].eq("test")]
        ids = sample_ids(expected)
        p = reload_sample(data, fp, row, ids)
        for role in roles:
            if role == "primary":
                expected_primary.add(key)
                group = tables["primary"].get_group(key)
            else:
                expected_sensitive.add(key + (role,))
                group = tables["sensitivity"].get_group(key + (role,))
            if "model_path" in group:
                require(set(group.model_path) == {row.model_path}, f"Model paths differ: {row.model_path}")
            aligned = validate_rows(group, expected)
            saved = aligned.loc[ids, "prob"].to_numpy()
            close(p, saved, row.model_path, 2e-6 if row.model == "D-MPNN" else 1e-12)
            errors[row.model_path] = float(np.max(np.abs(p - saved)))
            if role != "primary" and "primary" in roles:
                same = tables["primary"].get_group(key).set_index("source_id").sort_index()
                np.testing.assert_array_equal(aligned.prob, same.prob)
    require(set(tables["primary"].groups) == expected_primary and len(expected_primary) == 22, "Primary run keys")
    require(set(tables["sensitivity"].groups) == expected_sensitive and len(expected_sensitive) == 12, "RF rule run keys")
    return {"primary_runs": 22, "rf_rule_runs": 12, "weights_sha256_matched": len(errors),
            "reloaded_model_max_abs_errors": errors, "sample_ids": {s: sample_ids(data[data[s].eq("test")]) for s in SPLITS}}


def auc(y, scores):
    """Fraction of correctly ordered positive/negative pairs, with half-credit for ties."""
    npos = y.sum()
    if npos == 0 or npos == len(y):
        raise ValueError("AUC undefined")
    ranks = rankdata(scores, method="average")
    return (ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * (len(y) - npos))


def paired_scores(df):
    frames = {}
    for (split, model, seed), rows in df.groupby(["split", "model", "seed"]):
        wide = rows.pivot(index="source_id", columns="variant", values="prob")
        require(set(wide.columns) == {"base", "morgan"} and wide.notna().all().all(), "Unpaired rows")
        meta = rows[rows.variant.eq("base")].set_index("source_id").loc[wide.index]
        wide["y"] = meta.y
        wide["scaffold"] = meta.scaffold
        frames[(split, model, seed)] = wide
    return frames


def metrics(w, mask=None):
    if mask is not None:
        w = w.loc[mask]
    y, b, m = (w[k].to_numpy() for k in ["y", "base", "morgan"])
    a, z = auc(y, b), auc(y, m)
    cb, cm = ((v >= .5) == y for v in (b, m))
    gain, loss = ~cb & cm, cb & ~cm
    out = dict(base_auc=a, morgan_auc=z, delta_auc=z-a, corrected=gain.sum(), spoiled=loss.sum(),
               net=gain.sum()-loss.sum(), net_per100=100*(gain.sum()-loss.sum()) / len(w),
               n=len(w), n_scaffolds=w.scaffold.nunique(), base_correct=cb.sum(), morgan_correct=cm.sum(),
               base_accuracy=cb.mean(), morgan_accuracy=cm.mean())
    for tag, lbl in (("positive", 1), ("negative", 0)):
        out["corrected_" + tag] = sum(gain & (y == lbl))
        out["spoiled_" + tag] = sum(loss & (y == lbl))
    return out


def bootstrap(frames, cfg):
    main = {k[1:]: f for k, f in frames.items() if k[0] == "split_1"}
    ref = next(iter(main.values()))
    scaffold = ref.scaffold.to_numpy()
    clusters = [np.flatnonzero(scaffold == group) for group in sorted(set(scaffold))]
    y = ref.y.to_numpy()
    pairs = {k: (g.base.to_numpy(), g.morgan.to_numpy()) for k, g in main.items()}
    for g in main.values():
        np.testing.assert_array_equal(g.index, ref.index)
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    samples, skipped = [], 0
    while len(samples) < cfg["bootstrap_replicates"]:
        drawn = rng.integers(len(clusters), size=len(clusters))
        rows = np.concatenate([clusters[j] for j in drawn])
        target = y[rows]
        if len(np.unique(target)) < 2:
            skipped += 1
            continue
        delta = {k: auc(target, m[rows]) - auc(target, b[rows]) for k, (b, m) in pairs.items()}
        row = {model: np.mean([d for (name, _), d in delta.items() if name == model]) for model in MODELS}
        row.update({f"{name}_seed{seed}": d for (name, seed), d in delta.items()})
        row.update(n_test_drawn=len(target), n_distinct_scaffolds=len(set(drawn)), replicate=len(samples)+1)
        samples.append(row)
    return pd.DataFrame(samples), skipped


SUMMARY_COLUMNS = {
    "n": "n_test", "n_scaffolds": "n_scaffolds", "base_auc": "base_auc", "morgan_auc": "morgan_auc",
    "delta_auc": "delta_auc", "net_per100": "net_per_100", "corrected": "wrong_to_right",
    "spoiled": "right_to_wrong", "net": "net_correct", "base_correct": "base_correct",
    "morgan_correct": "morgan_correct", "base_accuracy": "base_accuracy", "morgan_accuracy": "morgan_accuracy",
}


def compare_table(expected, filename, keys, columns):
    exp = pd.DataFrame(expected).set_index(keys).sort_index()
    got = table(RESULTS / filename).set_index(keys).sort_index()
    require(exp.index.is_unique and got.index.is_unique and got.index.equals(exp.index), f"{filename} keys")
    for src, dst in columns.items():
        close(exp[src].to_numpy(dtype=float), got[dst].to_numpy(dtype=float), f"{filename}.{dst}")
    return got


def assess_scores(frames, rf, cfg):
    runs, class_counts = [], []
    for (split, model, seed), g in frames.items():
        keys = dict(split=split, model=model, seed=seed)
        r = metrics(g)
        runs.append(dict(**keys, **r))
        for y, tag, label in [(1, "positive", "BBB+"), (0, "negative", "BBB-")]:
            fixed = r["corrected_" + tag]
            lost = r["spoiled_" + tag]
            n = int((g.y == y).sum())
            class_counts.append(dict(**keys, label=label, aggregation="per_seed", n_class=n,
                                     wrong_to_right=fixed, right_to_wrong=lost, net_correct=fixed-lost,
                                     net_per_100_in_class=100*(fixed-lost)/n))
    compare_table(runs, "by_seed.tsv", ["split","model","seed"], SUMMARY_COLUMNS)
    avg = pd.DataFrame(runs).groupby(["split","model"]).mean().drop(columns="seed").reset_index()
    avg["seed_count"] = avg.apply(lambda x: sum(k[:2] == (x.split, x.model) for k in frames), axis=1)
    saved_avg = compare_table(avg, "summary.tsv", ["split","model"], dict(**SUMMARY_COLUMNS, seed_count="n_seeds"))
    byclass = pd.DataFrame(class_counts)
    keys = ["split","model","label"]
    columns = ["n_class","wrong_to_right","right_to_wrong","net_correct","net_per_100_in_class"]
    agg = byclass.groupby(keys)[columns].mean().reset_index().assign(seed="", aggregation="seed_mean")
    byclass["seed"] = byclass.seed.astype(str)
    compare_table(pd.concat([byclass, agg]), "class_flips.tsv", keys+["seed","aggregation"], {k:k for k in columns})
    rfrows = []
    for rule, group in rf.groupby("rule"):
        for (split, model, seed), g in paired_scores(group).items():
            rfrows.append(dict(split=split, model=model, seed=seed, rule=rule, **metrics(g)))
    compare_table(rfrows, "rf_sensitivity.tsv", ["split","model","seed","rule"], SUMMARY_COLUMNS)

    replicated, skipped = bootstrap(frames, cfg)
    for a, b in combinations(["LR", "RF", "D-MPNN"], 2):
        replicated[f"{a}_minus_{b}"] = replicated[a] - replicated[b]
    draws = table(RESULTS / "bootstrap_draws.tsv").sort_values("replicate")
    require(set(replicated.columns) == set(draws.columns), "Bootstrap columns")
    close(replicated.to_numpy(), draws[replicated.columns].to_numpy(), "Literal-row bootstrap replication")
    metadata = json.loads((RESULTS / "bootstrap_metadata.json").read_text())
    require(metadata["single_class_rejected"] == skipped and metadata["valid"] == len(replicated), "Bootstrap counts")
    intervals = []
    main = avg.loc[avg.split.eq("split_1")].set_index("model")
    for a, b in [(m, "") for m in MODELS] + list(combinations(["LR", "RF", "D-MPNN"], 2)):
        col = f"{a}_minus_{b}" if b else a
        lo, hi = np.quantile(replicated[col], [.025, .975])
        estimate = main.loc[a, "delta_auc"] - (main.loc[b, "delta_auc"] if b else 0)
        intervals.append(dict(split="split_1", kind="gain_difference" if b else "model_gain", model=a,
                              comparator=b, estimate=estimate, ci_low=lo, ci_high=hi))
        if not b:
            close([lo,hi], saved_avg.loc[("split_1",a), ["ci_low","ci_high"]].to_numpy(dtype=float), "Main CIs")
    require((saved_avg.loc[["split_2","split_3"], ["ci_low","ci_high"]] == "").all().all(), "Unexpected secondary CIs")
    compare_table(intervals,"bootstrap_intervals.tsv",["split","kind","model","comparator"],
                  {k:k for k in ["estimate","ci_low","ci_high"]})
    return {"primary_seed_pairs": len(runs), "seed_mean_rows": len(avg), "rf_rule_pairs": len(rfrows),
            "full_bootstrap_draws_replayed_by_physical_row_duplication": len(replicated),
            "single_class_redraws": skipped,
            "largest_bootstrap_absolute_error": float(np.abs(replicated.to_numpy() - draws[replicated.columns].to_numpy()).max())}


def verify_similarity(data, bits, frames, cfg):
    nn = table(RESULTS / "similarity_neighbors.tsv")
    strata = table(RESULTS / "similarity_strata.tsv").set_index(["split","bin"])
    require(set(nn.split)==set(SPLITS) and strata.index.is_unique and len(strata)==9, "Similarity table keys")
    counts = bits.sum(axis=1)
    lookup = data.reset_index().set_index("source_id")
    seed_flips, exhaustive_checks, all_bins = [], 0, {}
    for s in SPLITS:
        g = nn.loc[nn.split.eq(s)].set_index("source_id").sort_index()
        test = lookup[lookup[s].eq("test")].sort_index()
        train = lookup[lookup[s].eq("train")].sort_index()
        np.testing.assert_array_equal(g.index,test.index)
        require(set(g.nearest_train_source_id) <= set(train.index), "Nearest neighbor outside training")
        query = test["index"].to_numpy()
        ref = train.loc[g.nearest_train_source_id,"index"].to_numpy()
        intersection = (bits[query] & bits[ref]).sum(axis=1)
        union = counts[query] + counts[ref] - intersection
        np.testing.assert_array_equal(intersection, g.intersection_bits)
        np.testing.assert_array_equal(union, g.union_bits)
        close(intersection/union, g.similarity, "Neighbor pair similarities", 1e-15)
        for test_id in sample_ids(data[data[s].eq("test")]):
            refbits = bits[train["index"]]
            x = bits[lookup.at[test_id, "index"]]
            overlaps = refbits[:, x.astype(bool)].sum(axis=1)
            all_sim = overlaps/(x.sum() + counts[train["index"]] - overlaps)
            nearest_ids = train.index[all_sim == np.max(all_sim)]
            row = g.loc[test_id]
            require(row.nearest_train_source_id == min(nearest_ids) and row.nearest_ties == len(nearest_ids),
                    "Exhaustive nearest ID or tie count mismatch")
            exhaustive_checks += 1
        q1,q2 = np.quantile(g.similarity, cfg["similarity_quantiles"], method="linear")
        groups = np.array(["low","middle","high"])[np.searchsorted([q1,q2], g.similarity, side="left")]
        np.testing.assert_array_equal(g.bin, groups)
        all_bins[s] = g
        for name in ("low","middle","high"):
            members = g.index[g.bin == name]
            y = test.loc[members].label.eq("BBB+").to_numpy()
            vals = g.loc[members].similarity
            row = strata.loc[(s,name)]
            checks = dict(test_n=len(y), train_n=len(train), positive=y.sum(), negative=(~y).sum(),
                          scaffolds=test.loc[members].scaffold.nunique(), minimum=vals.min(), median=vals.median(),
                          maximum=vals.max(), q1=q1, q2=q2, n_at_q1=(vals == q1).sum(), n_at_q2=(vals == q2).sum())
            close(list(checks.values()), row[list(checks)].to_numpy(dtype=float), "Stratum descriptives")
            for (split, model, seed), w in frames.items():
                if split != s:
                    continue
                r = metrics(w.loc[members])
                seed_flips.append(dict(split=s,model=model,seed=seed,bin=name,**r))
    fields = dict(n="test_n", corrected="fixed", spoiled="broken", net="net", net_per100="net_per_100",
                  corrected_positive="fixed_positive", corrected_negative="fixed_negative",
                  spoiled_positive="broken_positive", spoiled_negative="broken_negative",
                  base_correct="base_correct", morgan_correct="morgan_correct", n_scaffolds="scaffolds")
    compare_table(seed_flips,"similarity_flips_by_seed.tsv",["split","model","seed","bin"],fields)
    means = pd.DataFrame(seed_flips).groupby(["split","model","bin"]).mean().reset_index()
    compare_table(means,"similarity_flips_mean.tsv",["split","model","bin"],fields)
    examples = table(RESULTS/"example_molecules.tsv").set_index("direction")
    require(set(examples.index) == {"fixed","broken"} and len(examples)==2, "Example directions")
    main = all_bins["split_1"]
    exact = pd.Series([Fraction(int(a),int(b)) for a,b in zip(main.intersection_bits,main.union_bits)],index=main.index)
    medians = {}
    for name, group in main.groupby("bin"):
        values = sorted(exact.loc[group.index])
        medians[name] = (values[(len(values)-1)//2]+values[len(values)//2])/2
    for direction, row in examples.iterrows():
        eligible = main.index
        for seed in (11,22,33):
            g = frames["split_1","D-MPNN",seed]
            base_right = g.base.ge(.5).eq(g.y)
            with_fp = g.morgan.ge(.5).eq(g.y)
            mask = (~base_right & with_fp) if direction=="fixed" else (base_right & ~with_fp)
            eligible = eligible.intersection(g.index[mask])
        require(len(eligible) == row.unanimous_candidates, f"Candidate count for {direction}")
        if not len(eligible):
            require(row.status == "no_unanimous_case", "Expected empty example")
            continue
        winner = min(eligible, key=lambda k:(abs(exact[k]-medians[main.at[k,"bin"]]),k))
        require(winner == row.source_id and row.status=="selected", f"Example selection for {direction}")
        source = lookup.loc[winner]
        require((source.parent,source.label,source.scaffold) == (row.parent,row.label,row.scaffold), "Example provenance")
        for seed in (11,22,33):
            for variant in ["base","morgan"]:
                close(frames["split_1","D-MPNN",seed].at[winner, variant],
                      row[f"{variant}_prob_seed_{seed}"], "Example probability")
    return {"selected_neighbor_pairs_verified": len(nn), "exhaustive_train_library_queries": exhaustive_checks,
            "bin_seed_rows_recomputed": len(seed_flips), "bin_mean_rows_recomputed": len(means),
            "example_rows_checked": len(examples)}


def main():
    start = time.perf_counter()
    report = {"python": sys.executable, "script_sha256": digest(Path(__file__))}
    try:
        torch.set_num_threads(1)
        data, fp, manifest, cfg = inputs()
        primary, rf = [table(PREDICTIONS/p) for p in ("test_primary.tsv", "test_rf_sensitivity.tsv")]
        report.update(primary_rows=len(primary), rf_rule_rows=len(rf), config_sha256=digest(ROOT/"config/test_evaluation.json"))
        report.update(model_checks(data, fp, manifest, primary, rf))
        frames = paired_scores(primary)
        report.update(assess_scores(frames, rf, cfg))
        report.update(verify_similarity(data, fp, frames, cfg))
        report["verified_sha256"] = {str(p.relative_to(ROOT)):digest(p) for base in (RESULTS,PREDICTIONS)
                                     for p in sorted(base.glob("*.tsv"))}
        report["status"] = "PASS"
    except Exception as exc:
        report.update(status="FAIL", error=repr(exc))
        raise
    finally:
        report["elapsed_seconds"] = round(time.perf_counter()-start, 4)
        tmp = RESULTS/"verification.json.tmp"
        tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        tmp.replace(RESULTS/"verification.json")
        print(json.dumps({k:v for k,v in report.items() if k in ["status","error","elapsed_seconds","primary_runs",
                                                                  "rf_rule_runs","weights_sha256_matched",
                                                                  "full_bootstrap_draws_replayed_by_physical_row_duplication"]}))


if __name__ == "__main__":
    main()
