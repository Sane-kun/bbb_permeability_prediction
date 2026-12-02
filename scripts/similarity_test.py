"""Per-split nearest training neighbors, paired threshold changes, and selected examples.

Run from the project root with the Boltz Python environment. --neighbors-only
builds the unlabeled nearest-neighbor assignments before predictions exist.
A full run recomputes them, then evaluates the saved test predictions.
"""
import argparse
import hashlib
import json
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import DataStructs, rdBase

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/evaluation"
SOURCE = ROOT / "data/molecules_and_splits.tsv"
CACHE = ROOT / "cache/fp.npz"
CONFIG = ROOT / "config/test_evaluation.json"
PREDS = ROOT / "results/predictions/test_primary.tsv"
SPLITS = ("split_1", "split_2", "split_3")
BINS = ("low", "middle", "high")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path):
    return pd.read_csv(path, sep="\t", keep_default_na=False, float_precision="round_trip")


def write(df, name):
    df.to_csv(OUT / name, sep="\t", index=False)


def nearest(frame, bits, quantiles):
    packed = np.packbits(bits, axis=1, bitorder="little")
    vectors = [DataStructs.CreateFromBinaryText(row.tobytes()) for row in packed]
    counts = bits.sum(axis=1)
    assert np.array_equal(counts, [v.GetNumOnBits() for v in vectors])
    ids = frame.source_id.to_numpy()
    all_neighbors, strata = [], []
    for split in SPLITS:
        train = np.flatnonzero(frame[split].eq("train"))
        test = np.flatnonzero(frame[split].eq("test"))
        train = train[np.argsort(ids[train])]
        train_vectors = [vectors[i] for i in train]
        rows = []
        for j, i in enumerate(test):
            sim = np.asarray(DataStructs.BulkTanimotoSimilarity(vectors[i], train_vectors))
            best = int(sim.argmax())  # With ascending numeric IDs, first is smallest in any tie.
            nn = train[best]
            inter = int(np.count_nonzero(bits[i] & bits[nn]))
            union = int(counts[i]) + int(counts[nn]) - inter
            assert union and inter / union == sim[best]
            ties = int(np.count_nonzero(sim == sim[best]))
            # Independently re-evaluate all references directly on the unpacked 0/1 array
            # for a deterministic spread of test queries in each split.
            if j in {0, len(test)//4, len(test)//2, 3*len(test)//4, len(test)-1}:
                intersections = np.bitwise_and(bits[train], bits[i]).sum(axis=1)
                check = intersections / (counts[i] + counts[train] - intersections)
                assert np.array_equal(check, sim)
            rows.append((split, ids[i], ids[nn], sim[best], ties, inter, union))
        result = pd.DataFrame(rows, columns=["split", "source_id", "nearest_train_source_id",
                                             "similarity", "nearest_ties", "intersection_bits", "union_bits"])
        q1, q2 = np.quantile(result.similarity, quantiles, method="linear")
        result["bin"] = np.select([result.similarity <= q1, result.similarity <= q2], BINS[:2], default=BINS[2])
        assert (result.groupby("similarity").bin.nunique() == 1).all()
        all_neighbors.append(result)
        # Attach labels and scaffold counts only after the cut points and bins have been fixed.
        enriched = result.merge(frame[["source_id", "scaffold", "label"]], on="source_id", validate="one_to_one")
        for name in BINS:
            grp = enriched[enriched.bin == name]
            vals = grp.similarity
            strata.append(dict(split=split, bin=name, q1=q1, q2=q2, test_n=len(grp),
                               train_n=len(train), scaffolds=grp.scaffold.nunique(),
                               positive=grp.label.eq("BBB+").sum(), negative=grp.label.eq("BBB-").sum(),
                               minimum=vals.min(), median=vals.median(), maximum=vals.max(),
                               n_at_q1=(vals == q1).sum(), n_at_q2=(vals == q2).sum()))
    return pd.concat(all_neighbors, ignore_index=True), pd.DataFrame(strata)


def flips_and_examples(predictions, neighbors, strata, frame, cfg):
    dcfg = json.loads((ROOT / "config/dmpnn.json").read_text())
    truth_key = frame.set_index("source_id")
    pred = predictions
    assert pred.prob.between(0,1).all() and not pred.isna().any().any()
    assert set(pred.model)=={"LR","RF","D-MPNN"} and set(pred.variant)=={"base","morgan"}
    assert len(pred.merge(neighbors[["split","source_id"]], on=["split","source_id"], validate="many_to_one")) == len(pred)
    assert np.array_equal(pred.y, pred.source_id.map(truth_key.label).eq(cfg["positive_label"]).astype(int))
    assert np.array_equal(pred.scaffold, pred.source_id.map(truth_key.scaffold))
    keys = ["split","model","seed","source_id"]
    wide = pred.pivot(index=keys, columns="variant", values="prob").reset_index()
    assert wide[["base","morgan"]].notna().all().all()
    wide.columns.name = None
    wide = wide.merge(neighbors, on=["split","source_id"], validate="many_to_one")
    wide["y"] = wide.source_id.map(truth_key.label).eq(cfg["positive_label"]).astype(int)
    threshold = cfg["threshold"]
    base_correct = wide.base.ge(threshold).eq(wide.y)
    fp_correct = wide.morgan.ge(threshold).eq(wide.y)
    wide["fixed"] = (~base_correct) & fp_correct
    wide["broken"] = base_correct & (~fp_correct)
    wide["base_correct"], wide["morgan_correct"] = base_correct, fp_correct
    rows = []
    for (split, model, seed), g in wide.groupby(["split","model","seed"]):
        assert set(g.source_id) == set(neighbors.loc[neighbors.split.eq(split),"source_id"])
        assert g.source_id.is_unique
        for name in BINS:
            sub = g[g.bin.eq(name)]
            plus = sub.y.eq(1)
            nf, nb = int(sub.fixed.sum()), int(sub.broken.sum())
            net = nf - nb
            assert net == int(sub.morgan_correct.sum()) - int(sub.base_correct.sum())
            rows.append(dict(split=split,model=model,seed=seed,bin=name,test_n=len(sub),
                             fixed=nf,broken=nb,net=net,net_per_100=100*net/len(sub),
                             fixed_positive=(sub.fixed&plus).sum(),fixed_negative=(sub.fixed&~plus).sum(),
                             broken_positive=(sub.broken&plus).sum(),broken_negative=(sub.broken&~plus).sum(),
                             base_correct=sub.base_correct.sum(),morgan_correct=sub.morgan_correct.sum()))
    seed_sets = wide.groupby(["split","model"]).seed.unique().to_dict()
    assert set(seed_sets) == {(s,m) for s in SPLITS for m in ("D-MPNN","LR","RF")}
    for (split, model), seeds in seed_sets.items():
        expected = dcfg["split_seeds"][split] if model == "D-MPNN" else [11]
        assert sorted(seeds.tolist())==sorted(expected)
    per_seed = pd.DataFrame(rows)
    groups = ["split","model","bin"]
    mean = per_seed.drop(columns="seed").groupby(groups, sort=False).mean().reset_index()
    mean["seed_count"] = per_seed.groupby(groups, sort=False).seed.nunique().to_numpy()
    counts = strata[["split","bin","scaffolds","positive","negative","median","test_n"]]
    per_seed = per_seed.merge(counts,on=["split","bin","test_n"],validate="many_to_one")
    mean = mean.merge(counts,on=["split","bin","test_n"],validate="many_to_one")

    assert len(per_seed) == len(seed_sets) * len(BINS) + 2 * len(BINS)
    assert len(mean) == len(seed_sets) * len(BINS)
    assert (per_seed.positive + per_seed.negative == per_seed.test_n).all()
    primary = wide[(wide.split == cfg["primary_split"]) & (wide.model == "D-MPNN")].copy()
    medians = strata[strata.split == cfg["primary_split"]].set_index("bin")["median"]
    primary["bin_median"] = primary.bin.map(medians)
    # Fractions are small exact Tanimoto ratios; compare distances to bin medians
    # via exact rational arithmetic, retaining genuine ties across different bins.
    raw_primary = neighbors[neighbors.split.eq(cfg["primary_split"])]
    exact = {r.source_id: Fraction(r.intersection_bits,r.union_bits) for r in raw_primary.itertuples()}
    exact_median = {}
    for name in BINS:
        vals=sorted(exact[id_] for id_ in raw_primary.loc[raw_primary.bin.eq(name),"source_id"])
        exact_median[name] = (vals[(len(vals)-1)//2]+vals[len(vals)//2])/2
    selections = []
    for change in ("fixed","broken"):
        unanimous = primary.groupby("source_id")[change].all()
        candidates = primary[primary.source_id.isin(unanimous.index[unanimous])]
        if candidates.empty:
            selections.append(dict(direction=change,status="no_unanimous_case",unanimous_candidates=0))
            continue
        winner = min(candidates.drop_duplicates("source_id").itertuples(),
                     key=lambda r:(abs(exact[r.source_id]-exact_median[r.bin]),r.source_id))
        sr = truth_key.loc[winner.source_id]
        out = dict(direction=change,status="selected",unanimous_candidates=int(unanimous.sum()),
                   source_id=winner.source_id,parent=sr.parent,scaffold=sr.scaffold,label=sr.label,y=winner.y,
                   bin=winner.bin,similarity=winner.similarity,bin_median=winner.bin_median,
                   abs_distance_to_median=float(abs(exact[winner.source_id]-exact_median[winner.bin])),
                   nearest_train_source_id=winner.nearest_train_source_id,nearest_ties=winner.nearest_ties)
        for r in candidates[candidates.source_id.eq(winner.source_id)].itertuples():
            out[f"base_prob_seed_{r.seed}"],out[f"morgan_prob_seed_{r.seed}"] = r.base, r.morgan
        selections.append(out)
    return per_seed, mean, pd.DataFrame(selections)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--neighbors-only", action="store_true")
    args = parser.parse_args()
    start = time.perf_counter()
    cfg = json.loads(CONFIG.read_text())
    assert digest(CACHE)==cfg["fingerprint_sha256"] and digest(SOURCE)==cfg["source_table_sha256"]
    frame = table(SOURCE)
    with np.load(CACHE,allow_pickle=False) as f:
        assert frame.source_id.is_unique and np.array_equal(frame.source_id,f["source_id"])
        bits = f["fp"]
    assert bits.shape==(len(frame),2048) and bits.dtype==np.uint8 and np.isin(bits,[0,1]).all()
    nn, strata = nearest(frame, bits, cfg["similarity_quantiles"])
    OUT.mkdir(parents=True, exist_ok=True)
    write(nn,"similarity_neighbors.tsv")
    write(strata,"similarity_strata.tsv")
    files = ["similarity_neighbors.tsv","similarity_strata.tsv"]
    if not args.neighbors_only:
        scoring = json.loads((ROOT / "results/predictions/scoring.json").read_text())
        assert digest(PREDS) == scoring["test_primary"]["sha256"]
        assert scoring["config_sha256"] == digest(CONFIG)
        per_seed, mean, examples = flips_and_examples(table(PREDS),nn,strata,frame,cfg)
        write(per_seed,"similarity_flips_by_seed.tsv")
        write(mean,"similarity_flips_mean.tsv")
        write(examples,"example_molecules.tsv")
        files += ["similarity_flips_by_seed.tsv","similarity_flips_mean.tsv","example_molecules.tsv"]
    record = dict(mode="neighbors_only" if args.neighbors_only else "full",
                  rdkit=rdBase.rdkitVersion,pandas=pd.__version__,numpy=np.__version__,
                  python=sys.executable,config_sha256=digest(CONFIG),source_sha256=digest(SOURCE),cache_sha256=digest(CACHE),
                  predictions_sha256=None if args.neighbors_only else digest(PREDS),
                  output_sha256={name:digest(OUT/name) for name in files},
                  rows=len(nn),exact_selected_neighbor_bitset_checks=len(nn),script_sha256=digest(Path(__file__)),
                  exhaustive_reference_vector_checks=5*len(SPLITS),elapsed_seconds=time.perf_counter()-start)
    (OUT/"similarity_run.json").write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps(record,indent=2))


if __name__ == "__main__":
    main()
