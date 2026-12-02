"""Verify the ten selected D-MPNNs against their frozen validation sets."""
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch

from dmpnn import DMPNN, batch_graphs, make_graph
from verify_dmpnn_smoke import ATOL, read_tsv
from verify_logistic import PROPERTIES, ROOT, auc, digest, require

OUT = ROOT / "results/training"
SEEDS = {"split_1": [11, 22, 33], "split_2": [11], "split_3": [11]}
VARIANTS = ("base", "morgan")
KEY = ["split", "variant", "seed"]


def check_epochs(curve, record, expected_orders, tag):
    curve = curve.sort_values("epoch")
    epochs = len(curve)
    require(0 < epochs <= 40 and epochs == record.epochs and
            np.array_equal(curve.epoch, np.arange(1, epochs + 1)), f"{tag}: Missing or extra epoch")
    require(np.isfinite(curve[["train_bce", "val_bce", "val_auc", "lr"]]).all().all()
            and (curve[["train_bce", "val_bce"]] >= 0).all().all()
            and curve.val_auc.between(0, 1).all() and (curve.lr == 0.001).all(),
            f"{tag}: Nonfinite metric, invalid loss/AUC or changed learning rate")
    require((curve.steps == math.ceil(record.n_train / 64)).all()
            and np.isfinite(curve.grad_norm_max).all() and (curve.grad_norm_max > 0).all(),
            f"{tag}: Missing batches or invalid gradient maximum")
    require(curve.order_sha256.tolist() == expected_orders[:epochs], f"{tag}: training order differs")
    top, best_epoch = -np.inf, None
    for r in curve.itertuples(index=False):
        if r.val_auc > top:
            top, best_epoch = r.val_auc, r.epoch
        if r.epoch - best_epoch == 5:
            require(r.epoch == epochs, f"{tag}: Missed first early-stop epoch {r.epoch}")
    require(epochs == 40 or epochs - best_epoch == 5, f"{tag}: Premature stop")
    require(record.stop_reason == ("patience" if epochs - best_epoch == 5 else "epoch_limit"),
            f"{tag}: Stop reason differs")
    require(record.best_epoch == best_epoch and float(record.val_auc) == top,
            f"{tag}: Failed to select earliest maximum validation AUC")
    return best_epoch


def check_model(path, metadata, run, train, valid, zval, bits, graphs, labels, predictions, hashes):
    name = path.stem
    split, variant, seed = metadata
    ckpt = torch.load(path, weights_only=True, map_location="cpu")
    require(all(ckpt[k] == v for k, v in hashes.items()), f"{name}: Hash mismatch")
    require(tuple(ckpt[k] for k in KEY) == metadata and list(ckpt["properties"]) == PROPERTIES
            and ckpt["depth"] == 3 and ckpt["hidden"] == 256 and ckpt["epoch"] == run.best_epoch
            and ckpt["val_auc"] == run.val_auc, f"{name}: Checkpoint metadata mismatch")
    require(np.array_equal(train.source_id, ckpt["train_ids"]) and
            np.array_equal(valid.source_id, ckpt["validation_ids"]), f"{name}: Checkpoint ID mismatch")
    props = train[PROPERTIES].to_numpy(dtype=np.float64)
    np.testing.assert_allclose(ckpt["scaler_mean"], props.mean(axis=0), atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(ckpt["scaler_scale"], props.std(ddof=0, axis=0), atol=1e-12, rtol=1e-12)
    require(np.array_equal(predictions.source_id, valid.source_id)
            and np.array_equal(predictions.y, labels)
            and np.array_equal(predictions.scaffold, valid.scaffold),
            f"{name}: Saved validation IDs, order, scaffolds or labels differ")
    saved = predictions.prob.to_numpy()
    require(np.isfinite(saved).all() and ((saved >= 0) & (saved <= 1)).all(), f"{name}: Probabilities invalid")
    extra = torch.from_numpy(zval if variant == "base" else np.column_stack([zval, bits]))
    model = DMPNN(extra_dim=extra.shape[1], hidden=256, depth=3)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    require(all(torch.isfinite(x).all() for x in model.parameters()), f"{name}: Invalid model parameter")
    require(run.n_train == len(train) and run.n_validation == len(valid) and
            run.n_parameters == sum(p.numel() for p in model.parameters()),
            f"{name}: Run counts differ")
    model.eval()
    with torch.inference_mode():
        logits = []
        for i in range(0, len(labels), 64):
            block = model(batch_graphs(graphs[i:i+64]), extra[i:i+64])
            require(block.shape == (len(graphs[i:i+64]),), f"{name}: Unexpected logits")
            logits.append(block)
        probs = torch.cat(logits).sigmoid().numpy()
    np.testing.assert_allclose(probs, saved, rtol=0, atol=ATOL, err_msg=name)
    saved_auc, reload_auc = auc(labels, saved), auc(labels, probs)
    np.testing.assert_allclose([saved_auc, reload_auc], run.val_auc, atol=1e-12, rtol=0, err_msg=name)
    return dict(split=split, variant=variant, seed=seed, selected_epoch=int(run.best_epoch),
                epochs=int(run.epochs), train_rows=len(train), validation_rows=len(valid),
                positive=int(labels.sum()), n_features=extra.shape[1], model_sha256=digest(path),
                saved_rank_auc=saved_auc, reloaded_rank_auc=reload_auc,
                max_probability_error=float(np.abs(saved - probs).max()))


def verify():
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    table = ROOT / "data/molecules_and_splits.tsv"
    cache = ROOT / "cache/fp.npz"
    cfg_path = ROOT / "config/dmpnn.json"
    cfg = json.loads(cfg_path.read_text())
    required = dict(split_seeds=SEEDS, patience=5, max_epochs=40, min_delta=0,
                    properties=PROPERTIES, variants=list(VARIANTS), positive_label="BBB+", device="cpu",
                    pooling="mean", batch_size=64, hidden=256, depth=3, prediction_hidden=256, dropout=0.0,
                    optimizer="Adam", lr=0.001, weight_decay=0.0, lr_schedule="constant",
                    loss="BCEWithLogitsLoss")
    require(all(cfg[k] == value for k, value in required.items()), "Unexpected training configuration")
    graph_path = ROOT / "scripts/dmpnn.py"
    hashes = dict(table_sha256=digest(table), cache_sha256=digest(cache),
                  config_sha256=digest(cfg_path), graph_sha256=digest(graph_path))
    data = read_tsv(table)
    require(data.source_id.is_unique, "Duplicate frozen source ID")
    with np.load(cache, allow_pickle=False) as loaded:
        require(np.array_equal(loaded["source_id"], data.source_id), "Fingerprint IDs differ")
        fp = loaded["fp"]
    require(fp.dtype == np.uint8 and fp.shape == (len(data), 2048) and (fp <= 1).all(),
            "Invalid binary fingerprint matrix")
    paths = [OUT / f"dmpnn_{kind}.tsv" for kind in ("curves", "runs", "validation", "paired")]
    curves, runs, preds, paired = [read_tsv(p) for p in paths]
    expected = {(s, v, k) for s, seeds in SEEDS.items() for k in seeds for v in VARIANTS}
    runs = runs.set_index(KEY)
    cg, pg = curves.groupby(KEY), preds.groupby(KEY)
    require(runs.index.is_unique and set(runs.index) == set(cg.groups) == set(pg.groups) == expected,
            "Unexpected, duplicated or missing run")
    pair_index = paired.set_index(["split", "seed"])
    require(pair_index.index.is_unique and set(pair_index.index) == {(s, k) for s, v, k in expected},
            "Incomplete or duplicated validation pairs")
    models, differences = [], []
    for split, seeds in SEEDS.items():
        train = data.loc[data[split] == "train"]
        val_mask = data[split] == "validation"
        valid = data.loc[val_mask]
        require(set(train.scaffold).isdisjoint(valid.scaffold), f"{split}: train/validation scaffold overlap")
        train_props = train[PROPERTIES].to_numpy(dtype=np.float64)
        mean, scale = train_props.mean(axis=0), train_props.std(ddof=0, axis=0)
        require((scale > 0).all(), f"{split}: Constant training property")
        zval = ((valid[PROPERTIES].to_numpy() - mean) / scale).astype(np.float32)
        graphs = [make_graph(s) for s in valid.parent]
        labels = valid.label.map({"BBB+": 1, "BBB-": 0}).to_numpy()
        require(set(labels) == {0, 1}, f"{split}: Unexpected validation labels")
        bits = fp[val_mask.to_numpy()]
        for seed in seeds:
            orders = training_order_hashes(train.source_id.to_numpy(), seed)
            records = {}
            for variant in VARIANTS:
                key = (split, variant, seed)
                run = runs.loc[key]
                check_epochs(cg.get_group(key), run, orders, key)
                path = ROOT / "models/dmpnn" / f"{split}_{variant}_seed{seed}.pt"
                require((ROOT / run.model_path).resolve() == path.resolve(), f"{key}: Model path differs")
                record = check_model(path, key, run, train, valid, zval, bits, graphs, labels,
                                     pg.get_group(key), hashes)
                models.append(record)
                records[variant] = record
            saved_pair = pair_index.loc[(split, seed)]
            base, morgan = (records[v]["reloaded_rank_auc"] for v in VARIANTS)
            np.testing.assert_allclose([base, morgan, morgan - base],
                   saved_pair[["base_val_auc", "morgan_val_auc", "delta_val_auc"]].to_numpy(dtype=float),
                   atol=1e-12, rtol=0, err_msg=str((split, seed)))
            differences.append(dict(split=split, seed=seed, delta_val_auc=morgan-base))
    return dict(device="cpu", torch=str(torch.__version__), cpu_threads=torch.get_num_threads(),
                affinity=sorted(os.sched_getaffinity(0)), hashes=hashes,
                table_hashes={p.name: digest(p) for p in paths}, curves_checked=len(curves),
                validation_predictions_checked=len(preds), models=models, paired_differences=differences)


def training_order_hashes(ids, seed):
    rng = np.random.default_rng(seed)
    return [hashlib.sha256(rng.permutation(ids).astype("<i8").tobytes()).hexdigest()
            for _ in range(40)]


if __name__ == "__main__":
    start = time.perf_counter()
    result = {"python": sys.executable}
    try:
        result.update(verify())
        result["status"] = "PASS"
    except Exception as exc:
        result.update(status="FAIL", error=repr(exc))
        raise
    finally:
        result["elapsed_seconds"] = round(time.perf_counter() - start, 4)
        (OUT / "dmpnn_verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print({k: result[k] for k in ("status", "elapsed_seconds", "curves_checked",
                                       "validation_predictions_checked", "error") if k in result})
