"""Train the ten prespecified CPU D-MPNNs and evaluate only their validation roles."""
import copy
import hashlib
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from rdkit import rdBase
import sklearn
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

from dmpnn import DMPNN, batch_graphs, make_graph
from dmpnn_smoke import batches, digest

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/dmpnn.json"
OUT = ROOT / "results/training"
MODELS = ROOT / "models/dmpnn"


@torch.inference_mode()
def validate(model, val_batches, targets, loss_fn):
    model.eval()
    logits = torch.cat([model(graph, extra) for graph, extra in val_batches])
    loss = loss_fn(logits, targets).item()
    probs = logits.sigmoid().numpy()
    if logits.shape != targets.shape or not np.isfinite(probs).all() or not np.isfinite(loss):
        raise ValueError("Invalid validation output")
    return roc_auc_score(targets.numpy(), probs), loss, probs


def fit(dev, graphs, extra, scaler, split, variant, seed, cfg, hashes):
    start = time.perf_counter()
    train, val = [np.flatnonzero(dev[split].eq(role)) for role in ("train", "validation")]
    ids = dev.source_id.to_numpy(dtype="<i8")
    y = torch.from_numpy(dev.label.eq(cfg["positive_label"]).to_numpy(dtype=np.float32))
    yv = y[val]
    batch_size = cfg["batch_size"]
    val_batches = [(batch_graphs([graphs[i] for i in idx]), extra[idx]) for idx in batches(val, batch_size)]
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = DMPNN(extra.shape[1], hidden=cfg["hidden"], depth=cfg["depth"]).to("cpu")
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loss_fn = nn.BCEWithLogitsLoss()
    tag = dict(split=split, variant=variant, seed=seed)
    best_auc = -np.inf
    history = []
    print("START", tag, flush=True)
    for epoch in range(1, cfg["max_epochs"] + 1):
        epoch_start = time.perf_counter()
        model.train()
        order = rng.permutation(train)
        total_loss, grad_norms = 0., []
        for idx in batches(order, batch_size):
            graph = batch_graphs([graphs[i] for i in idx])
            optimizer.zero_grad(set_to_none=True)
            logits = model(graph, extra[idx])
            if logits.shape != y[idx].shape:
                raise ValueError("Invalid training output shape")
            loss = loss_fn(logits, y[idx])
            loss.backward()
            norm = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in model.parameters()])).item()
            if not (torch.isfinite(loss) and np.isfinite(norm)):
                raise ValueError(f"Nonfinite training loss or gradient: {tag} epoch {epoch}")
            grad_norms.append(norm)
            optimizer.step()
            total_loss += loss.item() * len(idx)
        auc, bce, prob = validate(model, val_batches, yv, loss_fn)
        if auc > best_auc + cfg["min_delta"]:
            best_epoch, best_auc = epoch, auc
            best_state = copy.deepcopy(model.state_dict())
            best_prob = prob.copy()
        history.append(dict(**tag, epoch=epoch, train_bce=total_loss/len(train), val_bce=bce, val_auc=auc,
                            lr=optimizer.param_groups[0]["lr"], steps=len(grad_norms), grad_norm_max=max(grad_norms),
                            order_sha256=hashlib.sha256(ids[order].tobytes()).hexdigest(),
                            seconds=time.perf_counter()-epoch_start))
        print(f"  epoch={epoch:02d} train_bce={total_loss/len(train):.6f} val_auc={auc:.8f} best_epoch={best_epoch}", flush=True)
        if epoch - best_epoch >= cfg["patience"]:
            break
    model.load_state_dict(best_state)
    restored_auc, restored_loss, restored_prob = validate(model, val_batches, yv, loss_fn)
    np.testing.assert_array_equal(restored_prob, best_prob)
    assert restored_auc == best_auc
    name = f"{split}_{variant}_seed{seed}.pt"
    checkpoint = dict(**tag, **hashes, properties=cfg["properties"], hidden=cfg["hidden"], depth=cfg["depth"],
                      epoch=best_epoch, val_auc=float(best_auc), state_dict=model.state_dict(),
                      train_ids=ids[train].tolist(), validation_ids=ids[val].tolist(),
                      scaler_mean=scaler.mean_.tolist(), scaler_scale=scaler.scale_.tolist())
    row = dict(**tag, best_epoch=best_epoch, epochs=epoch, val_auc=best_auc, val_bce=restored_loss,
               stop_reason="patience" if epoch-best_epoch>=cfg["patience"] else "epoch_limit",
               n_train=len(train), n_validation=len(val), n_parameters=sum(p.numel() for p in model.parameters()),
               model_path=str((MODELS/name).relative_to(ROOT)), seconds=time.perf_counter()-start)
    preds = pd.DataFrame(dict(**tag, source_id=ids[val], scaffold=dev.scaffold.iloc[val], y=yv.numpy().astype(int),
                              prob=restored_prob.astype("float64")))
    return checkpoint, name, row, history, preds


def run():
    start = time.perf_counter()
    cfg = json.loads(CONFIG.read_text())
    assert cfg["device"] == "cpu" and cfg["optimizer"] == "Adam" and cfg["lr_schedule"] == "constant"
    torch.set_default_device("cpu")
    torch.set_num_threads(cfg["cpu_threads"])
    torch.set_num_interop_threads(cfg["interop_threads"])
    torch.use_deterministic_algorithms(True)
    table, cache = ROOT/"data/molecules_and_splits.tsv", ROOT/"cache/fp.npz"
    audit = json.loads((ROOT/"results/data_audit/audit.json").read_text())
    hashes = dict(table_sha256=digest(table), cache_sha256=digest(cache), config_sha256=digest(CONFIG),
                  graph_sha256=digest(Path(__file__).with_name("dmpnn.py")))
    assert hashes["table_sha256"] == audit["formal_input_sha256"] and hashes["cache_sha256"] == audit["cache_sha256"]
    data = pd.read_csv(table, sep="\t", float_precision="round_trip", keep_default_na=False)
    assert set(data.label)=={"BBB+","BBB-"} and data.source_id.is_unique
    with np.load(cache, allow_pickle=False) as f:
        assert np.array_equal(f["source_id"], data.source_id)
        bits = f["fp"]
    props = cfg["properties"]
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    rows, preds, curves = [], [], []
    graph_cache = {}
    with TemporaryDirectory(dir=OUT) as tmpdir:
        tmp = Path(tmpdir)
        for split, seeds in cfg["split_seeds"].items():
            mask = data[split].isin(["train", "validation"])
            dev = data.loc[mask].reset_index(drop=True)
            for sid, smiles in zip(dev.source_id, dev.parent):
                if sid not in graph_cache:
                    graph_cache[sid] = make_graph(smiles)
            graphs = [graph_cache[sid] for sid in dev.source_id]
            scaler = StandardScaler().fit(dev.loc[dev[split].eq("train"), props])
            z = torch.from_numpy(scaler.transform(dev[props]).astype("float32"))
            inputs = {"base":z, "morgan":torch.cat([z, torch.from_numpy(bits[mask].astype("float32"))], dim=1)}
            for seed in seeds:
                for variant in cfg["variants"]:
                    checkpoint, name, row, history, predictions = fit(
                        dev, graphs, inputs[variant], scaler, split, variant, seed, cfg, hashes)
                    torch.save(checkpoint, tmp/name)
                    curves.extend(history)
                    rows.append(row)
                    preds.append(predictions)
                    print("FINISHED", json.dumps(row), flush=True)
        runs = pd.DataFrame(rows)
        paired = runs.pivot(index=["split","seed"], columns="variant", values="val_auc").reset_index()
        paired = paired.rename(columns={"base":"base_val_auc","morgan":"morgan_val_auc"})
        paired["delta_val_auc"] = paired.morgan_val_auc - paired.base_val_auc
        for frame, suffix in [(runs,"runs"),(pd.DataFrame(curves),"curves"),(pd.concat(preds),"validation"),(paired,"paired")]:
            frame.to_csv(tmp/f"dmpnn_{suffix}.tsv", sep="\t", index=False)
        meta = dict(**hashes, script_sha256=digest(Path(__file__)), runs=len(rows), total_epochs=len(curves),
                    elapsed_seconds=time.perf_counter()-start, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    python=platform.python_version(), executable=sys.executable, torch=str(torch.__version__),
                    sklearn=sklearn.__version__, rdkit=rdBase.rdkitVersion, numpy=np.__version__, pandas=pd.__version__,
                    device="cpu", cpu_threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                    affinity=sorted(os.sched_getaffinity(0)), cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"))
        (tmp/"dmpnn_training.json").write_text(json.dumps(meta, indent=2)+"\n")
        for path in tmp.iterdir():
            path.replace((MODELS if path.suffix==".pt" else OUT)/path.name)
    print("COMPLETED", json.dumps(meta), flush=True)


if __name__ == "__main__":
    run()
