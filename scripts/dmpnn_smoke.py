"""Run a single CPU training and validation epoch for each paired input."""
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

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/dmpnn_smoke.json"
OUT = ROOT / "results/training/dmpnn_smoke"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def batches(indices, size):
    for start in range(0, len(indices), size):
        yield indices[start:start + size]


def run():
    start = time.perf_counter()
    cfg = json.loads(CONFIG.read_text())
    assert cfg["epochs"] == 1 and cfg["device"] == "cpu"
    torch.set_default_device("cpu")
    torch.set_num_threads(cfg["cpu_threads"])
    torch.set_num_interop_threads(cfg["interop_threads"])
    torch.use_deterministic_algorithms(True)
    table, cache = ROOT/"data/molecules_and_splits.tsv", ROOT/"cache/fp.npz"
    audit = json.loads((ROOT/"results/data_audit/audit.json").read_text())
    assert digest(table) == audit["formal_input_sha256"] and digest(cache) == audit["cache_sha256"]
    props = cfg["properties"]
    split = cfg["split"]
    df = pd.read_csv(table, sep="\t", usecols=["source_id", "parent", "label", split, *props],
                     float_precision="round_trip", keep_default_na=False)
    mask = df[split].isin(["train", "validation"]).to_numpy()
    with np.load(cache, allow_pickle=False) as saved:
        assert np.array_equal(saved["source_id"], df.source_id)
        fp = torch.from_numpy(saved["fp"][mask].astype("float32"))
    dev = df.loc[mask].reset_index(drop=True)
    train, val = [np.flatnonzero(dev[split].eq(role)) for role in ("train", "validation")]
    scaler = StandardScaler().fit(dev.iloc[train][props])
    z = torch.from_numpy(scaler.transform(dev[props]).astype("float32"))
    assert set(dev.label) == {"BBB+", "BBB-"}
    y = torch.from_numpy(dev.label.eq(cfg["positive_label"]).to_numpy(dtype=np.float32))
    graphs = [make_graph(smiles) for smiles in dev.parent]
    order = np.random.default_rng(cfg["seed"]).permutation(train)
    train_ids = dev.source_id.to_numpy()[train].tolist()
    val_ids = dev.source_id.to_numpy()[val].tolist()
    order_hash = hashlib.sha256(dev.source_id.to_numpy(dtype="<i8")[order].tobytes()).hexdigest()
    prep_seconds = time.perf_counter() - start
    print(f"Prepared {len(train)} training and {len(val)} validation graphs on CPU in {prep_seconds:.2f}s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    records, probabilities, steps = [], [], []
    with TemporaryDirectory(dir=OUT) as temp:
        tmp = Path(temp)
        for variant in cfg["variants"]:
            torch.manual_seed(cfg["seed"])
            extra = z if variant == "base" else torch.cat([z, fp], dim=1)
            model = DMPNN(extra.shape[1], hidden=cfg["hidden"], depth=cfg["depth"]).to("cpu")
            before_fit = {name: p.detach().clone() for name, p in model.named_parameters()}
            assert all(p.device.type == "cpu" and p.dtype == torch.float32 for p in model.parameters())
            loss_fn = nn.BCEWithLogitsLoss()
            opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
            model.train()
            train_start = time.perf_counter()
            total_loss = 0.0
            for step, idx in enumerate(batches(order, cfg["batch_size"]), start=1):
                graph = batch_graphs([graphs[i] for i in idx])
                opt.zero_grad(set_to_none=True)
                logits = model(graph, extra[idx])
                assert logits.shape == (len(idx),) and torch.isfinite(logits).all()
                loss = loss_fn(logits, y[idx])
                loss.backward()
                all_grads = [p.grad for p in model.parameters()]
                if any(g is None for g in all_grads):
                    raise ValueError("A parameter received no gradient")
                gradnorm = torch.linalg.vector_norm(torch.stack([g.norm() for g in all_grads])).item()
                if not (np.isfinite(gradnorm) and gradnorm > 0 and torch.isfinite(loss)):
                    raise ValueError("Invalid loss or gradient")
                opt.step()
                total_loss += loss.item() * len(idx)
                steps.append(dict(variant=variant, step=step, n=len(idx), loss=loss.item(), grad_norm=gradnorm))
                if step in (1, 40, 80):
                    print(f"{variant} step={step} BCE={loss.item():.4f} gradient_norm={gradnorm:.4f}", flush=True)
            train_seconds = time.perf_counter() - train_start
            val_start = time.perf_counter()
            model.eval()
            with torch.inference_mode():
                outputs = [model(batch_graphs([graphs[i] for i in idx]), extra[idx])
                           for idx in batches(val, cfg["batch_size"])]
                logits = torch.cat(outputs)
                val_loss = loss_fn(logits, y[val]).item()
                prob = logits.sigmoid().numpy()
            assert prob.shape == (len(val),) and np.isfinite(prob).all()
            assert np.all((prob >= 0) & (prob <= 1)) and np.isfinite(val_loss)
            val_auc = roc_auc_score(y[val].numpy(), prob)
            val_seconds = time.perf_counter() - val_start
            updates = {name: (p-before_fit[name]).detach().norm().item() for name, p in model.named_parameters()}
            if not all(np.isfinite(v) and v > 0 for v in updates.values()):
                raise ValueError("A parameter tensor was not updated")
            assert opt.param_groups[0]["lr"] == cfg["lr"]
            checkpoint = dict(variant=variant, seed=cfg["seed"], split=split, properties=props,
                hidden=cfg["hidden"], depth=cfg["depth"], scaler_mean=scaler.mean_.tolist(),
                scaler_scale=scaler.scale_.tolist(), train_ids=train_ids, validation_ids=val_ids,
                state_dict=model.state_dict(), epoch=1, scope="functional smoke only")
            torch.save(checkpoint, tmp/f"{variant}.pt")
            probabilities.append(pd.DataFrame(dict(variant=variant, source_id=val_ids,
                                        y=y[val].numpy().astype(int), prob=prob.astype("float64"))))
            vsteps = [s for s in steps if s["variant"] == variant]
            row = dict(variant=variant, n_train=len(train), n_val=len(val), extra_features=extra.shape[1],
                n_parameters=sum(p.numel() for p in model.parameters()), train_steps=len(vsteps),
                train_order_sha256=order_hash, train_bce=total_loss/len(train), val_bce=val_loss, val_auc=val_auc,
                grad_norm_min=min(s["grad_norm"] for s in vsteps), grad_norm_max=max(s["grad_norm"] for s in vsteps),
                train_seconds=train_seconds, val_seconds=val_seconds, epoch_seconds=train_seconds+val_seconds,
                memory_high_water_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                updates_l2=updates, optimizer=opt.__class__.__name__, lr=opt.param_groups[0]["lr"])
            records.append(row)
            print(f"{variant} complete, train+validation {row['epoch_seconds']:.2f}s AUC={val_auc:.5f}", flush=True)
        pd.concat(probabilities, ignore_index=True).to_csv(tmp/"validation.tsv", sep="\t", index=False)
        pd.DataFrame(steps).to_csv(tmp/"steps.tsv", sep="\t", index=False)
        meta = dict(stage="functional_smoke", runs=records, preparation_seconds=prep_seconds,
            elapsed_seconds=time.perf_counter()-start, device="cpu", threads=torch.get_num_threads(),
            interop_threads=torch.get_num_interop_threads(), affinity=sorted(os.sched_getaffinity(0)),
            cuda_visible=os.getenv("CUDA_VISIBLE_DEVICES"), executable=sys.executable,
            python=platform.python_version(), torch=torch.__version__, rdkit=rdBase.rdkitVersion,
            numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__,
            source_table_sha256=digest(table), fingerprint_sha256=digest(cache), config_sha256=digest(CONFIG),
            graph_code_sha256=digest(Path(__file__).with_name("dmpnn.py")), driver_sha256=digest(Path(__file__)))
        (tmp/"metrics.json").write_text(json.dumps(meta, indent=2)+"\n")
        for path in tmp.iterdir():
            path.replace(OUT/path.name)


if __name__ == "__main__":
    run()
