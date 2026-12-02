"""Generate held-out probabilities from the frozen model manifest, without fitting."""
import json
import os
import platform
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
import sklearn
import torch
from threadpoolctl import threadpool_limits

from dmpnn import DMPNN, batch_graphs, make_graph
from train_logistic import digest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/predictions"
CONFIG = ROOT / "config/test_evaluation.json"
PROPERTIES = ["MW", "cLogP", "TPSA", "HBD", "HBA", "rotatable"]


def classical_predict(kind, bundle, frame, bits):
    raw = frame[PROPERTIES]
    if kind == "LR":
        x = csr_matrix(bundle["scaler"].transform(raw))
    elif kind == "RF":
        x = np.ascontiguousarray(raw.to_numpy(), dtype=np.float32)
    else:
        raise ValueError(kind)
    if bundle["variant"] == "morgan":
        x = hstack([csr_matrix(x), csr_matrix(bits)], format="csr", dtype=x.dtype)
    estimator = bundle["model"]
    assert estimator.classes_.tolist() == [0, 1]
    return estimator.predict_proba(x)[:, 1]


@torch.inference_mode()
def graph_predict(bundle, frame, bits, graph_batches):
    z = (frame[PROPERTIES].to_numpy() - bundle["scaler_mean"]) / bundle["scaler_scale"]
    extra = z if bundle["variant"] == "base" else np.column_stack([z, bits])
    extra = torch.from_numpy(extra.astype(np.float32))
    model = DMPNN(extra.shape[1], hidden=bundle["hidden"], depth=bundle["depth"])
    model.load_state_dict(bundle["state_dict"], strict=True)
    model.eval()
    logits = [model(graph, extra[start:start+64]) for start, graph in graph_batches]
    return torch.cat(logits).sigmoid().numpy().astype(np.float64)


def run():
    start = time.perf_counter()
    cfg = json.loads(CONFIG.read_text())
    manifest = ROOT / "logs/prescore_model_manifest.tsv"
    table = ROOT / "data/molecules_and_splits.tsv"
    cache = ROOT / "cache/fp.npz"
    for path, key in [(manifest, "manifest_sha256"), (table, "source_table_sha256"),
                      (cache, "fingerprint_sha256")]:
        assert digest(path) == cfg[key], path
    read = dict(sep="\t", float_precision="round_trip", keep_default_na=False)
    frozen = pd.read_csv(table, **read)
    locked = pd.read_csv(manifest, **read)
    assert locked.model_path.is_unique and len(locked) == 28
    for r in locked.itertuples():
        assert digest(ROOT / r.model_path) == r.sha256, r.model_path
    with np.load(cache, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["source_id"], frozen.source_id)
        fp = saved["fp"]
    primary, sensitivity = [], []
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1, user_api="blas"):
        for split, entries in locked.groupby("split"):
            mask = frozen[split].eq("test")
            frame = frozen.loc[mask].reset_index(drop=True)
            bits = fp[mask]
            graphs = [make_graph(s) for s in frame.parent]
            batches = [(i, batch_graphs(graphs[i:i+64])) for i in range(0, len(graphs), 64)]
            for r in entries.itertuples():
                path = ROOT / r.model_path
                bundle = (torch.load(path, map_location="cpu", weights_only=True) if r.model == "D-MPNN"
                          else joblib.load(path))
                assert bundle["properties"] == PROPERTIES and len(frame) == r.n_test
                assert (bundle["split"], bundle["variant"], bundle["seed"]) == (split, r.variant, r.seed)
                assert bundle["cache_sha256"] == cfg["fingerprint_sha256"]
                assert bundle["table_sha256"] == cfg["source_table_sha256"]
                if "train_ids" in bundle:
                    np.testing.assert_array_equal(bundle["train_ids"], frozen.loc[frozen[split].eq("train"), "source_id"])
                prob = (graph_predict(bundle, frame, bits, batches) if r.model=="D-MPNN"
                        else classical_predict(r.model, bundle, frame, bits))
                assert prob.shape == (r.n_test,) and np.isfinite(prob).all() and np.all((prob>=0)&(prob<=1))
                block = pd.DataFrame(dict(split=split, model=r.model, variant=r.variant, seed=r.seed,
                    source_id=frame.source_id, scaffold=frame.scaffold, y=frame.label.eq(cfg["positive_label"]).astype(int),
                    prob=prob, model_path=r.model_path))
                for role in r.roles.split(","):
                    if role == "primary":
                        primary.append(block)
                    else:
                        assert r.model == "RF" and role == bundle["rule"]
                        sensitivity.append(block.assign(rule=role))
    OUT.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=OUT) as d:
        stage = Path(d)
        metadata = {}
        for name, blocks, n, expected in [("test_primary", primary, 22, 34336), ("test_rf_sensitivity", sensitivity, 12, 18728)]:
            frame = pd.concat(blocks, ignore_index=True)
            assert len(blocks)==n and len(frame)==expected
            keys = ["split","model","variant","seed","source_id"] + (["rule"] if name.endswith("sensitivity") else [])
            assert not frame.duplicated(keys).any()
            dest = stage / (name + ".tsv")
            frame.to_csv(dest, sep="\t", index=False)
            metadata[name] = dict(rows=len(frame), scoring_groups=n, sha256=digest(dest))
        metadata.update(unique_artifacts=len(locked), config_sha256=digest(CONFIG),
                        manifest_sha256=digest(manifest), script_sha256=digest(Path(__file__)),
                        seconds=time.perf_counter()-start, device="cpu", cpu_threads=torch.get_num_threads(),
                        python=platform.python_version(), executable=sys.executable, torch=str(torch.__version__),
                        sklearn=sklearn.__version__, numpy=np.__version__, affinity=sorted(os.sched_getaffinity(0)))
        (stage/"scoring.json").write_text(json.dumps(metadata, indent=2)+"\n")
        for path in stage.iterdir():
            path.replace(OUT/path.name)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    run()
