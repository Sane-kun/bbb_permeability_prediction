"""Independently reload the two one-epoch CPU checkpoints on split_1 validation."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem

from dmpnn import DMPNN, batch_graphs, make_graph
from verify_logistic import PROPERTIES, ROOT, auc, digest, require

OUT = ROOT / "results/training/dmpnn_smoke"
THREADS = 2
ATOL = 2e-6


def read_tsv(path):
    return pd.read_csv(path, sep="\t", keep_default_na=False, float_precision="round_trip")


def reference_logit(model, g, extra, omit_reverse=True):
    """Explicitly enumerate edges ending at u for each message u -> v."""
    src, dst = g.src.tolist(), g.dst.tolist()
    edge_features = torch.cat((g.atoms[g.src], g.bonds), dim=1)
    initial = model.edge_input(edge_features).relu()
    h = initial
    zero = initial.new_zeros(initial.shape[1])
    for _ in range(model.depth - 1):
        updates = []
        for u, v in zip(src, dst):
            predecessors = [i for i, (a, b) in enumerate(zip(src, dst))
                            if b == u and (a != v or not omit_reverse)]
            updates.append(h[predecessors].sum(dim=0) if predecessors else zero)
        if updates:
            h = (initial + model.edge_update(torch.stack(updates))).relu()
    messages = []
    for node in range(len(g.atoms)):
        incoming = [i for i, b in enumerate(dst) if b == node]
        messages.append(h[incoming].sum(dim=0) if incoming else zero)
    atom_input = torch.cat((g.atoms, torch.stack(messages)), dim=1)
    pooled = model.atom_output(atom_input).relu().mean(dim=0)
    return model.predictor(torch.cat([pooled, extra])).squeeze()


def graph_checks(model, width):
    # Technical fixtures with distinct chemistry and a stereocentre; no target labels.
    smiles = "F[C@H](O)C[SiH2]N"
    molecule = Chem.MolFromSmiles(smiles)
    permuted = Chem.RenumberAtoms(molecule, list(reversed(range(molecule.GetNumAtoms()))))
    ordered = Chem.MolToSmiles(permuted, canonical=False, isomericSmiles=True)
    require(ordered != smiles, "Renumbering fixture did not change atom order")
    graphs = [make_graph("[Xe]"), make_graph(smiles), make_graph(ordered)]
    original, reordered = graphs[1:]
    require(not torch.equal(original.atoms, reordered.atoms), "Atom order unchanged")
    require(graphs[0].atoms.shape[0] == 1 and graphs[0].src.numel() == 0, "Isolated atom lost")
    extra = torch.zeros((3, width))
    extra[:, :6] = torch.tensor([0.1, -0.3, 0.05, 0.7, -0.2, 0.4])
    if width > 6:
        extra[:, 13] = 1.0
    packed = batch_graphs(graphs)
    edges = torch.arange(len(packed.src))
    require(torch.equal(packed.rev[packed.rev], edges) and
            torch.equal(packed.src[packed.rev], packed.dst) and
            torch.equal(packed.dst[packed.rev], packed.src) and
            torch.equal(packed.molecule[packed.src], packed.molecule[packed.dst]),
            "Reverse edge indices or molecule boundaries differ")
    batched = model(packed, extra)
    singles = torch.cat([model(batch_graphs([g]), extra[j:j+1]) for j, g in enumerate(graphs)])
    explicit = torch.stack([reference_logit(model, g, extra[j]) for j, g in enumerate(graphs)])
    torch.testing.assert_close(batched, singles, rtol=0, atol=ATOL)
    torch.testing.assert_close(batched, explicit, rtol=0, atol=ATOL)
    torch.testing.assert_close(batched[1], batched[2], rtol=0, atol=ATOL)
    allowing_reverse = reference_logit(model, original, extra[1], omit_reverse=False)
    reverse_control_diff = abs((explicit[1] - allowing_reverse).item())
    require(reverse_control_diff > ATOL, "Fixture did not distinguish reverse-edge inclusion")
    return dict(isolated_atom_without_edges=True, renumbered_smiles=ordered,
                permutation_logit_difference=abs((batched[1] - batched[2]).item()),
                batch_single_max_abs_logit_difference=(batched - singles).abs().max().item(),
                explicit_nonbacktracking_mean_pool_max_abs_logit_difference=(batched - explicit).abs().max().item(),
                reverse_including_control_logit_difference=reverse_control_diff)


def verify():
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    frozen_path = ROOT / "data/molecules_and_splits.tsv"
    cache_path = ROOT / "cache/fp.npz"
    data = read_tsv(frozen_path)
    train = data.split_1.eq("train")
    validation = data.split_1.eq("validation")
    require(set(data.loc[train, "scaffold"]).isdisjoint(data.loc[validation, "scaffold"]),
            "Train/validation scaffolds overlap")
    train_data = data.loc[train]
    val_data = data.loc[validation]
    tr_props = train_data[PROPERTIES].to_numpy(dtype=np.float64)
    tr_mean, tr_std = tr_props.mean(axis=0), tr_props.std(ddof=0, axis=0)
    require((tr_std > 0).all() and data.source_id.is_unique, "Frozen inputs invalid")
    z = ((val_data[PROPERTIES].to_numpy(dtype=np.float64) - tr_mean) / tr_std).astype(np.float32)
    y = val_data.label.map({"BBB+": 1, "BBB-": 0}).to_numpy()
    require(set(y) == {0, 1}, "Unexpected class or mapping")
    with np.load(cache_path, allow_pickle=False) as cache:
        require(np.array_equal(cache["source_id"], data.source_id), "Fingerprint IDs differ")
        bits = cache["fp"][validation.to_numpy()]
    require(bits.dtype == np.uint8 and bits.shape == (len(y), 2048) and (bits <= 1).all(),
            "Invalid fingerprint matrix")
    graphs = [make_graph(smiles) for smiles in val_data.parent]
    predictions = read_tsv(OUT / "validation.tsv")
    require(set(predictions.variant) == {"base", "morgan"}, "Unexpected validation versions")
    metrics = json.loads((OUT / "metrics.json").read_text())
    recorded = {r["variant"]: r for r in metrics["runs"]}
    require(set(recorded) == {"base", "morgan"}, "Missing run metrics")
    result = {}
    for variant in ("base", "morgan"):
        path = OUT / f"{variant}.pt"
        ckpt = torch.load(path, weights_only=True, map_location="cpu")
        require(np.array_equal(ckpt["train_ids"], train_data.source_id)
                and np.array_equal(ckpt["validation_ids"], val_data.source_id)
                and ckpt["variant"] == variant and ckpt["seed"] == 11 and ckpt["epoch"] == 1
                and ckpt["split"] == "split_1"
                and list(ckpt["properties"]) == PROPERTIES and ckpt["hidden"] == 256
                and ckpt["depth"] == 3, f"{variant}: checkpoint metadata differ")
        np.testing.assert_allclose(ckpt["scaler_mean"], tr_mean, rtol=1e-7, atol=1e-10)
        np.testing.assert_allclose(ckpt["scaler_scale"], tr_std, rtol=1e-7, atol=1e-10)
        extra = torch.from_numpy(z if variant == "base" else np.column_stack([z, bits]))
        model = DMPNN(extra_dim=extra.shape[1], hidden=256, depth=3)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        model.eval()
        require(all(torch.isfinite(x).all().item() for x in model.parameters()), "Nonfinite parameters")
        with torch.inference_mode():
            chunks = []
            for i in range(0, len(y), 64):
                batch = batch_graphs(graphs[i:i+64])
                logits = model(batch, extra[i:i+64]).reshape(-1)
                chunks.append(torch.sigmoid(logits).numpy())
            probs = np.concatenate(chunks)
            checks = graph_checks(model, extra.shape[1])
        saved = predictions.loc[predictions.variant.eq(variant)]
        require(np.array_equal(saved.source_id, val_data.source_id) and np.array_equal(saved.y, y),
                f"{variant}: validation IDs/labels/order differ")
        require(np.isfinite(probs).all() and np.isfinite(saved.prob).all()
                and saved.prob.between(0, 1).all(), f"{variant}: invalid probabilities")
        np.testing.assert_allclose(probs, saved.prob, atol=ATOL, rtol=0, err_msg=variant)
        rank_auc, stored_auc = auc(y, probs), auc(y, saved.prob.to_numpy())
        np.testing.assert_allclose([rank_auc, stored_auc], recorded[variant]["val_auc"], rtol=0, atol=1e-12)
        result[variant] = dict(checkpoint_sha256=digest(path), reloaded_rank_auc=rank_auc,
                               saved_rank_auc=stored_auc, max_probability_difference=float(
                                   np.abs(probs - saved.prob.to_numpy()).max()),
                               graph_checks=checks)
    return dict(models=result, device="cpu", torch_threads=THREADS, torch_version=str(torch.__version__),
                train_rows=len(train_data), validation_rows=len(y), validation_positive=int(sum(y)),
                validation_prediction_rows=len(predictions), atol=ATOL,
                frozen_sha256=digest(frozen_path), cache_sha256=digest(cache_path),
                validation_sha256=digest(OUT / "validation.tsv"))


if __name__ == "__main__":
    started = time.perf_counter()
    report = dict(python=sys.executable)
    try:
        report.update(verify())
        report["status"] = "PASS"
    except Exception as exc:
        report.update(status="FAIL", error=repr(exc))
        raise
    finally:
        report["elapsed_seconds"] = round(time.perf_counter() - started, 4)
        output = json.dumps(report, indent=2)
        (OUT / "verification.json").write_text(output + "\n", encoding="utf-8")
        print(output)
