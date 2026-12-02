"""Audit the frozen input, describe the cohort and build one shared Morgan cache."""
from pathlib import Path
from hashlib import sha256
from itertools import combinations
import json
import platform
import sys
import time

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "results/data_audit"
PROPS = ["MW", "cLogP", "TPSA", "HBD", "HBA", "rotatable"]
ROLES = ["train", "validation", "test"]


def write_table(frame, name):
    frame.to_csv(OUT / (name + ".tsv"), sep="\t", index=False)


def load_frozen():
    return pd.read_csv(DATA / "molecules_and_splits.tsv", sep="\t", keep_default_na=False)


def main():
    start = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (ROOT / "cache").mkdir(exist_ok=True)
    prep = json.loads((DATA / "preparation.json").read_text())
    raw_path = DATA / "B3DB_classification.tsv"
    assert sha256(raw_path.read_bytes()).hexdigest() == prep["sha256"]
    raw = pd.read_csv(raw_path, sep="\t", keep_default_na=False)
    audit = pd.read_csv(DATA / "row_audit.tsv", sep="\t", keep_default_na=False)
    data = load_frozen()
    assert raw["NO."].is_unique and audit.source_id.is_unique and data.source_id.is_unique
    assert np.array_equal(raw["NO."], audit.source_id)
    assert np.array_equal(raw.SMILES, audit.smiles) and np.array_equal(raw["BBB+/BBB-"], audit.label)
    assert len(audit) == len(raw) == prep["source_rows"]
    assert audit.status.value_counts().to_dict() == prep["status"]
    kept = audit[audit.status.eq("included")].set_index("source_id").sort_index()
    pd.testing.assert_frame_equal(kept[["label","parent"]], data.set_index("source_id").sort_index()[["label","parent"]])
    assert data.parent.is_unique and data.parent.ne("").all() and data.scaffold.ne("").all()
    retained_labels = data.set_index("parent")["label"]
    duplicates = audit.loc[audit.status.eq("duplicate")]
    assert duplicates.parent.map(retained_labels).eq(duplicates.label).all()
    assert data.label.value_counts().to_dict() == {"BBB+":4955, "BBB-":2847}
    assert np.isfinite(data[PROPS].to_numpy(dtype=float)).all()
    assert prep["acyclic"] == data.scaffold.eq("ACYCLIC").sum()
    assert prep["scaffolds"] == data.scaffold.nunique()
    write_table(audit.status.value_counts().rename_axis("status").reset_index(name="n"), "flow")
    sizes = data.groupby("scaffold").size().reset_index(name="n").sort_values(["n","scaffold"], ascending=[False,True])
    write_table(sizes, "scaffold_sizes")
    summaries = []
    test_groups = []
    for split in range(1,4):
        role = data[f"split_{split}"]
        assert set(role) == set(ROLES)
        groups = {r: set(data.loc[role.eq(r),"scaffold"]) for r in ROLES}
        parents = {r: set(data.loc[role.eq(r),"parent"]) for r in ROLES}
        for a,b in combinations(ROLES,2):
            assert not (groups[a] & groups[b] or parents[a] & parents[b])
        test_groups.append(groups["test"])
        for r in ROLES:
            labels = data.loc[role.eq(r),"label"]
            summaries.append(dict(split=split,role=r,molecules=len(labels),scaffolds=len(groups[r]),
                                  positive=(labels=="BBB+").sum(),negative=(labels=="BBB-").sum()))
    assert not any(a & b for a,b in combinations(test_groups,2))
    summary = pd.DataFrame(summaries)
    pd.testing.assert_frame_equal(summary, pd.read_csv(DATA/"split_summary.tsv", sep="\t"))
    write_table(summary.assign(positive_fraction=summary.positive/summary.molecules), "splits")
    dev = data.loc[data.split_1.ne("test"), ["source_id","label"]+PROPS]
    write_table(dev, "development_properties")
    properties = []
    for label, grp in dev.groupby("label"):
        for prop in PROPS:
            q1, med, q3 = grp[prop].quantile([.25,.5,.75])
            properties.append(dict(label=label,property=prop,n=len(grp),median=med,q1=q1,q3=q3,iqr=q3-q1))
    write_table(pd.DataFrame(properties), "development_quantiles")

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False,
                                                            countSimulation=False, useBondTypes=True)
    bits = np.empty((len(data),2048), dtype=np.uint8)
    rebuilt_scaffolds = []
    for i, smiles in enumerate(data.parent):
        mol = Chem.MolFromSmiles(smiles)
        assert mol is not None, (data.source_id.iloc[i],smiles)
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        rebuilt_scaffolds.append(scaffold or "ACYCLIC")
        bits[i] = generator.GetFingerprintAsNumPy(mol)
    scaffold_match = data.scaffold.eq(rebuilt_scaffolds)
    if not scaffold_match.all():
        raise ValueError(f"Recomputed scaffolds differ for source_id {data.loc[~scaffold_match, 'source_id'].tolist()}")
    assert bits.max()==1 and bits.min()==0 and bits.any(axis=1).all()
    target = ROOT / "cache/fp.npz"
    tmp = target.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, source_id=data.source_id.to_numpy(dtype=np.int64), fp=bits)
    tmp.replace(target)
    with np.load(target) as saved:
        assert np.array_equal(saved["fp"],bits) and np.array_equal(saved["source_id"],data.source_id)
    record = dict(raw_sha256=prep["sha256"], formal_input_sha256=sha256((DATA/"molecules_and_splits.tsv").read_bytes()).hexdigest(),
                  raw_rows=len(raw), labels=data.label.value_counts().to_dict(), scaffolds=len(sizes), acyclic=prep["acyclic"],
                  input_rdkit=prep["rdkit"], cache_rdkit=rdBase.rdkitVersion, python=platform.python_version(),
                  executable=sys.executable, pandas=pd.__version__, numpy=np.__version__, cache_sha256=sha256(target.read_bytes()).hexdigest(),
                  fp_generator=generator.GetInfoString(), fingerprint_shape=list(bits.shape), dtype=str(bits.dtype),
                  scaffold_size_summary=sizes.n.describe().to_dict(), singleton_scaffolds=int(sizes.n.eq(1).sum()),
                  recomputed_scaffolds_matching=int(scaffold_match.sum()), same_label_duplicates=len(duplicates),
                  finite_property_values=int(data[PROPS].size), seconds=time.perf_counter()-start)
    (OUT/"audit.json").write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps(record,indent=2))


if __name__=="__main__":
    main()
