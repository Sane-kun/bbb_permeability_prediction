"""Prepare B3DB molecules and three fixed, scaffold-disjoint test panels."""
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from rdkit import Chem, rdBase
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

ROOT = Path(__file__).resolve().parent / "data"
SOURCE = ROOT / "B3DB_classification.tsv"
SEED = 20261127


def write_rows(name, rows):
    with (ROOT / name).open("w", newline="", encoding="utf-8") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def balanced_buckets(records):
    # Greedily balance counts of each label, with whole scaffolds indivisible.
    groups = defaultdict(Counter)
    totals = Counter()
    for row in records:
        groups[row["scaffold"]][row["label"]] += 1
        totals[row["label"]] += 1
    rng = random.Random(SEED)
    scaffolds = sorted(groups)
    rng.shuffle(scaffolds)
    scaffolds.sort(key=lambda s: sum(groups[s].values()), reverse=True)
    bins = [Counter() for _ in range(10)]
    bucket = {}
    for scaffold in scaffolds:
        counts = groups[scaffold]
        def cost(i):
            return sum((2 * bins[i][k] * v + v * v) / totals[k] ** 2
                       for k, v in counts.items())
        order = list(range(10))
        rng.shuffle(order)
        i = min(order, key=cost)
        bins[i].update(counts)
        bucket[scaffold] = i
    return bucket


def prepare():
    with SOURCE.open(encoding="utf-8-sig", newline="") as src:
        rows = list(csv.DictReader(src, delimiter="\t"))
    assert len({row["NO."] for row in rows}) == len(rows)
    by_parent = defaultdict(list)
    audit = []
    for row in rows:
        label = row["BBB+/BBB-"]
        assert label in {"BBB+", "BBB-"}
        entry = dict(source_id=row["NO."], smiles=row["SMILES"], label=label,
                     parent="", status="")
        audit.append(entry)
        mol = Chem.MolFromSmiles(row["SMILES"])
        if mol is None:
            entry["status"] = "parse_failed"
            continue
        parent = rdMolStandardize.ChargeParent(mol)
        key = Chem.MolToSmiles(parent, isomericSmiles=True)
        if not key:
            raise ValueError(f"Empty parent for {row['NO.']}")
        entry["parent"] = key
        by_parent[key].append(entry)

    records = []
    for key, entries in by_parent.items():
        if len({entry["label"] for entry in entries}) > 1:
            for entry in entries:
                entry["status"] = "label_conflict"
            continue
        for i, entry in enumerate(entries):
            entry["status"] = "included" if i == 0 else "duplicate"
        mol = Chem.MolFromSmiles(key)
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        records.append(dict(source_id=entries[0]["source_id"], parent=key,
                            label=entries[0]["label"], scaffold=scaffold or "ACYCLIC",
                            MW=Descriptors.MolWt(mol), cLogP=Crippen.MolLogP(mol),
                            TPSA=rdMolDescriptors.CalcTPSA(mol), HBD=Lipinski.NumHDonors(mol),
                            HBA=Lipinski.NumHAcceptors(mol), rotatable=Lipinski.NumRotatableBonds(mol)))
    bucket = balanced_buckets(records)
    summary = []
    prior_tests = set()
    for split in range(3):
        field = f"split_{split + 1}"
        partitions = defaultdict(list)
        for row in records:
            i = bucket[row["scaffold"]]
            role = "train"
            if i in (2 * split, 2 * split + 1):
                role = "test"
            elif i == 6 + split:
                role = "validation"
            row[field] = role
            partitions[role].append(row)
        seen = set()
        for role in ("train", "validation", "test"):
            members = partitions[role]
            scaffolds = {row["scaffold"] for row in members}
            assert seen.isdisjoint(scaffolds)
            seen.update(scaffolds)
            if role == "test":
                assert prior_tests.isdisjoint(scaffolds)
                prior_tests.update(scaffolds)
            labels = Counter(row["label"] for row in members)
            assert labels["BBB+"] and labels["BBB-"]
            summary.append(dict(split=split + 1, role=role, molecules=len(members),
                                scaffolds=len(scaffolds), positive=labels["BBB+"],
                                negative=labels["BBB-"]))
        assert len(seen) == len(bucket)
    assert len(records) == len({row["parent"] for row in records})
    write_rows("row_audit.tsv", audit)
    write_rows("molecules_and_splits.tsv", records)
    write_rows("split_summary.tsv", summary)
    provenance = dict(source="https://github.com/theochem/B3DB/tree/main/B3DB",
                      sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                      rdkit=rdBase.rdkitVersion, seed=SEED, source_rows=len(rows),
                      status=dict(Counter(row["status"] for row in audit)),
                      scaffolds=len(bucket), acyclic=sum(r["scaffold"] == "ACYCLIC" for r in records))
    (ROOT / "preparation.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    prepare()
