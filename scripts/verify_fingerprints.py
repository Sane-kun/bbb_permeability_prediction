"""Independently regenerate Morgan bits from the frozen parent SMILES."""
import csv
import hashlib
import json
import logging
from pathlib import Path
import shlex
import sys
import time
from datetime import datetime, timezone

import numpy as np
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdMolDescriptors

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "data/molecules_and_splits.tsv"
CACHE = ROOT / "cache/fp.npz"
REPORT = ROOT / "results/data_audit/fingerprint_check.json"


def verify(result):
    result.update(table_sha256=hashlib.sha256(TABLE.read_bytes()).hexdigest(),
                  cache_sha256=hashlib.sha256(CACHE.read_bytes()).hexdigest())
    with TABLE.open(encoding="utf-8", newline="") as handle:
        molecules = [(int(row["source_id"]), row["parent"])
                     for row in csv.DictReader(handle, delimiter="\t")]
    ids = np.array([source_id for source_id, _ in molecules])
    with np.load(CACHE, allow_pickle=False) as cache:
        if set(cache.files) != {"source_id", "fp"}:
            raise ValueError(f"Unexpected NPZ keys: {cache.files}")
        stored_ids, bits = cache["source_id"], cache["fp"]
    if (stored_ids.dtype.kind not in "iu" or len(np.unique(ids)) != len(ids)
            or not np.array_equal(stored_ids, ids)):
        raise ValueError("Invalid, duplicated or misordered source IDs")
    if bits.shape != (len(ids), 2048) or bits.dtype != np.uint8 or (bits > 1).any():
        raise ValueError("Cache has invalid dimensions, type or non-binary values")

    rdBase.LogToPythonLogger()
    logging.getLogger("rdkit").addFilter(
        lambda record: "DEPRECATION WARNING: please use MorganGenerator" not in record.getMessage())
    disagreements = []
    n_bit_differences = 0
    for i, (source_id, smiles) in enumerate(molecules):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Cannot parse parent for source_id={source_id}")
        regenerated = rdMolDescriptors.GetMorganFingerprintAsBitVect(
            mol, radius=2, nBits=2048, useChirality=False, useFeatures=False,
            useBondTypes=True, includeRedundantEnvironments=False)
        expected = np.zeros(2048, dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(regenerated, expected)
        n_diff = np.count_nonzero(expected != bits[i])
        if n_diff:
            disagreements.append(source_id)
            n_bit_differences += n_diff

    result.update(rows=len(ids), source_id_order_matches=True, keys=["source_id", "fp"],
                  dimensions=list(bits.shape), dtype=str(bits.dtype), binary=True,
                  differing_rows=len(disagreements), differing_bits=int(n_bit_differences),
                  first_mismatched_ids=disagreements[:10], checked_bits=int(bits.size),
                  on_bits=int(bits.sum()))
    if disagreements:
        raise ValueError(f"Fingerprint differences in {len(disagreements)} molecules")


if __name__ == "__main__":
    started = time.perf_counter()
    result = dict(started_utc=datetime.now(timezone.utc).isoformat(),
                  cwd=str(Path.cwd()), command=shlex.join([sys.executable, *sys.argv]),
                  rdkit=rdBase.rdkitVersion, numpy=np.__version__,
                  independent_api="GetMorganFingerprintAsBitVect",
                  radius=2, nBits=2048, useChirality=False, useFeatures=False,
                  useBondTypes=True, includeRedundantEnvironments=False)
    try:
        verify(result)
        result["status"] = "PASS"
    except Exception as exc:
        result.update(status="FAIL", error=repr(exc))
        raise
    finally:
        result["elapsed_seconds"] = round(time.perf_counter() - started, 4)
        message = json.dumps(result, indent=2, ensure_ascii=False)
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(message + "\n", encoding="utf-8")
        print(message)
