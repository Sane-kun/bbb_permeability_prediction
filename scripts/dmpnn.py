"""Directed-bond message passing for a binary molecular classifier.

make_graph encodes a sanitized parent SMILES on CPU. Atom features are one-hot
atomic number (1..118), total degree (0..5), formal charge (-2..2), total H
count (0..4), hybridization and RDKit CIP stereolabel, plus aromaticity and
atomic mass / 100. Bonds encode type, conjugation, ring membership and stereo.
Each categorical block has an explicit unknown bucket. No learned vocabulary
or dataset statistics enter the graph encoding.

Depth includes directed-edge initialization: depth=3 initializes each edge
from its source atom and bond, then makes two non-backtracking updates with
shared weights. Incoming edge states are summed at destination atoms. Atom
states are averaged over each molecule before the extra features are joined.
"""
from dataclasses import dataclass
from typing import Sequence

import torch
from rdkit import Chem
from torch import Tensor, nn


def _categories(values):
    return {value: i for i, value in enumerate(values)}


ATOMIC_NUMBER = _categories(range(1, 119))
DEGREE = _categories(range(6))
CHARGE = _categories(range(-2, 3))
HYDROGENS = _categories(range(5))
HYBRID = _categories(("UNSPECIFIED", "S", "SP", "SP2", "SP3", "SP2D", "SP3D", "SP3D2"))
CIP = _categories(("unassigned", "R", "S", "r", "s"))
BOND_TYPE = _categories(("SINGLE", "DOUBLE", "TRIPLE", "AROMATIC", "DATIVE"))
BOND_STEREO = _categories(("STEREONONE", "STEREOANY", "STEREOZ", "STEREOE",
                           "STEREOCIS", "STEREOTRANS", "STEREOATROPCW", "STEREOATROPCCW"))
ATOM_DIM = sum(len(c) + 1 for c in (ATOMIC_NUMBER, DEGREE, CHARGE, HYDROGENS, HYBRID, CIP)) + 2
BOND_DIM = len(BOND_TYPE) + len(BOND_STEREO) + 4


def _one_hot(value, categories):
    features = [0.] * (len(categories) + 1)
    features[categories.get(value, len(categories))] = 1.
    return features


def _atom_features(atom):
    if atom.HasProp("_CIPCode"):
        cip = atom.GetProp("_CIPCode")
    elif atom.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED:
        cip = "unassigned"
    else:
        cip = "other"
    return (_one_hot(atom.GetAtomicNum(), ATOMIC_NUMBER)
            + _one_hot(atom.GetTotalDegree(), DEGREE)
            + _one_hot(atom.GetFormalCharge(), CHARGE)
            + _one_hot(atom.GetTotalNumHs(includeNeighbors=True), HYDROGENS)
            + _one_hot(str(atom.GetHybridization()), HYBRID)
            + _one_hot(cip, CIP)
            + [float(atom.GetIsAromatic()), atom.GetMass() / 100.])


def _bond_features(bond):
    return (_one_hot(str(bond.GetBondType()), BOND_TYPE)
            + _one_hot(str(bond.GetStereo()), BOND_STEREO)
            + [float(bond.GetIsConjugated()), float(bond.IsInRing())])


@dataclass
class Graph:
    atoms: Tensor
    bonds: Tensor
    src: Tensor
    dst: Tensor
    rev: Tensor


@dataclass
class Batch(Graph):
    molecule: Tensor
    sizes: Tensor


def make_graph(smiles: str) -> Graph:
    """Use both orientations of every bond and preserve isolated atoms."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Cannot build a nonempty molecule from {smiles!r}")
    atoms = torch.tensor([_atom_features(a) for a in mol.GetAtoms()], dtype=torch.float32)
    bonds, src, dst = [], [], []
    for bond in mol.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        features = _bond_features(bond)
        src.extend((u, v))
        dst.extend((v, u))
        bonds.extend((features, features))
    return Graph(atoms, torch.tensor(bonds, dtype=torch.float32).reshape(-1, BOND_DIM),
                 torch.tensor(src, dtype=torch.long), torch.tensor(dst, dtype=torch.long),
                 torch.arange(len(src), dtype=torch.long) ^ 1)


def batch_graphs(graphs: Sequence[Graph]) -> Batch:
    """Concatenate CPU molecular graphs with independent atom and edge indices."""
    if not graphs:
        raise ValueError("An empty list is not a molecular batch")
    src, dst, rev, membership = [], [], [], []
    atom_offset = edge_offset = 0
    for i, graph in enumerate(graphs):
        src.append(graph.src + atom_offset)
        dst.append(graph.dst + atom_offset)
        rev.append(graph.rev + edge_offset)
        n = graph.atoms.shape[0]
        membership.append(torch.full((n,), i, dtype=torch.long))
        atom_offset += n
        edge_offset += graph.src.numel()
    sizes = torch.tensor([g.atoms.shape[0] for g in graphs], dtype=torch.long)
    return Batch(torch.cat([g.atoms for g in graphs]), torch.cat([g.bonds for g in graphs]),
                 torch.cat(src), torch.cat(dst), torch.cat(rev), torch.cat(membership), sizes)


class DMPNN(nn.Module):
    """Return one unnormalized BBB+ logit per molecule; BCEWithLogitsLoss is external."""

    def __init__(self, extra_dim: int, hidden: int = 256, depth: int = 3):
        super().__init__()
        if depth < 1 or hidden < 1 or extra_dim < 1:
            raise ValueError("depth, hidden, and extra_dim must be positive")
        self.depth = depth
        self.extra_dim = extra_dim
        self.edge_input = nn.Linear(ATOM_DIM + BOND_DIM, hidden, bias=False)
        self.edge_update = nn.Linear(hidden, hidden, bias=False)
        self.atom_output = nn.Linear(ATOM_DIM + hidden, hidden)
        self.predictor = nn.Sequential(nn.Linear(hidden + extra_dim, hidden),
                                       nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, batch: Batch, extra: Tensor) -> Tensor:
        if extra.shape != (batch.sizes.numel(), self.extra_dim):
            raise ValueError(f"Unexpected extra feature shape {tuple(extra.shape)}")
        edge_input = torch.cat((batch.atoms[batch.src], batch.bonds), dim=1)
        initial = self.edge_input(edge_input).relu()
        state = initial
        n_atoms = batch.atoms.shape[0]
        for _ in range(self.depth - 1):
            incoming = state.new_zeros((n_atoms, state.shape[1])).index_add_(0, batch.dst, state)
            nonbacktracking = incoming[batch.src] - state[batch.rev]
            state = (initial + self.edge_update(nonbacktracking)).relu()
        incoming = state.new_zeros((n_atoms, state.shape[1])).index_add_(0, batch.dst, state)
        atoms = self.atom_output(torch.cat((batch.atoms, incoming), dim=1)).relu()
        pooled = atoms.new_zeros((batch.sizes.numel(), atoms.shape[1]))
        pooled.index_add_(0, batch.molecule, atoms)
        pooled = pooled / batch.sizes[:, None]
        return self.predictor(torch.cat((pooled, extra), dim=1)).squeeze(-1)
