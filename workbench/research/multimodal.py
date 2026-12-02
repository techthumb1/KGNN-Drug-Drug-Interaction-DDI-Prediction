"""Independent CSK-inspired variant, not a reproduction of the authors' architecture.

Atom messages, BRICS fragment fingerprints and source-backed non-DDI context remain
separate tokens. Cross-attention therefore operates over multiple keys.
"""

import torch
from rdkit import Chem
from rdkit.Chem import BRICS, rdFingerprintGenerator
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import GINEConv

FP_SIZE = 1024
fingerprinter = rdFingerprintGenerator.GetMorganGenerator(
    radius=2, fpSize=FP_SIZE, includeChirality=True
)


def molecule(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("Invalid or empty SMILES; molecule coverage must not be silently dropped")
    mol = Chem.MolFromSmiles(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True))
    atom = torch.tensor(
        [
            [
                a.GetAtomicNum() / 100,
                a.GetDegree() / 6,
                a.GetFormalCharge() / 4,
                float(a.GetIsAromatic()),
                int(a.GetChiralTag()) / 3,
                a.GetTotalNumHs() / 4,
            ]
            for a in mol.GetAtoms()
        ],
        dtype=torch.float32,
    )
    edges, features = [], []
    for b in mol.GetBonds():
        feature = [
            b.GetBondTypeAsDouble() / 3,
            float(b.GetIsConjugated()),
            float(b.IsInRing()),
            int(b.GetStereo()) / 6,
        ]
        edges += [
            [b.GetBeginAtomIdx(), b.GetEndAtomIdx()],
            [b.GetEndAtomIdx(), b.GetBeginAtomIdx()],
        ]
        features += [feature, feature]
    data = Data(
        x=atom,
        edge_index=torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T,
        edge_attr=torch.tensor(features, dtype=torch.float32).reshape(-1, 4),
    )
    fragments = sorted(BRICS.BRICSDecompose(mol)) or [smiles]
    fps = []
    for fragment in fragments:
        part = Chem.MolFromSmiles(fragment)
        if part is None:
            raise ValueError("BRICS returned an invalid fragment")
        fps.append(torch.tensor(fingerprinter.GetFingerprintAsNumPy(part), dtype=torch.float32))
    return (
        data,
        torch.stack(fps),
        torch.tensor(fingerprinter.GetFingerprintAsNumPy(mol), dtype=torch.float32),
    )


class MolecularContextModel(nn.Module):
    def __init__(self, relations, neighbors, labels, hidden=64, mode="combined"):
        super().__init__()
        if mode not in {"combined", "molecule", "context"}:
            raise ValueError("Unknown modality ablation")
        self.mode = mode
        self.atoms = nn.Linear(6, hidden)
        self.bonds = nn.Linear(4, hidden)
        self.messages = nn.ModuleList(
            [
                GINEConv(
                    nn.Sequential(
                        nn.Linear(hidden, hidden * 2), nn.SiLU(), nn.Linear(hidden * 2, hidden)
                    )
                )
                for _ in range(3)
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(3)])
        self.motifs = nn.Linear(FP_SIZE, hidden)
        self.relations = nn.Embedding(relations + 1, hidden)
        self.neighbors = nn.Embedding(neighbors + 1, hidden)
        self.cross = nn.MultiheadAttention(hidden, 4, batch_first=True)
        self.norm = nn.LayerNorm(hidden)
        self.classifier = nn.Sequential(
            nn.Linear(hidden * 4, hidden * 2),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden * 2, labels),
        )

    def encode(self, graph, motifs, context):
        context_tokens = self.relations(context[:, 0]) + self.neighbors(context[:, 1])
        if self.mode == "context":
            return self.norm(context_tokens.mean(0))
        x, edge = self.atoms(graph.x), self.bonds(graph.edge_attr)
        for message, norm in zip(self.messages, self.norms, strict=True):
            x = norm(x + torch.nn.functional.silu(message(x, graph.edge_index, edge)))
        motif_tokens = self.motifs(motifs)
        keys = (
            motif_tokens if self.mode == "molecule" else torch.cat([motif_tokens, context_tokens])
        )
        attended, _ = self.cross(
            x.unsqueeze(0), keys.unsqueeze(0), keys.unsqueeze(0), need_weights=False
        )
        return self.norm((x + attended.squeeze(0)).mean(0))

    def forward(self, left, right):
        a, b = self.encode(*left), self.encode(*right)
        # Ordered features preserve potentially directional event labels.
        return self.classifier(torch.cat([a, b, a * b, a - b]))


class FingerprintBaseline(nn.Module):
    def __init__(self, labels):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(FP_SIZE * 2, 128), nn.SiLU(), nn.Linear(128, labels))

    def forward(self, left, right):
        return self.net(torch.cat([left, right]))


def prepare(dataset, device="cpu"):
    relations, neighbors = dataset.vocabulary()
    result, fps, identities = {}, {}, {}
    for identifier, drug in dataset.drugs.items():
        graph, motifs, fp = molecule(drug.smiles)
        identity = Chem.MolToSmiles(Chem.MolFromSmiles(drug.smiles), isomericSmiles=True)
        if identity in identities:
            raise ValueError(
                "Multiple drug IDs map to the same molecular identity; merge aliases before splitting"
            )
        identities[identity] = identifier
        context = sorted(
            {
                (relations.get(e.relation, 0), neighbors.get(f"{e.neighbor_type}:{e.neighbor}", 0))
                for e in drug.context
            }
        ) or [(0, 0)]
        result[identifier] = (
            graph.to(device),
            motifs.to(device),
            torch.tensor(context, dtype=torch.long, device=device),
        )
        fps[identifier] = fp.to(device)
    return result, fps, relations, neighbors
