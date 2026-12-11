"""Portable GNN: only NumPy, PyTorch and the Python standard library.

Input files are split by information source. Group A never opens physical
features. Targets are not members of InputDataset or model.forward().
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

groups = tuple("ABCDEF")
contactElements = (8, 7, 9, 16, 17)  # O, N, F, S, Cl
cutoffs = {8: 2.6, 7: 2.6, 9: 2.6, 16: 3.0, 17: 3.0}
nodeDim, edgeDim = 49, 13


def jsonBytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode()


def objectHash(value):
    return hashlib.sha256(jsonBytes(value)).hexdigest()


def fileHash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def readArrays(path, expected):
    with np.load(path, allow_pickle=False) as source:
        if set(source.files) != set(expected):
            raise ValueError(f"Unexpected array fields in {Path(path).name}")
        values = {key: source[key].copy() for key in expected}
    for key, value in values.items():
        if value.dtype.hasobject or not np.isfinite(value).all():
            raise ValueError(f"Nonfinite or object array: {key}")
    return values


def contactAngles(coordinates, contacts):
    """Coordinates: aligned heavy atoms followed by one Li. No energy input."""
    xyz = np.asarray(coordinates, dtype=np.float64)
    contacts = np.asarray(contacts, dtype=bool)
    if xyz.shape != (len(contacts) + 1, 3) or not np.isfinite(xyz).all():
        raise ValueError("Invalid aligned coordinates")
    vectors = xyz[:-1] - xyz[-1]
    radii = np.linalg.norm(vectors, axis=1)
    if (radii <= 0).any():
        raise ValueError("Atom overlaps Li")
    active = np.flatnonzero(contacts)
    pairs = [(int(i), int(j)) for p, i in enumerate(active) for j in active[p + 1 :]]
    cosines = []
    for i, j in pairs:
        value = np.dot(vectors[i], vectors[j]) / (radii[i] * radii[j])
        if not np.isfinite(value) or abs(value) > 1 + 1e-12:
            raise ValueError("Invalid angle cosine")
        cosines.append(value)  # No coordinate/distance clipping.
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2), np.asarray(cosines)


def shuffledContacts(values, assessed, entityId, seed):
    values = np.asarray(values, dtype=bool)
    assessed = np.asarray(assessed, dtype=bool)
    if (values & ~assessed).any():
        raise ValueError("Contact on atom without a reviewed rule")
    key = int(objectHash([entityId, int(seed), "withinMoleculeContactShuffleV1"])[:16], 16)
    generator = np.random.default_rng(key)
    result = values.copy()
    indices = np.flatnonzero(assessed)
    result[indices] = generator.permutation(values[indices])
    return result


class InputDataset:
    def __init__(self, root, group, seed):
        if group not in groups:
            raise ValueError("Unknown experiment group")
        self.root, self.group, self.seed = Path(root), group, seed
        self.records = json.loads((self.root / "records.json").read_text())
        self.base = readArrays(
            self.root / "baseGraphs.npz",
            ["x", "z", "nodePtr", "edgePtr", "edgeIndex", "edgeAttr", "lithiumBase"],
        )
        self.contacts = None
        self.distances = None
        self.angles = None
        if group != "A":
            self.contacts = readArrays(self.root / "contacts.npz", ["contact"])["contact"]
        if group in "DEF":
            self.distances = readArrays(self.root / "distances.npz", ["distance"])["distance"]
        if group == "F":
            self.angles = readArrays(self.root / "angles.npz", ["ptr", "pairs", "cosine"])
        self.validate()

    def validate(self):
        base = self.base
        n = len(self.records)
        ids = [r["entityId"] for r in self.records]
        if not n or len(set(ids)) != n:
            raise ValueError("Missing or duplicate molecule identities")
        for key, end in (("nodePtr", len(base["x"])), ("edgePtr", base["edgeIndex"].shape[1])):
            ptr = base[key]
            if (
                ptr.shape != (n + 1,)
                or ptr.dtype.kind not in "iu"
                or ptr[0] != 0
                or ptr[-1] != end
                or (np.diff(ptr) < (1 if key == "nodePtr" else 0)).any()
            ):
                raise ValueError("Invalid graph offsets")
        if (
            base["x"].shape != (len(base["z"]), 39)
            or base["lithiumBase"].shape != (39,)
            or base["edgeIndex"].shape[0] != 2
            or base["edgeAttr"].shape != (base["edgeIndex"].shape[1], 11)
            or base["edgeIndex"].dtype.kind not in "iu"
        ):
            raise ValueError("Graph shape differs from frozen schema")
        if (base["x"][:, -1] != 0).any() or base["lithiumBase"][-1] != 1:
            raise ValueError("Invalid organic/Li identity")
        for i in range(n):
            start, end = base["nodePtr"][i : i + 2]
            a, b = base["edgePtr"][i : i + 2]
            edges = base["edgeIndex"][:, a:b]
            if edges.size and ((edges < 0).any() or (edges >= end - start).any()):
                raise ValueError("Covalent edge crosses molecule")
            if base["z"][start:end].tolist() != self.records[i]["atomNumbers"]:
                raise ValueError("Atom order differs from record")
        if self.contacts is not None:
            if (
                self.contacts.shape != base["z"].shape
                or not np.isin(self.contacts, [0, 1]).all()
                or (self.contacts.astype(bool) & ~np.isin(base["z"], contactElements)).any()
            ):
                raise ValueError("Invalid contacts or unknown treated as positive")
        if self.distances is not None:
            if self.distances.shape != base["z"].shape or (self.distances <= 0).any():
                raise ValueError("Invalid Li distances")
            applicable = np.isin(base["z"], contactElements)
            reference = np.array(
                [
                    d <= cutoffs[z] if z in cutoffs else False
                    for z, d in zip(base["z"], self.distances, strict=True)
                ]
            )
            if not np.array_equal(reference[applicable], self.contacts[applicable]):
                raise ValueError("Contacts differ from frozen distance rule")
        if self.angles is not None:
            angles = self.angles
            if (
                angles["ptr"].shape != (n + 1,)
                or angles["ptr"][0] != 0
                or (np.diff(angles["ptr"]) < 0).any()
                or angles["ptr"][-1] != len(angles["cosine"])
                or angles["pairs"].shape != (len(angles["cosine"]), 2)
                or (np.abs(angles["cosine"]) > 1 + 1e-12).any()
            ):
                raise ValueError("Invalid angle arrays")
            for i in range(n):
                start, end = base["nodePtr"][i : i + 2]
                active = np.flatnonzero(self.contacts[start:end])
                expected = np.array(
                    [(a, b) for j, a in enumerate(active) for b in active[j + 1 :]], dtype=np.int64
                ).reshape(-1, 2)
                lo, hi = angles["ptr"][i : i + 2]
                if not np.array_equal(expected, angles["pairs"][lo:hi]):
                    raise ValueError("Missing, duplicated, or misaligned angle")

    def raw(self, index):
        base = self.base
        start, end = base["nodePtr"][index : index + 2]
        a, b = base["edgePtr"][index : index + 2]
        sample = {
            "baseX": base["x"][start:end],
            "z": base["z"][start:end],
            "edgeIndex": base["edgeIndex"][:, a:b],
            "edgeAttr": base["edgeAttr"][a:b],
            "lithiumBase": base["lithiumBase"],
            "group": self.group,
        }
        if self.group != "A":
            contact = self.contacts[start:end].astype(bool).copy()
            if self.group == "C":
                contact = shuffledContacts(
                    contact,
                    np.isin(sample["z"], contactElements),
                    self.records[index]["entityId"],
                    self.seed,
                )
            sample["contact"] = contact
        if self.group in "DEF":
            sample["distance"] = self.distances[start:end].copy()
        if self.group in "EF":
            contact = sample["contact"]
            sample["counts"] = np.array(
                [contact.sum()] + [(contact & (sample["z"] == z)).sum() for z in contactElements],
                dtype=float,
            )
        if self.group == "F":
            a, b = self.angles["ptr"][index : index + 2]
            sample["anglePairs"] = self.angles["pairs"][a:b].copy()
            sample["angleCosines"] = self.angles["cosine"][a:b].copy()
        return sample

    def shuffledAudit(self):
        if self.group != "C":
            return None
        rows = []
        for i, record in enumerate(self.records):
            start, end = self.base["nodePtr"][i : i + 2]
            before = self.contacts[start:end].astype(bool)
            after = self.raw(i)["contact"]
            rows.append(
                {
                    "entityId": record["entityId"],
                    "partitions": record["partitions"],
                    "changed": bool(np.any(before != after)),
                    "before": np.flatnonzero(before).tolist(),
                    "after": np.flatnonzero(after).tolist(),
                }
            )
        return {
            "seed": self.seed,
            "changedMolecules": sum(r["changed"] for r in rows),
            "totalMolecules": len(rows),
            "rows": rows,
        }


def fitNormalizer(data, indices, labels):
    if not indices:
        raise ValueError("Empty training partition")
    labels = np.asarray(labels, dtype=float)
    selected = labels[indices]
    if not np.isfinite(selected).all():
        raise ValueError("Nonfinite training target")
    normalizer = {
        "trainingEntityIds": [data.records[i]["entityId"] for i in indices],
        "energyMean": float(selected.mean()),
        "energyStd": max(float(selected.std()), 1e-6),
        "distanceMean": 0.0,
        "distanceStd": 1.0,
        "countMean": [0.0] * 6,
        "countStd": [1.0] * 6,
    }
    # Molecule-equal moments: a large molecule does not dominate scaling.
    if data.group in "DEF":
        distances = [data.raw(i)["distance"] for i in indices]
        mean = np.mean([d.mean() for d in distances])
        variance = np.mean([np.square(d).mean() for d in distances]) - mean**2
        normalizer.update(
            distanceMean=float(mean), distanceStd=max(float(np.sqrt(max(variance, 0))), 1e-6)
        )
    if data.group in "EF":
        counts = np.array([data.raw(i)["counts"] for i in indices])
        normalizer.update(
            countMean=counts.mean(axis=0).tolist(),
            countStd=np.maximum(counts.std(axis=0), 1.0).tolist(),
        )
    return normalizer


def encodeSample(raw, normalizer):
    """No target, identity number, raw xyz or energy is read here."""
    group = raw["group"]
    n = len(raw["baseX"])
    x = np.zeros((n + 1, nodeDim), dtype=np.float32)
    x[:n, :39] = raw["baseX"]
    x[n, :39] = raw["lithiumBase"]
    edges = raw["edgeIndex"].copy()
    attributes = np.zeros((len(raw["edgeAttr"]), edgeDim), dtype=np.float32)
    attributes[:, :11] = raw["edgeAttr"]
    attributes[:, 11] = 1  # covalent relation
    if group != "A":
        atoms = np.flatnonzero(raw["contact"])
        contactEdges = (
            np.array([(s, t) for atom in atoms for s, t in ((atom, n), (n, atom))], dtype=np.int64)
            .reshape(-1, 2)
            .T
        )
        extra = np.zeros((2 * len(atoms), edgeDim), dtype=np.float32)
        extra[:, 12] = 1  # geometric contact relation, not a covalent bond
        edges = np.concatenate([edges, contactEdges], axis=1)
        attributes = np.concatenate([attributes, extra], axis=0)
    if group in "DEF":
        x[:n, 39] = (raw["distance"] - normalizer["distanceMean"]) / normalizer["distanceStd"]
        x[:n, 40] = 1
    if group in "EF":
        x[n, 41:47] = (raw["counts"] - normalizer["countMean"]) / normalizer["countStd"]
        x[n, 47] = 1
    pairs, cosines = np.empty((0, 2), dtype=np.int64), np.empty(0, dtype=np.float32)
    if group == "F":
        pairs = raw["anglePairs"].copy()
        cosines = raw["angleCosines"].astype(np.float32)
        x[n, 48] = float(len(pairs) > 0)
    return {
        "x": x,
        "edgeIndex": edges,
        "edgeAttr": attributes,
        "anglePairs": pairs,
        "angleCosines": cosines,
        "heavyCount": n,
    }


def batchSamples(samples, device="cpu"):
    xs, edges, attributes, owners, pairs, cosines, angleOwners = [], [], [], [], [], [], []
    ptr, liIndices, heavyIndices = [0], [], []
    for owner, sample in enumerate(samples):
        offset, n = ptr[-1], sample["heavyCount"]
        xs.append(sample["x"])
        edges.append(sample["edgeIndex"] + offset)
        attributes.append(sample["edgeAttr"])
        owners.extend([owner] * (n + 1))
        heavyIndices.extend(range(offset, offset + n))
        liIndices.append(offset + n)
        pairs.append(sample["anglePairs"] + offset)
        cosines.append(sample["angleCosines"])
        angleOwners.extend([owner] * len(sample["anglePairs"]))
        ptr.append(offset + n + 1)

    def tensor(value, dtype):
        return torch.as_tensor(value, dtype=dtype, device=device)

    return SimpleNamespace(
        x=tensor(np.concatenate(xs), torch.float32),
        edge_index=tensor(np.concatenate(edges, axis=1), torch.long),
        edge_attr=tensor(np.concatenate(attributes), torch.float32),
        batch=tensor(owners, torch.long),
        ptr=tensor(ptr, torch.long),
        heavyIndices=tensor(heavyIndices, torch.long),
        liIndices=tensor(liIndices, torch.long),
        anglePairs=tensor(np.concatenate(pairs), torch.long),
        angleCosines=tensor(np.concatenate(cosines), torch.float32),
        angleOwners=tensor(angleOwners, torch.long),
        num_graphs=len(samples),
    )


def pooledSum(values, owners, count):
    return values.new_zeros((count, values.shape[1])).index_add(0, owners, values)


class CoordinationInputModel(nn.Module):
    def __init__(self, settings):
        super().__init__()
        width = settings["hiddenDim"]
        self.atomProjection = nn.Linear(nodeDim, width)
        self.bondProjection = nn.Linear(edgeDim, width)
        self.messages = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, width))
                for _ in range(settings["numLayers"])
            ]
        )
        self.updates = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(2 * width, width),
                    nn.SiLU(),
                    nn.Dropout(settings["dropout"]),
                    nn.Linear(width, width),
                )
                for _ in self.messages
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(width) for _ in self.messages])
        self.angleMessage = nn.Sequential(
            nn.Linear(2 * width + 1, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.gateHead = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, 1))
        self.energyHead = nn.Sequential(nn.Linear(4 * width, width), nn.SiLU(), nn.Linear(width, 1))

    def forward(self, graph):
        h = self.atomProjection(graph.x)
        bonds = self.bondProjection(graph.edge_attr)
        source, target = graph.edge_index
        for message, update, norm in zip(self.messages, self.updates, self.norms, strict=True):
            aggregate = h.new_zeros(h.shape).index_add(
                0, target, message(torch.cat((h[source], bonds), dim=-1))
            )
            h = norm(h + update(torch.cat((h, aggregate), dim=-1)))
        heavy = h[graph.heavyIndices]
        owners = graph.batch[graph.heavyIndices]
        sums = pooledSum(heavy, owners, graph.num_graphs)
        sizes = (graph.ptr[1:] - graph.ptr[:-1] - 1).to(h.dtype)[:, None]
        means = sums / sizes
        logits = self.gateHead(torch.cat((heavy, means[owners]), dim=-1)).squeeze(-1)
        weighted = pooledSum(heavy * logits.sigmoid()[:, None], owners, graph.num_graphs)
        left, right = graph.anglePairs.unbind(-1)
        angleInputs = torch.cat(
            (h[left] + h[right], torch.abs(h[left] - h[right]), graph.angleCosines[:, None]), dim=-1
        )
        angles = pooledSum(self.angleMessage(angleInputs), graph.angleOwners, graph.num_graphs)
        lithium = h[graph.liIndices] + angles
        energy = self.energyHead(torch.cat((sums, means, weighted, lithium), dim=-1)).squeeze(-1)
        return energy, logits


def predictEnergy(model, samples, normalizer, device="cpu"):
    model.eval()
    with torch.no_grad():
        prediction = model(batchSamples(samples, device))[0]
    return (
        prediction.cpu().numpy().astype(float) * normalizer["energyStd"] + normalizer["energyMean"]
    )
