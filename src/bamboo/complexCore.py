"""Target-free input loader: frozen 2D B graphs and matched full xTB structures."""

from pathlib import Path

import graphCore
import numpy as np
import torch
from bambooModel import groups

objectHash = graphCore.objectHash
fitNormalizer = graphCore.fitNormalizer


def spatialEdges(numbers, xyz):
    numbers, xyz = np.asarray(numbers), np.asarray(xyz)
    if xyz.shape != (len(numbers), 3) or not np.isfinite(xyz).all():
        raise ValueError("Missing, malformed or nonfinite xTB coordinates")
    distances = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=-1)
    offDiagonal = ~np.eye(len(xyz), dtype=bool)
    if (distances[offDiagonal] <= 1e-8).any():
        raise ValueError("Overlapping full atoms")
    return np.array(np.nonzero(offDiagonal & (distances < 5.0)), dtype=np.int64)


class InputDataset(graphCore.InputDataset):
    def __init__(self, root, group, seed):
        if group not in groups:
            raise ValueError("Unknown BAMBOO experiment group")
        # The inherited reader is permanently restricted to the old B inputs.
        super().__init__(root, "B", seed)
        self.experimentGroup = group
        self.coordinates = graphCore.readArrays(
            Path(root) / "xtbStructures.npz", ["z", "xyz", "ptr", "graphToFull"]
        )
        c = self.coordinates
        if (
            c["ptr"].dtype.kind not in "iu"
            or c["z"].dtype.kind not in "iu"
            or c["graphToFull"].dtype.kind not in "iu"
            or c["ptr"].shape != (len(self.records) + 1,)
            or c["ptr"][0] != 0
            or c["ptr"][-1] != len(c["z"])
            or (np.diff(c["ptr"]) <= 0).any()
            or c["xyz"].shape != (len(c["z"]), 3)
            or c["graphToFull"].shape != (len(self.base["z"]) + len(self.records),)
            or (c["z"] < 1).any()
            or (c["z"] >= 87).any()
        ):
            raise ValueError("Invalid full-atom structure offsets or atomic numbers")
        self.spatial = []
        for i, record in enumerate(self.records):
            start, end = c["ptr"][i : i + 2]
            lo, hi = self.base["nodePtr"][i : i + 2]
            mapping = c["graphToFull"][lo + i : hi + i + 1] - start
            z, xyz = c["z"][start:end], c["xyz"][start:end]
            if (
                len(set(mapping.tolist())) != len(mapping)
                or (mapping < 0).any()
                or (mapping >= len(z)).any()
                or z.tolist().count(3) != 1
                or z[mapping].tolist() != record["atomNumbers"] + [3]
                or np.any(np.delete(z, mapping) != 1)
            ):
                raise ValueError("Full atom identity, Li count or heavy-to-full mapping differs")
            radii = np.linalg.norm(xyz[mapping[:-1]] - xyz[mapping[-1]], axis=1)
            expected = [
                r <= graphCore.cutoffs[a] if a in graphCore.cutoffs else False
                for a, r in zip(z[mapping[:-1]], radii, strict=True)
            ]
            if not np.array_equal(expected, self.contacts[lo:hi]):
                raise ValueError("Matched xTB structure and contact table disagree")
            if record["fullAtomOrderSha256"] != objectHash(z.tolist()):
                raise ValueError("Full atom order hash mismatch")
            self.spatial.append(spatialEdges(z, xyz))

    def raw(self, index):
        sample = super().raw(index)
        lo, hi = self.base["nodePtr"][index : index + 2]
        start, end = self.coordinates["ptr"][index : index + 2]
        sample.update(
            fullZ=self.coordinates["z"][start:end].copy(),
            fullXyz=self.coordinates["xyz"][start:end].copy(),
            spatialEdges=self.spatial[index].copy(),
            graphToFull=self.coordinates["graphToFull"][lo + index : hi + index + 1].copy() - start,
        )
        return sample


def encodeSample(raw, normalizer):
    sample = graphCore.encodeSample(raw, normalizer)
    for name in ("fullZ", "fullXyz", "spatialEdges", "graphToFull"):
        sample[name] = raw[name].copy()
    return sample


def batchSamples(samples, device="cpu"):
    batch = graphCore.batchSamples(samples, device)
    zs, xyzs, edges, mappings = [], [], [], []
    offset = 0
    for sample in samples:
        zs.append(sample["fullZ"])
        xyzs.append(sample["fullXyz"])
        edges.append(sample["spatialEdges"] + offset)
        mappings.append(sample["graphToFull"] + offset)
        offset += len(sample["fullZ"])
    batch.fullZ = torch.as_tensor(np.concatenate(zs), dtype=torch.long, device=device)
    batch.fullXyz = torch.as_tensor(np.concatenate(xyzs), dtype=torch.float32, device=device)
    batch.spatialEdges = torch.as_tensor(
        np.concatenate(edges, axis=1), dtype=torch.long, device=device
    )
    batch.graphToFull = torch.as_tensor(np.concatenate(mappings), dtype=torch.long, device=device)
    return batch


def predictEnergy(model, samples, normalizer, device="cpu"):
    model.eval()
    with torch.no_grad():
        prediction = model(batchSamples(samples, device))[0]
    return (
        prediction.cpu().numpy().astype(float) * normalizer["energyStd"] + normalizer["energyMean"]
    )
