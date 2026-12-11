"""Coordinate inputs and target files are independent. No B3LYP geometry reader."""
from pathlib import Path
import numpy as np
import torch
import graphCore
from complexCore import InputDataset as ComplexDataset, spatialEdges
from complexCore import encodeSample as encodeComplex, batchSamples as batchComplex
from responseModel import groups

objectHash = graphCore.objectHash
fitNormalizer = graphCore.fitNormalizer


class InputDataset(ComplexDataset):
    def __init__(self, root, group, seed):
        self.responseGroup = group
        if group == "baseline2d":
            graphCore.InputDataset.__init__(self, root, "B", seed)
            return
        super().__init__(root, group, seed)
        if group == "singleStateFull":
            return
        self.neutral = graphCore.readArrays(Path(root) / "neutralStructures.npz", ["z", "xyz", "ptr"])
        c = self.neutral
        if (c["ptr"].dtype.kind not in "iu" or c["z"].dtype.kind not in "iu" or
                c["ptr"].shape != (len(self.records) + 1,) or c["ptr"][0] != 0 or
                c["ptr"][-1] != len(c["z"]) or (np.diff(c["ptr"]) <= 0).any() or
                c["xyz"].shape != (len(c["z"]), 3)):
            raise ValueError("Invalid neutral structure offsets")
        self.neutralEdges = []
        for i in range(len(self.records)):
            start, end = c["ptr"][i:i+2]
            lo, hi = self.coordinates["ptr"][i:i+2]
            if not np.array_equal(c["z"][start:end], self.coordinates["z"][lo:hi-1]) or self.coordinates["z"][hi-1] != 3:
                raise ValueError("Neutral/complex atom order is not aligned")
            self.neutralEdges.append(spatialEdges(c["z"][start:end], c["xyz"][start:end]))

    def raw(self, index):
        if self.responseGroup == "baseline2d":
            return graphCore.InputDataset.raw(self, index)
        sample = super().raw(index)
        sample["contactHeavy"] = sample["contact"].copy()
        if self.responseGroup != "singleStateFull":
            start, end = self.neutral["ptr"][index:index+2]
            sample.update(neutralZ=self.neutral["z"][start:end].copy(),
                          neutralXyz=self.neutral["xyz"][start:end].copy(),
                          neutralEdges=self.neutralEdges[index].copy(),
                          heavyToNeutral=sample["graphToFull"][:-1].copy())
        return sample


def encodeSample(raw, normalizer):
    if "fullZ" not in raw:
        return graphCore.encodeSample(raw, normalizer)
    result = encodeComplex(raw, normalizer)
    for key in ("contactHeavy", "neutralZ", "neutralXyz", "neutralEdges", "heavyToNeutral"):
        if key in raw:
            result[key] = raw[key].copy()
    return result


def batchSamples(samples, device="cpu"):
    if "fullZ" not in samples[0]:
        return graphCore.batchSamples(samples, device)
    batch = batchComplex(samples, device)
    batch.fullOwners = torch.as_tensor(np.concatenate([np.full(len(s["fullZ"]), i) for i, s in enumerate(samples)]), dtype=torch.long, device=device)
    batch.contactHeavy = torch.as_tensor(np.concatenate([s["contactHeavy"] for s in samples]), dtype=torch.bool, device=device)
    if "neutralZ" in samples[0]:
        offsets = np.r_[0, np.cumsum([len(s["neutralZ"]) for s in samples])]
        for field, dtype in (("neutralZ", torch.long), ("neutralXyz", torch.float32)):
            setattr(batch, field, torch.as_tensor(np.concatenate([s[field] for s in samples]), dtype=dtype, device=device))
        batch.neutralEdges = torch.as_tensor(np.concatenate([s["neutralEdges"] + offsets[i] for i, s in enumerate(samples)], axis=1), dtype=torch.long, device=device)
        batch.heavyToNeutral = torch.as_tensor(np.concatenate([s["heavyToNeutral"] + offsets[i] for i, s in enumerate(samples)]), dtype=torch.long, device=device)
    return batch


def predictEnergy(model, samples, normalizer, device="cpu"):
    model.eval()
    with torch.no_grad():
        prediction = model(batchSamples(samples, device))[0]
    return prediction.cpu().numpy().astype(float) * normalizer["energyStd"] + normalizer["energyMean"]
