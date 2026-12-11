"""Task-specific shared two-state encoder; only total energy is supervised.

Representation differences are NOT an interaction/deformation energy decomposition.
The native encoder is derived from BAMBOO, GPL-2.0-or-later (see source/).
"""
import torch
from torch import nn
from nativeEncoder import BambooEncoder, tensorHash
from graphCore import CoordinationInputModel, pooledSum

groups = ("baseline2d", "singleStateFull", "pairedStateFull", "pairedStateRandom", "pairedStatePartial")


class BambooCoordinationModel(nn.Module):
    def __init__(self, settings, group, seed, officialState):
        super().__init__()
        if group not in groups or settings != {"hiddenDim": 64, "numLayers": 2, "dropout": 0.1}:
            raise ValueError("Unregistered response architecture")
        self.group = group
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.graph = CoordinationInputModel(settings)
        if group == "baseline2d":
            return
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 3571)
            self.bamboo = BambooEncoder()
            if group == "pairedStateRandom":
                self.bamboo.randomize()
            else:
                self.bamboo.loadOfficial(officialState)
            torch.manual_seed(seed + 2461)
            self.correction = nn.Sequential(nn.Linear(451, 64), nn.SiLU(), nn.LayerNorm(64), nn.Linear(64, 1))
            nn.init.zeros_(self.correction[-1].weight)
            nn.init.zeros_(self.correction[-1].bias)
        for name, p in self.bamboo.named_parameters():
            p.requires_grad_(group != "pairedStatePartial" or name.startswith("last_attn."))

    def parameterAudit(self):
        state = self.state_dict()
        frozenNames = {n for n, p in self.named_parameters() if not p.requires_grad}
        return {
            "backboneSha256": tensorHash({n: v for n, v in state.items() if n.startswith("bamboo.")}),
            "frozenParametersSha256": tensorHash({n: v for n, v in state.items() if n in frozenNames}),
            "graphSha256": tensorHash(self.graph.state_dict()),
            "correctionSha256": tensorHash(self.correction.state_dict()) if hasattr(self, "correction") else None,
            "parameterCount": sum(p.numel() for p in self.parameters()),
            "trainableParameterCount": sum(p.numel() for p in self.parameters() if p.requires_grad),
            "trainableNames": [n for n, p in self.named_parameters() if p.requires_grad],
            "frozenNames": sorted(frozenNames),
        }

    def forward(self, batch):
        base, logits = self.graph(batch)
        if self.group == "baseline2d":
            return base, logits
        hC = self.bamboo(batch.fullZ, batch.fullXyz, batch.spatialEdges)
        n = batch.num_graphs
        organic = hC[batch.graphToFull[batch.heavyIndices]]
        if self.group == "singleStateFull":
            # Same slots retain complex information; only the neutral contribution is absent.
            difference = organic
        else:
            hN = self.bamboo(batch.neutralZ, batch.neutralXyz, batch.neutralEdges)
            difference = organic - hN[batch.heavyToNeutral]
        owners = batch.batch[batch.heavyIndices]
        def moments(h, owner):
            total = pooledSum(h, owner, n)
            count = pooledSum(h.new_ones((len(h), 1)), owner, n)
            return torch.cat((total, total / count.clamp_min(1)), dim=-1)
        whole = moments(hC, batch.fullOwners)
        response = moments(difference, owners)
        mask = batch.contactHeavy
        contactResponse = moments(difference[mask], owners[mask])
        lithium = hC[batch.graphToFull[batch.liIndices]]
        charges = hC.new_tensor([0., 1., float(self.group != "singleStateFull")]).expand(n, -1)
        correction = self.correction(torch.cat((whole, response, contactResponse, lithium, charges), dim=-1)).squeeze(-1)
        return base + correction, logits


def optimizerGroups(model, settings):
    result = []
    for prefix, rate, label in (("bamboo.", settings.get("encoderLearningRate", .0001), "encoder"),
                                (None, settings["learningRate"], "newModules")):
        params = [p for n, p in model.named_parameters() if p.requires_grad and
                  (n.startswith("bamboo.") if prefix else not n.startswith("bamboo."))]
        if params:
            result.append({"params": params, "lr": rate, "name": label})
    return result
