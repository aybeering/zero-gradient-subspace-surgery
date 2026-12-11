"""Differentiable port of the hash-bound BAMBOO paper.pt encoder, native full fine-tuning.

Derived from ByteDance BAMBOO (2022-2024), GPL-2.0-or-later. Modified
2026-09-10: port the serialized paper encoder (its names differ from current
source), replace torch_runstats scatter with index_add, add low-rank adapters,
and fuse a separate 2D/contact graph. Original physical output heads are absent.
"""

from __future__ import annotations

import hashlib
import math

import torch
from graphCore import CoordinationInputModel, pooledSum
from torch import nn
from torch.nn import functional as F

groups = ("frozenBamboo", "loraBamboo", "randomLora")
encoderPrefixes = ("atom_embtab.", "dis_rbf.", "dv_proj.", "first_attn.", "attns.", "last_attn.")


def tensorHash(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        value = value.detach().cpu().contiguous()
        digest.update(str((name, str(value.dtype), tuple(value.shape))).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def isLora(name):
    return name.endswith("loraA") or name.endswith("loraB")


class RadialBasis(nn.Module):
    def __init__(self):
        super().__init__()
        self.means = nn.Parameter(torch.linspace(math.exp(-5.0), 1.0, 32))
        self.betas = nn.Parameter(torch.full((32,), (2 / 32 * (1 - math.exp(-5.0))) ** -2))

    def forward(self, distance):
        distance = distance.unsqueeze(-1)
        return cutoff(distance) * torch.exp(-self.betas * (torch.exp(-distance) - self.means) ** 2)


def cutoff(distance):
    return 0.5 * (torch.cos(distance * math.pi / 5.0) + 1.0) * (distance < 5.0).float()


def scatter(values, row, count):
    return values.new_zeros((count, *values.shape[1:])).index_add(0, row, values)


class AttentionLayer(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.qkv_proj = nn.Linear(64, 192)
        self.o_proj = nn.Linear(64, {"first": 64, "middle": 192, "last": 128}[kind])
        self.layer_norm = nn.LayerNorm(64)
        if kind != "first":
            self.vec_proj = nn.Linear(64, 192 if kind == "middle" else 128, bias=False)

    def forward(self, h, row, col, dv, radial, dvdij, vec=None):
        qkv = self.qkv_proj(self.layer_norm(h)).reshape(-1, 16, 12)
        q, k, v = qkv[..., :4][row], qkv[..., 4:8][col], qkv[..., 8:][col]
        # paper.pt actually serializes SiLU (the source default is GELU).
        attention = F.silu((q * k).sum(-1)) * radial.unsqueeze(-1)
        scalar = scatter(v * dv * attention.unsqueeze(-1), row, len(h)).reshape(-1, 64)
        output = self.o_proj(scalar)
        if self.kind == "last":
            u1, u2 = self.vec_proj(vec).split(64, dim=-1)
            o2, o3 = output.split(64, dim=-1)
            return (u1 * u2).sum(-2) * o2 + o3
        # Deliberately no scalar attention factor here: exact serialized semantics.
        dvec = scatter(v.unsqueeze(-3) * dvdij, row, len(h)).reshape(-1, 3, 64)
        if self.kind == "first":
            return output, dvec
        u1, u2, u3 = self.vec_proj(vec).split(64, dim=-1)
        o1, o2, o3 = output.split(64, dim=-1)
        return (u1 * u2).sum(-2) * o2 + o3, u3 * o1.unsqueeze(-2) + dvec


class BambooEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.atom_embtab = nn.Embedding(87, 64)
        self.dis_rbf = RadialBasis()
        self.dv_proj = nn.Sequential(nn.Linear(32, 64, bias=False), nn.SiLU())
        self.first_attn = AttentionLayer("first")
        self.attns = nn.ModuleList([AttentionLayer("middle")])
        self.last_attn = AttentionLayer("last")

    def loadOfficial(self, state):
        expected = {k for k in self.state_dict() if not isLora(k)}
        if set(state) != expected:
            raise ValueError("Official encoder fields do not match the serialized architecture")
        missing, unexpected = self.load_state_dict(state, strict=False)
        if unexpected or set(missing) != {k for k in self.state_dict() if isLora(k)}:
            raise ValueError("Unexpected missing encoder weights")

    def randomize(self):
        # Independent random control: no learned checkpoint values remain.
        nn.init.normal_(self.atom_embtab.weight)
        with torch.no_grad():
            self.dis_rbf.means.copy_(torch.linspace(math.exp(-5.0), 1, 32))
            self.dis_rbf.betas.fill_((2 / 32 * (1 - math.exp(-5.0))) ** -2)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def graph_nn(self, h, edges, direction, radial, rbf):
        dv = self.dv_proj(rbf).reshape(-1, 16, 4)
        dvdij = dv.unsqueeze(-3) * direction.unsqueeze(-1).unsqueeze(-1)
        row, col = edges
        dx, vec = self.first_attn(h, row, col, dv, radial, dvdij)
        h = h + dx
        dx, dvec = self.attns[0](h, row, col, dv, radial, dvdij, vec)
        h = h + dx
        return h + self.last_attn(h, row, col, dv, radial, dvdij, vec + dvec)

    def forward(self, numbers, coordinates, edges):
        row, col = edges
        difference = coordinates[row] - coordinates[col]
        distance = torch.linalg.vector_norm(difference, dim=1)
        return self.graph_nn(
            self.atom_embtab(numbers),
            edges,
            difference / distance[:, None],
            cutoff(distance),
            self.dis_rbf(distance),
        )


