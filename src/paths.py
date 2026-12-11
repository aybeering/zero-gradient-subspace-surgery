"""
[INPUT]: depends on checkpoints/encoder/{config.json,encoder.pt}, checkpoints/model_*/, and src/bamboo/
[OUTPUT]: exports canonical repository Path constants and read-only loaders for 807 and 2,430 BAMBOO ensembles
[POS]: single source of truth for paths and checkpoint loading across scripts/01..06 and run_all.py
[PROTOCOL]: Update this header on change, then check GEMINI.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
BAMBOO_DIR = SRC_DIR / "bamboo"
CKPT_DIR = REPO_ROOT / "checkpoints"
DATA_DIR = REPO_ROOT / "data"
WSP_DATA_DIR = DATA_DIR / "wsp_807_zinc"
COHORT_2430_DIR = DATA_DIR / "cohort_2430"
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"

SEEDS_807 = (20260906, 20260907, 20260908)
SEEDS_2430 = (20261105, 20261106, 20261107)

if str(BAMBOO_DIR) not in sys.path:
    sys.path.insert(0, str(BAMBOO_DIR))

import bambooCore  # noqa: E402
from bambooModel import BambooCoordinationModel  # noqa: E402


def load_model_config() -> dict:
    """Return shared BAMBOO dual-state model configuration."""
    return json.loads((CKPT_DIR / "encoder/config.json").read_text(encoding="utf-8"))


def load_pretrained_encoder() -> dict[str, torch.Tensor]:
    """Load the frozen upstream BAMBOO encoder state dict used to initialize all models."""
    return torch.load(CKPT_DIR / "encoder/encoder.pt", map_location="cpu", weights_only=True)


def load_807_model(seed: int, weights_path: Path | None = None) -> tuple[BambooCoordinationModel, dict]:
    """Load an 807 dual-state BAMBOO checkpoint (default: original frozen seed) and its normalizer."""
    cfg = load_model_config()
    official = load_pretrained_encoder()
    model = BambooCoordinationModel(cfg["model"], cfg["group"], seed, official)
    ckpt = weights_path or (CKPT_DIR / f"model_807_original/seed{seed}.pt")
    norm = json.loads((CKPT_DIR / f"model_807_original/normalizer_seed{seed}.json").read_text(encoding="utf-8"))
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    model.eval()
    return model, norm


def load_2430_model(model_dir: Path, seed: int) -> tuple[BambooCoordinationModel, dict]:
    """Load a 2,430-cohort dual-state BAMBOO checkpoint and its normalizer."""
    cfg = load_model_config()
    official = load_pretrained_encoder()
    model = BambooCoordinationModel(cfg["model"], cfg["group"], seed, official)
    norm = json.loads((model_dir / f"seed{seed}/normalizer.json").read_text(encoding="utf-8"))
    model.load_state_dict(torch.load(model_dir / f"seed{seed}/best.pt", map_location="cpu", weights_only=True))
    model.eval()
    return model, norm


__all__ = [
    "REPO_ROOT",
    "SRC_DIR",
    "BAMBOO_DIR",
    "CKPT_DIR",
    "DATA_DIR",
    "WSP_DATA_DIR",
    "COHORT_2430_DIR",
    "RESULTS_DIR",
    "FIGURES_DIR",
    "SEEDS_807",
    "SEEDS_2430",
    "bambooCore",
    "BambooCoordinationModel",
    "load_model_config",
    "load_pretrained_encoder",
    "load_807_model",
    "load_2430_model",
]
