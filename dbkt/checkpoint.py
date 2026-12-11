"""Saving and loading a trained model together with its ID mappings."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from .data import Mappings
from .model import DBKT

MODEL_FILE = "model.pt"
MAPPINGS_FILE = "mappings.json"


def save(
    directory: str | Path,
    model: DBKT,
    mappings: Mappings,
    metadata: dict | None = None,
) -> Path:
    """Write ``model.pt`` and ``mappings.json`` into ``directory``."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "state_dict": model.state_dict(),
            "num_skills": model.num_skills,
            "num_students": model.num_students,
            "metadata": metadata or {},
        },
        directory / MODEL_FILE,
    )
    with open(directory / MAPPINGS_FILE, "w") as f:
        json.dump(mappings.to_dict(), f, indent=2)
    return directory


def load(directory: str | Path, device: torch.device | str = "cpu") -> tuple[DBKT, Mappings]:
    """Load a model and its mappings saved by :func:`save`."""
    directory = Path(directory)
    checkpoint = torch.load(directory / MODEL_FILE, map_location=device)
    state = checkpoint["state_dict"]

    model = DBKT(checkpoint["num_skills"], checkpoint["num_students"], state["q_matrix"])
    model.load_state_dict(state)
    model.to(device)

    with open(directory / MAPPINGS_FILE) as f:
        mappings = Mappings.from_dict(json.load(f))
    return model, mappings
