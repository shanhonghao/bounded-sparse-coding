"""The centered 16 x 16 fits. A row of a dictionary is one atom."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

DIRECTORY = Path(__file__).resolve().parent / "pretrained"
MODELS = json.loads((DIRECTORY / "models.json").read_text())


@dataclass(frozen=True)
class Fit:
    prior: str
    penalties: tuple
    epoch: int
    dictionaries: tuple
    fields: tuple
    cosines: tuple
    first_codes: tuple

    @property
    def synthesis(self):
        """Upper atoms combine lower atoms. Both results are in pixel coordinates."""
        return compose(self.dictionaries)


def compose(dictionaries):
    lower, *upper = dictionaries
    return (lower, upper[0] @ lower) if upper else (lower,)


def load(name):
    """Check the model file and load independent arrays, with no pickle objects."""
    meta = MODELS[name]
    path = DIRECTORY / (name + ".npz")
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError(f"Checksum mismatch for {path.name}. Download the file again.")
    layers = range(1, 1 + len(meta["widths"]))
    with np.load(path, allow_pickle=False) as f:
        def group(prefix):
            return tuple(f[f"{prefix}{i}"] for i in layers)
        return Fit(meta["prior"], tuple(meta["penalties"]), meta["epoch"],
                   group("D"), group("R"), group("cosine"), group("code"))
