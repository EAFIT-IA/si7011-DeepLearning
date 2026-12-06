"""Shared helpers for the S02 v3 figure scripts (make_s02_*.py).

- guardar(fig, name): deterministic SVG (text as paths, fixed hash salt, no date, no bbox crop),
  as the S01 v3 scripts do, so every figure keeps the canvas of its frame.
- resultados(n): the JSON written by notebook 2.n (copied next to this file after a run).
- fashion_mnist(): the training images and labels, downloaded with torchvision into
  ~/.cache/si7011 (public datasets are never committed, CLAUDE.md), with the subset of the notebooks.
"""
import json
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parents[2]))
from tools.paleta import C, usar_estilo  # noqa: E402,F401

# Fashion-MNIST class names in English (slide figures are in English; notebooks use Spanish)
CLASES = ["T-shirt", "trouser", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "ankle boot"]

# Frames of style_guide §2b (inches)
COMPLETO, PANEL, DOS, TIRA = (11, 5.5), (7.5, 5.5), (6, 5.5), (11, 2.8)


def guardar(fig, nombre):
    mpl.rcParams["svg.fonttype"] = "path"
    mpl.rcParams["svg.hashsalt"] = "si7011"
    mpl.rcParams["savefig.bbox"] = None
    fig.savefig(AQUI / nombre, metadata={"Date": None})
    print("ok", nombre)


def resultados(n):
    return json.loads((AQUI / f"resultados_2_{n}.json").read_text())


def fashion_mnist():
    """X_ent (10 000, 28, 28) uint8 and y_ent, the same subset as the notebooks (seed 0)."""
    from torchvision import datasets
    ent = datasets.FashionMNIST(Path.home() / ".cache/si7011", train=True, download=True)
    imagenes, etiquetas = ent.data.numpy(), ent.targets.numpy()
    orden = np.random.default_rng(0).permutation(len(imagenes))
    return imagenes[orden[:10_000]], etiquetas[orden[:10_000]]
