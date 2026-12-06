"""S02-F38 (P1-18): how Dataset and DataLoader work together (full frame).

index i → dataset[i] (raw image → transform → (x, y)) → the DataLoader stacks 64 → batch → model.
Numbers of notebook 2.2: 10 000 images, batches of 64, 157 iterations per epoch.
"""
import math
import matplotlib.pyplot as plt
import numpy as np
import comun_s02  # noqa: F401 — puts the repo root on sys.path
from tools.diagramas import caja, flecha, lienzo
from comun_s02 import C, fashion_mnist, guardar

assert math.ceil(10_000 / 64) == 157
X, y = fashion_mnist()
fig, ax = lienzo(11, 5.5, completo=True)
# Dataset box
ax.add_patch(plt.Rectangle((1.55, 1.3), 4.3, 3.4, fc="#f6f8fb", ec=C["teal"], lw=2.2))
ax.text(3.7, 4.95, "Dataset: dataset[i]", ha="center", fontsize=18, color=C["teal"], fontweight="bold")
caja(ax, 0.7, 3.0, 1.1, 0.8, "i", color=C["tinta"], tam=20)
ax.text(0.7, 2.35, "index", ha="center", fontsize=15)
iax = fig.add_axes([2.0 / 11, 2.35 / 5.5, 1.25 / 11, 1.25 / 5.5]); iax.imshow(X[3], cmap="gray_r"); iax.axis("off")
ax.text(2.62, 2.05, "raw image", ha="center", fontsize=15)
caja(ax, 4.65, 3.0, 1.6, 0.9, "transform", color=C["naranja"], relleno=C["fondo_naranja"], tam=16)
ax.text(4.65, 2.2, "flatten,\nstandardize", ha="center", va="top", fontsize=14)
flecha(ax, (1.25, 3.0), (1.95, 3.0), color=C["tinta"], r0=0, r1=0)
flecha(ax, (3.3, 3.0), (3.83, 3.0), color=C["tinta"], r0=0, r1=0)
flecha(ax, (5.47, 3.0), (6.25, 3.0), color=C["tinta"], r0=0, r1=0)
ax.text(6.3, 3.4, "(x, y)", fontsize=17, color=C["azul"])
ax.text(6.3, 2.6, "x: (784,)\ny: one int", fontsize=14, va="top")
# DataLoader
ax.add_patch(plt.Rectangle((7.55, 1.3), 2.0, 3.4, fc="#f6f8fb", ec=C["azul"], lw=2.2))
ax.text(8.55, 4.95, "DataLoader", ha="center", fontsize=18, color=C["azul"], fontweight="bold")
for k in range(7):
    ax.add_patch(plt.Rectangle((7.85, 4.05 - k * 0.3), 1.4, 0.22, fc="white", ec=C["azul"], lw=1.2))
ax.text(8.55, 1.55, "stacks 64\n(x, y) pairs", ha="center", fontsize=14)
flecha(ax, (6.95, 3.0), (7.55, 3.0), color=C["tinta"], r0=0, r1=0)
ax.text(9.68, 3.45, "batch", fontsize=16, color=C["azul"])
ax.text(9.68, 2.75, "x: (64, 784)\ny: (64,)", fontsize=14, va="top")
ax.text(5.5, 0.55, "shuffle=True: a new order every epoch · 10 000 / 64 → 157 batches per epoch",
        ha="center", fontsize=16, color=C["tinta"])
guardar(fig, "s02_f38_dataset_loader.svg")
