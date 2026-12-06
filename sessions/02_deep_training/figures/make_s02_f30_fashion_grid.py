"""S02-F30 (P1-02): Fashion-MNIST, 10 classes × 5 images, from the training subset of the notebooks.

Data: torchvision download into ~/.cache/si7011 (never committed). Run from the repo root.
"""
import matplotlib.pyplot as plt
import numpy as np
from comun_s02 import C, CLASES, COMPLETO, fashion_mnist, guardar, usar_estilo

X, y = fashion_mnist()
assert X.shape == (10_000, 28, 28) and set(y) == set(range(10))
usar_estilo()
fig = plt.figure(figsize=COMPLETO)
FILAS, lado, x0, y0 = 5, 0.86, 0.35, 0.15
for k in range(10):
    idx = np.where(y == k)[0][:FILAS]
    for f, i in enumerate(idx):
        ax = fig.add_axes([(x0 + k * (lado + 0.17)) / 11, (y0 + (FILAS - 1 - f) * (lado + 0.06)) / 5.5,
                           lado / 11, lado / 5.5])
        ax.imshow(X[i], cmap="gray_r")
        ax.axis("off")
    fig.text((x0 + k * (lado + 0.17) + lado / 2) / 11, (y0 + FILAS * (lado + 0.06) + 0.05) / 5.5, CLASES[k],
             ha="center", va="bottom", fontsize=15, color=C["tinta"])
guardar(fig, "s02_f30_fashion_grid.svg")
