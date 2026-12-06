"""S02-F31 (P1-03): an image is a vector of 784 numbers; a batch of n images is a matrix (n, 784).

Left: one training image (28 × 28). Right: its rows laid end to end (rows 1, 2, 3, …, 28), then
a batch as a stack of such vectors. Run from the repo root.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle
from comun_s02 import C, COMPLETO, fashion_mnist, guardar, usar_estilo

X, y = fashion_mnist()
img = X[np.where(y == 4)[0][0]]                 # a coat
assert img.reshape(-1).shape == (784,)
usar_estilo()
fig = plt.figure(figsize=COMPLETO)
ax0 = fig.add_axes([0.03, 0.2, 0.3, 0.6])
ax0.imshow(img, cmap="gray_r")
ax0.set_xticks(np.arange(-0.5, 28, 1), minor=True); ax0.set_yticks(np.arange(-0.5, 28, 1), minor=True)
ax0.grid(which="minor", color=C["gris_claro"], lw=0.3); ax0.grid(which="major", visible=False)
ax0.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
fig.text(0.18, 0.13, "28 × 28 pixels", ha="center", fontsize=17)

ax = fig.add_axes([0.36, 0, 0.64, 1]); ax.set_xlim(0, 7.04); ax.set_ylim(0, 5.5); ax.axis("off")
ax.add_patch(FancyArrowPatch((0.05, 2.75), (0.75, 3.75), arrowstyle="-|>", mutation_scale=22, color=C["teal"], lw=2.5))
ax.text(0.2, 3.5, "flatten", color=C["teal"], fontsize=17, rotation=55)

def tira(x0, yb, alto, filas, etiquetas=True):
    ancho = 1.3
    x = x0
    for r in filas:
        if r is None:
            ax.text(x + 0.25, yb + alto / 2, "…", ha="center", va="center", fontsize=22)
            x += 0.5
            continue
        ax.imshow(img[r:r + 1], cmap="gray_r", extent=(x, x + ancho, yb, yb + alto), aspect="auto", vmin=0, vmax=255)
        ax.add_patch(Rectangle((x, yb), ancho, alto, fill=False, ec=C["tinta"], lw=1))
        if etiquetas:
            ax.text(x + ancho / 2, yb + alto + 0.12, f"row {r + 1}", ha="center", fontsize=15)
        x += ancho + 0.05
    return x

fin = tira(0.9, 3.9, 0.45, [8, 12, 16, None, 24])
ax.text(0.9, 3.45, "x: one vector of 784 numbers", fontsize=18, color=C["azul"], va="top")
ax.text(fin - 0.05, 3.45, "(784,)", ha="right", va="top", fontsize=17, color=C["tinta"])
for k, yb in enumerate([1.9, 1.45, 1.0, 0.55]):
    tira(0.9, yb, 0.38, [8, 12, 16, None, 24], etiquetas=False)
ax.text(0.9, 2.85, "a batch of n images: one row per image", fontsize=18, color=C["azul"], va="top")
ax.text(fin - 0.05, 0.2, "(n, 784)", ha="right", fontsize=17)
guardar(fig, "s02_f31_image_to_vector.svg")
