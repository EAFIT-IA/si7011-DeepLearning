"""S02-F35 (P1-11): three predictions for an example of class 2, and their cross-entropy.

Multiclass half of v2 S01 F05D, redrawn as bars (true class in teal). Full frame.
"""
import matplotlib.pyplot as plt
import numpy as np
from comun_s02 import C, COMPLETO, guardar, usar_estilo

casos = [([0.1, 0.8, 0.1], "correct and confident"), ([0.2, 0.5, 0.3], "correct but unsure"),
         ([0.7, 0.2, 0.1], "wrong and confident")]
perdidas = [-np.log(p[1]) for p, _ in casos]
assert [round(v, 2) for v in perdidas] == [0.22, 0.69, 1.61]
usar_estilo()
fig, axes = plt.subplots(1, 3, figsize=COMPLETO, sharey=True)
for ax, (p, nombre), l in zip(axes, casos, perdidas):
    colores = [C["gris"], C["teal"], C["gris"]]
    ax.bar([1, 2, 3], p, color=colores, width=0.62)
    for i, v in enumerate(p):
        ax.text(i + 1, v + 0.02, f"{v}", ha="center", fontsize=16)
    ax.set_xticks([1, 2, 3], ["class 1", "class 2\n(true)", "class 3"], fontsize=15)
    ax.set_title(nombre, loc="center", fontsize=17, fontweight="normal")
    ax.text(2, -0.42, f"loss = −log {p[1]} = {l:.2f}", ha="center", fontsize=18,
            color=C["rojo"] if l > 1 else C["tinta"], transform=ax.transData)
    ax.set_ylim(0, 1)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("predicted probability")
fig.subplots_adjust(left=0.08, right=0.98, bottom=0.28, top=0.9, wspace=0.15)
guardar(fig, "s02_f35_confidence.svg")
