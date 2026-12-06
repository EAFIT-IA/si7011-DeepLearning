"""S02-R01 (P1-16): confusion matrix of notebook 2.1 on validation, from resultados_2_1.json.

Run from the repo root:  python sessions/02_deep_training/figures/make_s02_r01_confusion.py
"""
import matplotlib.pyplot as plt
import numpy as np
from comun_s02 import C, CLASES, COMPLETO, guardar, resultados, usar_estilo

r = resultados(1)
M = np.array(r["matriz_confusion"])
assert M.shape == (10, 10) and M.sum() == 2000
exactitud = np.trace(M) / M.sum()
assert abs(exactitud - r["exactitud_val"][-1]) < 1e-9          # 83.7 %
fuera = M.copy(); np.fill_diagonal(fuera, 0)
i, j = np.unravel_index(fuera.argmax(), fuera.shape)
assert (CLASES[i], CLASES[j], fuera.max()) == ("pullover", "coat", 52)

usar_estilo()
fig = plt.figure(figsize=COMPLETO)
ax = fig.add_axes([0.22, 0.26, 0.44, 0.72])
ax.imshow(M, cmap="Blues", vmax=120)
for a in range(10):
    for b in range(10):
        if M[a, b]:
            ax.text(b, a, M[a, b], ha="center", va="center", fontsize=11.5,
                    color="white" if M[a, b] > 80 else C["tinta"],
                    fontweight="bold" if (a, b) == (i, j) else "normal")
ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=C["naranja"], lw=3))
ax.set_xticks(range(10), CLASES, rotation=50, ha="right", fontsize=14)
ax.set_yticks(range(10), CLASES, fontsize=14)
ax.set_xlabel("predicted class")
ax.set_ylabel("true class")
ax.grid(False)
fig.text(0.68, 0.62, f"validation accuracy\n{exactitud:.1%}", fontsize=18, color=C["teal"], va="center")
fig.text(0.68, 0.40, f"{fuera.max()} pullovers\npredicted as coats", fontsize=16, color=C["naranja"], va="center")
guardar(fig, "s02_r01_confusion.svg")
