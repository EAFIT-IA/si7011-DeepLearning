"""S02-F52 a, b (P1-12a): a label as a class index and as a one-hot vector. Two panels, 6 × 5.5.

b) y one-hot · (−log p) summed over the 10 classes keeps only the true class: −log p_3.
"""
import numpy as np
import comun_s02  # noqa: F401 — puts the repo root on sys.path
from tools.diagramas import lienzo
from comun_s02 import C, CLASES, guardar

p = np.array([0.05, 0.02, 0.04, 0.6, 0.12, 0.01, 0.1, 0.02, 0.03, 0.01])
assert abs(p.sum() - 1) < 1e-12
uno = np.eye(10)[3]
assert abs((uno * -np.log(p)).sum() + np.log(p[3])) < 1e-12

fig, ax = lienzo(6, 5.5, completo=True)
ys = np.linspace(4.9, 0.6, 10)
for k, yk in enumerate(ys):
    col = C["teal"] if k == 3 else C["tinta"]
    ax.text(1.5, yk, f"{k}", ha="right", va="center", fontsize=17, color=col, fontweight="bold" if k == 3 else "normal")
    ax.text(1.8, yk, CLASES[k], va="center", fontsize=17, color=col)
ax.text(4.6, ys[3], "y = 3", va="center", fontsize=24, color=C["teal"], fontweight="bold")
ax.annotate("", (3.3, ys[3]), (4.5, ys[3]), arrowprops=dict(arrowstyle="-|>", color=C["teal"], lw=2.2))
ax.text(1.4, 5.3, "index", ha="right", fontsize=15, color=C["gris"])
guardar(fig, "s02_f52a_index.svg")

fig, ax = lienzo(6, 5.5, completo=True)
for x, t in [(1.25, "one-hot y"), (3.0, "−log p"), (4.85, "y · (−log p)")]:
    ax.text(x, 5.3, t, ha="center", fontsize=16, color=C["gris"])
for k, yk in enumerate(ys):
    col = C["teal"] if k == 3 else C["gris"]
    ax.text(1.25, yk, f"{uno[k]:.0f}", ha="center", va="center", fontsize=18, color=col)
    ax.text(2.15, yk, "×", ha="center", va="center", fontsize=15, color=C["gris"])
    ax.text(3.0, yk, f"{-np.log(p[k]):.2f}", ha="center", va="center", fontsize=17, color=col)
    ax.text(4.85, yk, f"{uno[k] * -np.log(p[k]):.2f}", ha="center", va="center", fontsize=17,
            color=C["teal"] if k == 3 else C["gris_claro"], fontweight="bold" if k == 3 else "normal")
ax.text(4.85, 0.1, f"sum = {-np.log(p[3]):.2f} = −log p₃", ha="center", fontsize=17, color=C["teal"])
guardar(fig, "s02_f52b_onehot.svg")
