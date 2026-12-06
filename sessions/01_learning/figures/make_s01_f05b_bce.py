"""S01-F05B (v3), P2-05: binary cross-entropy as a function of the prediction ŷ.

Adapted from the v2 figure s01_f05b_binary_cross_entropy_curves.svg (same idea: one curve per
true label), redrawn as a script for the figure + panel frame (7.5 × 5.5 in): one shared axis,
no title, v3 notation (ŷ, "loss"). The equation is in the slide's panel, not in the figure.
  y = 1 (blue):   loss = −log ŷ
  y = 0 (orange): loss = −log(1 − ŷ)
The red point marks a confident wrong prediction: y = 1 with ŷ = 0.05 → loss ≈ 3.0.

Run from the repo root:  python sessions/01_learning/figures/make_s01_f05b_bce.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.paleta import C, usar_estilo  # noqa: E402

SALIDA = Path(__file__).parent
YMAX = 4.2

usar_estilo()
p = np.linspace(0.005, 0.995, 600)
loss1, loss0 = -np.log(p), -np.log(1 - p)
assert np.isclose(-np.log(0.5), np.log(2)) and np.all(loss1 > 0) and np.all(loss0 > 0)
mal = 0.05
loss_mal = -np.log(mal)
assert abs(loss_mal - 3.0) < 0.01

fig = plt.figure(figsize=(7.5, 5.5))
ax = fig.add_axes([0.13, 0.15, 0.83, 0.80])
ax.plot(p, loss1, color=C["azul"], lw=3.4)
ax.plot(p, loss0, color=C["naranja"], lw=3.4)
ax.text(0.03, 1.05, "true label\ny = 1", color=C["azul"], fontsize=19, va="center")
ax.text(0.97, 1.05, "true label\ny = 0", color=C["naranja"], fontsize=19, va="center", ha="right")
ax.scatter([mal], [loss_mal], s=130, color=C["rojo"], zorder=5)
ax.annotate("y = 1 but ŷ = 0.05:\nconfident and wrong", xy=(mal, loss_mal), xytext=(0.14, 3.45),
            color=C["rojo"], fontsize=17, va="center",
            arrowprops=dict(arrowstyle="-", color=C["rojo"], lw=1.6))
ax.scatter([0.5], [np.log(2)], s=90, color=C["tinta"], zorder=5)
ax.annotate("ŷ = 0.5: loss = 0.69", xy=(0.5, np.log(2)), xytext=(0.5, 1.35), ha="center",
            fontsize=16, color=C["tinta"], arrowprops=dict(arrowstyle="-", color=C["tinta"], lw=1.2))
ax.set(xlim=(0, 1), ylim=(0, YMAX), xlabel="predicted probability ŷ", ylabel="loss")
ax.set_xticks([0, 0.25, 0.5, 0.75, 1])

with plt.rc_context({"savefig.bbox": None, "svg.hashsalt": "s01-f05b"}):
    fig.savefig(SALIDA / "s01_f05b_bce.svg", metadata={"Date": None})
print("ok s01_f05b_bce.svg")
