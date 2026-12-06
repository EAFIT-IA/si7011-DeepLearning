"""S02-F34 (P1-10): cross-entropy loss = −log p_y against p_y, with the three cases of P1-11.

Figure + panel frame. Same curve as the y = 1 branch of BCE (S01 F05B). Run from the repo root.
"""
import matplotlib.pyplot as plt
import numpy as np
from comun_s02 import C, PANEL, guardar, usar_estilo

p = np.linspace(0.015, 1, 400)
usar_estilo()
fig, ax = plt.subplots(figsize=PANEL)
ax.plot(p, -np.log(p), color=C["rojo"], lw=3.2)
for py_, dx, dy in [(0.8, 0, 45), (0.5, 10, 42), (0.2, 12, 10)]:
    l = -np.log(py_)
    ax.plot(py_, l, "o", ms=11, color=C["tinta"])
    ax.annotate(f"p = {py_}: loss {l:.2f}", (py_, l), xytext=(dx, dy), textcoords="offset points", fontsize=16,
                ha="center" if dx == 0 else "left")
assert abs(-np.log(0.2) - 1.609) < 1e-3
ax.text(0.06, 3.85, "confident and wrong:\nvery large loss", color=C["rojo"], fontsize=15, va="top")
ax.set(xlabel="$p_y$: probability of the true class", ylabel="loss", xlim=(0, 1.02), ylim=(0, 4.3))
fig.subplots_adjust(left=0.12, right=0.97, bottom=0.14, top=0.97)
guardar(fig, "s02_f34_cross_entropy.svg")
