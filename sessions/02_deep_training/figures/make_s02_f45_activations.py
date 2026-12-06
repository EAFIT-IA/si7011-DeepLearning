"""S02-F45 (P3-13): sigmoid, tanh and ReLU (top) and their derivatives (bottom); where the slope is
almost zero (< 0.05) the region is shaded. Extends S01 F29 (same colors) and redraws v2 F05.
"""
import matplotlib.pyplot as plt
import numpy as np
from comun_s02 import C, COMPLETO, guardar, usar_estilo

z = np.linspace(-5, 5, 1001)
sig = 1 / (1 + np.exp(-z))
fs = [("sigmoid", sig, sig * (1 - sig), C["azul"]), ("tanh", np.tanh(z), 1 - np.tanh(z) ** 2, C["naranja"]),
      ("ReLU", np.maximum(z, 0), (z > 0).astype(float), C["teal"])]
assert abs(fs[0][2].max() - 0.25) < 1e-6 and fs[1][2].max() <= 1
usar_estilo()
fig, axes = plt.subplots(2, 3, figsize=COMPLETO, sharex=True)
for k, (nombre, f, d, col) in enumerate(fs):
    a, b = axes[0, k], axes[1, k]
    plano = d < 0.05
    for ax in (a, b):
        ax.fill_between(z, 0, 1, where=plano, transform=ax.get_xaxis_transform(), color=C["fondo_naranja"], lw=0)
    a.plot(z, f, color=col, lw=3); b.plot(z, d, color=col, lw=3)
    a.set_title(nombre, loc="center", fontsize=18, color=col)
    b.text(0.03, 0.8, f"max slope {d.max():.2g}", transform=b.transAxes, fontsize=14, ha="left")
    a.set_ylim(-1.15, 5.2 if k == 2 else 1.15); b.set_ylim(-0.05, 1.15)
    b.set_xlabel("z")
axes[0, 0].set_ylabel("φ(z)"); axes[1, 0].set_ylabel("slope φ′(z)")
fig.text(0.98, 0.01, "shaded: slope almost zero, almost no gradient flows back", ha="right", fontsize=14,
         color=C["naranja"])
fig.subplots_adjust(left=0.08, right=0.98, bottom=0.13, top=0.93, hspace=0.12, wspace=0.22)
guardar(fig, "s02_f45_activations.svg")
