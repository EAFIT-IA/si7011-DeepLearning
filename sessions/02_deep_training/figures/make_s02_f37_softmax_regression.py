"""S02-F37 (P1-09) and F37s (P2-16).

F37 (figure + panel, 7.5 × 5.5): softmax regression x (784) → linear layer → z (10) → softmax → p (10),
with the parameter count 784·10 + 10 = 7 850.
F37s (strip 11 × 2.8): the MLP of notebook 2.4 as a row of layers, dropout in orange.
"""
import numpy as np
import comun_s02  # noqa: F401 — puts the repo root on sys.path
from tools.diagramas import caja, flecha, lienzo
from comun_s02 import C, guardar

assert 784 * 10 + 10 == 7850
fig, ax = lienzo(7.5, 5.5, completo=True)
def vector(x, n, color, etiqueta, valores=None, alto=0.36):
    y0 = 2.95 + n * alto / 2
    for i in range(n):
        ax.add_patch(__import__("matplotlib").patches.Rectangle((x - 0.22, y0 - (i + 1) * alto), 0.44, alto,
                     fc="white" if valores is None else C["fondo_teal"], ec=color, lw=1.4))
        if valores is not None:
            ax.add_patch(__import__("matplotlib").patches.Rectangle((x - 0.22, y0 - (i + 1) * alto), 0.44 * valores[i],
                         alto, fc=color, ec="none"))
    ax.text(x, y0 - n * alto - 0.35, etiqueta, ha="center", va="top", fontsize=16, color=color)
    return y0
vector(0.55, 12, C["azul"], "x\n784")
ax.text(0.55, 0.42 + 0.1, "", ha="center")
caja(ax, 2.2, 2.95, 1.6, 1.3, "linear\nlayer", color=C["teal"], relleno=C["fondo_teal"], tam=17)
ax.text(2.2, 1.95, "W: 10 × 784\nb: 10", ha="center", va="top", fontsize=15)
vector(3.85, 10, C["teal"], "z\n10 logits")
caja(ax, 5.2, 2.95, 1.25, 0.9, "softmax", color=C["naranja"], tam=17)
p = np.exp([1.5, -0.5, 0.8, -1.2, 0.1, -2, 0.4, -1.5, -0.3, -2.2]); p /= p.sum()
vector(6.65, 10, C["teal"], "p\nsums to 1", valores=p / p.max())
for a, b in [(0.85, 1.4), (3.0, 3.55), (4.15, 4.57), (5.83, 6.35)]:
    flecha(ax, (a, 2.95), (b, 2.95), color=C["tinta"], r0=0, r1=0, cabeza=14)
ax.text(3.75, 5.2, "784 · 10 + 10 = 7 850 parameters", ha="center", fontsize=18, color=C["tinta"], fontweight="bold")
guardar(fig, "s02_f37_softmax_regression.svg")

fig, ax = lienzo(11, 2.8, completo=True)
capas = [("Linear\n784 → 512", C["teal"]), ("ReLU", C["tinta"]), ("Dropout\n0.5", C["naranja"]),
         ("Linear\n512 → 512", C["teal"]), ("ReLU", C["tinta"]), ("Dropout\n0.5", C["naranja"]),
         ("Linear\n512 → 10", C["teal"])]
xs = np.linspace(0.85, 10.15, len(capas))
for i, (t, col) in enumerate(capas):
    caja(ax, xs[i], 1.45, 1.2 if "Linear" in t else 1.05, 1.1, t, color=col,
         relleno=C["fondo_naranja"] if col == C["naranja"] else "white", tam=15)
    if i:
        flecha(ax, (xs[i - 1] + 0.62, 1.45), (xs[i] - 0.62, 1.45), color=C["gris"], r0=0, r1=0, cabeza=12)
ax.text(5.5, 0.35, "no dropout after the output layer", ha="center", fontsize=15, color=C["gris"])
guardar(fig, "s02_f37s_mlp_dropout_strip.svg")
