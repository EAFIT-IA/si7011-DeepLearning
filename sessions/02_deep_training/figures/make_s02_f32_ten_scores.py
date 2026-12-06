"""S02-F32 (P1-04): the S01 layer (F30 primitives) with 10 outputs, one logit per class.

Figure + panel frame (7.5 × 5.5). x has 784 inputs (5 drawn, the rest as dots); W is 10 × 784.
"""
import numpy as np
import comun_s02  # noqa: F401 — puts the repo root on sys.path
from tools.diagramas import flecha, lienzo, nodo
from comun_s02 import C, CLASES, guardar

fig, ax = lienzo(7.5, 5.5, completo=True)
XI, XO = 1.1, 4.4
y_in = [4.7, 3.95, 3.2, 1.7, 0.95]
y_out = np.linspace(5.05, 0.6, 10)
for yi in y_in:
    for yo in y_out:
        flecha(ax, (XI, yi), (XO, yo), color=C["gris_claro"], lw=0.8, r0=0.3, r1=0.2, cabeza=6)
for k, yi in enumerate(y_in):
    nodo(ax, XI, yi, ["$x_1$", "$x_2$", "$x_3$", "$x_{783}$", "$x_{784}$"][k], color=C["azul"], relleno="#e8f1fa",
         r=0.3, tam=13)
ax.plot([XI] * 3, [2.25, 2.45, 2.65], "o", ms=4, color=C["azul"])   # vertical dots: x₄ … x₇₈₂
for k, yo in enumerate(y_out):
    nodo(ax, XO, yo, "", color=C["teal"], relleno=C["fondo_teal"], r=0.2)
    ax.text(XO + 0.35, yo, f"$z_{k}$", va="center", fontsize=15, color=C["teal"])
    ax.text(XO + 0.85, yo, CLASES[k], va="center", fontsize=15, color=C["tinta"])
ax.text(XI, 0.15, "784 inputs", ha="center", fontsize=16, color=C["azul"])
ax.text(XO + 0.6, 0.15, "10 logits", ha="center", fontsize=16, color=C["teal"])
ax.text((XI + XO) / 2, 5.3, "W: 10 × 784", ha="center", fontsize=17, color=C["tinta"], fontweight="bold")
guardar(fig, "s02_f32_ten_scores.svg")
