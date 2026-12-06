"""S01-F45 (v3), P3-08: the MLP 2 → 8 → 1 of notebook 1.5, with every unit, shape and count.

Redrawn with the course's node and arrow primitives (tools/diagramas.py, same style as F30) to fill
the full-figure frame. Shapes as in PyTorch: W₁ (8 × 2), b₁ (8), W₂ (1 × 8), b₂ (1);
8·2 + 8 = 24 and 1·8 + 1 = 9, so 33 parameters (checked against nn.Sequential in notebook 1.5).
Also used as the thumbnail of guided practice 1.5.

Run from the repo root:  python sessions/01_learning/figures/make_s01_f45_mlp_shapes.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from tools.diagramas import C, flecha, lienzo, nodo

widths = [2, 8, 1]
counts = [n_out * (n_in + 1) for n_in, n_out in zip(widths, widths[1:])]
assert counts == [24, 9] and sum(counts) == 33

mpl.rcParams["svg.fonttype"] = "path"
mpl.rcParams["svg.hashsalt"] = "si7011"
mpl.rcParams["savefig.bbox"] = None
fig, ax = lienzo(completo=True)

XI, XH, XO = 1.2, 4.3, 7.4
Y_IN = [4.05, 2.95]
Y_H = np.linspace(5.15, 1.85, 8)
Y_O = [3.5]
R_IN, R_H, R_O = 0.36, 0.19, 0.4
for yi in Y_IN:
    for yh in Y_H:
        flecha(ax, (XI, yi), (XH, yh), color=C["gris_claro"], lw=1.3, r0=R_IN, r1=R_H, cabeza=9)
for yh in Y_H:
    flecha(ax, (XH, yh), (XO, Y_O[0]), color=C["gris_claro"], lw=1.3, r0=R_H, r1=R_O, cabeza=9)
for k, yi in enumerate(Y_IN):
    nodo(ax, XI, yi, f"$x_{k + 1}$", color=C["azul"], relleno="#e8f1fa", r=R_IN, tam=20)
for yh in Y_H:
    nodo(ax, XH, yh, "", color=C["teal"], relleno=C["fondo_teal"], r=R_H)
nodo(ax, XO, Y_O[0], "ŷ", color=C["teal"], r=R_O, tam=22)
for x, texto, color in [(XI, "2 inputs", C["azul"]), (XH, "8 hidden units · ReLU", C["teal"]),
                        (XO, "1 output · σ", C["teal"])]:
    ax.text(x, 1.3, texto, ha="center", va="center", fontsize=18, color=color)

for x, texto, n in [((XI + XH) / 2, "W₁ (8 × 2) + b₁ (8)", counts[0]), ((XH + XO) / 2, "W₂ (1 × 8) + b₂ (1)", counts[1])]:
    ax.text(x, 0.55, f"{texto} = {n}", ha="center", va="center", fontsize=19, color=C["tinta"])
ax.text(9.65, 3.75, "33", ha="center", va="center", fontsize=60, fontweight="bold", color=C["teal"])
ax.text(9.65, 2.75, "parameters\n24 + 9", ha="center", va="center", fontsize=19, color=C["tinta"])
fig.savefig(Path(__file__).with_name("s01_f45_mlp_shapes.svg"), metadata={"Date": None})
plt.close(fig)
print("ok s01_f45_mlp_shapes.svg")
