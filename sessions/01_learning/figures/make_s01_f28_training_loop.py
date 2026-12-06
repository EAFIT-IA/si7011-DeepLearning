"""S01-F28 (v3), P2-20: the four steps the PyTorch loop performs on each mini-batch.

Adapted from the composition of v2 F01 (s01_f01_learning_loop.svg: forward → loss → backward →
update, with a return arrow), drawn as a strip for the "code above a wide figure" layout
(11 × 2.8 in, style_guide §2b) and with the PyTorch call of each step. Notation v3: L, η.
Colour by role (style_guide §3): the model teal, the cost red, the backward pass orange.
Also used as the thumbnail of guided practice 1.4.

Run from the repo root:  python sessions/01_learning/figures/make_s01_f28_training_loop.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from tools.diagramas import C, caja, flecha, lienzo

mpl.rcParams["svg.fonttype"] = "path"
mpl.rcParams["svg.hashsalt"] = "si7011"
mpl.rcParams["savefig.bbox"] = None

ETAPAS = [("1  forward", "modelo(x)", C["teal"], C["fondo_teal"]),
          ("2  cost", "BCE(logits, y)", C["rojo"], "#fbeaea"),
          ("3  backward", "perdida.backward()", C["naranja"], C["fondo_naranja"]),
          ("4  update", "optimizador.step()", C["teal"], C["fondo_teal"])]
BW, BH, Y = 2.35, 1.3, 1.75
XS = [1.3, 4.1, 6.9, 9.7]
assert XS[-1] + BW / 2 < 11 and XS[0] - BW / 2 > 0

fig, ax = lienzo(11, 2.8, completo=True)
for x, (titulo, codigo, color, fondo) in zip(XS, ETAPAS):
    caja(ax, x, Y, BW, BH, color=color, relleno=fondo, lw=2.6)
    ax.text(x, Y + 0.28, titulo, ha="center", va="center", fontsize=21, fontweight="bold", color=color)
    ax.text(x, Y - 0.27, codigo, ha="center", va="center", fontsize=14, family="monospace", color=C["tinta"])
for x0, x1 in zip(XS, XS[1:]):
    flecha(ax, (x0, Y), (x1, Y), color=C["tinta"], lw=2.4, r0=BW / 2, r1=BW / 2 + 0.03)
# next mini-batch: from update back to forward, under the boxes
ax.add_patch(FancyArrowPatch((XS[-1], Y - BH / 2 - 0.05), (XS[0], Y - BH / 2 - 0.05),
                             connectionstyle="arc3,rad=-0.12", arrowstyle="-|>", mutation_scale=18,
                             color=C["gris"], lw=2.2))
ax.text(5.5, 0.18, "next mini-batch", ha="center", va="center", fontsize=17, color=C["gris"])
fig.savefig(Path(__file__).with_name("s01_f28_training_loop.svg"), metadata={"Date": None})
plt.close(fig)
print("ok s01_f28_training_loop.svg")
