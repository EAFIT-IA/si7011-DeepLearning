"""S01-F48 (v3), P3-13b: layers as building blocks.

Top: one layer and its two duties. Forward: input → output. Backward: the gradient of the loss with
respect to its output → the gradient with respect to its input (passed to the layer before), plus
the gradients of its own parameters (W.grad, b.grad). Bottom: the MLP of notebook 1.5 as a row of
such blocks, each with the factor it applies going back (the same factors as animation E10:
× Wᵀ for a Linear layer, × 1 where z > 0 else 0 for ReLU), the loss starting the backward pass.
Full-figure frame (style_guide §2b).

Run from the repo root:  python sessions/01_learning/figures/make_s01_f48_layer_blocks.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import matplotlib as mpl
import matplotlib.pyplot as plt
from tools.diagramas import C, caja, flecha, lienzo

mpl.rcParams["svg.fonttype"] = "path"
mpl.rcParams["svg.hashsalt"] = "si7011"
mpl.rcParams["savefig.bbox"] = None
fig, ax = lienzo(completo=True)
FWD, BWD = C["tinta"], C["naranja"]

# ---- one block
YB, BW, BH = 4.05, 2.6, 1.15
caja(ax, 5.5, YB, BW, BH, "", color=C["teal"], relleno=C["fondo_teal"], lw=2.8)
ax.text(5.5, YB + 0.2, "one layer", ha="center", va="center", fontsize=22, fontweight="bold", color=C["teal"])
ax.text(5.5, YB - 0.25, "W, b", ha="center", va="center", fontsize=18, color=C["teal"])
yf, yb = YB + 0.3, YB - 0.3
flecha(ax, (2.45, yf), (5.5 - BW / 2, yf), color=FWD, lw=2.8, r0=0, r1=0.02)
flecha(ax, (5.5 + BW / 2, yf), (8.55, yf), color=FWD, lw=2.8, r0=0, r1=0.02)
flecha(ax, (8.55, yb), (5.5 + BW / 2, yb), color=BWD, lw=2.8, r0=0, r1=0.02)
flecha(ax, (5.5 - BW / 2, yb), (2.45, yb), color=BWD, lw=2.8, r0=0, r1=0.02)
ax.text(2.35, yf, "input", ha="right", va="center", fontsize=19, color=FWD)
ax.text(8.65, yf, "output", ha="left", va="center", fontsize=19, color=FWD)
ax.text(2.35, yb, "∂L/∂input", ha="right", va="center", fontsize=19, color=BWD)
ax.text(8.65, yb, "∂L/∂output", ha="left", va="center", fontsize=19, color=BWD)
ax.text(3.35, yf + 0.25, "forward", ha="center", va="bottom", fontsize=16, color=FWD)
ax.text(3.35, yb - 0.25, "backward", ha="center", va="top", fontsize=16, color=BWD)
flecha(ax, (5.5, YB - BH / 2), (5.5, 2.95), color=BWD, lw=2.2, r0=0, r1=0.02)
ax.text(5.65, 3.08, "W.grad, b.grad", ha="left", va="center", fontsize=17, color=BWD, family="monospace")

# ---- the network as a row of blocks
YR, W2, H2 = 1.5, 2.0, 0.85
bloques = [("Linear", "× Wᵀ  ·  W.grad"), ("ReLU", "× 1 if z > 0, else 0"),
           ("Linear", "× Wᵀ  ·  W.grad"), ("loss", "starts the backward")]
xs = [1.45, 4.1, 6.75, 9.4]
for x, (nombre, regla) in zip(xs, bloques):
    color = C["rojo"] if nombre == "loss" else C["teal"]
    caja(ax, x, YR, W2, H2, nombre, color=color, relleno="#fbeaea" if nombre == "loss" else C["fondo_teal"],
         tam=20, lw=2.4)
    ax.text(x, YR - H2 / 2 - 0.32, regla, ha="center", va="center", fontsize=15, color=BWD)
for x0, x1 in zip(xs, xs[1:]):
    flecha(ax, (x0 + W2 / 2, YR + 0.18), (x1 - W2 / 2, YR + 0.18), color=FWD, lw=2.2, r0=0, r1=0.02, cabeza=13)
    flecha(ax, (x1 - W2 / 2, YR - 0.18), (x0 + W2 / 2, YR - 0.18), color=BWD, lw=2.2, r0=0, r1=0.02, cabeza=13)
ax.plot([0.3, 10.7], [2.6, 2.6], color=C["gris_claro"], lw=1.2)
ax.text(0.35, 2.4, "a network: blocks in a row", ha="left", va="center", fontsize=16, color=C["gris"])
fig.savefig(Path(__file__).with_name("s01_f48_layer_blocks.svg"), metadata={"Date": None})
plt.close(fig)
print("ok s01_f48_layer_blocks.svg")
