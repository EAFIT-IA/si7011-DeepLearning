"""S01-F47 (v3), P3-13a: the computational graph of the MLP 2 → 8 → 1 of notebook 1.5.

The F42 graph (one neuron, P2-12) scaled up to the network: tensors in rounded boxes, operations
in teal, the parameters W₁, b₁, W₂, b₂ entering their Linear operation the way w and b enter F42,
the target y entering the loss. Under each tensor its shape for one example. The forward pass
computes and stores every tensor; backward (E10, next slide) walks the same graph in reverse.
Full-figure frame (style_guide §2b).

Run from the repo root:  python sessions/01_learning/figures/make_s01_f47_mlp_graph.py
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

Y, YP = 2.6, 4.2                  # main row, parameter row
TW, OW, H = 0.85, 1.08, 0.8           # tensor width, operation width, height
# (kind, label, shape, colour)
fila = [("t", "x", "(2)", C["azul"]), ("o", "Linear", "", C["teal"]), ("t", "z₁", "(8)", C["tinta"]),
        ("o", "ReLU", "", C["teal"]), ("t", "h", "(8)", C["tinta"]), ("o", "Linear", "", C["teal"]),
        ("t", "z₂", "(1)", C["tinta"]), ("o", "σ, BCE", "", C["teal"]), ("t", "L", "number", C["rojo"])]
GAP = 0.2
total = sum(TW if k == "t" else OW for k, *_ in fila) + GAP * (len(fila) - 1)
x = (11 - total) / 2
centros = []
for k, texto, forma, color in fila:
    w = TW if k == "t" else OW
    cx = x + w / 2
    centros.append((cx, w))
    if k == "t":
        caja(ax, cx, Y, w, H, texto, color=color, relleno="white", tam=22, lw=2.4)
        ax.text(cx, Y - H / 2 - 0.32, forma, ha="center", va="center", fontsize=16, color=C["gris"])
    else:
        caja(ax, cx, Y, w, H, texto, color=color, relleno=C["fondo_teal"], tam=17, lw=2.4)
    x += w + GAP
assert x - GAP <= 10.95, x
for (c0, w0), (c1, w1) in zip(centros, centros[1:]):
    flecha(ax, (c0 + w0 / 2, Y), (c1 - w1 / 2, Y), color=C["tinta"], lw=2.2, r0=0, r1=0.02, cabeza=13)

# parameters into their Linear, target into the loss
for k_op, etiquetas in [(1, ["W₁ (8 × 2)", "b₁ (8)"]), (5, ["W₂ (1 × 8)", "b₂ (1)"])]:
    cx = centros[k_op][0]
    for dx, et in zip((-0.62, 0.62), etiquetas):
        caja(ax, cx + dx, YP, 1.15, 0.62, et, color=C["teal"], relleno="white", tam=15, lw=2)
        flecha(ax, (cx + dx, YP - 0.31), (cx + dx * 0.35, Y + H / 2), color=C["teal"], lw=1.8,
               r0=0, r1=0.02, cabeza=11)
cy = centros[7][0]
caja(ax, cy, YP, 0.9, 0.62, "y", color=C["naranja"], relleno="white", tam=20, lw=2)
flecha(ax, (cy, YP - 0.31), (cy, Y + H / 2), color=C["naranja"], lw=1.8, r0=0, r1=0.02, cabeza=11)
ax.text(centros[3][0], YP + 0.72, "parameters: the numbers training changes", ha="center", va="center",
        fontsize=17, color=C["teal"])

ax.text(5.5, 1.05, "forward: every box is computed from left to right and stored", ha="center",
        va="center", fontsize=19, color=C["tinta"])
ax.text(5.5, 0.55, "backward reads the same graph from right to left", ha="center", va="center",
        fontsize=17, color=C["naranja"])
fig.savefig(Path(__file__).with_name("s01_f47_mlp_graph.svg"), metadata={"Date": None})
plt.close(fig)
print("ok s01_f47_mlp_graph.svg")
