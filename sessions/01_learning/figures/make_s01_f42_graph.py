"""S01-F42 (v3): computational graph of one binary-classification example (slides P2-12, P2-13).

x = 2, w = 1, b = −2, y = 1  →  z = 0  →  ŷ = σ(0) = 0.5  →  L = −log ŷ ≈ 0.69
backward: ∂L/∂ŷ = −1/ŷ = −2 · ∂L/∂z = ŷ − y = −0.5 · ∂L/∂w = x · ∂L/∂z = −1 (what w.grad holds)

Two outputs, each drawn for its frame (style_guide §2b):
  s01_f42_forward.svg          full figure, P2-12: the graph with the value on every node
  s01_f42s_backward_strip.svg  strip under the autograd code of P2-13 (11 × 2.8 in): the path
                               w → z → ŷ → L read backwards, the slope under each node

Run from the repo root:  python sessions/01_learning/figures/make_s01_f42_graph.py
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import matplotlib as mpl
import matplotlib.pyplot as plt
from tools.diagramas import C, caja, flecha, lienzo

SALIDA = Path(__file__).parent
x, w, b, y = 2, 1, -2, 1
z = w * x + b
p = 1 / (1 + math.exp(-z))
loss = -math.log(p)
dp = -1 / p
dz = p - y
dw = x * dz
assert (z, p, dp, dz, dw) == (0, 0.5, -2, -0.5, -1) and abs(loss - 0.693) < 1e-3
m = lambda v: f"{v:g}".replace("-", "−")

mpl.rcParams["svg.fonttype"] = "path"
mpl.rcParams["svg.hashsalt"] = "si7011"
mpl.rcParams["savefig.bbox"] = None
BW, BH = 2.0, 0.85                          # box size (in)

# ---- forward, full figure
fig, ax = lienzo(completo=True)
X = [1.25, 4.15, 7.05, 9.75]
nodos = {"x": (X[0], 4.35, f"x = {m(x)}", C["azul"]), "w": (X[0], 2.85, f"w = {m(w)}", C["teal"]),
         "b": (X[0], 1.35, f"b = {m(b)}", C["teal"]), "z": (X[1], 2.85, f"z = {m(z)}", C["tinta"]),
         "p": (X[2], 2.85, f"ŷ = {m(p)}", C["tinta"]), "L": (X[3], 2.85, f"L ≈ {loss:.2f}", C["rojo"]),
         "y": (X[3], 4.6, f"y = {m(y)}", C["naranja"])}
for a, c in [("x", "z"), ("w", "z"), ("b", "z"), ("z", "p"), ("p", "L"), ("y", "L")]:
    (x0, y0), (x1, y1) = nodos[a][:2], nodos[c][:2]
    vertical = x0 == x1
    flecha(ax, (x0, y0), (x1, y1), color=C["gris"], lw=2.4,
           r0=BH / 2 if vertical else BW / 2, r1=BH / 2 + 0.05 if vertical else BW / 2 + 0.05)
for nx, ny, texto, color in nodos.values():
    caja(ax, nx, ny, BW, BH, texto, color=color, tam=22)
for pos, texto in zip(X, ["inputs", "w x + b", "sigmoid", "binary cross-entropy"]):
    ax.text(pos, 0.35, texto, ha="center", fontsize=19, color=C["teal"])
fig.savefig(SALIDA / "s01_f42_forward.svg", metadata={"Date": None})
plt.close(fig)
print("ok s01_f42_forward.svg")

# ---- backward, strip
fig, ax = lienzo(11, 2.8, completo=True)
camino = [(f"w = {m(w)}", f"w.grad = {m(dw)}", C["teal"]), (f"z = {m(z)}", f"∂L/∂z = {m(dz)}", C["tinta"]),
          (f"ŷ = {m(p)}", f"∂L/∂ŷ = {m(dp)}", C["tinta"]), (f"L ≈ {loss:.2f}", "start at L", C["rojo"])]
for k, (valor, pendiente, color) in enumerate(camino):
    caja(ax, X[k], 1.95, BW, BH, valor, color=color, tam=22)
    ax.text(X[k], 0.75, pendiente, ha="center", va="center", fontsize=22,
            color=C["naranja"] if k == 0 else C["teal"], fontweight="bold" if k == 0 else "normal")
    if k:
        flecha(ax, (X[k], 1.95), (X[k - 1], 1.95), color=C["teal"], lw=2.6, r0=BW / 2, r1=BW / 2 + 0.05)
fig.savefig(SALIDA / "s01_f42s_backward_strip.svg", metadata={"Date": None})
plt.close(fig)
print("ok s01_f42s_backward_strip.svg")
