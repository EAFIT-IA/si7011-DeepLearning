"""Forward values and backward slopes for one binary classification example."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import matplotlib as mpl
from tools.diagramas import C, caja, flecha, lienzo

x, w, b, y = 2, 1, -2, 1
z = w * x + b
p = 1 / (1 + math.exp(-z))
loss = -math.log(p)
dz = p - y
dw = x * dz
assert (z, p, dz, dw) == (0, 0.5, -0.5, -1)

for backward in (False, True):
    fig, ax = lienzo()
    nodes = [(1, 4, f"x = {x}"), (1, 2.8, f"w = {w}"), (1, 1.6, f"b = {b}"),
             (4, 2.8, f"z = {z}"), (7, 2.8, f"ŷ = {p}"), (9.9, 2.8, f"L ≈ {loss:.2f}"),
             (9.9, 4.5, f"y = {y}")]
    for a, c in [(0, 3), (1, 3), (2, 3), (3, 4), (4, 5), (6, 5)]:
        start, end = nodes[a][:2], nodes[c][:2]
        if backward and a in (0, 6):
            continue
        if backward:
            start, end = end, start
        vertical = start[0] == end[0]
        flecha(ax, start, end, r0=0.3 if vertical else 0.68,
               r1=0.35 if vertical else 0.73, color=C["teal"] if backward else C["gris"])
    for nx, ny, label in nodes:
        caja(ax, nx, ny, 1.65, 0.68, label, tam=16)
    labels = (["∂L/∂w = −1", "∂L/∂z = −0.5", "∂L/∂ŷ = −2", "start at L"]
              if backward else ["inputs", "wx + b", "sigmoid", "binary CE"])
    for pos, label in zip((1, 4, 7, 9.9), labels):
        ax.text(pos, 0.72, label, ha="center", fontsize=15, color=C["teal"])
    direction = "backward" if backward else "forward"
    mpl.rcParams["svg.fonttype"] = "path"
    mpl.rcParams["svg.hashsalt"] = "si7011"
    mpl.rcParams["savefig.bbox"] = None
    fig.savefig(Path(__file__).with_name(f"s01_f42_{direction}.svg"), metadata={"Date": None})
