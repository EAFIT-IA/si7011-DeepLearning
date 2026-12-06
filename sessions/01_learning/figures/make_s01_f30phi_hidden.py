"""S01-F30φ: the F30 layer with the same activation φ on each output (slide P3-07).

Drawn at 7.5 × 5.5 in for the figure + panel layout (style_guide §2b); the equation h = φ(W x + b)
is in the panel, not in the figure.
Run from the repo root:  python sessions/01_learning/figures/make_s01_f30phi_hidden.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import matplotlib as mpl
from tools.diagramas import C, caja, flecha, lienzo, nodo

fig, ax = lienzo(7.5, 5.5)
rows, R = [4.55, 2.95, 1.35], 0.42
X_IN, X_Z, X_PHI, X_H = 0.75, 2.75, 4.75, 6.75
for i, y in enumerate(rows, 1):
    nodo(ax, X_IN, y, f"$x_{i}$", color=C["azul"], relleno="#e8f1fa", r=R, tam=21)
    for source_y in rows:
        flecha(ax, (X_IN, source_y), (X_Z, y), lw=1.6, r0=R, r1=R)
    nodo(ax, X_Z, y, f"$z_{i}$", r=R, tam=21)
    flecha(ax, (X_Z, y), (X_PHI, y), r0=R, r1=0.5, color=C["tinta"])
    caja(ax, X_PHI, y, 0.95, 0.8, "φ", color=C["teal"], relleno=C["fondo_teal"], tam=24)
    flecha(ax, (X_PHI, y), (X_H, y), r0=0.5, r1=R, color=C["tinta"])
    nodo(ax, X_H, y, f"$h_{i}$", color=C["teal"], r=R, tam=21)
for x, label in [(X_IN, "inputs"), (X_Z, "W x + b"), (X_PHI, "activation"), (X_H, "hidden units")]:
    ax.text(x, 0.3, label, ha="center", fontsize=17, color=C["teal"] if x in (X_PHI, X_H) else C["tinta"])
mpl.rcParams["svg.fonttype"] = "path"
mpl.rcParams["svg.hashsalt"] = "si7011"
mpl.rcParams["savefig.bbox"] = None
fig.savefig(Path(__file__).with_name("s01_f30phi_hidden.svg"), metadata={"Date": None})
