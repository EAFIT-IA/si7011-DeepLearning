"""Apply the same activation independently to each output of the F30 layer."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import matplotlib as mpl
from tools.diagramas import C, caja, flecha, lienzo, nodo

fig, ax = lienzo()
rows = [4.15, 2.75, 1.35]
for i, y in enumerate(rows, 1):
    nodo(ax, 1.2, y, f"$x_{i}$", color=C["azul"], relleno="#e8f1fa")
    for source_y in rows:
        flecha(ax, (1.2, source_y), (4.2, y), lw=1.6)
    nodo(ax, 4.2, y, f"$z_{i}$")
    flecha(ax, (4.2, y), (6.7, y), r1=0.5)
    caja(ax, 6.7, y, 1.1, 0.8, "φ", color=C["teal"], relleno=C["fondo_teal"])
    flecha(ax, (6.7, y), (9.3, y), r0=0.5)
    nodo(ax, 9.3, y, f"$h_{i}$", color=C["teal"])
for x, label in [(1.2, "inputs"), (4.2, "Wx + b"), (6.7, "activation"), (9.3, "hidden units")]:
    ax.text(x, 0.48, label, ha="center", fontsize=15)
mpl.rcParams["svg.fonttype"] = "path"
mpl.rcParams["svg.hashsalt"] = "si7011"
mpl.rcParams["savefig.bbox"] = None
fig.savefig(Path(__file__).with_name("s01_f30phi_hidden.svg"), metadata={"Date": None})
