"""Trace fitted parameters and fresh inputs into a prediction."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import matplotlib as mpl
from tools.diagramas import C, caja, flecha, lienzo

fig, ax = lienzo()
for x, label, color in [(1.25, "Labeled\nexamples", C["azul"]), (4, "Train\nmodel", C["teal"]),
                        (6.85, "Save\nparameters", C["teal"]), (9.7, "Load and\npredict", C["teal"])]:
    caja(ax, x, 2.75, 2.25, 1.35, label, color=color, tam=17)
for start, end in [(2.43, 2.82), (5.18, 5.67), (8.02, 8.52)]:
    flecha(ax, (start, 2.75), (end, 2.75), r0=0, r1=0, cabeza=13)
ax.text(9.7, 4.8, "New input", ha="center", color=C["azul"])
flecha(ax, (9.7, 4.5), (9.7, 3.45), r0=0, r1=0)
ax.text(1.25, 1.5, "1.1–1.2", ha="center", fontsize=15)
ax.text(4, 1.5, "Notebooks 1.3–1.5", ha="center", fontsize=15)
ax.text(6.85, 1.5, "mlp_lunas.pt", ha="center", fontsize=15)
ax.text(9.7, 1.5, "Notebook 1.6", ha="center", fontsize=15)
mpl.rcParams["svg.fonttype"] = "path"
mpl.rcParams["svg.hashsalt"] = "si7011"
mpl.rcParams["savefig.bbox"] = None
fig.savefig(Path(__file__).with_name("s01_f46_pipeline.svg"), metadata={"Date": None})
