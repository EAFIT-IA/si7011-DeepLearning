"""Disjoint examples for training and validation, with a frozen-model evaluation."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import matplotlib as mpl
from tools.diagramas import C, caja, flecha, lienzo

train, validation = [1, 3, 4, 6], [2, 5]
assert set(train).isdisjoint(validation) and sorted(train + validation) == list(range(1, 7))
fig, ax = lienzo()
caja(ax, 1.55, 2.7, 2.55, 1.0, "6 examples")
for ids, y, group, action, color in [(train, 4.1, "Training", "Fit parameters", C["azul"]),
                                    (validation, 1.4, "Validation", "Measure accuracy", C["naranja"])]:
    flecha(ax, (2.85, 2.7), (3.95, y), r0=0, r1=0)
    caja(ax, 5.45, y, 2.9, 1.25, group + "\n" + ", ".join(map(str, ids)), color=color, tam=17)
    flecha(ax, (6.95, y), (7.6, y), r0=0, r1=0)
    caja(ax, 9.2, y, 3.0, 1.25, action, color=color, tam=16)
flecha(ax, (9.2, 3.42), (9.2, 2.1), r0=0, r1=0, color=C["teal"])
ax.text(8.96, 2.77, "fitted model", ha="right", va="center", fontsize=14, color=C["teal"])
mpl.rcParams["svg.fonttype"] = "path"
mpl.rcParams["svg.hashsalt"] = "si7011"
mpl.rcParams["savefig.bbox"] = None
fig.savefig(Path(__file__).with_name("s01_f43_data_split.svg"), metadata={"Date": None})
