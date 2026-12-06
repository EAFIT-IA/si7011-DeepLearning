"""Dimensions and parameter count for the S01 binary classifier."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import matplotlib as mpl
from tools.diagramas import C, caja, flecha, lienzo

widths = [2, 8, 1]
counts = [n_out * (n_in + 1) for n_in, n_out in zip(widths, widths[1:])]
assert counts == [24, 9] and sum(counts) == 33
fig, ax = lienzo()
for x, w, label, color in [(1.05, 1.6, "Input\n2 values", C["azul"]),
                           (4.3, 3.2, "8 hidden units\nReLU", C["teal"]),
                           (8.65, 3.7, "1 output logit\nsigmoid → probability", C["teal"])]:
    caja(ax, x, 3.3, w, 1.6, label, color=color, tam=16)
for start, end in [(1.9, 2.65), (5.95, 6.75)]:
    flecha(ax, (start, 3.3), (end, 3.3), r0=0, r1=0)
for i, x in enumerate((4.3, 8.65)):
    ax.text(x, 1.85, f"W: {widths[i+1]} × {widths[i]}    b: {widths[i+1]}",
            ha="center", fontsize=17)
    ax.text(x, 1.22, f"{counts[i]} parameters", ha="center", color=C["teal"])
ax.text(5.5, 0.35, "24 + 9 = 33 trainable parameters", ha="center", weight="bold")
mpl.rcParams["svg.fonttype"] = "path"
mpl.rcParams["svg.hashsalt"] = "si7011"
mpl.rcParams["savefig.bbox"] = None
fig.savefig(Path(__file__).with_name("s01_f45_mlp_shapes.svg"), metadata={"Date": None})
