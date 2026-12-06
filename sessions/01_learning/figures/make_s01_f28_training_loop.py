"""The operations performed on one mini-batch in the S01 PyTorch loop."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import matplotlib as mpl
from tools.diagramas import C, caja, flecha, lienzo

fig, ax = lienzo()
stages = [(2.6, 4, "1   Forward", "Compute logits"),
          (8.4, 4, "2   Loss", "Compare logits with targets"),
          (8.4, 1.4, "3   Backward", "Clear gradients, then fill .grad"),
          (2.6, 1.4, "4   Update", "Optimizer changes W and b")]
for x, y, label, action in stages:
    caja(ax, x, y, 4.7, 1.25, color=C["teal"])
    ax.text(x, y + 0.22, label, ha="center", va="center", fontsize=19, weight="bold")
    ax.text(x, y - 0.27, action, ha="center", va="center", fontsize=14)
for start, end in [((5.0, 4), (6, 4)), ((8.4, 3.34), (8.4, 2.07)),
                   ((6, 1.4), (5, 1.4)), ((2.6, 2.07), (2.6, 3.34))]:
    flecha(ax, start, end, r0=0, r1=0)
ax.text(2.4, 2.7, "next batch", ha="right", va="center", fontsize=14)
mpl.rcParams["svg.fonttype"] = "path"
mpl.rcParams["svg.hashsalt"] = "si7011"
mpl.rcParams["savefig.bbox"] = None
fig.savefig(Path(__file__).with_name("s01_f28_training_loop.svg"), metadata={"Date": None})
