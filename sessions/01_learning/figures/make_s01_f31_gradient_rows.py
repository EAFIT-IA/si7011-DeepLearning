"""Build the correspondence between a neuron's weights and its loss derivatives."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import matplotlib as mpl
from tools.diagramas import C, lienzo, matriz, resaltar_fila

for step in range(4):
    fig, ax = lienzo()
    for x0, heading, gradient in [(1.2, "W", False), (6.4, "W.grad", True)]:
        cells = []
        for i in range(1, 4):
            row = []
            for j in range(1, 4):
                w = f"w_{{{i}{j}}}"
                row.append(r"$\frac{\partial L}{\partial " + w + "}$" if gradient else "$" + w + "$")
            cells.append(row)
        if step:
            resaltar_fila(ax, x0, x0 + 3.3, 2.7 + (2 - step) * 0.95, alto_celda=0.95)
        matriz(ax, x0, 2.7, cells, ancho_celda=1.1, alto_celda=0.95, tam=18)
        ax.text(x0 + 1.65, 4.55, heading, ha="center", fontsize=19)
    label = f"Neuron {step}   ·   corresponding rows" if step else "3 neurons   ×   3 input weights"
    ax.text(5.5, 0.5, label, ha="center", color=C["teal"], fontsize=17)
    mpl.rcParams["svg.fonttype"] = "path"
    mpl.rcParams["svg.hashsalt"] = "si7011"
    mpl.rcParams["savefig.bbox"] = None
    fig.savefig(Path(__file__).with_name(f"s01_f31_row{step}.svg"), metadata={"Date": None})
