"""S01-F31 (v3), P2-16: W next to its gradient, row i of one ↔ row i of the other (build of 4 steps).

Matrices drawn large so the build fills the full-figure frame (style_guide §2b).
Run from the repo root:  python sessions/01_learning/figures/make_s01_f31_gradient_rows.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import matplotlib as mpl
from tools.diagramas import C, lienzo, matriz, resaltar_fila

AC, AL, YC = 1.35, 1.15, 2.85   # cell width, cell height, vertical centre
for step in range(4):
    fig, ax = lienzo(completo=True)
    for x0, heading, gradient in [(0.9, "W", False), (6.05, "W.grad", True)]:
        cells = []
        for i in range(1, 4):
            row = []
            for j in range(1, 4):
                w = f"w_{{{i}{j}}}"
                row.append(r"$\frac{\partial L}{\partial " + w + "}$" if gradient else "$" + w + "$")
            cells.append(row)
        if step:
            resaltar_fila(ax, x0, x0 + 3 * AC, YC + (2 - step) * AL, alto_celda=AL)
        matriz(ax, x0, YC, cells, ancho_celda=AC, alto_celda=AL, tam=32 if gradient else 27)
        ax.text(x0 + 1.5 * AC, YC + 1.5 * AL + 0.3, heading, ha="center", fontsize=25)
    label = f"Neuron {step}   ·   corresponding rows" if step else "3 neurons   ×   3 input weights"
    ax.text(5.5, 0.38, label, ha="center", color=C["teal"], fontsize=21)
    mpl.rcParams["svg.fonttype"] = "path"
    mpl.rcParams["svg.hashsalt"] = "si7011"
    mpl.rcParams["savefig.bbox"] = None
    fig.savefig(Path(__file__).with_name(f"s01_f31_row{step}.svg"), metadata={"Date": None})
