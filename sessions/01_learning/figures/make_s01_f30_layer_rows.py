"""S01-F30 (v3): from one neuron to a layer — each row of W is one neuron (slides P1-05, P1-06).

Left: 3 inputs feed 3 neurons. Right: the same layer as z = W x + b.
  a) the layer, nothing highlighted
  b) neuron 1 and row 1 of W (and b1, z1) in orange
  c) neuron 2 and row 2
  d) neuron 3 and row 3
  e) everything in place: "row i of W = the weights of neuron i"
  e_panel) e redrawn for the figure + panel frame of P1-14 (7.5 × 5.5): the layer above, z = W x + b below
w_ij = weight from input j to neuron i, so W has one row per neuron and one column per input
(PyTorch: nn.Linear(in, out).weight has shape (out, in)).

Run from the repo root:  python sessions/01_learning/figures/make_s01_f30_layer_rows.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.paleta import C                                           # noqa: E402
from tools.diagramas import lienzo, nodo, flecha, matriz, resaltar_fila  # noqa: E402

SALIDA = Path(__file__).parent
Y = [4.15, 2.75, 1.35]                       # rows of the drawing (inputs and neurons)
X_IN, X_N = 0.7, 3.4
AC = 0.62                                    # cell height, same as matriz()


def dibujar(activa=None, final=False):
    fig, ax = lienzo()
    for j, y in enumerate(Y):
        nodo(ax, X_IN, y, f"$x_{j + 1}$", color=C["azul"], relleno="#e8f1fa")
    for i, yi in enumerate(Y):
        on = activa == i
        col = C["naranja"] if on else (C["tinta"] if final else C["gris"])
        for j, yj in enumerate(Y):
            flecha(ax, (X_IN, yj), (X_N, yi), color=col if (on or final) else C["gris_claro"],
                   lw=2.6 if on else 1.6)
        nodo(ax, X_N, yi, f"$z_{i + 1}$", color=col, relleno=C["fondo_naranja"] if on else "white")
    ax.text(X_IN, 0.45, "inputs", ha="center", color=C["azul"], fontsize=14)
    ax.text(X_N, 0.45, "neurons", ha="center", color=C["tinta"], fontsize=14)

    # z = W x + b, aligned with the neurons
    yc = Y[1]
    zx0 = 4.9
    cols_z = [[C["naranja"] if activa == i else C["tinta"]] for i in range(3)]
    _, zx1, _, _ = matriz(ax, zx0, yc, [[f"$z_{i + 1}$"] for i in range(3)], cols_z, ancho_celda=0.62)
    ax.text(zx1 + 0.38, yc, "$=$", va="center", ha="center", fontsize=20)
    wx0 = zx1 + 0.75
    celdas = [[f"$w_{{{i + 1}{j + 1}}}$" for j in range(3)] for i in range(3)]
    colw = [[C["naranja"] if activa == i else C["tinta"]] * 3 for i in range(3)]
    if activa is not None:
        y_fila = yc + AC - activa * AC
        resaltar_fila(ax, wx0, wx0 + 3 * 0.78, y_fila)
    _, wx1, wy0, wy1 = matriz(ax, wx0, yc, celdas, colw)
    _, xx1, _, _ = matriz(ax, wx1 + 0.12, yc, [[f"$x_{j + 1}$"] for j in range(3)],
                          [[C["azul"]]] * 3, ancho_celda=0.62)
    ax.text(xx1 + 0.12, yc, "$+$", va="center", fontsize=20)
    cols_b = [[C["naranja"] if activa == i else C["teal"]] for i in range(3)]
    matriz(ax, xx1 + 0.5, yc, [[f"$b_{i + 1}$"] for i in range(3)], cols_b, ancho_celda=0.62)
    ax.text((wx0 + wx1) / 2, wy0 - 0.3, "W", ha="center", va="top", fontsize=19, color=C["tinta"],
            fontweight="bold")

    if activa is not None:
        ax.text((wx0 + wx1) / 2, wy1 + 0.25,
                f"row {activa + 1} = the weights of neuron {activa + 1}",
                ha="center", fontsize=16, color=C["naranja"])
    if final:
        ax.text((wx0 + wx1) / 2, wy1 + 0.25, "one row per neuron · one column per input",
                ha="center", fontsize=16, color=C["tinta"])
    return fig


def dibujar_panel():
    """F30e for the figure + panel layout (style_guide §2b): layer on top, equation below."""
    fig, ax = lienzo(7.5, 5.5)
    yr, xi, xn = [5.1, 4.25, 3.4], 2.3, 5.2
    for j, y in enumerate(yr):
        nodo(ax, xi, y, f"$x_{j + 1}$", color=C["azul"], relleno="#e8f1fa")
    for i, yi in enumerate(yr):
        for yj in yr:
            flecha(ax, (xi, yj), (xn, yi), color=C["tinta"], lw=1.6)
        nodo(ax, xn, yi, f"$z_{i + 1}$")
    ax.text(xi - 0.6, yr[1], "inputs", ha="right", va="center", color=C["azul"], fontsize=17)
    ax.text(xn + 0.6, yr[1], "neurons", ha="left", va="center", color=C["tinta"], fontsize=17)
    yc, zx0 = 1.2, 0.95
    _, zx1, _, _ = matriz(ax, zx0, yc, [[f"$z_{i + 1}$"] for i in range(3)], ancho_celda=0.62)
    ax.text(zx1 + 0.38, yc, "$=$", va="center", ha="center", fontsize=20)
    wx0 = zx1 + 0.75
    _, wx1, wy0, wy1 = matriz(ax, wx0, yc, [[f"$w_{{{i + 1}{j + 1}}}$" for j in range(3)] for i in range(3)])
    _, xx1, _, _ = matriz(ax, wx1 + 0.12, yc, [[f"$x_{j + 1}$"] for j in range(3)], [[C["azul"]]] * 3,
                          ancho_celda=0.62)
    ax.text(xx1 + 0.12, yc, "$+$", va="center", fontsize=20)
    matriz(ax, xx1 + 0.5, yc, [[f"$b_{i + 1}$"] for i in range(3)], [[C["teal"]]] * 3, ancho_celda=0.62)
    ax.text((wx0 + wx1) / 2, wy1 + 0.12, "W", ha="center", va="bottom", fontsize=20, fontweight="bold")
    return fig


fig = dibujar_panel()
fig.savefig(SALIDA / "s01_f30e_all_panel.svg")
plt.close(fig)
print("ok", "s01_f30e_all_panel.svg")

for nombre, kw in [("a_layer", {}), ("b_row1", dict(activa=0)), ("c_row2", dict(activa=1)),
                   ("d_row3", dict(activa=2)), ("e_all", dict(final=True))]:
    fig = dibujar(**kw)
    fig.savefig(SALIDA / f"s01_f30{nombre}.svg")
    plt.close(fig)
    print("ok", f"s01_f30{nombre}.svg")
