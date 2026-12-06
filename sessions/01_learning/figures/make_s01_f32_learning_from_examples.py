"""S01-F32 (v3): learning means choosing the numbers inside the model from examples (slide P1-02).

Two frames:
  a) a table of examples (x1, x2 -> y) goes into a model whose numbers theta are unknown
  b) + the model's predictions y-hat next to the targets y: learning = make them agree
Replaces the v2 F01A (dataset formalism, two panels, examples box) in v3.

Run from the repo root:  python sessions/01_learning/figures/make_s01_f32_learning_from_examples.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.paleta import C                                  # noqa: E402
from tools.diagramas import lienzo, caja, flecha           # noqa: E402

SALIDA = Path(__file__).parent
FILAS = [("0.5", "1.2", "0"), ("2.1", "0.1", "1"), ("1.0", "0.8", "0"), ("0.3", "1.5", "1")]
PRED = ["0.2", "0.9", "0.6", "0.7"]
Y0, DY = 4.0, 0.62


def tabla(ax, x0, encabezado, columnas, colores):
    for j, (h, col) in enumerate(zip(encabezado, colores)):
        ax.text(x0 + j * 0.85, Y0 + 0.62, h, ha="center", fontsize=18, color=col, fontweight="bold")
        for i, fila in enumerate(columnas):
            ax.text(x0 + j * 0.85, Y0 - i * DY, fila[j], ha="center", va="center", fontsize=17,
                    color=col)
    ax.plot([x0 - 0.4, x0 + (len(encabezado) - 1) * 0.85 + 0.4], [Y0 + 0.4] * 2,
            color=C["gris_claro"], lw=1.5)


def dibujar(paso):
    fig, ax = lienzo()
    tabla(ax, 0.8, ["$x_1$", "$x_2$"], FILAS, [C["azul"], C["azul"]])
    ax.text(1.22, 1.15, "examples", ha="center", fontsize=15, color=C["azul"])
    flecha(ax, (2.6, 3.1), (4.0, 3.1), color=C["tinta"], lw=2.4, r0=0, r1=0)
    caja(ax, 5.3, 3.1, 2.4, 1.7, "", color=C["teal"], relleno=C["fondo_teal"])
    ax.text(5.3, 3.45, "model", ha="center", fontsize=19, color=C["teal"], fontweight="bold")
    ax.text(5.3, 2.75, r"numbers $\theta$ = ?" if paso == 1 else r"numbers $\theta$",
            ha="center", fontsize=17, color=C["teal"])
    flecha(ax, (6.6, 3.1), (8.0, 3.1), color=C["tinta"], lw=2.4, r0=0, r1=0)
    if paso == 1:
        ax.text(8.3, 3.1, "?", va="center", fontsize=26, color=C["gris"])
    else:
        tabla(ax, 8.55, ["ŷ", "y"], [(p, f[2]) for p, f in zip(PRED, FILAS)],
              [C["teal"], C["tinta"]])
        ax.text(8.97, 1.15, "prediction · target", ha="center", fontsize=15, color=C["tinta"])
        ax.text(5.5, 0.35, r"learning: adjust $\theta$ so that ŷ approximates y",
                ha="center", fontsize=17, color=C["tinta"],
                bbox=dict(fc=C["fondo_naranja"], ec=C["naranja"], boxstyle="round,pad=0.35"))
    return fig


for nombre, paso in [("a_examples", 1), ("b_learning", 2)]:
    fig = dibujar(paso)
    fig.savefig(SALIDA / f"s01_f32{nombre}.svg")
    plt.close(fig)
    print("ok", f"s01_f32{nombre}.svg")
