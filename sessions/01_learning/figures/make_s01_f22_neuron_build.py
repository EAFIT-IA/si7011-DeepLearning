"""S01-F22 (v3): one neuron, built in five steps on the same canvas (slide P1-03).

  a) the inputs x1, x2, x3
  b) + one weight per input, all arriving at a sum
  c) + the bias, and the score z leaves the sum
  d) + the activation phi, output a = phi(z)
  e) the same neuron with numbers: x = (2, 1, -1), w = (0.5, -1, 2), b = 0.5  ->  z = -1.5

This drawing is THE neuron of the course (style_guide §4): reuse it, do not redraw it.
Run from the repo root:  python sessions/01_learning/figures/make_s01_f22_neuron_build.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt

m = lambda v: f"{v:g}".replace("-", "\u2212")                # true minus sign

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.paleta import C                                    # noqa: E402
from tools.diagramas import lienzo, nodo, flecha, caja        # noqa: E402

SALIDA = Path(__file__).parent
X_IN, Y_IN = 1.3, [4.3, 2.75, 1.2]
SUMA, PHI, SAL = (5.6, 2.75), (8.0, 2.75), (10.1, 2.75)
NUM = dict(x=[2, 1, -1], w=[0.5, -1, 2], b=0.5)
z_num = sum(a * b for a, b in zip(NUM["x"], NUM["w"])) + NUM["b"]          # -1.5


def dibujar(paso, numeros=False):
    fig, ax = lienzo()
    for k, y in enumerate(Y_IN):                                           # a) inputs
        etiqueta = m(NUM['x'][k]) if numeros else f"$x_{k + 1}$"
        nodo(ax, X_IN, y, etiqueta, color=C["azul"], relleno="#e8f1fa")
    if not numeros:
        ax.text(X_IN, 0.35, "inputs", ha="center", color=C["azul"], fontsize=15)

    if paso >= 2:                                                          # b) weights + sum
        nodo(ax, *SUMA, r"$\Sigma$", r=0.55, tam=24)
        for k, y in enumerate(Y_IN):
            flecha(ax, (X_IN, y), SUMA, color=C["teal"], lw=2.4, r1=0.55)
            xm, ym = X_IN + 0.45 * (SUMA[0] - X_IN), y + 0.45 * (SUMA[1] - y)
            txt = "×" + m(NUM['w'][k]) if numeros else f"$w_{k + 1}$"
            ax.text(xm, ym + 0.28, txt, ha="center", fontsize=18, color=C["teal"],
                    bbox=dict(fc="white", ec="none", pad=1))
        if not numeros:
            ax.text(3.45, 0.35, "weights", ha="center", color=C["teal"], fontsize=15)

    if paso >= 3:                                                          # c) bias + z
        caja(ax, SUMA[0], 4.75, 0.9, 0.6, m(NUM['b']) if numeros else "$b$",
             color=C["teal"], relleno="#e3f1ef")
        flecha(ax, (SUMA[0], 4.45), SUMA, color=C["teal"], lw=2.4, r0=0, r1=0.55)
        ax.text(SUMA[0] + 0.62, 4.75, "bias", va="center", color=C["teal"], fontsize=15)
        destino = PHI if paso >= 4 else (7.7, 2.75)
        flecha(ax, SUMA, destino, color=C["tinta"], lw=2.4, r0=0.55, r1=0.55 if paso >= 4 else 0)
        ax.text(6.75, 3.12, "z = " + m(z_num) if numeros else "$z$", ha="center",
                fontsize=19, color=C["tinta"])

    if paso >= 4:                                                          # d) activation
        caja(ax, *PHI, 1.0, 0.9, r"$\varphi$", color=C["tinta"], relleno="#f1f3f5", tam=24)
        flecha(ax, (PHI[0] + 0.5, PHI[1]), SAL, color=C["tinta"], lw=2.4, r0=0, r1=0)
        ax.text(SAL[0] + 0.1, 2.75, r"$a=\varphi(z)$", va="center", fontsize=19, color=C["tinta"])
        ax.text(PHI[0], 1.95, "activation\n(Part 2)", ha="center", va="top",
                color=C["gris"], fontsize=13)

    if numeros:                                                            # e) arithmetic
        prods = " + ".join(f"({m(a)})({m(b)})" for a, b in zip(NUM["x"], NUM["w"]))
        ax.text(5.5, 0.35, f"z = {prods} + {m(NUM['b'])} = {m(z_num)}", ha="center",
                fontsize=17, color=C["tinta"],
                bbox=dict(fc=C["fondo_naranja"], ec=C["naranja"], boxstyle="round,pad=0.35"))
    return fig


for nombre, paso, num in [("a_inputs", 1, False), ("b_weights", 2, False), ("c_bias", 3, False),
                          ("d_activation", 4, False), ("e_numbers", 4, True)]:
    fig = dibujar(paso, num)
    fig.savefig(SALIDA / f"s01_f22{nombre}.svg")
    plt.close(fig)
    print("ok", f"s01_f22{nombre}.svg")
