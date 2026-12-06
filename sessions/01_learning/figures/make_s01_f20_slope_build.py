"""S01-F20 (v3): build sequence "the slope of the loss says which way is downhill".

Three frames on the same axes, so they can be stacked as fragments:
  a) the loss curve and the current point
  b) + the tangent at that point (the slope)
  c) + the step against the slope, to the next point

Same function and numbers as animation E3 and the v3 slides:
L(w) = (w - 3)^2, w0 = 1, eta = 0.1  ->  w1 = 1.4.

Panel outputs (7.5 × 5.5 in, style_guide §2b): s01_f20a_point_panel.svg (prediction P2-11) and
s01_f20c_step_panel.svg (gradient descent P2-10, figure + panel). The full-width build is P2-09.

Run from the repo root:  python sessions/01_learning/figures/make_s01_f20_slope_build.py
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))
from tools.paleta import usar_estilo, C  # noqa: E402

SALIDA = Path(__file__).parent
usar_estilo()

L = lambda w: (w - 3) ** 2
dL = lambda w: 2 * (w - 3)
w0, eta = 1.0, 0.1
w1 = w0 - eta * dL(w0)                      # 1.4
w = np.linspace(-0.5, 6.5, 300)


def base(figsize=(11, 5.5), etiqueta=(-105, 8)):
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(w, L(w), color=C["rojo"], lw=2.8)
    ax.set_xlim(-0.5, 6.5)
    ax.set_ylim(-1, 13)
    ax.set_xlabel("weight w")
    ax.set_ylabel("loss L")
    ax.plot(w0, L(w0), "o", color=C["azul"], ms=13, zorder=5)
    ax.annotate(f"w = {w0:g}\nL = {L(w0):g}", (w0, L(w0)), xytext=etiqueta,
                textcoords="offset points", color=C["azul"], fontsize=16)
    ax.annotate("minimum", (3, 0), xytext=(0, 18), textcoords="offset points",
                ha="center", color=C["gris"], fontsize=14)
    return fig, ax


def tangente(ax):
    t = np.linspace(w0 - 1.0, w0 + 1.1, 2)
    ax.plot(t, L(w0) + dL(w0) * (t - w0), color=C["naranja"], lw=2.6)
    ax.text(1.75, 9.0, f"slope ∂L/∂w = {str(int(dL(w0))).replace('-', '−')}\nnegative: L decreases\nas w increases",
            color=C["naranja"], fontsize=16)


def paso(ax):
    ax.annotate("", (w1, L(w1)), (w0, L(w0)),
                arrowprops=dict(arrowstyle="-|>", color=C["teal"], lw=3.2,
                                mutation_scale=26, shrinkA=8, shrinkB=8))
    ax.plot(w1, L(w1), "o", color=C["teal"], ms=13, zorder=5)
    ax.annotate(f"w = {w1:g}\nL = {L(w1):.2f}", (w1, L(w1)), xytext=(16, 10),
                textcoords="offset points", color=C["teal"], fontsize=16)


for sufijo, extras in [("a_point", []), ("b_slope", [tangente]), ("c_step", [tangente, paso])]:
    fig, ax = base()
    for f in extras:
        f(ax)
    fig.savefig(SALIDA / f"s01_f20{sufijo}.svg")
    plt.close(fig)
    print("ok", f"s01_f20{sufijo}.svg")

for sufijo, extras in [("a_point_panel", []), ("c_step_panel", [tangente, paso])]:
    fig, ax = base(figsize=(7.5, 5.5), etiqueta=(-62, -78))
    for f in extras:
        f(ax)
    fig.savefig(SALIDA / f"s01_f20{sufijo}.svg")
    plt.close(fig)
    print("ok", f"s01_f20{sufijo}.svg")
