"""S01-F23 (v3): what the weights and the bias do (slide P1-04).

With two inputs, the points where the neuron's score is zero, w1 x1 + w2 x2 + b = 0, form a line.
The neuron says "positive" on the side where z > 0 (shaded); w points to that side.
  a) w = (1, 1),    b = 0
  b) w = (1, -0.6), b = 0     the weights turn the line   (before: gray dashed)
  c) w = (1, -0.6), b = -1.2  the bias shifts it           (before: gray dashed)

Drawn at 6 × 5.5 in for the two-panel layout of P1-09 (b and c side by side).
Run from the repo root:  python sessions/01_learning/figures/make_s01_f23_weights_bias.py
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.paleta import usar_estilo, C   # noqa: E402

SALIDA = Path(__file__).parent
usar_estilo()
LIM = 3
m = lambda v: f"{v:g}".replace("-", "−")
ESTADOS = [((1.0, 1.0), 0.0), ((1.0, -0.6), 0.0), ((1.0, -0.6), -1.2)]


def recta(ax, w, b, **kw):
    x1 = np.linspace(-LIM, LIM, 2)
    ax.plot(x1, -(w[0] * x1 + b) / w[1], **kw)


def dibujar(k):
    w, b = ESTADOS[k]
    fig, ax = plt.subplots(figsize=(6, 5.5))   # two-panel frame (style_guide §2b)
    g = np.linspace(-LIM, LIM, 400)
    X1, X2 = np.meshgrid(g, g)
    ax.contourf(X1, X2, w[0] * X1 + w[1] * X2 + b, levels=[0, 1e9], colors=[C["fondo_teal"]])
    if k > 0:
        wa, ba = ESTADOS[k - 1]
        recta(ax, wa, ba, color=C["gris"], lw=2.2, ls="--")
    recta(ax, w, b, color=C["teal"], lw=3.4)
    # w is perpendicular to the line and points to the side z > 0
    p0 = -b * np.array(w) / np.dot(w, w)                    # point of the line closest to the origin
    u = np.array(w) / np.linalg.norm(w)
    ax.annotate("", p0 + 1.1 * u, p0, arrowprops=dict(arrowstyle="-|>", color=C["naranja"],
                                                      lw=2.6, mutation_scale=22))
    ax.text(*(p0 + 1.25 * u), "w", color=C["naranja"], fontsize=19, ha="center", va="center")
    ax.text(0.02, 0.97, f"w = ({m(w[0])}, {m(w[1])})  ·  b = {m(b)}", transform=ax.transAxes,
            va="top", fontsize=18, color=C["tinta"], bbox=dict(fc="white", ec="none", pad=2))
    lado = p0 + 1.9 * u + np.array([-u[1], u[0]]) * 0.9
    ax.text(*lado, "z > 0", color=C["teal"], fontsize=17, ha="center")
    lado = p0 - 1.9 * u + np.array([-u[1], u[0]]) * 0.9
    ax.text(*lado, "z < 0", color=C["gris"], fontsize=17, ha="center")
    ax.set_xlim(-LIM, LIM)
    ax.set_ylim(-LIM, LIM)
    ax.set_aspect("equal")
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$", rotation=0, labelpad=14)
    ax.tick_params(labelsize=15)
    return fig


for k, nombre in enumerate(["a_line", "b_weights_turn", "c_bias_shifts"]):
    fig = dibujar(k)
    fig.savefig(SALIDA / f"s01_f23{nombre}.svg")
    plt.close(fig)
    print("ok", f"s01_f23{nombre}.svg")
