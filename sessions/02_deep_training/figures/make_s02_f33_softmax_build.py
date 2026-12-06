"""S02-F33 a–c (P1-05): the softmax, step by step, on four classes (figure + panel frame).

a) logits z (one negative) · b) e^z, all positive · c) e^z / Σ e^z, adding to 1.
Same categories in the three steps; different numbers from the worked example of P1-06 on purpose.
Adapts the first half of v2 S01 F05C into a build. Run from the repo root.
"""
import matplotlib.pyplot as plt
import numpy as np
from comun_s02 import C, PANEL, guardar, usar_estilo

clases = ["T-shirt", "trouser", "pullover", "dress"]
z = np.array([1.5, -0.5, 0.8, -1.2])
e = np.exp(z)
p = e / e.sum()
assert abs(p.sum() - 1) < 1e-12 and np.argmax(p) == np.argmax(z)
usar_estilo()
pasos = [("a", z, "score z", "{:.1f}", (-1.6, 2.0), None),
         ("b", e, "e^z", "{:.2f}", (0, 5.2), f"sum = {e.sum():.2f}"),
         ("c", p, "probability p", "{:.2f}", (0, 0.75), "sum = 1")]
for sufijo, v, ylabel, fmt, ylim, nota in pasos:
    fig, ax = plt.subplots(figsize=PANEL)
    color = C["azul"] if sufijo == "a" else (C["naranja"] if sufijo == "b" else C["teal"])
    ax.bar(range(4), v, color=color, width=0.62)
    ax.axhline(0, color=C["tinta"], lw=1)
    for i, val in enumerate(v):
        ax.text(i, val + (0.04 * (ylim[1] - ylim[0])) * (1 if val >= 0 else -2.2), fmt.format(val),
                ha="center", fontsize=17)
    ax.set_xticks(range(4), clases, fontsize=16)
    ax.set_ylabel(ylabel.replace("e^z", "$e^{z}$"), fontsize=17)
    ax.set_ylim(*ylim)
    ax.grid(axis="x", visible=False)
    if nota:
        ax.text(3.45, ylim[1] * 0.92, nota, ha="right", va="top", fontsize=18, color=color)
    fig.subplots_adjust(left=0.15, right=0.97, bottom=0.12, top=0.96)
    guardar(fig, f"s02_f33{sufijo}_{['logits', 'exp', 'probs']['abc'.index(sufijo)]}.svg")
