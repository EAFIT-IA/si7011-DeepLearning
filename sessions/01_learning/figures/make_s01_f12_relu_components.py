"""S01-F12A (v3), P3-05: two shifted and scaled ReLU units and their sum.

Re-made as a script from the v2 PNG s01_f12_two_relu_components.png (same composition and numbers;
the PNG had no source): r1(x) = a1·ReLU(x − b1) with a1 = 1.5, b1 = −0.5; r2(x) = a2·ReLU(x − b2)
with a2 = −2.5, b2 = 2; f = r1 + r2 bends at b1 and at b2. Full-figure frame, labels ≥ 16 pt,
palette colours (r1 blue, r2 orange, the sum teal; components dashed in the third panel).

Run from the repo root:  python sessions/01_learning/figures/make_s01_f12_relu_components.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.paleta import C, usar_estilo  # noqa: E402

A1, B1, A2, B2 = 1.5, -0.5, -2.5, 2.0
x = np.linspace(-2, 5, 701)
relu = lambda v: np.maximum(v, 0)
r1, r2 = A1 * relu(x - B1), A2 * relu(x - B2)
f = r1 + r2
assert np.isclose(f[np.searchsorted(x, B2)], A1 * (B2 - B1))          # peak 3.75 at b2
assert np.allclose(f[x <= B1], 0)

usar_estilo()
fig, axes = plt.subplots(1, 3, figsize=(11, 5.5), sharey=True)
fig.subplots_adjust(left=0.07, right=0.985, bottom=0.15, top=0.86, wspace=0.12)
titulos = [(r"$r_1(x) = a_1\,\mathrm{ReLU}(x - b_1)$", C["azul"]),
           (r"$r_2(x) = a_2\,\mathrm{ReLU}(x - b_2)$", C["naranja"]),
           (r"$f(x) = r_1(x) + r_2(x)$", C["teal"])]
for ax, (titulo, color) in zip(axes, titulos):
    ax.set_title(titulo, color=color, fontsize=18, pad=12)
    ax.axhline(0, color=C["gris"], lw=1.2)
    for b in (B1, B2):
        ax.axvline(b, color=C["gris_claro"], lw=1.4, ls=":")
    ax.set(xlim=(-2, 5), ylim=(-7.8, 9.2), xticks=[-2, 0, 2, 4], yticks=[-6, -3, 0, 3, 6, 9])
    ax.set_xlabel("$x$")
    ax.text(B1, -7.4, "$b_1$", ha="center", fontsize=17, color=C["tinta"])
    ax.text(B2, -7.4, "$b_2$", ha="center", fontsize=17, color=C["tinta"])
axes[0].plot(x, r1, color=C["azul"], lw=3.4)
axes[0].text(1.0, 7.7, "$a_1 = 1.5$", color=C["azul"], fontsize=18)
axes[1].plot(x, r2, color=C["naranja"], lw=3.4)
axes[1].text(-1.6, 7.7, "$a_2 = -2.5$", color=C["naranja"], fontsize=18)
axes[2].plot(x, r1, color=C["azul"], lw=2, ls="--", alpha=0.7)
axes[2].plot(x, r2, color=C["naranja"], lw=2, ls="--", alpha=0.7)
axes[2].plot(x, f, color=C["teal"], lw=3.6)
axes[2].scatter([B1, B2], [0, A1 * (B2 - B1)], s=70, color=C["teal"], zorder=5)
axes[2].text(3.9, 7.6, "$r_1$", color=C["azul"], fontsize=18)
axes[2].text(3.3, -6.3, "$r_2$", color=C["naranja"], fontsize=18)
axes[2].text(3.6, 2.7, "$f$", color=C["teal"], fontsize=22)
with plt.rc_context({"savefig.bbox": None, "svg.hashsalt": "s01-f12"}):
    fig.savefig(Path(__file__).with_name("s01_f12_relu_components.svg"), metadata={"Date": None})
plt.close(fig)
print("ok s01_f12_relu_components.svg")
