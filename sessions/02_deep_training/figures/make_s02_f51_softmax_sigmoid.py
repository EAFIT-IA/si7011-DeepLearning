"""S02-F51 a, b (P1-08): with two classes, softmax of the scores (z, 0) is the sigmoid σ(z). Two panels, 6 × 5.5.

a) scores (z, 0) with z = 1.2 → softmax → (0.77, 0.23).  b) σ(z) with the same point marked.
"""
import matplotlib.pyplot as plt
import numpy as np
from comun_s02 import C, DOS, guardar, usar_estilo

z = 1.2
sm = np.exp([z, 0]) / np.exp([z, 0]).sum()
sig = 1 / (1 + np.exp(-z))
assert abs(sm[0] - sig) < 1e-12
usar_estilo()
fig, (a1, a2) = plt.subplots(1, 2, figsize=DOS, gridspec_kw=dict(wspace=0.45))
a1.bar([0, 1], [z, 0.02], color=C["azul"], width=0.6)
a1.set_xticks([0, 1], ["class 1", "class 0"])
a1.set(ylim=(0, 1.45), ylabel="score")
for i, v in enumerate([z, 0]):
    a1.text(i, max(v, 0) + 0.05, f"{v:g}", ha="center", fontsize=17)
a2.bar([0, 1], sm, color=C["teal"], width=0.6)
a2.set_xticks([0, 1], ["class 1", "class 0"])
a2.set(ylim=(0, 1), ylabel="softmax")
for i, v in enumerate(sm):
    a2.text(i, v + 0.03, f"{v:.2f}", ha="center", fontsize=17)
for a in (a1, a2):
    a.grid(axis="x", visible=False)
fig.text(0.5, 0.03, "$e^{z} / (e^{z} + e^{0})$", ha="center", fontsize=18)
fig.subplots_adjust(left=0.13, right=0.98, bottom=0.2, top=0.96)
guardar(fig, "s02_f51a_two_scores.svg")

fig, ax = plt.subplots(figsize=DOS)
zz = np.linspace(-5, 5, 300)
ax.plot(zz, 1 / (1 + np.exp(-zz)), color=C["teal"], lw=3)
ax.plot([z, z], [0, sig], ls="--", color=C["gris"]); ax.plot([-5, z], [sig, sig], ls="--", color=C["gris"])
ax.plot(z, sig, "o", ms=12, color=C["naranja"])
ax.annotate(f"σ({z}) = {sig:.2f}", (z, sig), xytext=(15, -35), textcoords="offset points", fontsize=17, color=C["naranja"])
ax.set(xlabel="z", ylabel="σ(z)", xlim=(-5, 5), ylim=(0, 1.02))
fig.subplots_adjust(left=0.16, right=0.97, bottom=0.14, top=0.96)
guardar(fig, "s02_f51b_sigmoid.svg")
