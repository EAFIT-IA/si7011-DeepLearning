"""S02-F42 (P3-05): adaptive learning rates. Two parameters whose gradients differ by 20×:
plain SGD steps differ by 20× too; dividing by the recent gradient size (RMSProp idea) gives similar steps.
Numbers: L = ½(u² + 20 v²) at (u, v) = (1, 1); η = 0.05 for SGD, η = 0.05 for the scaled step.
"""
import matplotlib.pyplot as plt
import numpy as np
from comun_s02 import C, COMPLETO, guardar, usar_estilo

g = np.array([1.0, 20.0])                 # gradients of u and v at (1, 1)
eta = 0.05
sgd = eta * g
eta_a = 0.5                               # an adaptive method uses its own η (Adam: 10⁻³ on real networks)
adapt = eta_a * g / np.sqrt(g ** 2)       # recent size = |g| for a constant gradient
assert np.allclose(adapt, eta_a)
usar_estilo()
fig, axes = plt.subplots(1, 3, figsize=COMPLETO)
axes[2].sharey(axes[1])
for ax, vals, tit, fmt in [(axes[0], g, "gradient", "{:g}"), (axes[1], sgd, "SGD step: η · gradient", "{:.2f}"),
                           (axes[2], adapt, "adaptive: η · gradient / its size", "{:.2f}")]:
    ax.bar([0, 1], vals, color=[C["azul"], C["naranja"]], width=0.55)
    for i, v in enumerate(vals):
        ax.text(i, v * 1.03, fmt.format(v), ha="center", va="bottom", fontsize=18)
    ax.set_xticks([0, 1], ["u (flat)", "v (steep)"], fontsize=16)
    ax.set_title(tit, loc="center", fontsize=16, fontweight="normal")
    ax.set_yticks([]); ax.grid(False); ax.set_ylim(0, max(vals) * 1.25 if ax is axes[0] else 1.25)
    ax.spines["left"].set_visible(False)
fig.subplots_adjust(left=0.03, right=0.98, bottom=0.12, top=0.88, wspace=0.25)
guardar(fig, "s02_f42_adaptive_steps.svg")
