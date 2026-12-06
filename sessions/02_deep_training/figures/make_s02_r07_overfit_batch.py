"""S02-R07 (P3-17): loss on one batch of 64 over 200 Adam steps, notebook 2.6 (resultados_2_6.json).

Healthy MLP → ≈ 0; MLP with a softmax before CrossEntropyLoss → cannot go below −log(e / (e + 9)).
"""
import matplotlib.pyplot as plt
import numpy as np
from comun_s02 import C, PANEL, guardar, resultados, usar_estilo

r = resultados(6)
bien, mal = np.array(r["perdida_mlp"]), np.array(r["perdida_softmax_de_mas"])
cota = -np.log(np.e / (np.e + 9))
assert bien[-1] < 0.01 and mal.min() > cota and abs(cota - 1.461) < 1e-3

usar_estilo()
fig, ax = plt.subplots(figsize=PANEL)
ax.plot(bien, color=C["teal"], lw=3.2)
ax.plot(mal, color=C["rojo"], lw=3)
ax.axhline(cota, color=C["gris"], ls="--", lw=1.8)
ax.axhline(np.log(10), color=C["gris_claro"], ls=":", lw=1.8)
ax.text(198, np.log(10) + 0.05, "ln 10", ha="right", va="bottom", color=C["gris"], fontsize=14)
ax.text(198, mal[-1] + 0.08, "softmax twice: stuck", ha="right", va="bottom", color=C["rojo"], fontsize=16)
ax.text(198, cota - 0.08, f"floor {cota:.2f}", ha="right", va="top", color=C["gris"], fontsize=14)
ax.text(198, 0.12, "healthy MLP → 0", ha="right", va="bottom", color=C["teal"], fontsize=16)
ax.set(xlabel="step", ylabel="loss on one batch of 64", xlim=(0, 200), ylim=(0, 2.5))
fig.subplots_adjust(left=0.13, right=0.97, bottom=0.14, top=0.96)
guardar(fig, "s02_r07_overfit_batch.svg")
