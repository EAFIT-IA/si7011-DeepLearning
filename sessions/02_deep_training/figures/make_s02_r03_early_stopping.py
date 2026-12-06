"""S02-R03 (P2-07): early stopping on the curves of notebook 2.3 (wide MLP, 2 000 images).

Best validation epoch and the epoch where patience 10 stops, both from resultados_2_3.json.
"""
import matplotlib.pyplot as plt
import numpy as np
from comun_s02 import C, COMPLETO, guardar, resultados, usar_estilo

r = resultados(3)
mejor, parada = r["mejor_epoca"], r["parada_paciencia_10"]
assert mejor == int(np.argmin(r["perdida_val"])) + 1 == 23 and parada == mejor + 10

usar_estilo()
fig, ax = plt.subplots(figsize=COMPLETO)
ep = np.arange(1, 61)
ax.axvspan(mejor, parada, color=C["fondo_naranja"], zorder=0)
ax.plot(ep, r["perdida_ent"], color=C["azul"], lw=2.8)
ax.plot(ep, r["perdida_val"], color=C["naranja"], lw=2.8)
ax.plot(mejor, r["perdida_val"][mejor - 1], "o", ms=12, color=C["teal"], zorder=5)
ax.annotate(f"best epoch {mejor}\nsaved to mejor.pt", (mejor, r["perdida_val"][mejor - 1]), xytext=(-150, -95),
            textcoords="offset points", color=C["teal"], fontsize=16,
            arrowprops=dict(arrowstyle="-|>", color=C["teal"], lw=1.8))
ax.text((mejor + parada) / 2, 1.0, "patience\n10 epochs", ha="center", va="top",
        fontsize=15, color=C["naranja"])
ax.axvline(parada, color=C["gris"], ls="--", lw=2)
ax.text(parada + 0.8, 1.25, f"stop at {parada}", color=C["gris"], fontsize=15, va="top")
ax.annotate("training", (60, r["perdida_ent"][-1]), xytext=(6, 0), textcoords="offset points",
            color=C["azul"], va="center", fontsize=15)
ax.annotate("validation", (60, r["perdida_val"][-1]), xytext=(6, 0), textcoords="offset points",
            color=C["naranja"], va="center", fontsize=15)
ax.set(xlabel="epoch", ylabel="cross-entropy", xlim=(0, 68), ylim=(0, 1.3))
fig.subplots_adjust(left=0.1, right=0.97, bottom=0.15, top=0.95)
guardar(fig, "s02_r03_early_stopping.svg")
