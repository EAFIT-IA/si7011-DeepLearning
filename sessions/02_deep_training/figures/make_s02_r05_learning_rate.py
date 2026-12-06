"""S02-R05 (P3-02) and R05a (P3-02a): learning rate in notebook 2.5, from resultados_2_5.json.

R05: training loss per epoch for SGD with η = 0.001 / 0.03 / 1 (η = 1 has a spike off the axis).
R05a: validation loss after 3 epochs vs η on a log axis (the notebook's search).
"""
import matplotlib.pyplot as plt
import numpy as np
from comun_s02 import C, COMPLETO, guardar, resultados, usar_estilo

r = resultados(5)
curvas, busq = r["curvas_eta"], r["busqueda"]
usar_estilo()

fig, ax = plt.subplots(figsize=COMPLETO)
ep = np.arange(1, 11)
for eta, color, nombre in [("0.001", C["azul"], "too small"), ("0.03", C["teal"], "good"), ("1.0", C["rojo"], "too large")]:
    y = np.array(curvas[eta]["perdida_ent"])
    ax.plot(ep, np.minimum(y, 3.2), color=color, lw=3)
    for e in np.where(y > 3.2)[0]:              # points off the axis: write their value
        ax.annotate(f"{y[e]:.1f} ↑", (e + 1, 3.2), xytext=(0, 4), textcoords="offset points", ha="center",
                    va="bottom", fontsize=14, color=color)
    ax.annotate(f"η = {float(eta):g}  ({nombre})", (10, min(y[-1], 3.2)), xytext=(8, 0), textcoords="offset points",
                color=color, va="center", fontsize=15)
ax.set(xlabel="epoch", ylabel="training loss", xlim=(0.5, 14.3), ylim=(0, 3.6), xticks=range(1, 11))
fig.subplots_adjust(left=0.1, right=0.97, bottom=0.15, top=0.95)
guardar(fig, "s02_r05_eta_curves.svg")

fig, ax = plt.subplots(figsize=COMPLETO)
etas, perd = np.array(busq["etas"]), np.array(busq["perdida_val"])
k = int(np.argmin(perd))
assert etas[k] == 0.1
ax.plot(etas, perd, "o-", color=C["teal"], lw=3, ms=11)
ax.plot(etas[k], perd[k], "o", ms=18, mfc="none", mec=C["naranja"], mew=3)
ax.annotate(f"best: η = {etas[k]:g}", (etas[k], perd[k]), xytext=(-40, 60), textcoords="offset points",
            color=C["naranja"], fontsize=16, ha="right", arrowprops=dict(arrowstyle="-|>", color=C["naranja"]))
ax.annotate("training breaks", (etas[-1], perd[-1]), xytext=(-20, -10), textcoords="offset points",
            color=C["rojo"], fontsize=15, ha="right", va="top")
ax.set_xscale("log")
ax.set(xlabel="learning rate η (log scale)", ylabel="validation loss after 3 epochs", ylim=(0, 3.1))
ax.set_xticks(etas, [f"{e:g}" for e in etas])
ax.minorticks_off()
fig.subplots_adjust(left=0.1, right=0.97, bottom=0.15, top=0.95)
guardar(fig, "s02_r05a_eta_search.svg")
