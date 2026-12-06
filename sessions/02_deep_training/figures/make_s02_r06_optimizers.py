"""S02-R06 (P3-12): validation loss of SGD, momentum, Adam and Adam + cosine, notebook 2.5."""
import matplotlib.pyplot as plt
import numpy as np
from comun_s02 import C, COMPLETO, guardar, resultados, usar_estilo

H = resultados(5)["historias"]
usar_estilo()
fig, ax = plt.subplots(figsize=COMPLETO)
ep = np.arange(1, 11)
estilos = [("SGD", dict(color=C["gris"], ls="--", lw=2.4), 0), ("momentum", dict(color=C["azul"], lw=2.8), 12),
           ("Adam", dict(color=C["naranja"], lw=2.8), -6), ("Adam + coseno", dict(color=C["teal"], lw=3.4), -6)]
for nombre, kw, dy in estilos:
    v = H[nombre]["perdida_val"]
    etiqueta = nombre.replace("coseno", "cosine")
    ax.plot(ep, v, **kw)
    ax.annotate(f"{etiqueta}  {v[-1]:.2f}", (10, v[-1]), xytext=(8, dy), textcoords="offset points",
                color=kw["color"], va="center", fontsize=15)
assert H["Adam + coseno"]["perdida_val"][-1] < H["Adam"]["perdida_val"][-1] < H["SGD"]["perdida_val"][-1]
ax.set(xlabel="epoch", ylabel="validation loss", xlim=(0.5, 13.6), ylim=(0.3, 0.9), xticks=range(1, 11))
fig.subplots_adjust(left=0.1, right=0.97, bottom=0.15, top=0.95)
guardar(fig, "s02_r06_optimizers.svg")
