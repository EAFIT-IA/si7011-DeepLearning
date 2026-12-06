"""S02-R04 (P2-19) and R04a (P2-12): notebook 2.4, from resultados_2_4.json.

R04: validation loss per epoch — no regularization (gray dashed, the 2.3 run), dropout 0.5, weight decay 0.01.
R04a: norm of all weights at the end, none vs weight decay (figure + panel frame).
"""
import matplotlib.pyplot as plt
import numpy as np
from comun_s02 import C, COMPLETO, PANEL, guardar, resultados, usar_estilo

r = resultados(4)
H, N = r["historias"], r["normas_pesos"]
assert abs(H["sin regularizar"]["perdida_val"][-1] - resultados(3)["perdida_val"][-1]) < 1e-9   # same run as 2.3

usar_estilo()
fig, ax = plt.subplots(figsize=COMPLETO)
ep = np.arange(1, 61)
estilos = [("sin regularizar", "no regularization", dict(color=C["gris"], ls="--", lw=2.4)),
           ("dropout 0.5", "dropout 0.5", dict(color=C["teal"], lw=3.2)),
           ("weight decay 0.01", "weight decay 0.01", dict(color=C["azul"], lw=3.0))]
desfase = {"no regularization": 0, "dropout 0.5": 8, "weight decay 0.01": -10}
for clave, etiqueta, kw in estilos:
    v = H[clave]["perdida_val"]
    ax.plot(ep, v, **kw)
    ax.annotate(f"{etiqueta}  {v[-1]:.2f}", (60, v[-1]), xytext=(8, desfase[etiqueta]), textcoords="offset points",
                color=kw["color"], va="center", fontsize=15)
ax.set(xlabel="epoch", ylabel="validation loss", xlim=(0, 78), ylim=(0.4, 1.0))
fig.subplots_adjust(left=0.1, right=0.97, bottom=0.15, top=0.95)
guardar(fig, "s02_r04_regularization.svg")

fig, ax = plt.subplots(figsize=PANEL)
valores = [N["sin regularizar"], N["weight decay 0.01"]]
assert 0.5 < valores[1] / valores[0] < 0.6
ax.bar([0, 1], valores, color=[C["gris"], C["teal"]], width=0.6)
for x, v in enumerate(valores):
    ax.text(x, v + 0.4, f"{v:.1f}", ha="center", fontsize=20, color=C["tinta"])
ax.set_xticks([0, 1], ["no penalty\n(λ = 0)", "weight decay\n(λ = 0.01)"], fontsize=16)
ax.set(ylabel="size of all weights (norm)", ylim=(0, 24), xlim=(-0.6, 1.6))
ax.grid(axis="x", visible=False)
fig.subplots_adjust(left=0.16, right=0.97, bottom=0.18, top=0.95)
guardar(fig, "s02_r04a_weight_norms.svg")
