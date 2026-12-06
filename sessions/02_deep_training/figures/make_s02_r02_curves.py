"""S02-R02 (P2-03) and R02b–d (P2-04, build): learning curves from the notebook results.

R02: softmax regression of notebook 2.2 (15 epochs). R02b–d: three panels revealed one at a time,
same y axis: softmax regression (2.2), wide MLP with dropout (2.4), wide MLP on 2 000 images (2.3).
Redraws v2 F13 (synthetic) from real runs (style_guide §4b). Run from the repo root.
"""
import matplotlib.pyplot as plt
from comun_s02 import C, COMPLETO, guardar, resultados, usar_estilo

usar_estilo()
r2, r3, r4 = resultados(2), resultados(3), resultados(4)["historias"]["dropout 0.5"]
assert len(r2["perdida_ent"]) == 15 and len(r3["perdida_ent"]) == 60 == len(r4["perdida_ent"])


def curvas(ax, h, etiquetas=True):
    ep = range(1, len(h["perdida_ent"]) + 1)
    ax.plot(ep, h["perdida_ent"], color=C["azul"], lw=2.8)
    ax.plot(ep, h["perdida_val"], color=C["naranja"], lw=2.8)
    if etiquetas:
        n = len(ep)
        ax.annotate("training", (n, h["perdida_ent"][-1]), xytext=(6, 0), textcoords="offset points",
                    color=C["azul"], va="center", fontsize=15)
        ax.annotate("validation", (n, h["perdida_val"][-1]), xytext=(6, 0), textcoords="offset points",
                    color=C["naranja"], va="center", fontsize=15)


# R02: one model, both curves
fig, ax = plt.subplots(figsize=COMPLETO)
curvas(ax, r2)
ax.set(xlabel="epoch", ylabel="cross-entropy", xlim=(0.5, 17.5), ylim=(0, 0.8), xticks=range(1, 16, 2))
fig.subplots_adjust(left=0.1, right=0.97, bottom=0.15, top=0.95)
guardar(fig, "s02_r02_curves.svg")

# R02b–d: the three regimes, cumulative build
paneles = [(r2, "softmax regression\n10 000 images"), (r4, "wide MLP + dropout\n2 000 images"),
           (r3, "wide MLP\n2 000 images")]
for k, sufijo in enumerate("abc"):
    fig, axes = plt.subplots(1, 3, figsize=COMPLETO, sharey=True)
    for i, (ax, (h, titulo)) in enumerate(zip(axes, paneles)):
        ax.set(ylim=(0, 1.3), xlabel="epoch")
        ax.set_title(titulo, fontsize=16, loc="center", fontweight="normal")
        if i <= k:
            curvas(ax, h, etiquetas=False)
        else:
            ax.axis("off")                    # hidden until its build step; keeps the shared y ticks
            ax.set_title("", loc="center")
    axes[0].set_ylabel("cross-entropy")
    axes[0].text(14, 0.62, "validation", color=C["naranja"], ha="right", fontsize=15)
    axes[0].text(14, 0.2, "training", color=C["azul"], ha="right", fontsize=15)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.15, top=0.86, wspace=0.12)
    guardar(fig, f"s02_r02_fit_{sufijo}.svg")
