"""S02-F39 (P2-02): training, validation and test sets with their roles (adapts S01 F43 to three sets).

Numbers of notebooks 2.1–2.6: 10 000 / 2 000 / 2 000 images (2.3–2.4 train on the first 2 000).
"""
import matplotlib.pyplot as plt
from comun_s02 import C, guardar
from tools.diagramas import lienzo as _l

fig, ax = _l(11, 5.5, completo=True)
partes = [(10_000, "training", "fit θ:\nthe weights and biases", C["azul"], "#e8f1fa"),
          (2_000, "validation", "choose: epochs, p, λ, η,\nwhich model to keep", C["naranja"], C["fondo_naranja"]),
          (2_000, "test", "report once,\nat the very end", C["teal"], C["fondo_teal"])]
total = sum(p[0] for p in partes)
x, ancho_total, y0, alto = 0.5, 10.0, 3.0, 1.2
for k, (n, nombre, uso, col, fondo) in enumerate(partes):
    w = ancho_total * n / total
    ax.add_patch(plt.Rectangle((x, y0), w, alto, fc=fondo, ec=col, lw=2.5))
    ax.text(x + w / 2, y0 + alto / 2, f"{nombre}\n{n:,}".replace(",", " "), ha="center", va="center",
            fontsize=19, color=col, fontweight="bold")
    xr = [2.2, 5.5, 8.8][k]                                   # role cards evenly spaced below the bar
    ax.plot([x + w / 2, x + w / 2, xr], [y0, y0 - 0.35, y0 - 0.75], color=col, lw=1.6)
    ax.text(xr, y0 - 0.85, uso, ha="center", va="top", fontsize=17, color=C["tinta"])
    x += w
ax.text(5.5, 4.65, "14 000 Fashion-MNIST images, split once, before training", ha="center", fontsize=18,
        color=C["tinta"])
ax.text(5.5, 0.45, "a decision made on the test set makes it one more validation set", ha="center",
        fontsize=16, color=C["gris"])
guardar(fig, "s02_f39_three_sets.svg")
