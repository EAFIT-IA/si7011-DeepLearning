"""S02-F40a (P2-06): remedies for overfitting, one card each; augmentation pointed to Session 03."""
import comun_s02  # noqa: F401 — puts the repo root on sys.path
from tools.diagramas import caja, lienzo
from comun_s02 import C, guardar

fig, ax = lienzo(11, 5.5, completo=True)
cartas = [("more data", "the best regularizer,\nwhen you can get it", C["teal"]),
          ("a smaller model", "fewer parameters\nto memorize with", C["teal"]),
          ("weight decay", "a pull of every\nweight toward zero", C["teal"]),
          ("dropout", "random units off\nat every step", C["teal"]),
          ("early stopping", "keep the epoch with\nthe best validation", C["teal"]),
          ("data augmentation", "new examples from\nold ones · Session 03", C["gris"])]
for k, (tit, txt, col) in enumerate(cartas):
    x, y = 1.95 + (k % 3) * 3.55, 3.95 - (k // 3) * 2.45
    caja(ax, x, y, 3.2, 2.0, "", color=col, relleno=C["fondo_teal"] if col == C["teal"] else "white")
    ax.text(x, y + 0.5, tit, ha="center", va="center", fontsize=20, color=col, fontweight="bold", zorder=5)
    ax.text(x, y - 0.3, txt, ha="center", va="center", fontsize=16, color=C["tinta"] if col == C["teal"] else C["gris"],
            zorder=5)
guardar(fig, "s02_f40a_remedies.svg")
