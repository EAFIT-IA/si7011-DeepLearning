"""S02-F50 (C-01): the training recipe of Session 02, as seven stages in two rows (full frame)."""
import comun_s02  # noqa: F401 — puts the repo root on sys.path
from tools.diagramas import caja, flecha, lienzo
from comun_s02 import C, guardar

etapas = [("data", "Dataset, transform\ntrain / val / test", C["azul"]),
          ("model", "MLP · dropout\n· BatchNorm", C["teal"]),
          ("loss", "cross-entropy\non logits", C["teal"]),
          ("optimizer", "Adam / AdamW\n+ cosine schedule", C["teal"]),
          ("checks", "loss ≈ ln C\none batch → 0", C["naranja"]),
          ("best checkpoint", "early stopping\non validation", C["naranja"]),
          ("prediction", "model.eval()\nraw rows → classes", C["azul"])]
fig, ax = lienzo(11, 5.5, completo=True)
pos = [(1.6, 4.0), (4.25, 4.0), (6.9, 4.0), (9.55, 4.0), (9.55, 1.55), (6.0, 1.55), (2.45, 1.55)]
for (x, y), (tit, txt, col) in zip(pos, etapas):
    caja(ax, x, y, 2.35, 1.75, "", color=col)
    ax.text(x, y + 0.45, tit, ha="center", va="center", fontsize=19, color=col, fontweight="bold", zorder=5)
    ax.text(x, y - 0.3, txt, ha="center", va="center", fontsize=15, color=C["tinta"], zorder=5)
for (a, b) in zip(pos, pos[1:]):
    if a[1] == b[1]:
        s = 1 if b[0] > a[0] else -1
        flecha(ax, (a[0] + s * 1.2, a[1]), (b[0] - s * 1.2, b[1]), color=C["gris"], r0=0, r1=0, cabeza=16)
    else:
        flecha(ax, (a[0], a[1] - 0.9), (b[0], b[1] + 0.9), color=C["gris"], r0=0, r1=0, cabeza=16)
guardar(fig, "s02_f50_recipe.svg")
