"""S02-F36 (P1-13): what each PyTorch loss expects, two classes vs ten (strip 11 × 2.8).

Adapts v2 S01 F05E: MSE row dropped (no regression in S02), baked title dropped; the new row in teal.
"""
import comun_s02  # noqa: F401 — puts the repo root on sys.path
from tools.diagramas import caja, lienzo
from comun_s02 import C, guardar

fig, ax = lienzo(11, 2.8, completo=True)
cols = [1.2, 3.75, 6.6, 9.4]
anchos = [2.0, 2.9, 2.7, 2.7]
for x, t in zip(cols, ["task", "model output (logits)", "target", "loss"]):
    ax.text(x, 2.5, t, ha="center", fontsize=15, color=C["gris"])
filas = [(1.75, ["two classes (S01)", "(B,) · float", "0 or 1 · float", "BCEWithLogitsLoss"], C["gris"]),
         (0.75, ["ten classes", "(B, 10) · float", "index 0…9 · long", "CrossEntropyLoss"], C["teal"])]
for y, textos, color in filas:
    for x, w, t in zip(cols, anchos, textos):
        caja(ax, x, y, w, 0.72, t, color=color, relleno=C["fondo_teal"] if color == C["teal"] else "white", tam=17)
guardar(fig, "s02_f36_loss_inputs.svg")
