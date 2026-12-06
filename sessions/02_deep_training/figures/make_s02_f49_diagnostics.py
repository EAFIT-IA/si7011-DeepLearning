"""S02-F49 (P3-18): symptom → what to check → what to try, five rows (adapts v2 F19, cut to S01–S02 topics:
He init, LayerNorm, warmup, clipping and augmentation removed; no J notation)."""
import comun_s02  # noqa: F401 — puts the repo root on sys.path
from tools.diagramas import caja, flecha, lienzo
from comun_s02 import C, guardar

filas = [("loss is NaN or jumps up", "η", "lower η by ×3–×10"),
         ("loss does not move", "η too small? a bug?\noverfit one batch", "raise η · fix the bug"),
         ("training ↓, validation ↑", "the gap per epoch", "dropout, weight decay,\nearly stopping, more data"),
         ("noisy curve", "batch size, η", "larger batch · lower η\n· a schedule"),
         ("initial loss far from ln C", "output layer, labels,\nsoftmax applied twice", "fix it before tuning anything")]
fig, ax = lienzo(11, 5.5, completo=True)
cols, anchos = [1.85, 5.5, 9.15], [3.3, 3.3, 3.3]
for x, t, col in zip(cols, ["symptom", "check", "try"], [C["rojo"], C["azul"], C["teal"]]):
    ax.text(x, 5.2, t, ha="center", fontsize=18, color=col, fontweight="bold")
for k, fila in enumerate(filas):
    y = 4.45 - k * 0.98
    for x, w, t, col in zip(cols, anchos, fila, [C["rojo"], C["azul"], C["teal"]]):
        caja(ax, x, y, w, 0.82, t, color=col, tam=15)
    flecha(ax, (cols[0] + 1.68, y), (cols[1] - 1.68, y), color=C["gris"], r0=0, r1=0, cabeza=12)
    flecha(ax, (cols[1] + 1.68, y), (cols[2] - 1.68, y), color=C["gris"], r0=0, r1=0, cabeza=12)
guardar(fig, "s02_f49_diagnostics.svg")
