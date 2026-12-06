"""S01-F43 (v3), P2-21: training and validation data, with the numbers of notebook 1.4.

640 half-moon examples are split once, before training: 512 to fit W and b, 128 only to measure
accuracy. The validation accuracy is read from resultados_1_4.json (written by notebook 1.4), so
the figure shows the number students get. Redrawn to fill the full-figure frame (style_guide §2b).

Run from the repo root:  python sessions/01_learning/figures/make_s01_f43_data_split.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from tools.diagramas import C, caja, flecha, lienzo

AQUI = Path(__file__).parent
r = json.loads((AQUI / "resultados_1_4.json").read_text())
N, N_ENT = 640, 512
N_VAL = N - N_ENT
assert N_ENT / N == 0.8 and "512 entrenamiento / 128 validación" in r["datos"]
exactitud = r["exactitud_val"]

mpl.rcParams["svg.fonttype"] = "path"
mpl.rcParams["svg.hashsalt"] = "si7011"
mpl.rcParams["savefig.bbox"] = None
fig, ax = lienzo(completo=True)

X0, X1, YB, HB = 0.4, 10.6, 3.75, 0.85                 # the bar of all examples
xc = X0 + (X1 - X0) * N_ENT / N
ax.text(X0, YB + HB + 0.3, f"{N} examples (half moons), split once, before training",
        fontsize=20, va="center", color=C["tinta"])
for a, b, fondo, borde, texto in [(X0, xc, "#e8f1fa", C["azul"], f"{N_ENT} · training (80 %)"),
                                  (xc, X1, C["fondo_naranja"], C["naranja"], f"{N_VAL}\nvalidation")]:
    ax.add_patch(Rectangle((a, YB), b - a, HB, facecolor=fondo, edgecolor=borde, lw=2.6))
    ax.text((a + b) / 2, YB + HB / 2, texto, ha="center", va="center", fontsize=21 if "\n" not in texto else 18,
            color=borde, linespacing=1.0)

YC = 1.75
xe, xv = 2.6, 8.95
flecha(ax, ((X0 + xc) / 2, YB), (xe, YC + 0.65), color=C["azul"], lw=2.6, r0=0, r1=0)
flecha(ax, ((xc + X1) / 2, YB), (xv, YC + 0.65), color=C["naranja"], lw=2.6, r0=0, r1=0)
caja(ax, xe, YC, 3.4, 1.3, "", color=C["azul"], relleno="#e8f1fa", lw=2.6)
ax.text(xe, YC + 0.25, "fit W and b", ha="center", va="center", fontsize=22, color=C["azul"])
ax.text(xe, YC - 0.27, "the training loop", ha="center", va="center", fontsize=17, color=C["tinta"])
caja(ax, xv, YC, 3.2, 1.3, "", color=C["naranja"], relleno=C["fondo_naranja"], lw=2.6)
ax.text(xv, YC + 0.25, "measure accuracy", ha="center", va="center", fontsize=21, color=C["naranja"])
ax.text(xv, YC - 0.27, f"{exactitud * 100:.0f} % on validation", ha="center", va="center", fontsize=19,
        color=C["tinta"])
flecha(ax, (xe + 1.75, YC), (xv - 1.65, YC), color=C["teal"], lw=3.0, r0=0, r1=0.03)
ax.text((xe + 1.75 + xv - 1.65) / 2, YC + 0.3, "fitted model", ha="center", fontsize=18, color=C["teal"])
ax.text(5.5, 0.4, "validation examples never update W and b", ha="center", va="center",
        fontsize=18, color=C["gris"])
fig.savefig(AQUI / "s01_f43_data_split.svg", metadata={"Date": None})
plt.close(fig)
print("ok s01_f43_data_split.svg", f"{exactitud:.4f}")
