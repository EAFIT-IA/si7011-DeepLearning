"""S01-F46 (v3), P3-16: from training to prediction, as notebook 1.6 does it.

Adapted from the composition of v2 F04 (s01_f04_training_vs_inference.svg: a training column and an
inference column), with the two files notebook 1.6 saves in the middle: mlp.pt (W and b) and
preparacion.pt (mean and std of the training features). A new raw input goes through the same
preparation, the loaded model and σ. The example prediction is the one notebook 1.6 prints for
x = (0.5, −0.2): class 1, probability 0.9851 → 0.99. Full-figure frame; also the thumbnail of practice 1.6.

Run from the repo root:  python sessions/01_learning/figures/make_s01_f46_pipeline.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from tools.diagramas import C, caja, flecha, lienzo

mpl.rcParams["svg.fonttype"] = "path"
mpl.rcParams["svg.hashsalt"] = "si7011"
mpl.rcParams["savefig.bbox"] = None
fig, ax = lienzo(completo=True)

XT, XF, XP = 1.55, 5.5, 9.35            # columns: training, saved files, prediction
W, H = 2.5, 0.85


def bloque(x, y, titulo, sub, color, fondo, w=W, tam=19):
    caja(ax, x, y, w, H, color=color, relleno=fondo, lw=2.4)
    ax.text(x, y + (0.15 if sub else 0), titulo, ha="center", va="center", fontsize=tam, color=color)
    if sub:
        ax.text(x, y - 0.2, sub, ha="center", va="center", fontsize=14, color=C["tinta"],
                family="monospace")


for x, t in [(XT, "training"), (XF, "saved files"), (XP, "prediction")]:
    ax.text(x, 5.3, t, ha="center", va="center", fontsize=21, fontweight="bold", color=C["tinta"])

# training column
bloque(XT, 4.0, "training data (x, y)", "", C["azul"], "#e8f1fa")
bloque(XT, 2.4, "model", "MLP(2, 8)", C["teal"], C["fondo_teal"])
bloque(XT, 0.85, "cost → backward → step", "", C["rojo"], "#fbeaea", w=3.0, tam=17)
flecha(ax, (XT, 4.0 - H / 2), (XT, 2.4 + H / 2), color=C["tinta"], lw=2.2, r0=0, r1=0.03)
ax.add_patch(FancyArrowPatch((XT - 0.55, 2.4 - H / 2), (XT - 0.55, 0.85 + H / 2), arrowstyle="-|>",
                             mutation_scale=16, color=C["rojo"], lw=2.2))
ax.add_patch(FancyArrowPatch((XT + 0.55, 0.85 + H / 2), (XT + 0.55, 2.4 - H / 2), arrowstyle="-|>",
                             mutation_scale=16, color=C["rojo"], lw=2.2))

# saved files
bloque(XF, 4.0, "preparacion.pt", "mean, std", C["gris"], "#f4f5f7", w=2.4)
bloque(XF, 2.4, "mlp.pt", "W and b", C["gris"], "#f4f5f7", w=2.4)
flecha(ax, (XT + W / 2, 4.0), (XF - 1.2, 4.0), color=C["tinta"], lw=2.2, r0=0, r1=0.03)
ax.text((XT + W / 2 + XF - 1.2) / 2, 4.22, "of training", ha="center", fontsize=15, color=C["tinta"])
flecha(ax, (XT + W / 2, 2.4), (XF - 1.2, 2.4), color=C["tinta"], lw=2.2, r0=0, r1=0.03)
ax.text((XT + W / 2 + XF - 1.2) / 2, 2.62, "torch.save", ha="center", fontsize=15, color=C["tinta"],
        family="monospace")

# prediction column
bloque(XP, 4.5, "new x, raw", "[0.5, -0.2]", C["azul"], "#e8f1fa")
bloque(XP, 3.45, "preparar(x)", "", C["teal"], C["fondo_teal"])
bloque(XP, 2.4, "loaded model", "load_state_dict", C["teal"], C["fondo_teal"])
bloque(XP, 1.05, "σ → class 1", "probability 0.99", C["naranja"], C["fondo_naranja"])
for y0, y1 in [(4.5, 3.45), (3.45, 2.4), (2.4, 1.05)]:
    flecha(ax, (XP, y0 - H / 2), (XP, y1 + H / 2), color=C["tinta"], lw=2.2, r0=0, r1=0.03)
flecha(ax, (XF + 1.2, 4.0), (XP - W / 2, 3.5), color=C["gris"], lw=2.2, r0=0, r1=0.03)
flecha(ax, (XF + 1.2, 2.4), (XP - W / 2, 2.4), color=C["gris"], lw=2.2, r0=0, r1=0.03)
fig.savefig(Path(__file__).with_name("s01_f46_pipeline.svg"), metadata={"Date": None})
plt.close(fig)
print("ok s01_f46_pipeline.svg")
