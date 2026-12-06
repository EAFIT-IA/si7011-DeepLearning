"""S01-F01 (v3), C-01: the learning loop that summarises the session.

Adapted from the v2 SVG s01_f01_learning_loop.svg (same cycle: forward → loss → backward → update,
with the input x and the target y entering from outside), redrawn as a script that fills the
full-figure frame. v3 notation: ŷ, L, ∂L/∂θ, θ ← θ − η ∂L/∂θ (no g, ∇ or θ′). Colour by role:
model teal, cost red, backward orange. Saved as s01_f01_learning_loop_v3.svg; the v2 file stays
for the v2 deck.

Run from the repo root:  python sessions/01_learning/figures/make_s01_f01_learning_loop.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import matplotlib as mpl
import matplotlib.pyplot as plt
from tools.diagramas import C, caja, flecha, lienzo

mpl.rcParams["svg.fonttype"] = "path"
mpl.rcParams["svg.hashsalt"] = "si7011"
mpl.rcParams["savefig.bbox"] = None
fig, ax = lienzo(completo=True)

W, H = 3.1, 1.35
XL, XR, YT, YB = 2.75, 8.25, 3.85, 1.25
etapas = [(XL, YT, "forward", "ŷ = model(x)", C["teal"], C["fondo_teal"]),
          (XR, YT, "loss", "L(ŷ, y)", C["rojo"], "#fbeaea"),
          (XR, YB, "backward", "∂L/∂θ, one per parameter", C["naranja"], C["fondo_naranja"]),
          (XL, YB, "update", "θ ← θ − η ∂L/∂θ", C["teal"], C["fondo_teal"])]
for x, y, titulo, sub, color, fondo in etapas:
    caja(ax, x, y, W, H, color=color, relleno=fondo, lw=2.6)
    ax.text(x, y + 0.26, titulo, ha="center", va="center", fontsize=23, fontweight="bold", color=color)
    ax.text(x, y - 0.27, sub, ha="center", va="center", fontsize=18, color=C["tinta"])

kw = dict(color=C["tinta"], lw=2.6, r0=0, r1=0.03)
flecha(ax, (XL + W / 2, YT), (XR - W / 2, YT), **kw)
flecha(ax, (XR, YT - H / 2), (XR, YB + H / 2), **kw)
flecha(ax, (XR - W / 2, YB), (XL + W / 2, YB), **kw)
flecha(ax, (XL, YB + H / 2), (XL, YT - H / 2), color=C["teal"], lw=2.6, r0=0, r1=0.03)
for x, y, t, ha in [((XL + XR) / 2, YT + 0.28, "ŷ", "center"), (XR + 0.18, (YT + YB) / 2, "L", "left"),
                    ((XL + XR) / 2, YB + 0.28, "∂L/∂θ", "center"),
                    (XL - 0.18, (YT + YB) / 2, "new θ", "right")]:
    ax.text(x, y, t, ha=ha, va="center", fontsize=21, color=C["teal"] if t == "new θ" else C["tinta"])
flecha(ax, (0.25, YT), (XL - W / 2, YT), color=C["azul"], lw=2.6, r0=0, r1=0.03)
ax.text(0.25, YT + 0.3, "x", fontsize=22, color=C["azul"])
flecha(ax, (XR, 5.4), (XR, YT + H / 2), color=C["naranja"], lw=2.6, r0=0, r1=0.03)
ax.text(XR + 0.15, 5.12, "target y", fontsize=19, color=C["naranja"], va="center")
ax.text((XL + XR) / 2, (YT + YB) / 2, "repeated for every mini-batch\nand every epoch", ha="center",
        va="center", fontsize=18, color=C["gris"])
fig.savefig(Path(__file__).with_name("s01_f01_learning_loop_v3.svg"), metadata={"Date": None})
plt.close(fig)
print("ok s01_f01_learning_loop_v3.svg")
