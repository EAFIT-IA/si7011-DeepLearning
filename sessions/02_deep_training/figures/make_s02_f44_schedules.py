"""S02-F44 (P3-09) and F44s (P3-10): η per epoch, constant vs cosine (CosineAnnealingLR, T_max = 10).

Values from PyTorch itself, η₀ = 10⁻³ as in notebook 2.5. Adapts v2 F10 (two schedules instead of four).
"""
import matplotlib.pyplot as plt
import numpy as np
import torch
from comun_s02 import C, COMPLETO, TIRA, guardar, usar_estilo

opt = torch.optim.Adam([torch.zeros(1, requires_grad=True)], lr=1e-3)
prog = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)
etas = []
for _ in range(10):
    etas.append(opt.param_groups[0]["lr"]); opt.step(); prog.step()
etas = np.array(etas) * 1e3
assert etas[0] == 1.0 and etas[-1] < 0.03
ep = np.arange(1, 11)
usar_estilo()
fig, ax = plt.subplots(figsize=COMPLETO)
ax.plot(ep, np.ones(10), "--o", color=C["gris"], lw=2.2)
ax.plot(ep, etas, "-o", color=C["teal"], lw=3.2, ms=9)
ax.text(10.2, 1.0, "constant", va="center", fontsize=16, color=C["gris"])
ax.text(10.2, etas[-1] + 0.03, "cosine", va="center", fontsize=16, color=C["teal"])
ax.text(2.0, 0.55, "large steps early:\nmove fast", fontsize=16, color=C["tinta"])
ax.text(7.2, 0.62, "small steps late:\nsettle", fontsize=16, color=C["tinta"])
ax.set(xlabel="epoch", ylabel="η (× 0.001)", xlim=(0.5, 11.5), ylim=(0, 1.15), xticks=ep)
fig.subplots_adjust(left=0.1, right=0.97, bottom=0.15, top=0.95)
guardar(fig, "s02_f44_schedules.svg")

fig, ax = plt.subplots(figsize=TIRA)
ax.plot(ep, etas, "-o", color=C["teal"], lw=3, ms=8)
for e, v in zip(ep, etas):
    ax.text(e, v + 0.1, f"{v:.2f}", ha="center", fontsize=13)
ax.set(xlabel="epoch", ylabel="η (× 0.001)", xlim=(0.5, 10.5), ylim=(0, 1.3), xticks=ep)
fig.subplots_adjust(left=0.09, right=0.98, bottom=0.3, top=0.95)
guardar(fig, "s02_f44s_schedules_strip.svg")
