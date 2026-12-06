"""S02-F46 (P3-14): batch normalization of two units over a batch of 256: standardize, then scale and shift.

Figure + panel frame. Adapts v2 F11 (three panels kept, the μ_B, s_B², γ ⊙ ẑ + β formulas replaced by words).
γ, β are example values (what the network learns), applied with nn.BatchNorm1d's formula.
"""
import matplotlib.pyplot as plt
import numpy as np
import torch
from comun_s02 import C, PANEL, guardar, usar_estilo

rng = np.random.default_rng(0)
z = np.c_[rng.normal(3.0, 2.0, 256), rng.normal(-1.0, 0.5, 256)].astype(np.float32)
bn = torch.nn.BatchNorm1d(2).train()
with torch.no_grad():
    zn = bn(torch.tensor(z)).numpy()                      # γ = 1, β = 0: only standardized
gamma, beta = np.array([1.5, 0.7]), np.array([0.5, -0.3])
zs = zn * gamma + beta
assert np.allclose(zn.mean(0), 0, atol=1e-5) and np.allclose(zn.std(0), 1, atol=1e-2)
usar_estilo()
fig, axes = plt.subplots(3, 1, figsize=PANEL, sharex=True)
bins = np.linspace(-6, 10, 60)
for ax, datos, tit in [(axes[0], z, "the batch, per unit"), (axes[1], zn, "standardized: mean 0, std 1"),
                       (axes[2], zs, "scaled and shifted by learned γ, β")]:
    ax.hist(datos[:, 0], bins=bins, color=C["azul"], alpha=0.8)
    ax.hist(datos[:, 1], bins=bins, color=C["naranja"], alpha=0.8)
    ax.set_yticks([]); ax.grid(False); ax.spines["left"].set_visible(False)
    ax.text(0.99, 0.85, tit, transform=ax.transAxes, ha="right", va="top", fontsize=16)
axes[0].text(0.02, 0.85, "unit 1", transform=axes[0].transAxes, color=C["azul"], fontsize=15, va="top")
axes[0].text(0.02, 0.55, "unit 2", transform=axes[0].transAxes, color=C["naranja"], fontsize=15, va="top")
axes[2].set_xlabel("value of the unit before ReLU")
fig.subplots_adjust(left=0.04, right=0.98, bottom=0.13, top=0.98, hspace=0.18)
guardar(fig, "s02_f46_batchnorm.svg")
