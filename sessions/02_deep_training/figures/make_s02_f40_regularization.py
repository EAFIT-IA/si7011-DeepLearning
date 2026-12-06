"""S02-F40 (P2-11): the same 15 noisy points fitted by a degree-12 polynomial with three penalties.

Adapts v2 F14 (plots only; the J_λ formula and the bar chart dropped). Ridge regression solved exactly
on standardized polynomial features, so the three curves are real fits. An illustration of the idea,
not a claim about Fashion-MNIST.
"""
import matplotlib.pyplot as plt
import numpy as np
from comun_s02 import C, COMPLETO, guardar, usar_estilo

rng = np.random.default_rng(3)
x = np.sort(rng.uniform(-1, 1, 15))
y = np.sin(np.pi * x) + rng.normal(0, 0.25, x.size)
GRADO = 12
def rasgos(v):
    return np.vander(v, GRADO + 1, increasing=True)[:, 1:]
F = rasgos(x); mu, sd = F.mean(0), F.std(0)
def ajustar(lam):
    A = (F - mu) / sd
    w = np.linalg.solve(A.T @ A + lam * np.eye(GRADO), A.T @ (y - y.mean()))
    return lambda v: ((rasgos(v) - mu) / sd) @ w + y.mean(), np.linalg.norm(w)
xs = np.linspace(x.min(), x.max(), 400)          # no extrapolation beyond the data
usar_estilo()
fig, axes = plt.subplots(1, 3, figsize=COMPLETO, sharey=True)
normas = []
for ax, (lam, nombre) in zip(axes, [(1e-8, "no penalty: fits the noise"), (0.05, "moderate: smooth"),
                                    (30.0, "too strong: fits nothing")]):
    f, n = ajustar(lam); normas.append(n)
    ax.plot(xs, np.sin(np.pi * xs), color=C["gris"], ls="--", lw=1.8)
    ax.plot(xs, np.clip(f(xs), -2.4, 2.4), color=C["teal"], lw=3)
    ax.plot(x, y, "o", color=C["tinta"], ms=7)
    ax.set_title(nombre, loc="center", fontsize=16, fontweight="normal")
    ax.set(xticks=[], ylim=(-2.4, 2.4))
    ax.set_xlabel(f"λ = {lam:g}" if lam > 1e-6 else "λ = 0", fontsize=16)
assert normas[0] > normas[1] > normas[2]          # stronger penalty → smaller weights
axes[0].set_yticks([])
fig.text(0.5, 0.02, "gray dashed: the true curve · teal: the fitted model", ha="center", fontsize=15, color=C["gris"])
fig.subplots_adjust(left=0.03, right=0.99, bottom=0.17, top=0.9, wspace=0.08)
guardar(fig, "s02_f40_regularization.svg")
