"""S02-F53 (P3-03) and F43 (P3-06): optimizers on the narrow valley L = ½(u² + 20 v²) of v2 A02.

F53: SGD alone (η = 0.09, the animation's setting), full frame.
F43: SGD · momentum (η = 0.04, β = 0.7) · Adam (η = 0.3), 40 steps from the same start (adapts v2 F09:
same composition, RMSProp panel and the baked title dropped, L instead of J). Run from the repo root.
The panels compare the shape of the paths, not a race: on this clean quadratic Adam (best η ≈ 0.3) ends at
L ≈ 0.11, above tuned SGD (0.02); momentum ends at 3e-5. The Fashion-MNIST comparison is R06.
"""
import matplotlib.pyplot as plt
import numpy as np
from comun_s02 import C, COMPLETO, guardar, usar_estilo

P0, N = np.array([-9.0, 1.5]), 40
grad = lambda p: np.array([1.0 * p[0], 20.0 * p[1]])
L = lambda p: 0.5 * (p[0] ** 2 + 20 * p[1] ** 2)

def sgd(eta, beta=0.0):
    p, v, P = P0.copy(), np.zeros(2), [P0.copy()]
    for _ in range(N):
        v = beta * v + grad(p); p = p - eta * v; P.append(p.copy())
    return np.array(P)

def adam(eta, b1=0.9, b2=0.999, eps=1e-8):
    p, m, s, P = P0.copy(), np.zeros(2), np.zeros(2), [P0.copy()]
    for t in range(1, N + 1):
        g = grad(p); m = b1 * m + (1 - b1) * g; s = b2 * s + (1 - b2) * g * g
        p = p - eta * (m / (1 - b1 ** t)) / (np.sqrt(s / (1 - b2 ** t)) + eps); P.append(p.copy())
    return np.array(P)

rutas = {"SGD": sgd(0.09), "momentum": sgd(0.04, 0.7), "Adam": adam(0.3)}
finales = {k: L(v[-1]) for k, v in rutas.items()}
assert finales["momentum"] < 1e-3 < finales["SGD"] < 0.05
U, V = np.meshgrid(np.linspace(-10, 2, 300), np.linspace(-2, 2, 200))
usar_estilo()

def valle(ax):
    ax.contour(U, V, 0.5 * (U ** 2 + 20 * V ** 2), levels=[0.5, 2, 6, 14, 26, 42], colors="#a9c6ea", linewidths=1.4)
    ax.plot(*P0, "o", mfc="white", mec=C["tinta"], ms=10, mew=2); ax.plot(0, 0, "*", color=C["tinta"], ms=14)
    ax.set(xlim=(-10, 2), ylim=(-2, 2), xticks=[], yticks=[]); ax.set_aspect("equal")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)

fig, ax = plt.subplots(figsize=COMPLETO)
valle(ax)
R = rutas["SGD"]
ax.plot(R[:, 0], R[:, 1], "-o", color=C["azul"], lw=2.6, ms=4)
ax.annotate("start", P0, xytext=(-10, 16), textcoords="offset points", fontsize=16)
ax.annotate("minimum", (0, 0), xytext=(-20, -34), textcoords="offset points", fontsize=16)
ax.text(-5, 1.75, "steep across: each step overshoots to the other wall", ha="center", fontsize=16, color=C["azul"])
ax.text(-5, -1.9, "flat along the valley: progress toward the minimum is slow", ha="center", fontsize=16, color=C["gris"])
fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.98)
guardar(fig, "s02_f53_sgd_valley.svg")

fig, axes = plt.subplots(3, 1, figsize=COMPLETO)
for ax, (nombre, R), col in zip(axes, rutas.items(), [C["azul"], C["naranja"], C["teal"]]):
    valle(ax)
    ax.plot(R[:, 0], R[:, 1], "-o", color=col, lw=2.4, ms=3.5)
    ax.text(-10.3, 0, nombre, ha="right", va="center", fontsize=18, color=col, fontweight="bold")
    ax.text(2.3, 0, {"SGD": "zig-zags across", "momentum": "builds speed\nalong the valley",
                     "Adam": "similar step size\nin u and in v"}[nombre], ha="left", va="center", fontsize=15, color=C["tinta"])
fig.subplots_adjust(left=0.13, right=0.83, bottom=0.02, top=0.98, hspace=0.08)
guardar(fig, "s02_f43_optimizer_paths.svg")
print({k: f"{v:.2e}" for k, v in finales.items()})
