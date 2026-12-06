"""S02-F41 a–d (P2-14): dropout as a build — three training steps with different units off, then inference.

Network 4 → 6 → 6 → 3; each training step drops each hidden unit with p = 0.5 (fixed seeds, at least one
unit kept per layer). Adapts v2 F15: same composition, split into steps, the r ~ Bernoulli formula dropped.
"""
import numpy as np
import comun_s02  # noqa: F401 — puts the repo root on sys.path
from tools.diagramas import flecha, lienzo, nodo
from comun_s02 import C, guardar

capas = [4, 6, 6, 3]
xs = [1.6, 4.1, 6.6, 9.1]
def ys(n):
    return np.linspace(4.55, 4.55 - (n - 1) * 0.72, n) - (6 - n) * 0.36

rng = np.random.default_rng(7)
mascaras = []
for _ in range(3):
    m = [rng.random(6) > 0.5 for _ in range(2)]
    for v in m:
        v[rng.integers(6)] = True
    mascaras.append(m)

def dibujar(mascara, rotulo, nombre):
    fig, ax = lienzo(11, 5.5, completo=True)
    vivo = [np.ones(4, bool)] + (mascara if mascara else [np.ones(6, bool)] * 2) + [np.ones(3, bool)]
    for l in range(3):
        for i, ya in enumerate(ys(capas[l])):
            for j, yb in enumerate(ys(capas[l + 1])):
                if vivo[l][i] and vivo[l + 1][j]:
                    flecha(ax, (xs[l], ya), (xs[l + 1], yb), color=C["gris_claro"], lw=1.2, r0=0.27, r1=0.27, cabeza=7)
    for l, n in enumerate(capas):
        for i, y in enumerate(ys(n)):
            if l == 0:
                nodo(ax, xs[l], y, "", color=C["azul"], relleno="#e8f1fa", r=0.27)
            elif l == 3:
                nodo(ax, xs[l], y, "", color=C["teal"], relleno="white", r=0.27)
            elif vivo[l][i]:
                nodo(ax, xs[l], y, "", color=C["teal"], relleno=C["fondo_teal"], r=0.27)
            else:
                nodo(ax, xs[l], y, "×", color=C["gris_claro"], relleno="white", r=0.27, tam=20)
    ax.text(5.35, 0.35, rotulo, ha="center", fontsize=20, color=C["naranja"] if mascara else C["teal"], fontweight="bold")
    guardar(fig, nombre)

for k, (m, suf) in enumerate(zip(mascaras, "abc")):
    dibujar(m, ["training step t", "training step t + 1", "training step t + 2"][k], f"s02_f41{suf}_step{k + 1}.svg")
dibujar(None, "inference: model.eval(), all units on", "s02_f41d_inference.svg")
