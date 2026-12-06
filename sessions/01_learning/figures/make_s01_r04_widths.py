"""S01-R04 (v3), P3-15: decision boundaries for logistic regression and MLPs with 1, 2 and 8 hidden units.

Drawn from a real run of notebook 1.5. resultados_1_5.json holds the validation accuracies but not
the models, so this script re-trains with the exact code, data, split, standardization and seeds of
notebook 1.5 (moons part) and asserts that every validation accuracy equals the saved one before
drawing; the number on the slide is the number students get. Points and regions are drawn in the
original units of the data (the models see the standardized inputs).

Run from the repo root (CPU, ~15 s):  python sessions/01_learning/figures/make_s01_r04_widths.py
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.paleta import C, usar_estilo  # noqa: E402

AQUI = Path(__file__).parent
guardado = json.loads((AQUI / "resultados_1_5.json").read_text())["exactitud_val_lunas"]

# ---- notebook 1.5, sections 2, 4, 5, 6 (moons), unchanged
X, y = make_moons(n_samples=640, noise=0.2, random_state=1)
X_ent, X_val, y_ent, y_val = train_test_split(X, y, test_size=0.2, random_state=1, stratify=y)
media, desv = X_ent.mean(axis=0), X_ent.std(axis=0)
X_ent_s, X_val_s = (X_ent - media) / desv, (X_val - media) / desv


class MLP(nn.Module):
    def __init__(self, num_entradas, num_ocultas):
        super().__init__()
        self.capas = nn.Sequential(nn.Linear(num_entradas, num_ocultas), nn.ReLU(), nn.Linear(num_ocultas, 1))

    def forward(self, x):
        return self.capas(x)


class RegresionLogistica(nn.Module):
    def __init__(self, num_entradas):
        super().__init__()
        self.lineal = nn.Linear(num_entradas, 1)

    def forward(self, x):
        return self.lineal(x)


def crear_cargadores(X_ent, y_ent, X_val, y_val, tam_lote=32):
    a_tensor = lambda a: torch.tensor(a, dtype=torch.float32)
    datos_ent = TensorDataset(a_tensor(X_ent), a_tensor(y_ent).view(-1, 1))
    datos_val = TensorDataset(a_tensor(X_val), a_tensor(y_val).view(-1, 1))
    return (DataLoader(datos_ent, batch_size=tam_lote, shuffle=True),
            DataLoader(datos_val, batch_size=len(datos_val)))


def entrenar_epoca(modelo, cargador, optimizador):
    modelo.train()
    for x, y in cargador:
        perdida = F.binary_cross_entropy_with_logits(modelo(x), y)
        optimizador.zero_grad()
        perdida.backward()
        optimizador.step()


def entrenar(modelo, cargador, num_epocas=100, eta=1.0):
    optimizador = torch.optim.SGD(modelo.parameters(), lr=eta)
    for epoca in range(num_epocas):
        entrenar_epoca(modelo, cargador, optimizador)
    return modelo


@torch.no_grad()
def calcular_exactitud(modelo, cargador):
    modelo.eval()
    correctos, total = 0, 0
    for x, y in cargador:
        correctos += ((modelo(x) > 0).float() == y).sum().item()
        total += len(y)
    return correctos / total


cargador_ent, cargador_val = crear_cargadores(X_ent_s, y_ent, X_val_s, y_val)
modelos = {}
torch.manual_seed(1)
modelos["regresión logística"] = entrenar(RegresionLogistica(2), cargador_ent)
for h in [1, 2, 8]:
    torch.manual_seed(1)
    modelos[f"ocultas = {h}"] = entrenar(MLP(2, h), cargador_ent)
exactitudes = {k: calcular_exactitud(m, cargador_val) for k, m in modelos.items()}
assert exactitudes == guardado, (exactitudes, guardado)
print("accuracies reproduce resultados_1_5.json:", exactitudes)

# ---- figure
usar_estilo()
titulos = {"regresión logística": "logistic regression", "ocultas = 1": "1 hidden unit",
           "ocultas = 2": "2 hidden units", "ocultas = 8": "8 hidden units"}
g1, g2 = np.meshgrid(np.linspace(-1.7, 2.7, 300), np.linspace(-1.3, 1.8, 300))
malla = torch.tensor((np.c_[g1.ravel(), g2.ravel()] - media) / desv, dtype=torch.float32)
fig, axes = plt.subplots(1, 4, figsize=(11, 4.6), sharex=True, sharey=True)
fig.subplots_adjust(left=0.055, right=0.995, bottom=0.15, top=0.86, wspace=0.06)
for ax, (clave, modelo) in zip(axes, modelos.items()):
    with torch.no_grad():
        clase = (modelo.eval()(malla) > 0).reshape(g1.shape).numpy()
    ax.contourf(g1, g2, clase, levels=[-0.5, 0.5, 1.5], colors=[C["azul"], C["naranja"]], alpha=0.13)
    ax.contour(g1, g2, clase, levels=[0.5], colors=C["teal"], linewidths=2.8)
    ax.plot(*X_val[y_val == 0].T, "D", ms=4, color=C["azul"])
    ax.plot(*X_val[y_val == 1].T, "^", ms=5, color=C["naranja"])
    destacado = clave == "ocultas = 8"
    ax.set_title(f"{titulos[clave]}\n{exactitudes[clave]:.0%}", fontsize=17, pad=8,
                 color=C["teal"] if destacado else C["tinta"], fontweight="bold" if destacado else "normal")
    ax.set_xlabel("$x_1$")
    ax.set(xlim=(-1.7, 2.7), ylim=(-1.3, 1.8), xticks=[-1, 0, 1, 2], yticks=[-1, 0, 1])
axes[0].set_ylabel("$x_2$")
with plt.rc_context({"savefig.bbox": None, "svg.hashsalt": "s01-r04"}):
    fig.savefig(AQUI / "s01_r04_widths.svg", metadata={"Date": None})
plt.close(fig)
print("ok s01_r04_widths.svg")
