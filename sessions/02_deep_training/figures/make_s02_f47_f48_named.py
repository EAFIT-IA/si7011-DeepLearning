"""S02-F47 (P3-15) and F48 (P3-16): the two named-and-linked topics, from real runs in this script.

F47: gradient size of each Linear layer's weights in an MLP 784 → 8 × 256 → 10 with PyTorch's default
init, one batch of 256 Fashion-MNIST images, sigmoid vs ReLU (redraws v2 F04, which was synthetic).
F48: training loss per epoch of the 784 → 256 → 10 MLP of notebook 2.5, all-zero weights vs the default,
SGD η = 0.1, 5 epochs on the 10 000 training images. With zero weights every hidden unit outputs 0 and
receives no gradient: only the output bias learns, so the loss stays at ≈ ln 10.
"""
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from comun_s02 import C, PANEL, fashion_mnist, guardar, usar_estilo

X, y = fashion_mnist()
X = torch.tensor(((X.reshape(-1, 784) - X.mean()) / X.std()).astype(np.float32)); y = torch.tensor(y)
usar_estilo()

def profunda(act):
    torch.manual_seed(0)
    capas, n = [], 784
    for _ in range(8):
        capas += [nn.Linear(n, 256), act()]; n = 256
    return nn.Sequential(*capas, nn.Linear(256, 10))

normas = {}
for nombre, act in [("sigmoid", nn.Sigmoid), ("ReLU", nn.ReLU)]:
    m = profunda(act)
    F.cross_entropy(m(X[:256]), y[:256]).backward()
    normas[nombre] = [l.weight.grad.norm().item() for l in m if isinstance(l, nn.Linear)]
ratio = {k: v[0] / v[-1] for k, v in normas.items()}
assert ratio["sigmoid"] < 1e-3 < ratio["ReLU"]
fig, ax = plt.subplots(figsize=PANEL)
capas = np.arange(1, 10)
for nombre, col in [("sigmoid", C["rojo"]), ("ReLU", C["teal"])]:
    ax.plot(capas, normas[nombre], "-o", color=col, lw=3, ms=8)
    ax.annotate(nombre, (9, normas[nombre][-1]), xytext=(10, 0), textcoords="offset points", va="center",
                color=col, fontsize=17)
ax.set_yscale("log")
ax.set(xlabel="layer (1 = next to the input)", ylabel="size of the gradient of W", xticks=capas, xlim=(0.5, 10.6))
fig.subplots_adjust(left=0.15, right=0.97, bottom=0.14, top=0.96)
guardar(fig, "s02_f47_gradient_depth.svg")

def entrenar(cero):
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10))
    if cero:
        for p in m.parameters():
            nn.init.zeros_(p)
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    hist = [F.cross_entropy(m(X), y).item()]
    for _ in range(5):
        for i in torch.randperm(10_000).split(64):
            loss = F.cross_entropy(m(X[i]), y[i]); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            hist.append(F.cross_entropy(m(X), y).item())
    return hist

cero, defecto = entrenar(True), entrenar(False)
assert abs(cero[-1] - np.log(10)) < 0.01 and defecto[-1] < 0.5
fig, ax = plt.subplots(figsize=PANEL)
ax.plot(range(6), cero, "-o", color=C["rojo"], lw=3, ms=8)
ax.plot(range(6), defecto, "-o", color=C["teal"], lw=3, ms=8)
ax.text(5, cero[-1] + 0.1, "all weights zero", ha="right", color=C["rojo"], fontsize=17)
ax.text(5, defecto[-1] - 0.12, "PyTorch default", ha="right", va="top", color=C["teal"], fontsize=17)
ax.set(xlabel="epoch", ylabel="training loss", ylim=(0, 2.6), xticks=range(6))
fig.subplots_adjust(left=0.13, right=0.97, bottom=0.14, top=0.96)
guardar(fig, "s02_f48_zero_init.svg")
print({k: f"{v:.1e}" for k, v in ratio.items()}, cero[-1], defecto[-1])
