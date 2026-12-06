"""Two linear decision rules on the four XOR inputs."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import matplotlib as mpl
from tools.paleta import C, usar_estilo

usar_estilo()
points = np.array([(0, 0), (0, 1), (1, 0), (1, 1)])
target = points[:, 0] ^ points[:, 1]
fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), sharey=True)
for ax, threshold, sign in zip(axes, (0.5, 1.5), (1, -1)):
    predicted = sign * (points.sum(axis=1) - threshold) > 0
    missed = points[predicted != target]
    assert len(missed) == 1
    t = np.linspace(-0.35, 1.35)
    ax.plot(t, threshold - t, "--", color=C["gris"])
    for cls, marker, color in [(0, "o", C["azul"]), (1, "s", C["naranja"])]:
        x, y = points[target == cls].T
        ax.scatter(x, y, s=165, marker=marker, color=color)
        for px, py in zip(x, y):
            ax.text(px, py + 0.13, f"y = {cls}", ha="center", fontsize=14)
    ax.scatter(*missed.T, s=470, facecolors="none", edgecolors=C["rojo"], linewidths=2)
    op = ">" if sign > 0 else "<"
    ax.set(xlim=(-0.35, 1.35), ylim=(-0.35, 1.35), xticks=[0, 1], yticks=[0, 1],
           xlabel="Input x₁", aspect="equal", title=f"Predict 1 if x₁ + x₂ {op} {threshold}")
axes[0].set_ylabel("Input x₂")
fig.text(0.5, 0.055, "Ring = misclassified example", ha="center", color=C["rojo"])
fig.subplots_adjust(bottom=0.2, top=0.87)
mpl.rcParams["svg.fonttype"] = "path"
mpl.rcParams["svg.hashsalt"] = "si7011"
mpl.rcParams["savefig.bbox"] = None
fig.savefig(Path(__file__).with_name("s01_f44_xor.svg"), metadata={"Date": None})
