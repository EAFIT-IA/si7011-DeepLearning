"""Three activation functions evaluated on the same input grid."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import matplotlib as mpl
from tools.paleta import C, usar_estilo

usar_estilo()
z = np.linspace(-4, 4, 401)
fig, ax = plt.subplots(figsize=(11, 5.5))
for label, values, color, at_zero, offset in [
    ("ReLU", np.maximum(z, 0), C["teal"], 0, 0),
    ("sigmoid", 1 / (1 + np.exp(-z)), C["azul"], 0.5, -12),
    ("tanh", np.tanh(z), C["naranja"], 0, 11),
]:
    assert values[200] == at_zero
    ax.plot(z, values, color=color, lw=2.8)
    ax.annotate(label, (4, values[-1]), xytext=(8, offset), textcoords="offset points",
                va="center", color=color)
ax.set(xlabel="Input z", ylabel="Activation φ(z)", xlim=(-4, 5), xticks=range(-4, 5),
       ylim=(-1.2, 4.3))
fig.subplots_adjust(left=0.12, bottom=0.18)
mpl.rcParams["svg.fonttype"] = "path"
mpl.rcParams["svg.hashsalt"] = "si7011"
mpl.rcParams["savefig.bbox"] = None
fig.savefig(Path(__file__).with_name("s01_f29_activations.svg"), metadata={"Date": None})
