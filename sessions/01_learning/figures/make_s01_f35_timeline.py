"""S01-F35 (v3), P1-05: selected milestones in neural networks.

A categorical timeline with equal spacing (not a quantitative time axis).
The 1986 entry marks the landmark paper popularizing backpropagation,
not the first historical invention of the method.

Run from the repository root:
    python sessions/01_learning/figures/make_s01_f35_timeline.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.paleta import C, usar_estilo  # noqa: E402

SALIDA = Path(__file__).parent
EVENTS = [
    (1958, 'Perceptron', 'Rosenblatt'),
    (1969, 'Single-layer limits', 'XOR · Minsky & Papert'),
    (1986, 'Backpropagation', 'Rumelhart, Hinton\n& Williams'),
    (2012, 'AlexNet', 'Krizhevsky et al.'),
    (2017, 'Transformer', 'Vaswani et al.'),
]


def dibujar():
    usar_estilo()
    fig = plt.figure(figsize=(11, 5.5))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 11), ylim=(0, 5.5), aspect='equal')
    ax.axis('off')
    y = 2.75
    xs = [1.3, 3.4, 5.5, 7.6, 9.7]
    ax.annotate('', (10.65, y), (0.35, y),
                arrowprops=dict(arrowstyle='-|>', color=C['gris'], lw=2.3,
                                mutation_scale=18, shrinkA=0, shrinkB=0))
    for i, (x, (year, name, authors)) in enumerate(zip(xs, EVENTS)):
        side = 1 if i % 2 == 0 else -1
        col = C['teal'] if i == 0 else C['azul']
        ax.plot([x, x], [y, y + side * .43], color=col, lw=1.8)
        ax.scatter([x], [y], s=115, facecolor='white', edgecolor=col,
                   linewidth=2.4, zorder=4)
        ax.text(x, y + side * .68, str(year), color=col, fontsize=23,
                weight='bold', ha='center', va='center')
        ax.text(x, y + side * 1.19, name, color=C['tinta'], fontsize=19,
                weight='bold', ha='center', va='center')
        ax.text(x, y + side * 1.72, authors, color=C['tinta'], fontsize=14,
                ha='center', va='center', linespacing=1.2)
    ax.text(5.5, .28, 'Selected milestones · spacing not to scale',
            fontsize=13, color='#5b6577', ha='center', va='center')
    return fig


if __name__ == '__main__':
    fig = dibujar()
    with plt.rc_context({'savefig.bbox': None}):
        fig.savefig(SALIDA / 's01_f35_timeline.svg')
    plt.close(fig)
