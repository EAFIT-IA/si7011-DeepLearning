"""S01-F34 (v3), P1-04: data as tensors.

Use the same four examples as F32 and F33. A scalar is rank 0, one
feature vector is rank 1, and a dataset and a mini-batch of feature
vectors are both rank 2. The targets form separate rank-1 tensors.

Run from the repository root:
    python sessions/01_learning/figures/make_s01_f34_tensors.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.paleta import C, usar_estilo  # noqa: E402

SALIDA = Path(__file__).parent
X = [[0.5, 1.2], [2.1, 0.1], [1.0, 0.8], [0.3, 1.5]]
Y = [[0], [1], [0], [1]]


def dibujar():
    usar_estilo()
    fig = plt.figure(figsize=(11, 5.5))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 11), ylim=(0, 5.5))
    ax.set_aspect('equal')
    ax.axis('off')

    blue_fill = '#e8f1fa'
    gray_fill = '#f1f3f5'
    panels = [(0.25, 1.60, 'Scalar'), (2.13, 2.02, 'Vector'),
              (4.43, 3.04, 'Dataset'), (7.75, 3.00, 'Mini-batch')]
    for x, width, label in panels:
        ax.add_patch(FancyBboxPatch((x, 1.08), width, 3.78,
                                   boxstyle='round,pad=0.02,rounding_size=0.12',
                                   facecolor='white', edgecolor=C['gris_claro'], lw=1.3))
        ax.text(x+width/2, 4.51, label, ha='center', va='center',
                fontsize=20, fontweight='bold', color=C['tinta'])
    for a, b in zip(panels, panels[1:]):
        ax.annotate('', xy=(b[0]-0.035, 3.12), xytext=(a[0]+a[1]+0.035, 3.12),
                    arrowprops=dict(arrowstyle='-|>', color=C['gris'], lw=1.6,
                                    mutation_scale=13, shrinkA=0, shrinkB=0))

    def cells(x, top, rows, color, fill, w=0.68, h=0.48):
        for i, row in enumerate(rows):
            for j, v in enumerate(row):
                xx, yy = x+j*w, top-(i+1)*h
                ax.add_patch(Rectangle((xx, yy), w, h, facecolor=fill,
                                       edgecolor=C['gris_claro'], lw=0.85))
                ax.text(xx+w/2, yy+h/2, str(v), color=color,
                        ha='center', va='center', fontsize=19)
        return len(rows[0])*w, len(rows)*h

    def shape(x, y, label, color=C['tinta']):
        ax.text(x, y, label, ha='center', va='center', fontsize=18, color=color)

    # Rank zero: a number (no axes), not a length-one vector.
    ax.text(1.05, 3.12, '0.5', ha='center', va='center', fontsize=27,
            color=C['azul'])
    shape(1.05, 1.48, 'shape ()')

    # Rank one: the first example's features, displayed horizontally.
    ax.text(3.14, 3.70, r'$x$', ha='center', va='center', fontsize=21, color=C['azul'])
    cells(3.14-0.68, 3.36, [X[0]], C['azul'], blue_fill)
    shape(3.14, 1.48, 'shape (2,)')

    # Dataset: feature matrix and separate target vector.
    x0, y0, top = 4.84, 6.42, 3.78
    ax.text(x0+0.68, 4.02, r'$X$', ha='center', fontsize=21, color=C['azul'])
    ax.text(y0+0.34, 4.02, r'$y$', ha='center', fontsize=21, color=C['tinta'])
    cells(x0, top, X, C['azul'], blue_fill)
    cells(y0, top, Y, C['tinta'], gray_fill)
    ax.add_patch(Rectangle((x0-0.06, top-0.96), y0+0.68-x0+0.12, 0.96,
                           facecolor='none', edgecolor=C['naranja'], lw=2.1,
                           zorder=5))
    shape(x0+0.68, 1.48, '(4, 2)', C['azul'])
    shape(y0+0.34, 1.48, '(4,)', C['tinta'])

    # Mini-batch: selected rows, same feature count. No new tensor axis.
    bx, by, bt = 8.15, 9.73, 3.78
    ax.text(bx+0.68, 4.02, r'$X$', ha='center', fontsize=21, color=C['azul'])
    ax.text(by+0.34, 4.02, r'$y$', ha='center', fontsize=21, color=C['tinta'])
    cells(bx, bt, X[:2], C['azul'], blue_fill)
    cells(by, bt, Y[:2], C['tinta'], gray_fill)
    ax.add_patch(Rectangle((bx-0.06, bt-0.96), by+0.68-bx+0.12, 0.96,
                           facecolor='none', edgecolor=C['naranja'], lw=2.1,
                           zorder=5))
    ax.text(9.25, 2.37, 'two selected rows', ha='center', va='center',
            color=C['naranja'], fontsize=16)
    shape(bx+0.68, 1.48, '(2, 2)', C['azul'])
    shape(by+0.34, 1.48, '(2,)', C['tinta'])

    ax.text(5.5, 0.55, r'One row per example  ·  One column per feature  ·  $X$: $(n,d)$, $y$: $(n,)$',
            ha='center', va='center', fontsize=19, color=C['tinta'])
    return fig


if __name__ == '__main__':
    fig = dibujar()
    with plt.rc_context({'savefig.bbox': None}):
        fig.savefig(SALIDA / 's01_f34_tensors.svg')
    plt.close(fig)
