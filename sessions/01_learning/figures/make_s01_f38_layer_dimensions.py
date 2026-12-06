"""S01-F38 (v3), P1-15: dimensions of a linear layer.

Four neurons, three features. Each cell occupies the same area; the
column vectors depict the algebraic product, while their shape labels
use the one-dimensional PyTorch tensor convention.

Run from the repository root:
    python sessions/01_learning/figures/make_s01_f38_layer_dimensions.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.paleta import C, usar_estilo  # noqa: E402

SALIDA = Path(__file__).parent


def dibujar():
    usar_estilo()
    fig = plt.figure(figsize=(11, 5.5))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 11), ylim=(0, 5.5))
    ax.set_aspect('equal')
    ax.axis('off')

    m, d = 4, 3
    cell = 0.80
    cy = 2.48
    blue_fill = '#e8f1fa'
    gray_fill = '#f1f3f5'

    def block(x, rows, cols, entries, title, subtitle, shape, color, fill):
        width, height = cols * cell, rows * cell
        bottom = cy - height / 2
        for i in range(rows):
            for j in range(cols):
                xx, yy = x + j * cell, bottom + (rows - i - 1) * cell
                ax.add_patch(Rectangle((xx, yy), cell, cell, facecolor=fill,
                                       edgecolor=C['gris_claro'], lw=0.9))
                ax.text(xx + cell/2, yy + cell/2, entries[i][j],
                        ha='center', va='center', fontsize=19, color=color)
        ax.add_patch(Rectangle((x, bottom), width, height, facecolor='none',
                               edgecolor=color, lw=1.8))
        center = x + width/2
        ax.text(center, 5.13, title, ha='center', va='center', fontsize=25,
                color=color)
        ax.text(center, 4.72, subtitle, ha='center', va='center', fontsize=17,
                color=C['tinta'])
        ax.text(center, 0.47, shape, ha='center', va='center', fontsize=20,
                color=color)
        return bottom, height

    xw, xx, xb, xz = 1.31, 4.56, 6.57, 8.76
    bottom, height = block(xw, m, d,
                           [[rf'$w_{{{i+1}{j+1}}}$' for j in range(d)] for i in range(m)],
                           r'$W$', 'weights', '(4, 3)', C['teal'], C['fondo_teal'])
    block(xx, d, 1, [[rf'$x_{j+1}$'] for j in range(d)],
          r'$x$', 'input', '(3,)', C['azul'], blue_fill)
    block(xb, m, 1, [[rf'$b_{i+1}$'] for i in range(m)],
          r'$b$', 'bias', '(4,)', C['teal'], C['fondo_teal'])
    block(xz, m, 1, [[rf'$z_{i+1}$'] for i in range(m)],
          r'$z$', 'output', '(4,)', C['tinta'], gray_fill)

    # Actual matrix dimensions, not decorative or approximate blocks.
    ax.annotate('', xy=(xw+d*cell, 4.35), xytext=(xw, 4.35),
                arrowprops=dict(arrowstyle='<->', color=C['gris'], lw=1.5,
                                shrinkA=0, shrinkB=0))
    ax.text(xw+d*cell/2, 4.35, '3 inputs', ha='center', va='center',
            fontsize=15, color=C['tinta'],
            bbox=dict(facecolor='white', edgecolor='none', pad=1.2))
    ax.annotate('', xy=(1.04, bottom+height), xytext=(1.04, bottom),
                arrowprops=dict(arrowstyle='<->', color=C['gris'], lw=1.5,
                                shrinkA=0, shrinkB=0))
    ax.text(0.77, cy, '4 neurons', rotation=90, ha='center', va='center',
            fontsize=17, color=C['tinta'])

    for x, symbol in [(4.14, r'$\cdot$'), (5.96, '$+$'), (8.07, '$=$')]:
        ax.text(x, cy, symbol, fontsize=28, ha='center', va='center', color=C['tinta'])

    assert d == 3 and m == 4
    return fig


if __name__ == '__main__':
    fig = dibujar()
    with plt.rc_context({'savefig.bbox': None}):
        fig.savefig(SALIDA / 's01_f38_layer_dimensions.svg')
    plt.close(fig)
