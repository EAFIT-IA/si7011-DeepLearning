"""S01-F36 (v3), P1-08: geometric interpretation of the dot product.

Keep the weight vector fixed and all three input-vector norms equal.
The aligned, orthogonal and opposed input vectors have dot products
+4, 0 and -4 respectively. In the aligned case the arrows share a ray;
the shorter weight arrow is drawn over the longer input arrow.

Run from the repository root:
    python sessions/01_learning/figures/make_s01_f36_dot_product.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.paleta import C, usar_estilo  # noqa: E402

SALIDA = Path(__file__).parent
W = np.array([1, 1])
CASES = [
    ('Aligned', np.array([2, 2]), 'Positive', (1.70, 2.22)),
    ('Orthogonal', np.array([-2, 2]), 'Zero', (-1.85, 2.22)),
    ('Opposed', np.array([-2, -2]), 'Negative', (-1.85, -2.28)),
]


def vector(ax, v, color, lw, zorder):
    ax.add_patch(FancyArrowPatch((0, 0), tuple(v), arrowstyle='-|>',
                                mutation_scale=20, linewidth=lw,
                                color=color, shrinkA=0, shrinkB=0,
                                zorder=zorder))


def dibujar():
    usar_estilo()
    fig = plt.figure(figsize=(11, 5.5))
    for i, (name, x, sign, x_label) in enumerate(CASES):
        left = 0.035 + i * 0.323
        ax = fig.add_axes([left, 0.23, 0.284, 0.568])
        ax.set(xlim=(-2.65, 2.65), ylim=(-2.65, 2.65), aspect='equal')
        ax.set_xticks(range(-2, 3))
        ax.set_yticks(range(-2, 3))
        ax.tick_params(axis='both', length=0, labelsize=11, pad=3)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(color=C['gris_claro'], linewidth=0.75, alpha=0.65)
        ax.axhline(0, color=C['gris'], lw=1.25, zorder=1)
        ax.axvline(0, color=C['gris'], lw=1.25, zorder=1)
        ax.set_axisbelow(True)
        ax.text(2.52, -0.18, '$x_1$', ha='right', va='top', fontsize=12,
                color=C['tinta'])
        ax.text(0.15, 2.50, '$x_2$', ha='left', va='top', fontsize=12,
                color=C['tinta'])
        vector(ax, x, C['azul'], 3.8, 3)
        vector(ax, W, C['teal'], 3.0, 4)
        ax.text(*x_label, r'$\mathbf{x}$', color=C['azul'], fontsize=19,
                ha='center', va='center', weight='bold')
        ax.text(1.13, 0.64, r'$\mathbf{w}$', color=C['teal'], fontsize=19,
                ha='left', va='center', weight='bold')
        if i == 1:
            # Square angle marker on the two perpendicular unit directions.
            u = W / np.linalg.norm(W) * .39
            v = x / np.linalg.norm(x) * .39
            pts = np.array([u, u + v, v])
            ax.plot(pts[:, 0], pts[:, 1], color=C['gris'], lw=1.5, zorder=5)
        cx = left + 0.142
        fig.text(cx, 0.89, name, ha='center', va='center', fontsize=21,
                 color=C['tinta'], weight='bold')
        fig.text(cx, 0.83, f'x = ({x[0]}, {x[1]})'.replace('-', '−'),
                 ha='center', va='center', fontsize=16, color=C['azul'])
        dot = int(W @ x)
        value = f'{dot:+d}' if dot else '0'
        fig.text(cx, 0.135, r'$\mathbf{w}\cdot\mathbf{x}=' + value + '$',
                 ha='center', va='center', fontsize=22, color=C['tinta'])
        fig.text(cx, 0.066, sign, ha='center', va='center', fontsize=16,
                 color=C['tinta'])
    fig.text(0.5, 0.975, r'Same weight vector: $\mathbf{w}=(1,1)$',
             ha='center', va='top', color=C['teal'], fontsize=17)
    return fig


if __name__ == '__main__':
    fig = dibujar()
    with plt.rc_context({'savefig.bbox': None}):
        fig.savefig(SALIDA / 's01_f36_dot_product.svg')
    plt.close(fig)
