"""S01-F33 (v3), P1-03: supervised-learning terminology.

Reuse the four binary-classification examples and model outputs from F32.
An example consists of features and its observed target; the model's estimated
probability of class 1 is a separate output, not a feature or observed label.

Run from the repository root:
    python sessions/01_learning/figures/make_s01_f33_terminology.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.paleta import C, usar_estilo  # noqa: E402

SALIDA = Path(__file__).parent
FILAS = [(0.5, 1.2, 0, 0.2), (2.1, 0.1, 1, 0.9),
         (1.0, 0.8, 0, 0.6), (0.3, 1.5, 1, 0.7)]


def dibujar():
    usar_estilo()
    fig = plt.figure(figsize=(11, 5.5))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 11), ylim=(0, 5.5))
    ax.set_aspect('equal')
    ax.axis('off')

    # Observed data and model output occupy distinct groups.
    xs = [3.10, 4.70, 6.30, 8.95]
    left, right = 2.30, 7.10
    pred_left, pred_right = 7.95, 9.95
    header_y, top, bottom = 3.70, 3.43, 1.19
    dy = (top - bottom) / len(FILAS)

    def panel(x, width, fill):
        ax.add_patch(FancyBboxPatch((x, bottom), width, top - bottom + 0.55,
                                   boxstyle='round,pad=0.02,rounding_size=0.08',
                                   facecolor=fill, edgecolor=C['gris_claro'], lw=1.2))

    panel(left, right-left, 'white')
    panel(pred_left, pred_right-pred_left, C['fondo_teal'])
    ax.add_patch(Rectangle((left, top), 3.20, 0.55, fc='#e8f1fa', ec='none'))
    ax.add_patch(Rectangle((5.50, top), 1.60, 0.55, fc='#f1f3f5', ec='none'))
    for x, label, color in [(xs[0], r'$x_1$', C['azul']),
                            (xs[1], r'$x_2$', C['azul']),
                            (xs[2], r'$y$', C['tinta']),
                            (xs[3], r'$\hat{y}$', C['teal'])]:
        ax.text(x, header_y, label, ha='center', va='center', fontsize=22, color=color)

    for i, fila in enumerate(FILAS):
        y = top - (i + 0.5)*dy
        if i:
            for a, b in [(left, right), (pred_left, pred_right)]:
                ax.plot([a, b], [top-i*dy]*2, color=C['gris_claro'], lw=0.8)
        for j, value in enumerate(fila):
            ax.text(xs[j], y, str(value), ha='center', va='center', fontsize=21,
                    color=[C['azul'], C['azul'], C['tinta'], C['teal']][j])
    for x in [3.90, 5.50]:
        ax.plot([x, x], [bottom, top], color=C['gris_claro'], lw=0.8)
    # Highlight the example, not the prediction.
    ax.add_patch(Rectangle((left, top-dy), right-left, dy, fill=False,
                           edgecolor=C['naranja'], lw=2.5, zorder=5))
    ax.annotate('', xy=(left-0.06, top-dy/2), xytext=(1.55, top-dy/2),
                arrowprops=dict(arrowstyle='-|>', color=C['naranja'], lw=2))
    ax.text(1.48, top-dy/2, 'example', ha='right', va='center',
            fontsize=18, color=C['naranja'], fontweight='bold')

    # Group labels, with a bracket spanning the input features.
    ax.plot([left+0.15, left+0.15, 5.35, 5.35], [4.12, 4.25, 4.25, 4.12],
            lw=1.8, color=C['azul'])
    ax.text(3.90, 4.43, r'features $x$', ha='center', va='bottom',
            fontsize=20, color=C['azul'], fontweight='bold')
    ax.text(xs[2], 4.43, 'target', ha='center', va='bottom', fontsize=20,
            color=C['tinta'], fontweight='bold')
    ax.text(xs[3], 4.43, 'prediction', ha='center', va='bottom', fontsize=20,
            color=C['teal'], fontweight='bold')
    ax.text(xs[3], 4.13, 'probability of class 1', ha='center', va='center',
            fontsize=15, color=C['teal'])

    ax.text(5.5, 0.55, 'Classification: categorical target   ·   Regression: continuous-valued target',
            ha='center', va='center', fontsize=18, color=C['tinta'])
    return fig


if __name__ == '__main__':
    fig = dibujar()
    # Fixed canvas avoids geometry changes if reused in a build sequence.
    with plt.rc_context({'savefig.bbox': None}):
        fig.savefig(SALIDA / 's01_f33_terminology.svg')
    plt.close(fig)
