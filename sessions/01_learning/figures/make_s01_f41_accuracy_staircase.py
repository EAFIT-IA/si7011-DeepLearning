"""S01-F41 (v3), P2-04: accuracy is a staircase in a weight.

Uses the exact 20 observations from F37 (original v1 toy dataset).
Vary w1 while holding w2=1 and b=-2, as in F37. For the strict
classification rule z>0, changes can occur only at w1=(2-x2)/x1.
Evaluate the accuracy at each interval midpoint rather than approximating
jump locations with a sampling grid. Vertical dashed lines show jumps;
the exact endpoint value depends on the sign of x1 and the strict tie rule.

Run from the repository root:
    python sessions/01_learning/figures/make_s01_f41_accuracy_staircase.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.paleta import C, usar_estilo  # noqa: E402
from make_s01_f37_decision_boundary import TOY  # noqa: E402

SALIDA = Path(__file__).parent


def accuracy(w1):
    x1, x2, y = TOY.T
    return 100 * np.count_nonzero((w1 * x1 + x2 - 2 > 0) == y) / len(y)


def dibujar():
    usar_estilo()
    fig = plt.figure(figsize=(11, 5.5))
    ax = fig.add_axes([.12, .19, .83, .67])
    lo, hi = -6, 6
    x1, x2, _ = TOY.T
    # x1=0 would yield a score independent of the varied weight.
    nonzero = x1 != 0
    roots = (2 - x2[nonzero]) / x1[nonzero]
    edges = np.r_[lo, np.unique(roots[(roots > lo) & (roots < hi)]), hi]
    mids = (edges[1:] + edges[:-1]) / 2
    vals = np.array([accuracy(w) for w in mids])
    ax.axvspan(1, 3, color=C['fondo_naranja'], alpha=.9, zorder=0)
    ax.hlines(vals, edges[:-1], edges[1:], color=C['azul'], lw=3.0, zorder=3)
    for x, a, b in zip(edges[1:-1], vals[:-1], vals[1:]):
        if a != b:
            ax.vlines(x, min(a, b), max(a, b), color=C['gris'], lw=1.2,
                      linestyle='--', zorder=2)
    ax.plot([1, 3], [accuracy(1), accuracy(3)], 'o', ms=8,
            color=C['naranja'], zorder=4)
    ax.annotate('', xy=(3, 96), xytext=(1, 96),
                arrowprops=dict(arrowstyle='<->', color=C['naranja'], lw=2))
    ax.text(2, 91, 'same accuracy', ha='center', fontsize=16,
            color=C['naranja'], weight='bold')
    ax.text(2, 85.5, 'slope = 0', ha='center', fontsize=16, color=C['tinta'])
    ax.set(xlim=(lo, hi), ylim=(30, 105), xlabel='weight $w_1$',
           ylabel='Accuracy (%)')
    ax.set_xticks(np.arange(-6, 7, 2))
    ax.set_yticks(np.arange(40, 101, 20))
    ax.set_axisbelow(True)
    fig.text(.535, .94, r'$z=w_1x_1+x_2-2$   |   $w_2=1$, $b=-2$ fixed',
             ha='center', fontsize=19, color=C['tinta'])
    fig.text(.535, .035, '20 original toy examples · dashed jumps occur when a prediction changes',
             ha='center', fontsize=14, color=C['tinta'])
    assert len(TOY) == 20 and accuracy(1) == accuracy(3) == 100
    assert set(vals).issubset(set(np.arange(0, 101, 5)))
    for left, right, val in zip(edges[:-1], edges[1:], vals):
        assert all(accuracy(left + f*(right-left)) == val for f in (.1,.5,.9))
    return fig


if __name__ == '__main__':
    fig = dibujar()
    with plt.rc_context({'savefig.bbox': None}):
        fig.savefig(SALIDA / 's01_f41_accuracy_staircase.svg')
    plt.close(fig)
