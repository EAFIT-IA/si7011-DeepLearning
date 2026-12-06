"""S01-F26 (v3), P2-02: from a score to a binary probability.

Three frames on identical axes: identity, hard step (strict z > 0),
and sigmoid. The last frame shows the sigmoid alone, with its midpoint
and open range. The vertical window crops the unbounded identity line.
Drawn at 7.5 × 5.5 in for the figure + panel layout of P2-02; the equation is in the panel.

Run from the repository root:
    python sessions/01_learning/figures/make_s01_f26_sigmoid_build.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.paleta import C, usar_estilo  # noqa: E402

SALIDA = Path(__file__).parent
Z = np.linspace(-6, 6, 601)
P = 1 / (1 + np.exp(-Z))


def base():
    usar_estilo()
    fig = plt.figure(figsize=(7.5, 5.5))          # figure + panel frame (style_guide §2b)
    ax = fig.add_axes([0.15, 0.16, 0.81, 0.78])
    ax.set(xlim=(-6, 6), ylim=(-1.2, 1.5), xlabel='score $z$',
           ylabel='activation output')
    ax.set_xticks(np.arange(-6, 7, 2))
    ax.set_yticks([-1, 0, .5, 1], labels=['−1', '0', '0.5', '1'])
    ax.axvline(0, color=C['gris'], lw=1.3, zorder=1)
    ax.axhline(0, color=C['gris'], lw=1.3, zorder=1)
    return fig, ax


def identity(ax, reference=False):
    color = C['gris'] if reference else C['azul']
    ax.plot(Z, Z, color=color, lw=2.1 if reference else 3.2,
            ls='--' if reference else '-', zorder=3)
    ax.annotate('identity:\noutput = score' if not reference else 'identity',
                xy=(-.85, -.85), xytext=(-5.6, -.72), color=color,
                fontsize=17, va='center',
                arrowprops=dict(arrowstyle='-', color=color, lw=1.3))
    if not reference:
        ax.text(2.0, .93, 'Unbounded output', fontsize=17, color=C['tinta'])


def step(ax):
    col = C['teal']
    ax.plot([-6, 0], [0, 0], color=col, lw=3.4, zorder=4)
    ax.plot([0, 6], [1, 1], color=col, lw=3.4, zorder=4)
    ax.scatter([0], [0], s=95, color=col, zorder=6)
    ax.scatter([0], [1], s=95, facecolors='white', edgecolors=col,
               linewidths=2.5, zorder=6)
    ax.text(2.2, 1.13, 'step: 1 if $z>0$', color=col, fontsize=17)
    ax.text(-5.3, .13, '0 if $z\\leq 0$', color=col, fontsize=17)


def sigmoid(ax):
    col = C['teal']
    ax.axhline(1, color=C['gris'], lw=1.5, ls='--', zorder=1)
    ax.axhline(0, color=C['gris'], lw=1.5, ls='--', zorder=1)
    ax.plot(Z, P, color=col, lw=3.5, zorder=4)
    ax.plot([0, 0], [0, .5], color=C['naranja'], lw=1.8, ls=':', zorder=3)
    ax.plot([-6, 0], [.5, .5], color=C['naranja'], lw=1.8, ls=':', zorder=3)
    ax.scatter([0], [.5], s=110, color=C['naranja'], zorder=5)
    ax.annotate(r'$\sigma(0)=0.5$', xy=(0, .5), xytext=(1.0, -.47),
                color=C['naranja'], fontsize=18, ha='left',
                arrowprops=dict(arrowstyle='-', color=C['naranja'], lw=1.6))
    ax.text(2.55, 1.14, 'sigmoid', color=col, fontsize=19, fontweight='medium')
    ax.text(-5.4, -.77, r'Range: $0<\sigma(z)<1$', color=col, fontsize=18)


if __name__ == '__main__':
    assert np.all((P > 0) & (P < 1)) and np.isclose(P[len(P)//2], .5)
    for name in ['a_identity', 'b_step', 'c_sigmoid']:
        fig, ax = base()
        if name == 'a_identity':
            identity(ax)
        elif name == 'b_step':
            identity(ax, reference=True)
            step(ax)
        else:
            sigmoid(ax)
        with plt.rc_context({'savefig.bbox': None, 'svg.hashsalt': 's01-f26'}):
            fig.savefig(SALIDA / f's01_f26{name}.svg', metadata={'Date': None})
            fig.savefig(SALIDA / f's01_f26{name}.png', dpi=150)
        plt.close(fig)
