"""S01-F40 (v3), P2-03: logistic regression as the F22 neuron with sigmoid.

Reuse F22's inputs, weighted edges, summation, bias and activation layout.
Only the activation and interpretation of the output change.
Run from the repository root:
    python sessions/01_learning/figures/make_s01_f40_logistic_regression.py
"""
import sys
from pathlib import Path
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.paleta import C  # noqa: E402
from tools.diagramas import lienzo, nodo, flecha, caja  # noqa: E402

SALIDA = Path(__file__).parent
X_IN, Y_IN = 1.3, [4.3, 2.75, 1.2]
SUMA, SIG = (5.6, 2.75), (8.0, 2.75)


def dibujar():
    fig, ax = lienzo()
    # Use the entire fixed canvas while keeping the F22 node positions.
    ax.set_position([0, 0, 1, 1])
    for k, y in enumerate(Y_IN):
        nodo(ax, X_IN, y, f'$x_{k+1}$', color=C['azul'], relleno='#e8f1fa')
        flecha(ax, (X_IN, y), SUMA, color=C['teal'], lw=2.4, r1=0.55)
        xm = X_IN + 0.45 * (SUMA[0] - X_IN)
        ym = y + 0.45 * (SUMA[1] - y)
        ax.text(xm, ym+0.28, f'$w_{k+1}$', ha='center', fontsize=18,
                color=C['teal'], bbox=dict(fc='white', ec='none', pad=1))
    nodo(ax, *SUMA, r'$\Sigma$', r=0.55, tam=24)
    caja(ax, SUMA[0], 4.75, 0.9, 0.6, '$b$', color=C['teal'],
         relleno=C['fondo_teal'])
    flecha(ax, (SUMA[0], 4.45), SUMA, color=C['teal'], lw=2.4, r0=0, r1=0.55)
    ax.text(SUMA[0]+0.62, 4.75, 'bias', va='center', color=C['teal'], fontsize=15)
    flecha(ax, SUMA, SIG, color=C['tinta'], lw=2.4, r0=0.55, r1=0.55)
    ax.text(6.75, 3.12, '$z$', ha='center', fontsize=19, color=C['tinta'])
    ax.text(6.75, 2.18, 'score', ha='center', fontsize=15, color=C['tinta'])
    caja(ax, *SIG, 1, 0.9, r'$\sigma$', color=C['naranja'],
         relleno=C['fondo_naranja'], tam=24)
    ax.text(SIG[0], 1.95, 'sigmoid', ha='center', va='top',
            fontsize=16, color=C['naranja'])
    flecha(ax, (8.5, 2.75), (10.1, 2.75), color=C['teal'], lw=2.4, r0=0, r1=0)
    ax.text(9.65, 3.22, r'$\hat{y}=\sigma(z)$', ha='center', fontsize=19,
            color=C['teal'])
    ax.text(9.65, 2.29, 'estimated\nprobability\nof class 1', ha='center',
            va='top', fontsize=15, color=C['teal'], linespacing=1.25)
    ax.text(X_IN, 0.35, 'inputs', ha='center', color=C['azul'], fontsize=15)
    ax.text(3.45, 0.35, 'weights', ha='center', color=C['teal'], fontsize=15)
    ax.text(8.0, 0.48, r'Predict class 1 if $\hat{y}>0.5$; otherwise class 0.',
            ha='center', va='center', fontsize=15, color=C['tinta'],
            bbox=dict(fc=C['fondo_teal'], ec=C['teal'], boxstyle='round,pad=0.4'))
    return fig


if __name__ == '__main__':
    fig = dibujar()
    with plt.rc_context({'savefig.bbox': None}):
        fig.savefig(SALIDA / 's01_f40_logistic_regression.svg')
        fig.savefig(SALIDA / 's01_f40_preview.png', dpi=150)
    plt.close(fig)
