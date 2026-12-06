"""S01-F27 (v3), P2-08: binary cross-entropy as a function of parameters.

Use the original 20 toy observations imported from F37, as in F41.
Keep w2=1: left varies w1 with b=-2; right varies w1 and b.
BCE is evaluated from logits with logaddexp, avoiding log(0).
The orange markers denote the same two parameter choices in both panels.
These are parameter slices, not a claim of a finite global optimum.

Run from the repository root:
    python sessions/01_learning/figures/make_s01_f27_loss_landscape.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.paleta import C, usar_estilo  # noqa: E402
from make_s01_f37_decision_boundary import TOY  # noqa: E402

SALIDA = Path(__file__).parent


def loss(w1, b):
    x1, x2, y = TOY.T
    z = np.asarray(w1)[..., None] * x1 + x2 + np.asarray(b)[..., None]
    return np.logaddexp(0, (1 - 2*y) * z).mean(axis=-1)


def dibujar():
    usar_estilo()
    fig = plt.figure(figsize=(11, 5.5))
    a = fig.add_axes([.085, .19, .365, .64])
    c = fig.add_axes([.57, .19, .375, .64])
    w = np.linspace(-2, 6, 401)
    bias = np.linspace(-5, 1, 301)
    W, B = np.meshgrid(w, bias)
    A, D = (1., -2.), (3., -2.)
    points = np.array([A, D])
    values = loss(points[:, 0], points[:, 1])
    assert len(TOY) == 20 and values[0] > values[1] > 0
    assert np.all((points[:, 0,None]*TOY[:,0]+TOY[:,1]+points[:,1,None] > 0) == TOY[:,2])
    a.plot(w, loss(w, -2), color=C['teal'], lw=3)
    a.scatter(points[:,0], values, color=C['naranja'], s=70, zorder=5,
              edgecolors='white', linewidths=.7)
    for label, p, val, offset in zip(['A','B'], points, values, [(8,32),(15,20)]):
        a.annotate(f'{label}: {val:.3f}', (p[0], val), xytext=offset,
                   textcoords='offset points', ha='center', fontsize=14,
                   color=C['naranja'], weight='bold',
                   arrowprops=dict(arrowstyle='-', color=C['naranja'], lw=1))
    a.set(xlim=(-2,6), ylim=(0,1.5), xlabel='weight $w_1$', ylabel='Mean BCE')
    a.set_xticks([-2,0,2,4,6]); a.set_yticks([0,.5,1,1.5]); a.set_axisbelow(True)
    a.set_title('One parameter', fontsize=19, pad=13)
    # Contours of actual BCE, with numeric levels (not an arbitrary surface).
    levels = [.04,.08,.16,.32,.64,1.28,2.56]
    cs = c.contour(W, B, loss(W,B), levels=levels, colors=C['teal'], linewidths=1.45)
    c.clabel(cs, levels=[.04,.08,.16,.32,.64,1.28], inline=True,
             fontsize=12, fmt='%g', manual=[(4.76,-3),(2.54,-4),
             (1.12,-3),(1.13,-4),(-.2,-3),(-.63,-4)])
    c.axhline(-2, color=C['gris'], linestyle='--', lw=1.7, zorder=2)
    c.scatter(points[:,0], points[:,1], color=C['naranja'], s=70, zorder=5,
              edgecolors='white', linewidths=.7)
    for label, p in zip(['A','B'], points):
        c.annotate(label, p, xytext=(0,10), textcoords='offset points',
                   ha='center', color=C['naranja'], weight='bold', fontsize=15,
                   bbox=dict(fc='white', ec='none', pad=.5))
    c.set(xlim=(-2,6),ylim=(-5,1),xlabel='weight $w_1$',ylabel='bias $b$')
    c.set_xticks([-2,0,2,4,6]); c.set_yticks([-5,-3,-1,1]); c.grid(False)
    c.set_title('Two parameters', fontsize=19, pad=13)
    c.text(5.85,-1.8,'$b=-2$',ha='right',color=C['tinta'],fontsize=13,
           bbox=dict(fc='white',ec='none',pad=1))
    fig.text(.51,.94,r'$z=w_1x_1+x_2+b$   |   $w_2=1$ fixed',ha='center',fontsize=19,color=C['tinta'])
    fig.text(.51,.035,'Same 20 examples as F41 · A and B: 100% accuracy, different loss',
             ha='center',fontsize=14,color=C['tinta'])
    # Verify the slice and contour correspond to the same objective.
    np.testing.assert_allclose(loss(w,-2), loss(w,np.full_like(w,-2)))
    return fig


if __name__ == '__main__':
    fig = dibujar()
    with plt.rc_context({'savefig.bbox': None}):
        fig.savefig(SALIDA / 's01_f27_loss_landscape.svg')
    plt.close(fig)
