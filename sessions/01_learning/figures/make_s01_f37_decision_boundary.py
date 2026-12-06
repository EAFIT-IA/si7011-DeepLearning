"""S01-F37 (v3), P1-10: a line in 2D and a plane in 3D.

Left: exact 20-row toy dataset from the v1 course (snapshot of
Lecture01/notebooks/1_perceptron/1_perceptron/perceptron_toydata-truncated.txt,
https://github.com/jdmartinev/SI7011-DeepLearning). The hand-picked neuron
w=(1,1), b=-2 separates the two classes. Right: illustrative 3D points,
not measured data, for w=(1,1,1), b=-2. Both use z=0 as the boundary.
The snapshot is included so generation does not depend on network access
or the yet-to-be-added v3 dataset file.

Run from the repository root:
    python sessions/01_learning/figures/make_s01_f37_decision_boundary.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.paleta import C, usar_estilo  # noqa: E402

SALIDA = Path(__file__).parent
TOY = np.array([
    [.77, -1.14, 0], [-.33, 1.44, 0], [.91, -3.07, 0],
    [-.37, -1.91, 0], [-.63, -1.53, 0], [.39, -1.99, 0],
    [-.49, -2.74, 0], [-.68, -1.52, 0], [-.10, -3.43, 0],
    [-.05, -1.95, 0], [3.88, .65, 1], [.73, 2.97, 1],
    [.83, 3.94, 1], [1.59, 1.25, 1], [1.14, 3.91, 1],
    [1.73, 2.80, 1], [1.31, 1.85, 1], [1.56, 3.85, 1],
    [1.23, 2.54, 1], [1.33, 2.03, 1],
])
P3 = np.array([
    [.0, .2, .2], [.4, 1.1, -.2], [1.5, -.1, .1],
    [.8, .1, 2.3], [1.8, 1.7, .8], [2.2, .7, 1.3],
])


def dibujar():
    usar_estilo()
    fig = plt.figure(figsize=(11, 5.5))
    # Verify every point is on the intended side of the boundary.
    assert np.array_equal((TOY[:, :2].sum(1) > 2).astype(int), TOY[:, 2])
    assert np.array_equal(P3.sum(1) > 2, [False]*3 + [True]*3)
    ax = fig.add_axes([.085, .27, .35, .59])
    lo, hi = -4.2, 4.2
    xx = np.linspace(-1.65, 4.25, 200)
    ax.fill_between(xx, 2-xx, hi, color=C['fondo_teal'], alpha=.85)
    ax.plot(xx, 2-xx, color=C['teal'], lw=3)
    for cls, color, marker in [(0, C['azul'], 'o'), (1, C['naranja'], '^')]:
        p = TOY[TOY[:, 2] == cls]
        ax.scatter(p[:, 0], p[:, 1], c=color, marker=marker, s=65,
                   edgecolors='white', linewidths=.7, zorder=4)
    ax.set(xlim=(-1.65, 4.25), ylim=(lo, hi), xlabel='$x_1$', ylabel='$x_2$')
    ax.set_xticks([-1,0,1,2,3,4]); ax.set_yticks(range(-4,5,2))
    ax.set_aspect('equal', adjustable='box')
    ax.set_axisbelow(True)
    ax.text(-1.37, 3.78, '$z=0$', color=C['teal'], fontsize=16,
            bbox=dict(facecolor='white', edgecolor='none', pad=2))
    ax.text(3.65, 3.75, '$z>0$', color=C['teal'], fontsize=16, ha='right')
    ax.text(3.65, -3.65, '$z<0$', color=C['gris'], fontsize=16, ha='right')
    fig.text(.26, .95, '2 inputs → line', ha='center', fontsize=20, weight='bold')
    fig.text(.26, .105, '$x_1+x_2-2=0$', ha='center', fontsize=19, color=C['teal'])
    ax3 = fig.add_axes([.49,.27,.47,.60], projection='3d')
    u = np.linspace(-.4, 2.5, 16)
    U,V = np.meshgrid(u,u)
    Q = 2-U-V
    ax3.plot_surface(U,V,Q, color=C['teal'], alpha=.22, linewidth=0,
                     shade=False, antialiased=True)
    # A plane's four edges make the boundary visible in static PDF output.
    for a,b in [(np.full_like(u,u[0]),u),(np.full_like(u,u[-1]),u),
                (u,np.full_like(u,u[0])),(u,np.full_like(u,u[-1]))]:
        ax3.plot(a,b,2-a-b,color=C['teal'],lw=1.2,alpha=.85)
    for p, color, marker in [(P3[:3],C['azul'],'o'), (P3[3:],C['naranja'],'^')]:
        ax3.scatter(*p.T,c=color,marker=marker,s=75,depthshade=False,
                    edgecolors='white',linewidths=.7)
    ax3.set(xlim=(-.5,2.6),ylim=(-.5,2.6),zlim=(-3,3),
            xlabel='$x_1$',ylabel='$x_2$',zlabel='$x_3$')
    ax3.set_xticks([0,1,2]);ax3.set_yticks([0,1,2]);ax3.set_zticks([-2,0,2])
    ax3.tick_params(labelsize=11, pad=0)
    ax3.set_box_aspect((3.1,3.1,6))
    ax3.view_init(elev=22,azim=35)
    for axis in (ax3.xaxis,ax3.yaxis,ax3.zaxis):
        axis.pane.set_facecolor('white'); axis.pane.set_edgecolor(C['gris_claro'])
    ax3.text(.05,.15,2-.05-.15,'$z=0$',color=C['teal'],fontsize=15)
    fig.text(.725,.95,'3 inputs → plane',ha='center',fontsize=20,weight='bold')
    fig.text(.725,.105,'$x_1+x_2+x_3-2=0$',ha='center',fontsize=19,color=C['teal'])
    handles = [Line2D([],[],marker='o',color='none',markerfacecolor=C['azul'],
                      markeredgecolor='none',markersize=8,label='Class 0'),
               Line2D([],[],marker='^',color='none',markerfacecolor=C['naranja'],
                      markeredgecolor='none',markersize=9,label='Class 1')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.005),ncol=2,
               fontsize=14,handletextpad=.2,columnspacing=2)
    return fig


if __name__ == '__main__':
    fig = dibujar()
    with plt.rc_context({'savefig.bbox': None}):
        fig.savefig(SALIDA / 's01_f37_decision_boundary.svg')
    plt.close(fig)
