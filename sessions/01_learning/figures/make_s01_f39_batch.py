"""S01-F39 (v3), P1-16: processing a batch.

Five examples, three features and four neurons (same layer as F38).
X and Z have one row per example; W is stored as (4, 3), so W.T is
(3, 4). Bias b has shape (4,) and is broadcast across all five rows.
The third example is highlighted in both X and Z.

Two outputs (style_guide §2b, draw for the frame):
  s01_f39_batch.svg        full figure, P1-16
  s01_f39s_batch_strip.svg strip under the code of P1-17 (11 × 2.8 in): the four blocks to scale
                           with their shapes, no cell labels

Run from the repository root:
    python sessions/01_learning/figures/make_s01_f39_batch.py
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
    n, d, m = 5, 3, 4
    cell, cy = 0.54, 2.65
    highlighted = 2  # third example (zero-based)

    def block(x, entries, title, subtitle, shape, color, fill, row=None):
        rows, cols = len(entries), len(entries[0])
        width, height = cols * cell, rows * cell
        bottom = cy - height / 2
        for i in range(rows):
            for j in range(cols):
                xx, yy = x + j * cell, bottom + (rows - i - 1) * cell
                active = i == row
                ax.add_patch(Rectangle((xx, yy), cell, cell,
                    facecolor=C['fondo_naranja'] if active else fill,
                    edgecolor=C['gris_claro'], lw=0.9))
                ax.text(xx + cell/2, yy + cell/2, entries[i][j],
                        ha='center', va='center', fontsize=16,
                        color=C['naranja'] if active else color)
        ax.add_patch(Rectangle((x, bottom), width, height, facecolor='none',
                               edgecolor=color, lw=1.8))
        if row is not None:
            ax.add_patch(Rectangle((x, bottom + (rows-row-1)*cell), width, cell,
                                   facecolor='none', edgecolor=C['naranja'], lw=2.2))
        center = x + width/2
        ax.text(center, 5.03, title, ha='center', va='center', fontsize=25, color=color)
        ax.text(center, 4.58, subtitle, ha='center', va='center', fontsize=15, color=C['tinta'])
        ax.text(center, 0.90, shape, ha='center', va='center', fontsize=20, color=color)
        return center

    xx, xw, xb, xz = 0.38, 2.68, 5.53, 8.48
    cx = block(xx, [[rf'$x_{{{i+1}{j+1}}}$' for j in range(d)] for i in range(n)],
               '$X$', 'inputs', '(5, 3)', C['azul'], '#e8f1fa', highlighted)
    block(xw, [[rf'$w_{{{j+1}{i+1}}}$' for j in range(m)] for i in range(d)],
          r'$W^{\top}$', 'transposed weights', '(3, 4)', C['teal'], C['fondo_teal'])
    cb = block(xb, [[rf'$b_{j+1}$' for j in range(m)]], '$b$', 'bias', '(4,)',
               C['teal'], C['fondo_teal'])
    cz = block(xz, [[rf'$z_{{{i+1}{j+1}}}$' for j in range(m)] for i in range(n)],
               '$Z$', 'outputs', '(5, 4)', C['tinta'], '#f1f3f5', highlighted)

    for x, symbol in [(2.34, r'$\cdot$'), (5.18, '$+$'), (8.07, '$=$')]:
        ax.text(x, cy, symbol, ha='center', va='center', fontsize=26, color=C['tinta'])

    # Broadcast the same vector over all rows of the product; b is not tiled in memory.
    ax.text(cb, 1.93, 'added to every row', ha='center', va='center', fontsize=14,
            color=C['teal'])
    ax.text(cx, 0.34, 'example 3', ha='center', va='center', fontsize=15,
            color=C['naranja'])
    ax.text(cz, 0.34, 'same example', ha='center', va='center', fontsize=15,
            color=C['naranja'])
    assert (n, d, m) == (5, 3, 4)
    return fig


def dibujar_tira():
    usar_estilo()
    fig = plt.figure(figsize=(11, 2.8))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 11), ylim=(0, 2.8))
    ax.set_aspect('equal')
    ax.axis('off')
    cell, cy = 0.36, 1.62
    bloques = [('$X$', (5, 3), C['azul'], '#e8f1fa', 2), (r'$W^{\top}$', (3, 4), C['teal'], C['fondo_teal'], None),
               ('$b$', (1, 4), C['teal'], C['fondo_teal'], None), ('$Z$', (5, 4), C['tinta'], '#f1f3f5', 2)]
    simbolos = [r'$\cdot$', '$+$', '$=$']
    ancho_nombre = {'$X$': 0.45, r'$W^{\top}$': 0.8, '$b$': 0.4, '$Z$': 0.45}
    x = 0.15
    for k, (nombre, (filas, cols), color, fondo, fila) in enumerate(bloques):
        ax.text(x + ancho_nombre[nombre], cy, nombre, ha='right', va='center', fontsize=26, color=color)
        x += ancho_nombre[nombre] + 0.12
        w, h = cols * cell, filas * cell
        y0 = cy - h / 2
        for i in range(filas):
            for j in range(cols):
                activa = i == fila
                ax.add_patch(Rectangle((x + j * cell, y0 + (filas - i - 1) * cell), cell, cell,
                                       facecolor=C['fondo_naranja'] if activa else fondo,
                                       edgecolor=C['gris_claro'], lw=0.8))
        ax.add_patch(Rectangle((x, y0), w, h, facecolor='none', edgecolor=color, lw=2))
        if fila is not None:
            ax.add_patch(Rectangle((x, y0 + (filas - fila - 1) * cell), w, cell, facecolor='none',
                                   edgecolor=C['naranja'], lw=2.4))
        forma = f'({filas}, {cols})' if nombre != '$b$' else f'({cols},)'
        ax.text(x + w / 2, 0.24, forma, ha='center', va='center', fontsize=22, color=color)
        x += w
        if k < 3:
            ax.text(x + 0.45, cy, simbolos[k], ha='center', va='center', fontsize=28, color=C['tinta'])
            x += 0.9
    assert x < 10.9, x
    return fig


if __name__ == '__main__':
    for nombre, f in [('s01_f39_batch.svg', dibujar), ('s01_f39s_batch_strip.svg', dibujar_tira)]:
        fig = f()
        with plt.rc_context({'savefig.bbox': None}):
            fig.savefig(SALIDA / nombre)
        plt.close(fig)
        print('ok', nombre)
