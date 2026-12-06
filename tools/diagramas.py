"""Primitivas de diagrama de SI7011: neuronas, flechas y matrices dibujadas siempre igual.

Una neurona, una capa o una matriz de pesos se ven idénticas en S01 y en S06
(course/style_guide.md §4). Coordenadas de datos en un lienzo de 11 × 5.5.

Uso:
    from tools.diagramas import lienzo, nodo, flecha, caja, matriz
    fig, ax = lienzo()
"""
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

from tools.paleta import C, usar_estilo

R_NODO = 0.36


def lienzo(ancho=11, alto=5.5, completo=False):
    """Lienzo en coordenadas de pulgadas (1 unidad = 1 in).

    completo=True: los ejes cubren toda la figura, así el dibujo llena el lienzo cuando se guarda
    sin recorte (savefig.bbox = None). Úsalo en figuras nuevas (style_guide §4: dibujar para el marco).
    Por defecto los ejes tienen los márgenes de matplotlib; las figuras ya hechas dependen de eso.
    """
    usar_estilo()
    if completo:
        fig = plt.figure(figsize=(ancho, alto))
        ax = fig.add_axes([0, 0, 1, 1])
    else:
        fig, ax = plt.subplots(figsize=(ancho, alto))
    ax.set_xlim(0, ancho)
    ax.set_ylim(0, alto)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def nodo(ax, x, y, texto="", color=C["tinta"], relleno="white", r=R_NODO, tam=18, lw=2.2):
    ax.add_patch(Circle((x, y), r, facecolor=relleno, edgecolor=color, lw=lw, zorder=3))
    if texto:
        ax.text(x, y, texto, ha="center", va="center", fontsize=tam, color=color, zorder=4)


def flecha(ax, p0, p1, color=C["gris"], lw=2.0, r0=R_NODO, r1=R_NODO, cabeza=16):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=cabeza, color=color,
                                 lw=lw, shrinkA=r0 * 72, shrinkB=r1 * 72, zorder=2))


def caja(ax, x, y, ancho, alto, texto="", color=C["tinta"], relleno="white", tam=18, lw=2.2):
    ax.add_patch(FancyBboxPatch((x - ancho / 2, y - alto / 2), ancho, alto,
                                boxstyle="round,pad=0.02,rounding_size=0.12",
                                facecolor=relleno, edgecolor=color, lw=lw, zorder=3))
    if texto:
        ax.text(x, y, texto, ha="center", va="center", fontsize=tam, color=color, zorder=4)


def matriz(ax, x0, y_centro, celdas, colores=None, ancho_celda=0.78, alto_celda=0.62, tam=17):
    """Dibuja una matriz (lista de filas de texto) con corchetes. Devuelve (x0, x1, y0, y1)."""
    filas, cols = len(celdas), len(celdas[0])
    alto = filas * alto_celda
    y_arriba = y_centro + alto / 2
    for i, fila in enumerate(celdas):
        for j, t in enumerate(fila):
            col = colores[i][j] if colores else C["tinta"]
            ax.text(x0 + (j + 0.5) * ancho_celda, y_arriba - (i + 0.5) * alto_celda, t,
                    ha="center", va="center", fontsize=tam, color=col, zorder=4)
    x1 = x0 + cols * ancho_celda
    for xb, s in [(x0, 1), (x1, -1)]:                      # corchetes
        ax.plot([xb + s * 0.12, xb, xb, xb + s * 0.12],
                [y_arriba, y_arriba, y_arriba - alto, y_arriba - alto], color=C["tinta"], lw=1.8)
    return x0, x1, y_arriba - alto, y_arriba


def resaltar_fila(ax, x0, x1, y_centro, alto_celda=0.62, color=C["naranja"]):
    ax.add_patch(Rectangle((x0 + 0.04, y_centro - alto_celda / 2 + 0.04), x1 - x0 - 0.08,
                           alto_celda - 0.08, facecolor=C["fondo_naranja"], edgecolor=color,
                           lw=2.0, zorder=1))
