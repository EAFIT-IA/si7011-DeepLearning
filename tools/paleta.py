"""Paleta y helpers de estilo de SI7011, compartidos por figuras de diapositivas y notebooks.

Uso:
    from tools.paleta import usar_estilo, C, curvas
    usar_estilo()
    curvas(ax, historial_base, "línea base", rol="referencia")
    curvas(ax, historial, "con dropout", rol="cambio")

Las reglas están en course/style_guide.md, sección 3.
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

_ESTILO = Path(__file__).with_name("si7011.mplstyle")

# Colores con rol fijo en todo el curso
C = {
    "tinta": "#172033",       # texto
    "titulo": "#153b63",      # títulos del deck
    "azul": "#1f6fb4",        # serie principal / entrenamiento
    "naranja": "#d9631e",     # serie comparada / validación
    "teal": "#167d78",        # modelo, predicción, "lo nuevo"
    "rojo": "#c0392b",        # error, pérdida, fuga, lo que falla
    "gris": "#9aa0a6",        # referencia, línea base, lo de antes
    "gris_claro": "#c4cbd5",  # rejilla, elementos de fondo
    "fondo_teal": "#e3f1ef",  # resaltar una región
    "fondo_naranja": "#fdeee3",
}

ROLES = {
    "referencia": dict(color=C["gris"], lw=2.0, ls="--"),
    "cambio": dict(color=C["teal"], lw=3.2),
    "principal": dict(color=C["azul"], lw=2.6),
    "comparada": dict(color=C["naranja"], lw=2.6),
}


def usar_estilo():
    """Aplica el estilo del curso (tools/si7011.mplstyle)."""
    plt.style.use(_ESTILO)


def curvas(ax, historial, etiqueta, rol="principal", metrica="loss"):
    """Dibuja un historial {'train_<metrica>': [...], 'val_<metrica>': [...]}:
    validación en línea continua (es la que importa), entrenamiento en línea
    delgada punteada, ambas del color de su rol. Etiqueta al final de la curva
    en vez de usar leyenda."""
    kw = ROLES[rol]
    tr, va = historial[f"train_{metrica}"], historial[f"val_{metrica}"]
    ax.plot(range(1, len(tr) + 1), tr, color=kw["color"], lw=1.6, ls=":")
    ax.plot(range(1, len(va) + 1), va, color=kw["color"], lw=kw["lw"],
            ls="--" if rol == "referencia" else "-")
    ax.annotate(etiqueta, (len(va), va[-1]), xytext=(6, 0), textcoords="offset points",
                va="center", color=kw["color"], fontsize=14)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("época")
    ax.set_ylabel(metrica)
