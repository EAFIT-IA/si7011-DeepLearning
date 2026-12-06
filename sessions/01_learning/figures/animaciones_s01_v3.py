"""Animaciones de la sesión 01 en v3, preparadas para el marco de la diapositiva.

Un video de 1920 × 1080 se ve a unos 960 px de ancho en la diapositiva (layout de animación,
course/style_guide.md §2b), así que el texto de la escena se ve a la mitad de su tamaño. Esta capa
se importa antes que las escenas y, sin tocar sus archivos fuente:
  1. agranda el texto pequeño (Text, MathTex, Tex, números de los ejes) con la regla `escala`;
  2. quita las leyendas de la parte inferior (texto colocado con to_edge(DOWN, buff ≤ 0.5)):
     la diapositiva ya tiene su leyenda debajo del video;
  3. quita los títulos dentro del video (EscenaBase.titulo y los de la lista TITULOS);
  4. si un texto agrandado queda fuera del cuadro al colocarlo (next_to, move_to), lo corre adentro.
Las escenas son las de v2/v3 (escenas_s01_v3.py, escenas_s01.py, escena_relu.py, escena_capas.py,
escena_grafo_v3.py); aquí solo se re-declaran con el sufijo _v3, que da el nombre del MP4.

Render (video lineal y póster = último cuadro), desde esta carpeta:
    S01_VIDEO=1 manim -qh animaciones_s01_v3.py E4_TasaAprendizaje_v3
    S01_VIDEO=1 manim -qh -s animaciones_s01_v3.py E4_TasaAprendizaje_v3     # solo el póster
"""
import os

os.environ.setdefault("S01_VIDEO", "1")

import manim  # noqa: E402
from manim import DOWN, DecimalNumber, MathTex, Mobject, Tex, Text  # noqa: E402


SUAVE = {"activo": False}          # escenas muy densas (E2): agrandar menos


def escala(fs):
    """Tamaño de letra v3: lo pequeño crece más; lo grande casi no cambia."""
    if fs is None:
        return None
    if SUAVE["activo"]:
        return fs * (1.2 if fs <= 22 else 1.08 if fs <= 30 else 1)
    if fs <= 22:
        return fs * 1.4
    if fs <= 30:
        return fs * 1.2
    return fs


# Títulos y notas secundarias que se ocultan (la diapositiva o sus notas los llevan).
TITULOS = {"Each layer transforms the space"}
NOTAS = ("orange: how much each value changes the cost", "Arrows have fixed length",
         "MLP · training accuracy")


def _agrandar(cls, nombre_kw="font_size"):
    original = cls.__init__

    def __init__(self, *args, **kw):
        if nombre_kw in kw and kw[nombre_kw] is not None:
            kw[nombre_kw] = escala(kw[nombre_kw])
        original(self, *args, **kw)
        if cls is Text and args and isinstance(args[0], str) and (
                args[0] in TITULOS or any(n in args[0] for n in NOTAS)):
            self.set_opacity(0)

    cls.__init__ = __init__


for _cls in (Text, MathTex, Tex, DecimalNumber):
    _agrandar(_cls)

_to_edge = Mobject.to_edge


def _to_edge_v3(self, edge=manim.LEFT, buff=manim.DEFAULT_MOBJECT_TO_EDGE_BUFFER):
    resultado = _to_edge(self, edge, buff)
    if edge is DOWN or (hasattr(edge, "__len__") and tuple(edge) == tuple(DOWN)):
        if buff <= 0.5:                      # leyenda inferior: la diapositiva la reemplaza
            self.set_opacity(0)
    return resultado


Mobject.to_edge = _to_edge_v3


def _dentro(m):
    """Texto agrandado que se sale del cuadro: se corre hacia adentro (margen 0.12)."""
    if isinstance(m, (Text, MathTex, Tex)):
        lim = manim.config.frame_width / 2 - 0.12
        if m.get_right()[0] > lim:
            m.shift(manim.LEFT * (m.get_right()[0] - lim))
        if m.get_left()[0] < -lim:
            m.shift(manim.RIGHT * (-lim - m.get_left()[0]))
    return m


for _metodo in ("next_to", "move_to"):
    def _envolver(original):
        def envuelto(self, *args, **kw):
            return _dentro(original(self, *args, **kw))
        return envuelto
    setattr(Mobject, _metodo, _envolver(getattr(Mobject, _metodo)))

# ---- las escenas, re-declaradas con el sufijo _v3 (después de los parches)
import escenas_s01_v3 as _v3  # noqa: E402
import escenas_s01 as _v2  # noqa: E402
import escena_relu as _relu  # noqa: E402
import escena_capas as _capas  # noqa: E402
import escena_grafo_v3 as _grafo  # noqa: E402


class E2_PuntajeProbabilidad_v3(_v3.E2_PuntajeProbabilidad_v3):
    def setup(self):
        SUAVE["activo"] = True
        super().setup()


class E3_DescensoGradiente_v3(_v3.E3_DescensoGradiente_v3):
    pass


class E4_TasaAprendizaje_v3(_v3.E4_TasaAprendizaje_v3):
    pass


class E5_Activacion_v3(_v3.E5_Activacion_v3):
    pass


class E6_TransformacionEspacio_v3(_v2.E6_TransformacionEspacio):
    titulo = ""
    codigo = ""


class E7_AproximacionReLU_v3(_relu.E7_AproximacionReLU):
    pass


class E8_CapasTransformanEspacio_v3(_capas.E8_CapasTransformanEspacio):
    pass


class E10_GrafoForwardBackward_v3(_grafo.E10_GrafoForwardBackward_v3):
    pass
