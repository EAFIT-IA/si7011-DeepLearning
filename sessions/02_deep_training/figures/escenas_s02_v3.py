"""SI7011 v3 · Session 02 · A02v3: momentum in a narrow valley (slide P3-04, figure + panel frame).

Adapted from A02_MomentumValley of escenas_s02.py (v2), same data: L = ½(u² + 20 v²), start (−9, 1.5),
SGD η = 0.09 and momentum η = 0.04, β = 0.7, 40 steps. v3 changes (style_guide §4b, plan §3):
no title or notes baked into the video (the slide has both), L instead of J, no ∇ notation, and a
layout for the figure + panel frame (aspect ≈ 1.38): the valley on top, the cost per step below.

Render from this folder:
    S01_VIDEO=1 manim -qh escenas_s02_v3.py A02_MomentumValley_v3        # video
    S01_VIDEO=1 manim -qh -s escenas_s02_v3.py A02_MomentumValley_v3     # poster (last frame)
"""
import numpy as np
from manim import (DOWN, LEFT, ORIGIN, RIGHT, UP, Axes, Circle, Create, Dot, FadeIn, Integer, Line,
                   LaggedStart, ValueTracker, VGroup, VMobject, always_redraw, config, rate_functions, smooth)

from escenas_s02 import (AZUL, GRIS_EJE, GRIS_TXT, L1, L2, N_PASOS, NARANJA, NAVY, OPT, P0, EscenaBase, J_val, M,
                         T, trayectoria)

config.pixel_width, config.pixel_height = 1440, 1040        # figure + panel frame, ~720 × 520 on the slide
config.frame_height = 8.0
config.frame_width = 8.0 * 1440 / 1040

ETIQUETAS = {"SGD": "SGD", "Momentum": "momentum"}


def ejes_log(x_range, dec_min, dec_max, x_length, y_length, x_label, y_label, paso_dec=1):
    """As escenas_s02.ejes_log, with numbers sized for the figure + panel frame (≥ 14 px on the slide)."""
    ax = Axes(x_range=x_range, y_range=[0, dec_max - dec_min, paso_dec], x_length=x_length, y_length=y_length,
              tips=False,
              axis_config={"color": GRIS_EJE, "stroke_width": 1.8, "include_ticks": True, "tick_size": 0.06},
              x_axis_config={"include_numbers": True, "font_size": 30,
                             "decimal_number_config": {"num_decimal_places": 0, "color": GRIS_EJE}})
    marcas = VGroup(*[M(rf"10^{{{k}}}", font_size=30, color=GRIS_EJE).next_to(ax.c2p(x_range[0], k - dec_min),
                                                                              LEFT, buff=0.12)
                      for k in range(dec_min, dec_max + 1, paso_dec)])
    lx = M(x_label, font_size=32, color=GRIS_TXT).next_to(ax.x_axis.get_end(), RIGHT, buff=0.15)
    ly = M(y_label, font_size=34, color=GRIS_TXT).next_to(ax.y_axis, UP, buff=0.12)
    return VGroup(ax, marcas, lx, ly), ax


class A02_MomentumValley_v3(EscenaBase):
    def construct(self):
        trays = {n: trayectoria(eta, beta) for n, _, eta, beta in OPT}
        assert J_val(trays["Momentum"][20]) < 0.01 < J_val(trays["SGD"][20])   # as in v2: 0.93 vs 0.0004

        # ---------- the valley (same scale on u and v)
        ESC = 0.85
        ax = Axes(x_range=[-10, 2, 2], y_range=[-2, 2, 1], x_length=12 * ESC, y_length=4 * ESC, tips=False,
                  axis_config={"color": GRIS_EJE, "stroke_width": 1.6, "include_ticks": False})
        ax.move_to([0, 1.85, 0])
        lu = M("u", font_size=36, color=GRIS_TXT).next_to(ax.x_axis.get_end(), RIGHT, buff=0.12)
        lv = M("v", font_size=36, color=GRIS_TXT).next_to(ax.y_axis.get_end(), UP, buff=0.08)
        contornos = VGroup()
        for c in [0.5, 2, 6, 14, 26, 42]:
            a_, b_ = np.sqrt(2 * c / L1), np.sqrt(2 * c / L2)
            t = np.linspace(0, 2 * np.pi, 200)
            pts = [ax.c2p(a_ * np.cos(s), b_ * np.sin(s)) for s in t
                   if -10 <= a_ * np.cos(s) <= 2 and -2 <= b_ * np.sin(s) <= 2]
            if len(pts) > 2:
                contornos.add(VMobject(stroke_color="#a9c6ea", stroke_width=2).set_points_smoothly(pts))
        minimo = Dot(ax.c2p(0, 0), radius=0.08, color=NAVY)
        inicio = Circle(radius=0.1, color=NAVY, stroke_width=3).move_to(ax.c2p(*P0))
        etq_v = T("steep across", font_size=24, color=GRIS_TXT).next_to(ax.c2p(-0.2, 2), LEFT, buff=0.1)
        etq_u = T("flat along the valley", font_size=24, color=GRIS_TXT).next_to(ax.c2p(-5.5, -2), UP, buff=0.08)

        # ---------- cost per step (log scale), below
        grupo_c, axc = ejes_log([0, N_PASOS, 10], -4, 2, 8.2, 1.9, r"\text{step}", r"L", paso_dec=2)
        grupo_c.move_to([0.35, -2.55, 0])

        ley = VGroup()
        for n, col, eta, beta in OPT:
            txt = rf"\eta={eta:g}" if beta == 0 else rf"\eta={eta:g},\ \beta={beta:g}"
            ley.add(VGroup(Line(ORIGIN, RIGHT * 0.5, color=col, stroke_width=7),
                           T(ETIQUETAS[n], font_size=26, color=col), M(txt, font_size=28, color=GRIS_TXT))
                    .arrange(RIGHT, buff=0.15))
        ley.arrange(RIGHT, buff=0.6).move_to([0, -0.5, 0])

        k_t = ValueTracker(0)
        contador = always_redraw(lambda: VGroup(M("t=", font_size=34),
                                                Integer(int(round(k_t.get_value())), font_size=34, color=NAVY))
                                 .arrange(RIGHT, buff=0.08).move_to([4.6, -1.2, 0]))

        def ruta(n, col):
            def dib():
                k = int(round(k_t.get_value()))
                P = trays[n][:k + 1]
                g = VGroup()
                if k >= 1:
                    g.add(VMobject(stroke_color=col, stroke_width=4.5).set_points_as_corners([ax.c2p(*p) for p in P]))
                g.add(Dot(ax.c2p(*P[-1]), radius=0.08, color=col))
                return g
            return always_redraw(dib)

        def costo(n, col):
            def dib():
                k = int(round(k_t.get_value()))
                Ls = [np.log10(max(J_val(p), 1e-4)) for p in trays[n][:k + 1]]
                pts = [axc.c2p(i, v + 4) for i, v in enumerate(Ls)]
                g = VGroup(Dot(pts[-1], radius=0.06, color=col))
                if len(pts) > 1:
                    g.add(VMobject(stroke_color=col, stroke_width=4).set_points_as_corners(pts))
                return g
            return always_redraw(dib)

        self.play(Create(ax), FadeIn(lu), FadeIn(lv), LaggedStart(*[Create(c) for c in contornos], lag_ratio=0.1),
                  run_time=1.6)
        self.play(FadeIn(minimo), FadeIn(inicio), FadeIn(etq_u), FadeIn(etq_v))
        self.pausa(1.0)
        self.play(Create(grupo_c), FadeIn(ley), FadeIn(contador))
        self.add(VGroup(*[ruta(n, col) for n, col, *_ in OPT]), VGroup(*[costo(n, col) for n, col, *_ in OPT]))
        for k in range(1, 7):                       # the first steps one by one: SGD bounces, momentum averages
            self.play(k_t.animate.set_value(k), run_time=0.6, rate_func=smooth)
        self.pausa(1.0)
        self.play(k_t.animate.set_value(N_PASOS), run_time=5, rate_func=rate_functions.ease_in_out_sine)
        self.wait(2.0)
