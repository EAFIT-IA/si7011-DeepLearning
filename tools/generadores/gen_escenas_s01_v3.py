"""Builds sessions/01_learning/figures/escenas_s01_v3.py from the v2 scenes of escenas_s01.py.

v3 changes (plan rev. 4, §3): no title baked into the video (the slide has one), and only the
v3 notation (ŷ, loss, L as the cost, h for hidden units; no J, no L_i). E2, E4 and E5 are
copied with text replacements; E3 is rewritten as its two-weight ending only.
"""
import re
from pathlib import Path

D = Path(__file__).resolve().parents[2] / "sessions/01_learning/figures"
src = (D / "escenas_s01.py").read_text()


def clase(nombre):
    i = src.index(f"class {nombre}(EscenaBase):")
    j = src.index("\n# ======", i)
    return src[i:j].rstrip() + "\n"


def reemplazar(t, pares):
    for a, b in pares:
        assert a in t, (a[:60])
        t = t.replace(a, b)
    return t


# ---------------------------------------------------------------- E2
e2 = reemplazar(clase("E2_PuntajeProbabilidad"), [
    ("class E2_PuntajeProbabilidad(EscenaBase):", "class E2_PuntajeProbabilidad_v3(EscenaBase):"),
    ("ax.move_to(LEFT * 3.55 + DOWN * 0.3)", "ax.move_to(LEFT * 3.55 + UP * 0.1)"),
    ('titulo = "From score z to probability to loss"', 'titulo = ""'),
    ('gp, np_ = lectura("p", pr()', 'gp, np_ = lectura(r"\\hat y", pr()'),
    ('gl, nl = lectura(r"L", perdida()', 'gl, nl = lectura(r"\\text{loss}", perdida()'),
    ('"z", "p", decimales=1, fs=16)', '"z", r"\\hat y", decimales=1, fs=16)'),
    ('r"p=\\sigma(z)=\\frac{1}{1+e^{-z}}"', 'r"\\hat y=\\sigma(z)=\\frac{1}{1+e^{-z}}"'),
    ('"p", r"L", decimales=1, fs=16)', 'r"\\hat y", r"\\text{loss}", decimales=1, fs=16)'),
    ('r"y=1:\\ -\\log p"', 'r"y=1:\\ -\\log \\hat y"'),
    ('r"y=0:\\ -\\log(1-p)"', 'r"y=0:\\ -\\log(1-\\hat y)"'),
    ("The threshold p ≥ 0.5 is the same as z ≥ 0.", "The threshold ŷ ≥ 0.5 is the same as z ≥ 0."),
    ("its loss is −log p (natural log).", "its loss is −log ŷ (natural log)."),
    ('resaltar={"−log p": NARANJA}', 'resaltar={"−log ŷ": NARANJA}'),
    ("Confident and correct: p near 1 and loss near 0.", "Confident and correct: ŷ near 1 and loss near 0."),
    ("As p → 0, −log p grows without bound.", "As ŷ → 0, −log ŷ grows without bound."),
    ("same position and same p,", "same position and same ŷ,"),
    ("p for y = 1, 1 − p for y = 0.", "ŷ for y = 1, 1 − ŷ for y = 0."),
])

# ---------------------------------------------------------------- E4
e4 = reemplazar(clase("E4_TasaAprendizaje"), [
    ("class E4_TasaAprendizaje(EscenaBase):", "class E4_TasaAprendizaje_v3(EscenaBase):"),
    ('titulo = "Learning rate"', 'titulo = ""'),
    ("regla.next_to(self.encabezado, DOWN, buff=0.2).set_x(0)", "regla.to_edge(UP, buff=0.35).set_x(0)"),
    ('"t", r"L_t", fs=15)', '"t", r"L", fs=15)'),
])

# ---------------------------------------------------------------- E5 (first part only)
e5 = clase("E5_Activacion")
e5 = e5[:e5.index("        # ---------------------------------------------------------- 2 · con ReLU")]
e5 = e5.rstrip() + "\n        self.wait(1.0)\n"
e5 = reemplazar(e5, [
    ("class E5_Activacion(EscenaBase):", "class E5_Activacion_v3(EscenaBase):"),
    ('titulo = "Why we need an activation"', 'titulo = ""'),
    ('"x", "a_j", fs=16)', '"x", "h_j", fs=16)'),
    ('r"\\text{Hidden layer (no activation): } a_j = w_{1j}\\,x + b_{1j}"',
     'r"\\text{Hidden layer, no activation: } h_j = w_{1j}\\,x + b_{1j}"'),
    ('r"\\text{Output: } f(x)=\\textstyle\\sum_j w_{2j}\\,a_j + b_2"',
     'r"\\text{Output: } f(x)=\\textstyle\\sum_j w_{2j}\\,h_j + b_2"'),
    ('f"a_{j + 1}"', 'f"h_{j + 1}"'),
    ('r"f(x)=(w_2^\\top w_1)\\,x+(w_2^\\top b_1+b_2)=-1.5\\,x+3.25"', 'r"f(x)=-1.5\\,x+3.25"'),
    ("Another line: a composition of affine maps is still affine.",
     "Another line: a linear layer after a linear layer is still linear."),
])

# ---------------------------------------------------------------- E3 (two-weight ending, rewritten)
e3 = '''class E3_DescensoGradiente_v3(EscenaBase):
    """Gradient descent in two parameters on the level curves of the cost L(w, b).
    v3: only the two-weight ending of E3; the one-weight part is the F20 build."""
    titulo = ""

    def construct(self):
        x, y = datos_regresion()
        w_opt, b_opt, L_opt, H = optimo_mse(x, y)
        esc = 1.2  # same scale on both axes: the gradient is really perpendicular to the level curves
        axC = ejes([-0.4, 2.6, 0.5], [0.0, 4.2, 0.5], 3.0 * esc, 4.2 * esc, "w", "b", decimales=1, fs=16)
        axC.move_to(LEFT * 3.0 + DOWN * 0.35)
        niveles = [0.25, 0.5, 1.0, 1.75, 2.75, 4.0]
        tonos = color_gradient([GRIS_CLARO, ROJO], len(niveles))[::-1]
        contornos = VGroup(*[curva(axC, elipse_nivel(nv, w_opt, b_opt, L_opt, H), color=c, stroke_width=2.5)
                             for nv, c in zip(niveles, tonos)])
        sub = Text("Level curves of the cost L(w, b)", font_size=20, color=GRIS)
        sub.next_to(axC, UP, buff=0.1)
        self.play(Create(axC), FadeIn(axC.etiquetas), FadeIn(sub))
        self.play(LaggedStart(*[Create(c) for c in contornos], lag_ratio=0.12))

        th = np.array([0.6, 1.0])
        g = grad_mse(*th, x, y)
        u = g / np.linalg.norm(g)
        p0 = axC.c2p(*th)
        largo = 1.1
        f_grad = Arrow(p0, p0 + largo * np.array([u[0], u[1], 0]), buff=0, color=ROJO, stroke_width=5)
        f_desc = Arrow(p0, p0 - largo * np.array([u[0], u[1], 0]), buff=0, color=TEAL, stroke_width=5)
        l_grad = Text("gradient", font_size=20, color=ROJO).next_to(f_grad.get_end(), DOWN, buff=0.08)
        l_desc = Text("− gradient", font_size=20, color=TEAL).next_to(f_desc.get_end(), UP, buff=0.08)
        m0 = punto(p0, NARANJA, 0.1, anillo=True)
        texto = VGroup(
            MathTex(r"\\text{gradient}=\\begin{bmatrix}\\partial L/\\partial w\\\\ \\partial L/\\partial b\\end{bmatrix}",
                    font_size=32),
            MathTex(rf"\\text{{at }}({th[0]:.1f},\\,{th[1]:.1f}):\\ \\begin{{bmatrix}}{g[0]:.2f}\\\\ {g[1]:.2f}\\end{{bmatrix}}",
                    font_size=30),
            Text("Arrows have fixed length: they show direction only.", font_size=18, color=GRIS),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to(RIGHT * 3.4 + UP * 1.1)
        self.play(FadeIn(m0), Write(texto[0]))
        self.leyenda("Question: at this point, in which direction does the cost grow fastest?")
        self.pausa()
        self.play(GrowArrow(f_grad), FadeIn(l_grad), Write(texto[1]), FadeIn(texto[2]))
        self.play(GrowArrow(f_desc), FadeIn(l_desc))
        self.leyenda("The gradient points to the fastest local increase, perpendicular to the level curve. Its negative: descent.")
        self.pausa()

        self.play(FadeOut(f_grad), FadeOut(l_grad), FadeOut(f_desc), FadeOut(l_desc))
        regla = MathTex(r"\\theta \\leftarrow \\theta-\\eta\\,\\text{gradient},\\quad \\eta=0.1", font_size=30)
        regla.next_to(texto, DOWN, buff=0.45, aligned_edge=LEFT)
        gL, nL = lectura(r"L", mse(*th, x, y), fs=30, color=ROJO)
        gT, nT = lectura(r"\\text{step}", 0, decimales=0, fs=30)
        lect = VGroup(gT, gL).arrange(RIGHT, buff=0.6).next_to(regla, DOWN, buff=0.35, aligned_edge=LEFT)
        self.play(Write(regla), FadeIn(lect))
        actual = th.copy()
        for t in range(1, 16):
            nuevo = actual - 0.1 * grad_mse(*actual, x, y)
            seg = Line(axC.c2p(*actual), axC.c2p(*nuevo), color=NARANJA, stroke_width=3)
            d = punto(axC.c2p(*nuevo), NARANJA, 0.05)
            rt = 0.7 if t <= 4 else 0.3
            self.play(Create(seg), FadeIn(d), nT.animate.set_value(t),
                      nL.animate.set_value(mse(*nuevo, x, y)), run_time=rt)
            actual = nuevo
        self.leyenda("Each step uses the gradient at the current point. The path bends toward the minimum.")
        self.pausa()
        self.wait(0.5)
'''

cabecera = '''"""Escenas de la sesión 1 en la versión v3 del curso (SI7011).

Generado por tools/generadores/gen_escenas_s01_v3.py a partir de escenas_s01.py (v2), que no se modifica.
Cambios v3 (course/plans/v3_S01_plan.md, §3):
- sin título dentro del video: la diapositiva ya tiene el suyo;
- notación v3: ŷ para la predicción, "loss" para la pérdida de un ejemplo, L para el costo,
  h para las unidades ocultas; sin J ni L_i;
- E3 conserva solo el final con dos parámetros; E5 solo la primera parte.

Render (video lineal), desde esta carpeta:
    S01_VIDEO=1 manim -qh escenas_s01_v3.py E2_PuntajeProbabilidad_v3
"""
from escenas_s01 import *  # noqa: F401,F403  (helpers, paleta y EscenaBase de v2)
from escenas_s01 import curva, punto, poligonal  # noqa: F401
from comun import datos_regresion, optimo_mse, elipse_nivel, grad_mse, mse, lectura  # noqa: F401


'''
out = cabecera + e2 + "\n\n" + e3 + "\n\n" + e4 + "\n\n" + e5
(D / "escenas_s01_v3.py").write_text(out)
print("ok escenas_s01_v3.py", out.count("\nclass "), "classes")
