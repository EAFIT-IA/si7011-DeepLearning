"""Escenas de la sesión 1 en la versión v3 del curso (SI7011).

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


class E2_PuntajeProbabilidad_v3(EscenaBase):
    codigo = "S01-V05·V06"
    titulo = ""

    def construct(self):
        c0, c1 = datos_clasificacion()
        s = ValueTracker(0.0)          # posición del punto sobre su trayectoria
        et = ValueTracker(1.0)         # etiqueta verdadera del punto (1 o 0)
        A, B = np.array([2.1, 2.0]), np.array([-2.4, -2.3])

        def pos():
            return A + s.get_value() * (B - A)

        def z():
            p = pos()
            return p[0] + p[1]  # w1 = w2 = 1, b = 0

        def pr():
            return float(sigmoide(z()))

        def perdida():
            p = pr()
            return float(-np.log(p)) if et.get_value() > 0.5 else float(-np.log(1 - p))

        # ---- plano de entrada
        ax = ejes([-3, 3, 1], [-3, 3, 1], 5.3, 5.3, "x_1", "x_2", fs=18)
        ax.move_to(LEFT * 3.55 + UP * 0.1)
        reg1 = Polygon(ax.c2p(3, -3), ax.c2p(3, 3), ax.c2p(-3, 3), stroke_width=0).set_fill(NARANJA, 0.09)
        reg0 = Polygon(ax.c2p(-3, -3), ax.c2p(3, -3), ax.c2p(-3, 3), stroke_width=0).set_fill(AZUL_CLASE, 0.09)
        frontera = DashedLine(ax.c2p(-3, 3), ax.c2p(3, -3), color=TINTA, stroke_width=3)
        lbl_f = MathTex("z=0", font_size=28).next_to(ax.c2p(-2.4, 2.4), RIGHT, buff=0.15)
        lbl_pos = MathTex("z>0", font_size=26, color=NARANJA).move_to(ax.c2p(2.2, -1.2))
        lbl_neg = MathTex("z<0", font_size=26, color=AZUL_CLASE).move_to(ax.c2p(-2.2, 1.2))
        pts0 = VGroup(*[punto(ax.c2p(*p), AZUL_CLASE, 0.075) for p in c0])
        pts1 = VGroup(*[punto(ax.c2p(*p), NARANJA, 0.075) for p in c1])
        formula = MathTex(r"z = w_1x_1 + w_2x_2 + b", r"\quad (w_1=w_2=1,\ b=0)", font_size=28)
        formula[1].set_color(GRIS).scale(0.85)
        formula.next_to(ax, UP, buff=0.12)
        clases = VGroup(
            VGroup(punto(ORIGIN, NARANJA), Text("class 1", font_size=18)).arrange(RIGHT, buff=0.1),
            VGroup(punto(ORIGIN, AZUL_CLASE), Text("class 0", font_size=18)).arrange(RIGHT, buff=0.1),
        ).arrange(RIGHT, buff=0.3).next_to(ax, DOWN, buff=0.08).shift(RIGHT * 1.6)

        def color_et():
            return NARANJA if et.get_value() > 0.5 else AZUL_CLASE

        movil = always_redraw(lambda: VGroup(
            Circle(radius=0.17, color=TINTA, stroke_width=2.5).move_to(ax.c2p(*pos())),
            punto(ax.c2p(*pos()), color_et(), 0.11),
        ))
        movil_lbl = always_redraw(lambda: MathTex(
            f"y={int(round(et.get_value()))}", font_size=26, color=color_et()
        ).next_to(movil, UR, buff=0.02))

        # ---- lecturas
        gz, nz = lectura("z", z(), fs=30)
        gp, np_ = lectura(r"\hat y", pr(), decimales=3, fs=30)
        gl, nl = lectura(r"\text{loss}", perdida(), decimales=3, fs=30, color=ROJO)
        nz.add_updater(lambda m: m.set_value(z()))
        np_.add_updater(lambda m: m.set_value(pr()))
        nl.add_updater(lambda m: m.set_value(perdida()))
        lect = VGroup(gz, gp, gl).arrange(RIGHT, buff=0.55).move_to(RIGHT * 3.4 + UP * 2.75)

        # ---- panel sigmoid
        axS = ejes([-6, 6, 2], [0, 1, 0.5], 5.0, 1.75, "z", r"\hat y", decimales=1, fs=16)
        axS.move_to(RIGHT * 3.4 + UP * 1.0)
        curvaS = axS.plot(sigmoide, x_range=[-6, 6], color=TEAL, stroke_width=4)
        umbral = DashedLine(axS.c2p(-6, 0.5), axS.c2p(6, 0.5), color=GRIS, stroke_width=1.5, dash_length=0.06)
        formS = MathTex(r"\hat y=\sigma(z)=\frac{1}{1+e^{-z}}", font_size=24).move_to(axS.c2p(-3.6, 0.8))
        marcaS = always_redraw(lambda: VGroup(
            DashedLine(axS.c2p(z(), 0), axS.c2p(z(), pr()), color=NARANJA, stroke_width=2, dash_length=0.05),
            DashedLine(axS.c2p(z(), pr()), axS.c2p(0, pr()), color=NARANJA, stroke_width=2, dash_length=0.05),
            punto(axS.c2p(z(), pr()), NARANJA, 0.09, anillo=True)))
        refs = VGroup()
        for zz, txt in [(-2, "0.12"), (0, "0.5"), (2, "0.88")]:
            d = punto(axS.c2p(zz, sigmoide(zz)), GRIS, 0.06)
            t = MathTex(txt, font_size=20, color=GRIS).next_to(d, UL if zz < 1 else DR, buff=0.05)
            refs.add(VGroup(d, t))

        # ---- panel BCE
        axB = ejes([0, 1, 0.5], [0, 5, 1], 5.0, 1.75, r"\hat y", r"\text{loss}", decimales=1, fs=16)
        axB.move_to(RIGHT * 3.4 + DOWN * 1.85)
        pmin = np.exp(-5)
        c_y1 = axB.plot(lambda p: -np.log(p), x_range=[pmin, 1 - 1e-4], color=NARANJA, stroke_width=4)
        c_y0 = axB.plot(lambda p: -np.log(1 - p), x_range=[1e-4, 1 - pmin], color=AZUL_CLASE, stroke_width=4)
        lbl_y1 = MathTex(r"y=1:\ -\log \hat y", font_size=22, color=NARANJA)
        lbl_y1.next_to(axB.c2p(0.035, 3.6), RIGHT, buff=0.12)
        lbl_y0 = MathTex(r"y=0:\ -\log(1-\hat y)", font_size=22, color=AZUL_CLASE)
        lbl_y0.next_to(axB.c2p(0.965, 3.6), LEFT, buff=0.12)

        def realce(m):
            activo_y1 = et.get_value() > 0.5
            c_y1.set_stroke(opacity=1.0 if activo_y1 else 0.25)
            lbl_y1.set_opacity(1.0 if activo_y1 else 0.35)
            c_y0.set_stroke(opacity=0.25 if activo_y1 else 1.0)
            lbl_y0.set_opacity(0.35 if activo_y1 else 1.0)
        realzador = Mobject()
        realzador.add_updater(realce)
        marcaB = always_redraw(lambda: punto(axB.c2p(pr(), perdida()), ROJO, 0.09, anillo=True))
        refsB = VGroup(
            VGroup(punto(axB.c2p(0.9, -np.log(0.9)), GRIS, 0.06),
                   MathTex(r"0.9\to 0.105", font_size=19, color=GRIS).next_to(axB.c2p(0.9, -np.log(0.9)), UP, buff=0.12)),
            VGroup(punto(axB.c2p(0.1, -np.log(0.1)), GRIS, 0.06),
                   MathTex(r"0.1\to 2.303", font_size=19, color=GRIS).next_to(axB.c2p(0.1, -np.log(0.1)), RIGHT, buff=0.12)),
        )

        # ---------------------------------------------------------- 1 · puntaje
        self.play(Create(ax), FadeIn(ax.etiquetas), Write(formula))
        self.play(FadeIn(reg1), FadeIn(reg0), LaggedStart(*[GrowFromCenter(p) for p in [*pts0, *pts1]], lag_ratio=0.03),
                  FadeIn(clases))
        self.play(Create(frontera), Write(lbl_f), FadeIn(lbl_pos), FadeIn(lbl_neg))
        self.leyenda("The score z can take any real value. The line z = 0 separates two decisions.")
        self.play(FadeIn(movil), FadeIn(movil_lbl), FadeIn(gz))
        self.pausa()
        self.play(s.animate.set_value(0.72), run_time=3.5)
        self.play(s.animate.set_value(0.25), run_time=2.5)
        self.leyenda("Question: z changes sign when it crosses the boundary. Is z a probability?")
        self.pausa()

        # ---------------------------------------------------------- 2 · sigmoid
        self.play(Create(axS), FadeIn(axS.etiquetas), Create(umbral), Write(formS))
        self.play(Create(curvaS), FadeIn(gp))
        self.play(FadeIn(refs), FadeIn(marcaS))
        self.leyenda("No: the sigmoid σ(z) maps z into (0, 1). The threshold ŷ ≥ 0.5 is the same as z ≥ 0.")
        self.pausa()
        self.play(s.animate.set_value(0.7), run_time=3)
        self.play(s.animate.set_value(0.35), run_time=2)
        self.play(FadeOut(refs))
        self.pausa()

        # ---------------------------------------------------------- 3 · BCE
        self.add(realzador)
        self.play(Create(axB), FadeIn(axB.etiquetas))
        self.play(Create(c_y1), Create(c_y0), FadeIn(lbl_y1), FadeIn(lbl_y0), FadeIn(gl))
        self.play(FadeIn(marcaB), FadeIn(refsB))
        self.leyenda("The point has y = 1: its loss is −log ŷ (natural log).",
                     resaltar={"−log ŷ": NARANJA})
        self.pausa()
        self.play(s.animate.set_value(0.08), run_time=2)
        self.leyenda("Confident and correct: ŷ near 1 and loss near 0.")
        self.pausa()
        self.leyenda("Question: what happens to the loss if the point moves deep into the wrong region?")
        self.pausa()
        self.play(s.animate.set_value(1.0), run_time=5, rate_func=linear)
        self.leyenda("Confident and wrong ⇒ large loss. As ŷ → 0, −log ŷ grows without bound.")
        self.pausa()

        # ---------------------------------------------------------- 4 · cambiar la etiqueta
        self.leyenda("Question: same position and same ŷ, but now the true label is y = 0. What loss do you expect?")
        self.pausa()
        self.play(et.animate.set_value(0.0), run_time=1.5)
        self.leyenda("BCE scores the probability given to the true class: ŷ for y = 1, 1 − ŷ for y = 0.")
        self.pausa()
        self.wait(0.5)


class E3_DescensoGradiente_v3(EscenaBase):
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
            MathTex(r"\text{gradient}=\begin{bmatrix}\partial L/\partial w\\ \partial L/\partial b\end{bmatrix}",
                    font_size=32),
            MathTex(rf"\text{{at }}({th[0]:.1f},\,{th[1]:.1f}):\ \begin{{bmatrix}}{g[0]:.2f}\\ {g[1]:.2f}\end{{bmatrix}}",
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
        regla = MathTex(r"\theta \leftarrow \theta-\eta\,\text{gradient},\quad \eta=0.1", font_size=30)
        regla.next_to(texto, DOWN, buff=0.45, aligned_edge=LEFT)
        gL, nL = lectura(r"L", mse(*th, x, y), fs=30, color=ROJO)
        gT, nT = lectura(r"\text{step}", 0, decimales=0, fs=30)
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


class E4_TasaAprendizaje_v3(EscenaBase):
    codigo = "S01-V09"
    titulo = ""

    def construct(self):
        L = lambda w: (w - 3) ** 2  # noqa: E731
        etas = [0.05, 0.4, 1.1]
        comentarios = ["slow", "fast", "oscillates and diverges"]
        xs = [-4.6, 0.0, 4.6]
        T = 6

        regla = MathTex(r"w_{t+1}-3=(1-2\eta)\,(w_t-3),\qquad w_0=1", font_size=32)
        regla.to_edge(UP, buff=0.35).set_x(0)
        self.play(Write(regla))

        columnas = []
        for eta, cx in zip(etas, xs):
            axP = ejes([-3, 9, 3], [0, 36, 12], 3.9, 2.0, "w", r"L", fs=15)
            axP.move_to(np.array([cx, 0.75, 0]))
            axT = ejes([0, T, 1], [0, 36, 12], 3.9, 1.35, "t", r"L", fs=15)
            axT.move_to(np.array([cx, -1.95, 0]))
            cab = MathTex(rf"\eta={eta:g}", rf"\quad 1-2\eta={1 - 2 * eta:g}", font_size=28)
            cab[1].set_color(GRIS)
            cab.next_to(axP, UP, buff=0.15)
            curvaP = axP.plot(L, x_range=[-3, 9], color=ROJO, stroke_width=3)
            columnas.append(dict(eta=eta, axP=axP, axT=axT, cab=cab, curva=curvaP, w=1.0, hist=[(0, 4.0)]))
        self.play(*[AnimationGroup(Create(c["axP"]), Create(c["axT"]), FadeIn(c["cab"])) for c in columnas])
        self.play(*[Create(c["curva"]) for c in columnas])
        for c in columnas:
            c["dot"] = punto(c["axP"].c2p(1, 4), NARANJA, 0.08, anillo=True)
            c["dotT"] = punto(c["axT"].c2p(0, 4), NARANJA, 0.06)
        self.play(*[FadeIn(c["dot"]) for c in columnas], *[FadeIn(c["dotT"]) for c in columnas])
        gT, nT = lectura("t", 0, decimales=0, fs=30)
        gT.next_to(regla, RIGHT, buff=0.8)
        self.add(gT)
        self.leyenda("Question: same function, same w₀. What will each learning rate η do over 6 steps?")
        self.pausa()

        for t in range(1, T + 1):
            anims = [nT.animate.set_value(t)]
            for c in columnas:
                w0 = c["w"]
                w1 = 3 + (1 - 2 * c["eta"]) * (w0 - 3)
                ax = c["axP"]
                salto = Arrow(ax.c2p(w0, L(w0)), ax.c2p(w1, L(w1)), buff=0.06, color=NARANJA,
                              stroke_width=2.5, max_tip_length_to_length_ratio=0.12, max_stroke_width_to_length_ratio=10)
                nuevo = punto(ax.c2p(w1, L(w1)), NARANJA, 0.08, anillo=True)
                viejo = punto(ax.c2p(w0, L(w0)), GRIS, 0.045)
                c["hist"].append((t, L(w1)))
                seg = Line(c["axT"].c2p(*c["hist"][-2]), c["axT"].c2p(*c["hist"][-1]), color=NARANJA, stroke_width=2.5)
                dT = punto(c["axT"].c2p(t, L(w1)), NARANJA, 0.05)
                anims += [GrowArrow(salto), Transform(c["dot"], nuevo), FadeIn(viejo), Create(seg), FadeIn(dT)]
                c["w"] = w1
            self.play(*anims, run_time=1.0 if t < 3 else 0.7)
        notas = VGroup(*[
            Text(txt, font_size=22, color=TEAL if i < 2 else ROJO, weight="BOLD").next_to(c["axT"], DOWN, buff=0.12)
            for i, (txt, c) in enumerate(zip(comentarios, columnas))])
        self.play(FadeIn(notas))
        self.leyenda("Here it converges if 0 < η < 1. These values belong to this function and scale; they are not a recipe for networks.")
        self.pausa()
        self.wait(0.5)


class E5_Activacion_v3(EscenaBase):
    codigo = "S01-V12"
    titulo = ""

    def construct(self):
        w1 = np.array([1.0, -1.0, 1.0])
        b1 = np.array([1.0, 0.5, -1.5])
        w2 = np.array([1.0, 1.0, -1.5])
        b2 = -0.5
        colores = [TEAL, NARANJA, AZUL_CLASE]
        XR = (-3, 3)
        quiebres = list(-b1 / w1)          # −1, 0.5, 1.5
        relu = lambda v: np.maximum(v, 0)  # noqa: E731

        axI = ejes([-3, 3, 1], [-5, 5, 1], 5.4, 3.4, "x", "h_j", fs=16)
        axI.move_to(LEFT * 3.5 + DOWN * 0.55)
        axO = ejes([-3, 3, 1], [-3, 8, 1], 5.4, 3.4, "x", "f(x)", fs=16)
        axO.move_to(RIGHT * 3.4 + DOWN * 0.55)

        tI = MathTex(r"\text{Hidden layer, no activation: } h_j = w_{1j}\,x + b_{1j}", font_size=28).next_to(axI, UP, buff=0.55)
        tO = MathTex(r"\text{Output: } f(x)=\textstyle\sum_j w_{2j}\,h_j + b_2", font_size=28).next_to(axO, UP, buff=0.55)
        pI = MathTex(r"w_1=(1,\,-1,\,1),\ \ b_1=(1,\,0.5,\,-1.5)", font_size=22, color=GRIS).next_to(tI, DOWN, buff=0.1)
        pO = MathTex(r"w_2=(1,\,1,\,-1.5),\ \ b_2=-0.5", font_size=22, color=GRIS).next_to(tO, DOWN, buff=0.1)

        def afin(j):
            return lambda t: w1[j] * t + b1[j]

        def lineas_ocultas(activ=False):
            g = VGroup()
            for j in range(3):
                f = (lambda t, j=j: relu(w1[j] * t + b1[j])) if activ else afin(j)
                g.add(poligonal(axI, f, quiebres if activ else [], XR, color=colores[j], stroke_width=4))
            return g

        def aportes(ax, activ=False):
            g = VGroup()
            for j in range(3):
                f = (lambda t, j=j: w2[j] * relu(w1[j] * t + b1[j])) if activ else \
                    (lambda t, j=j: w2[j] * (w1[j] * t + b1[j]))
                c = poligonal(ax, f, quiebres if activ else [], XR, color=colores[j], stroke_width=2.5)
                g.add(DashedVMobject(c, num_dashes=40, dashed_ratio=0.55))
            return g

        def salida(ax, activ=False):
            if activ:
                f = lambda t: float(np.dot(w2, relu(w1 * t + b1)) + b2)  # noqa: E731
            else:
                f = lambda t: float(np.dot(w2, w1 * t + b1) + b2)  # noqa: E731
            return poligonal(ax, f, quiebres if activ else [], XR, color=ROJO, stroke_width=5)

        # ---------------------------------------------------------- 1 · composición afín
        self.play(Create(axI), Create(axO), Write(tI), Write(tO), FadeIn(pI), FadeIn(pO))
        ocultas = lineas_ocultas()
        self.play(LaggedStart(*[Create(l) for l in ocultas], lag_ratio=0.3))
        et_ocultas = VGroup(*[MathTex(f"h_{j + 1}", font_size=24, color=colores[j]) for j in range(3)])
        for j, e in enumerate(et_ocultas):
            e.next_to(ocultas[j].get_end(), RIGHT, buff=0.08)
        self.play(FadeIn(et_ocultas))
        self.leyenda("Question: if we add these three lines with weights w₂ⱼ, what shape is f(x)?")
        self.pausa()
        ap = aportes(axO)
        self.play(*[TransformFromCopy(ocultas[j], ap[j]) for j in range(3)], run_time=1.5)
        sal = salida(axO)
        self.play(ReplacementTransform(ap.copy(), sal), ap.animate.set_opacity(0.35), run_time=1.5)
        alg = MathTex(r"f(x)=-1.5\,x+3.25", font_size=28, color=ROJO)
        alg.to_edge(DOWN, buff=1.05)
        self.play(Write(alg))
        self.leyenda("Another line: a linear layer after a linear layer is still linear.")
        self.pausa()
        self.wait(1.0)
