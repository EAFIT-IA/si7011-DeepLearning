"""Generates sessions/01_learning/slides/S01_v3_slides.qmd (SI7011 v3, Session 01, plan rev. 4).

Run from sessions/01_learning/slides:  python ../../../tools/generadores/gen_s01_v3_slides.py S01_v3_slides.qmd
Edit the deck here, not in the .qmd, or regenerate and lose hand edits.

Every slide uses one of the layouts of course/quarto/si7011.scss (style_guide.md §2b):
full figure (fig, build), figure + side panel (figpanel), two panels (dos), code above a wide
figure (code_fig), code + panel (code_panel), equation-led (eq_cards), prediction, practice card,
exercise cards.
"""
import sys
from pathlib import Path

REPO = "EAFIT-IA/si7011-DeepLearning"
NB = "sessions/01_learning/notebooks"
out = []


def add(t):
    out.append(t.strip("\n") + "\n")


def notes(t):
    return f"\n::: notes\n{t.strip()}\n:::\n"


def cap_(c):
    return f"\n[{c}]{{.pie}}\n" if c else ""


def img(f, frag=None):
    a = "" if frag is None else (f"{{.fragment fragment-index={frag}}}" if frag else "{.fragment}")
    return f"![](../figures/{f}){a}"


# ---------------------------------------------------------------- layouts

def fig(f, cap=None, note=None):
    """Layout 1 · full figure."""
    alto = "" if cap else " .alto"
    return f"::: {{.lienzo{alto}}}\n{img(f)}\n:::\n" + cap_(cap) + (notes(note) if note else "")


def build(files, cap=None, note=None):
    """Layout 1 · full figure, revealed in steps on the same canvas."""
    alto = "" if cap else " .alto"
    t = f"::: {{.lienzo{alto} .r-stack}}\n"
    t += "\n\n".join(img(f, None if i == 0 else i) for i, f in enumerate(files)) + "\n:::\n"
    return t + cap_(cap) + (notes(note) if note else "")


def figpanel(figs, panel, cap=None, note=None, naranja=False):
    """Layout 2 · figure (or build) on the left, panel with the equation / numbers / points on the right."""
    if isinstance(figs, str):
        izq = f"::: {{.fig}}\n{img(figs)}\n:::"
    else:
        izq = "::: {.fig .r-stack}\n" + "\n\n".join(img(f, None if i == 0 else i) for i, f in enumerate(figs)) + "\n:::"
    clase = ".panel .naranja" if naranja else ".panel"
    return (f":::: {{.figpanel}}\n{izq}\n\n::: {{{clase}}}\n{panel.strip()}\n:::\n::::\n"
            + cap_(cap) + (notes(note) if note else ""))


def dos(izq, der, cap=None, note=None, fragmento=True):
    """Layout 3 · two panels: (label, figure) and (label, figure); the second as a fragment."""
    frag = " .fragment" if fragmento else ""
    return (f":::: {{.dos}}\n::: {{}}\n[{izq[0]}]{{.etiqueta}}\n{img(izq[1])}\n:::\n\n"
            f"::: {{{frag.strip()}}}\n[{der[0]}]{{.etiqueta}}\n{img(der[1])}\n:::\n::::\n"
            + cap_(cap) + (notes(note) if note else ""))


def code_fig(code, f, cap=None, note=None):
    """Layout 4 · code above a wide figure."""
    return (f":::: {{.codigoarriba}}\n::: {{}}\n```python\n{code.strip()}\n```\n:::\n\n::: {{}}\n{img(f)}\n:::\n::::\n"
            + cap_(cap) + (notes(note) if note else ""))


def code_side(code, f, cap=None, note=None):
    """Layout 4 · code on the left, a squarish figure on the right."""
    return (f":::: {{.codigofig}}\n::: {{}}\n```python\n{code.strip()}\n```\n:::\n\n::: {{}}\n{img(f)}\n:::\n::::\n"
            + cap_(cap) + (notes(note) if note else ""))


def code_panel(code, panel, cap=None, note=None):
    """Layout 4 · code on the left, the result or the key numbers in a panel on the right."""
    return (f":::: {{.codigo-panel}}\n::: {{}}\n```python\n{code.strip()}\n```\n:::\n\n::: {{.panel}}\n{panel.strip()}\n:::\n::::\n"
            + cap_(cap) + (notes(note) if note else ""))


def eq_cards(tex, cards, cap=None, note=None):
    """Equation-led slide: the equation large, then up to three definition cards."""
    t = f"::: {{.ecuacion-grande}}\n$$\n{tex}\n$$\n:::\n\n:::: {{.tres}}\n"
    for titulo, texto in cards:
        t += f"::: {{}}\n[{titulo}]{{.rotulo}}\n{texto}\n:::\n"
    return t + "::::\n" + cap_(cap) + (notes(note) if note else "")


def eqp(tex, rotulo=None):
    """An equation inside a panel."""
    r = f"[{rotulo}]{{.rotulo}}\n\n" if rotulo else ""
    return f"{r}::: {{.ecuacion}}\n$$\n{tex}\n$$\n:::\n"


def pending(fid, what, cap=None, note=None):
    t = f"::: {{.pendiente}}\n**Figure S01-{fid} · pending**\n\n{what}\n:::\n"
    return t + cap_(cap) + (notes(note) if note else "")


def video(mp4, poster, cap, note=None):
    t = ("::: {.animacion}\n```{=html}\n"
         f'<video controls preload="none" poster="../figures/{poster}">\n'
         f'  <source src="../figures/{mp4}" type="video/mp4">\n</video>\n'
         f'<img class="poster-pdf" src="../figures/{poster}" alt="final frame of the animation">\n'
         "```\n:::\n")
    return t + f"\n[{cap} [Animation]({'../figures/' + mp4}).]{{.pie}}\n" + (notes(note) if note else "")


def badges(path):
    blob = f"https://github.com/{REPO}/blob/main/{path}"
    return (f"[[Colab](https://colab.research.google.com/github/{REPO}/blob/main/{path}) "
            f"[Kaggle](https://kaggle.com/kernels/welcome?src={blob})]{{.abrir}}")


def practice(num, title_es, time, mirar, file, thumb):
    """Practice card: notebook, time, open buttons, a thumbnail, what to look at."""
    items = "\n".join(f"{i}. {m}" for i, m in enumerate(mirar, 1))
    return (f":::: {{.tarjeta}}\n::: {{}}\n[Notebook {num}]{{.rotulo style=\"color:#167d78;font-weight:700\"}}\n"
            f"[{title_es}]{{.nombre}}\n\n[{time} min]{{.tiempo-grande}}\n\n{badges(f'{NB}/{file}')}\n\n{img(thumb)}\n:::\n\n"
            f"::: {{.mirar}}\n**What to look at**\n\n{items}\n:::\n::::\n")


def prediction(question, options, cap, visual=None, setup=None):
    """Prediction: the setup drawn (or written in a panel) on the left, the options as tiles on the right."""
    izq = visual if visual else f"::: {{.panel .naranja}}\n{setup}\n:::"
    t = f":::: {{.prediccion-cuerpo}}\n::: {{}}\n{izq.strip()}\n:::\n\n::: {{}}\n[{question}]{{.pregunta}}\n\n::::: {{.opciones}}\n"
    for letter, txt in zip("ABC", options):
        t += f"::: {{}}\n[{letter}]{{.letra}} {txt}\n:::\n"
    return t + ":::::\n:::\n::::\n" + cap_(cap)


def exercises(items, note=None):
    """Exercise cards: one per exercise."""
    t = ":::: {.ejercicio-tarjetas}\n"
    for eid, title, folder, start, task in items:
        path = f"{NB}/ejercicios/{folder}"
        t += (f"::: {{}}\n[{eid}]{{.id}}\n[{title}]{{.tit}}\n{task}\n\n"
              f"[from notebook {start} · 5 min · [folder](https://github.com/{REPO}/tree/main/{path})]{{.desde}}\n:::\n")
    t += "::::\n\n[Each exercise changes one cell of a worked notebook. Solutions in `notebooks/soluciones/` after class.]{.pie}\n"
    return t + (notes(note) if note else "")


def divider(part, title, so_far, now, sid):
    return (f"## {title} {{.divisor}}\n\n[Part {part}]{{.parte}}\n\n"
            f"[So far: {so_far}<br>Now: {now}]{{.hasta}}\n" + notes(sid))


# ---------------------------------------------------------------- front matter
add('''---
# SI7011 v3 · Session 01 deck, generated from the plan course/plans/v3_S01_plan.md (rev. 4).
# Slide IDs (O-xx, P1-xx, P2-xx, P3-xx, C-xx) are in the speaker notes.
# Missing figures appear as dashed placeholders and are registered in ../figures/figures.md.
# Render: quarto render S01_v3_slides.qmd  ·  PDF: python tools/quarto_pdf.py sessions/01_learning/slides/S01_v3_slides.html
title: "Session 01 · Learning"
subtitle: "How does a neural network learn?"
footer: "SI7011 · Deep Learning · Session 01"
format:
  revealjs:
    theme: [default, ../../../course/quarto/si7011.scss]
    width: 1280
    height: 720
    margin: 0.04
    slide-number: c/t
    transition: none
    controls: false
    html-math-method: mathjax
    pdf-separate-fragments: true
    pdf-max-pages-per-slide: 8
    highlight-style: github
    code-line-numbers: false
    chalkboard:
      buttons: false
execute:
  echo: false
jupyter: python3
---
''')

# ---------------------------------------------------------------- opening
add('''## Course overview {#O-02}

:::: {.mapa}
::: {.hoy}
**S01 · Learning**
How does a neural network learn?
:::
::: {}
**S02 · Training well**
How do we train one that generalizes?
:::
::: {}
**S03 · Vision**
How does image structure shape the network?
:::
::: {}
**S04 · Without labels**
Can it learn features with no labels?
:::
::: {}
**S05 · Sequences**
How does a network remember the past?
:::
::: {}
**S06 · Foundation models**
What if we keep only attention, at scale?
:::
::::

[Session 01: from a single neuron to a network trained from examples, and its implementation in PyTorch.]{.pie}
''' + notes("O-02."))

add('''## Session outline

| | Part | Time | Practice |
|---|---|---|---|
| 1 | The neuron and the linear layer | 0:00 – 1:20 | notebooks 1.1, 1.2 · exercises 1.A–1.C |
| | *Break* | 1:20 – 1:30 | |
| 2 | Learning by gradient descent | 1:30 – 2:50 | notebooks 1.3, 1.4 · exercises 2.A–2.C |
| 3 | Nonlinear models | 2:50 – 4:00 | notebooks 1.5, 1.6 · exercises 3.A–3.C |

[Each part: about 40 minutes of lecture followed by about 40 minutes of notebooks.]{.pie}
''' + notes("O-03."))

# ---------------------------------------------------------------- part 1
add(divider(1, "The neuron and the linear layer", "nothing yet.",
            "what one neuron computes, and what many neurons compute together.", "P1-01."))

add("## Learning from examples\n\n" + build(["s01_f32a_examples.svg", "s01_f32b_learning.svg"],
    "We do not write the rule: we give examples and let the model's numbers θ change until ŷ matches y.",
    note="P1-02. We do not write the rule; we give examples (x, y) and let the model's numbers θ change until its predictions ŷ agree with the targets y."))

add("## Supervised learning: terminology\n\n" + fig("s01_f33_terminology.svg",
    "Each example pairs features x with a target y; the model produces a prediction ŷ.",
    "P1-03. Vocabulary used for the rest of the course. S01 is classification throughout."))

add("## Data as tensors\n\n" + fig("s01_f34_tensors.svg",
    "A dataset of n examples with d features is a matrix X of shape (n, d).",
    "P1-04. Notebook 1.1 starts by printing X.shape and np.bincount(y), as in the v1 notebooks."))

add("## Historical note: from the perceptron to deep learning\n\n" + fig("s01_f35_timeline.svg",
    "The artificial neuron of today is the direct descendant of the perceptron.",
    "P1-05. One minute. The XOR point comes back in Part 3 (P3-02); the Transformer in S06."))

add("## The artificial neuron\n\n" + '''::: {.lienzo .r-stack}
![](../figures/s01_f22a_inputs.svg)

![](../figures/s01_f22b_weights.svg){.fragment fragment-index=1}

![](../figures/s01_f22c_bias.svg){.fragment fragment-index=2}

![](../figures/s01_f22d_activation.svg){.fragment fragment-index=3}
:::

::: {.fragment fragment-index=4 .pie}
$z = w_1x_1 + w_2x_2 + w_3x_3 + b \\;=\\; \\mathbf{w}\\cdot\\mathbf{x} + b$ — the score: a weighted sum of the inputs plus the bias.
:::
''' + notes("P1-06, equation 1. Inputs (data, blue) → one weight per input (the model's numbers, teal) → sum → bias → the score z → activation φ (chosen in Part 2). The equation appears after the picture."))

add("## Worked example: the score of a neuron\n\n" + figpanel("s01_f22e_numbers.svg", '''
[the numbers]{.rotulo}
x = (2, 1, −1)<br>
w = (0.5, −1, 2)<br>
b = 0.5

[Compute z before the next step.]{style="color:#d9631e;font-weight:700"}

::: {.fragment}
2·0.5 + 1·(−1) + (−1)·2 + 0.5

**z = −1.5**
:::
''', note="P1-07. Ask the class to compute z before revealing it. Notebook 1.1 starts with exactly these numbers."))

add("## The dot product\n\n" + fig("s01_f36_dot_product.svg",
    "The dot product w·x measures how much x points in the direction of w.",
    "P1-08. Prepares the geometric reading of the boundary: w points to the positive side."))

add("## Weights and bias\n\n" + dos(("change w: the line turns", "s01_f23b_weights_turn.svg"),
    ("change b: the line moves", "s01_f23c_bias_shifts.svg"),
    "The weights rotate the decision boundary z = 0; the bias translates it.",
    "P1-09. Start from w = (1, 1), b = 0 (dashed). Left: change only w — the line turns; w always points to the positive side. Right: change only b — the line moves without turning."))

add("## The decision boundary\n\n" + fig("s01_f37_decision_boundary.svg",
    "The points where z = 0 form a line in 2-D, a plane in 3-D and a hyperplane in d dimensions.",
    "P1-10. A single neuron can only separate classes with a flat boundary — the limitation Part 3 removes."))

PUNTOS_PQR = '''```{python}
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parents[2]))
import matplotlib.pyplot as plt
from tools.paleta import usar_estilo, C
usar_estilo()
fig, ax = plt.subplots(figsize=(6, 5.2))
for nombre, (x1, x2) in {"P": (2, 1), "Q": (0, 0), "R": (1, 0.5)}.items():
    ax.plot(x1, x2, "o", ms=16, color=C["tinta"])
    ax.annotate(f"{nombre} = ({x1:g}, {x2:g})", (x1, x2), xytext=(14, 10),
                textcoords="offset points", fontsize=19)
ax.set(xlim=(-1, 3.5), ylim=(-1, 2.5), xlabel="$x_1$", ylabel="$x_2$")
ax.axhline(0, color=C["gris_claro"], lw=1)
ax.axvline(0, color=C["gris_claro"], lw=1)
plt.show()
```'''

add("## Classification by a single neuron {.prediccion}\n\n" + prediction(
    "w = (1, 1), b = −1. Which points have z > 0?",
    ["P only", "P and R", "P, Q and R"],
    "Write down your answer. You will check it in notebook 1.1.", visual=PUNTOS_PQR) + notes(
    "P1-11, prediction 1. z_P = 2, z_Q = −1, z_R = 0.5 → P and R. Do not reveal."))

add("## Guided practice 1.1 · The artificial neuron {.practica}\n\n" + practice(
    "1.1", "La neurona artificial", 12,
    ["Build `Neurona` cell by cell: `__init__` → `forward` → `predecir`.",
     "Check z = −1.5 for the numbers of P1-07.",
     "Check your answer to the prediction: P, Q, R.",
     "*Tu turno:* move w and b until every toy point is on the right side."],
    "sesion_01_1_neurona.ipynb", "s01_f22e_numbers.svg") + notes("P1-12."))

add("## From one neuron to a layer\n\n" + build(["s01_f30a_layer.svg", "s01_f30b_row1.svg", "s01_f30c_row2.svg", "s01_f30d_row3.svg"],
    "Each neuron has its own weights; row i of W holds the weights of neuron i.",
    "P1-13. Light the neurons one at a time. w_ij = weight from input j to neuron i."))

add("## Matrix form of a layer\n\n" + figpanel("s01_f30e_all_panel.svg",
    "[one neuron]{.rotulo}\n\n$z = \\mathbf{w}\\cdot\\mathbf{x} + b$\n\n[a layer: equation 2]{.rotulo}\n\n" + eqp(r"\mathbf{z} = W\mathbf{x} + \mathbf{b}")
    + "\nthe vector **w** becomes the matrix **W**: one row per neuron; one bias and one score per neuron.",
    note="P1-14, equation 2. The vector w of one neuron becomes the matrix W of the layer by stacking the neurons' weights as rows; b becomes one bias per neuron, z one score per neuron."))

add("## Dimensions of a layer\n\n" + fig("s01_f38_layer_dimensions.svg",
    "W has one row per neuron (m) and one column per input (d).",
    "P1-15. The shapes students will print in notebook 1.2."))

add("## Processing a batch\n\n" + fig("s01_f39_batch.svg",
    "$Z = X\\,W^{\\top} + \\mathbf{b}$ — one row per example, one column per neuron.",
    "P1-16, equation 3. PyTorch puts the batch first, hence X Wᵀ."))

add("## The linear layer in PyTorch\n\n" + code_fig('''
capa = nn.Linear(3, 4)   # 3 inputs, 4 neurons

X = torch.randn(5, 3)    # a batch: 5 examples, 3 features
Z = capa(X)              # Z = X Wᵀ + b

Z.shape                  # torch.Size([5, 4])   one row per example
''', "s01_f39s_batch_strip.svg", "`nn.Linear` stores W and b and computes X Wᵀ + b for a whole batch at once.", "P1-17."))

add("## Parameters of a linear layer {.prediccion}\n\n" + prediction(
    "How many numbers does it learn?", ["7", "12", "16"],
    "Write down your answer. You will check it in notebook 1.2.",
    setup="`nn.Linear(3, 4)`\n\na layer with **3 inputs** and **4 neurons**") + notes(
    "P1-18, prediction 2. Typical answers: 7 (3 + 4), 12 (only the weights). Do not reveal: notebook 1.2 prints weight.shape (4, 3) and the 16."))

add("## Guided practice 1.2 · The linear layer {.practica}\n\n" + practice(
    "1.2", "La capa lineal", 12,
    ["Stack three neurons: row i of W is neuron i.",
     "Check `W @ x + b` against the three scores, one by one.",
     "A batch: print `X.shape`, `W.T.shape`, `Z.shape`.",
     "Check your answer to the prediction: the parameters of `nn.Linear(3, 4)`."],
    "sesion_01_2_capa.ipynb", "s01_f30e_all.svg") + notes("P1-19."))

add("## Exercises 1.A–1.C\n\n" + exercises([
    ("1.A", "Random weights", "1A_pesos_aleatorios", "1.1",
     "Initialize w and b at random for five seeds and compare the boundaries and accuracies. Why do we need learning?"),
    ("1.B", "A layer by hand", "1B_capa_a_mano", "1.2",
     "Write `capa(X, W, b)` for a batch with two loops and check it against `nn.Linear`."),
    ("1.C", "Counting parameters", "1C_contar_parametros", "1.2",
     "Parameters of `nn.Linear(784, 10)` and of 784 → 128 → 10: by formula, then with `numel()`."),
], "P1-21. 1.A motivates Part 2: random weights rarely separate the data — we need a way to learn them."))

# ---------------------------------------------------------------- part 2
add(divider(2, "Learning by gradient descent", "a layer computes z = W x + b for any W and b.",
            "how to find good ones — a cost, its slope, and the loop that repeats.", "P2-01."))

add("## The sigmoid function\n\n" + figpanel(["s01_f26a_identity.svg", "s01_f26b_step.svg", "s01_f26c_sigmoid.svg"], '''
[from a score to a probability]{.rotulo}

identity → step → sigmoid: the sigmoid is a smooth step.

::: {.fragment fragment-index=2}
''' + eqp(r"\sigma(z) = \frac{1}{1 + e^{-z}}", "equation 4") + '''
- σ(0) = 0.5
- always between 0 and 1
- large z → 1, very negative z → 0
:::
''', note="P2-02, equation 4. The v1 sequence: identity, step, then the sigmoid; the equation with the last step."))

add("## Logistic regression\n\n" + fig("s01_f40_logistic_regression.svg",
    "Logistic regression is one neuron with a sigmoid: ŷ > 0.5 exactly when z > 0.",
    "P2-03. Same boundary as Part 1; what changes is that the output is now a probability."))

add("## Accuracy as a training criterion\n\n" + fig("s01_f41_accuracy_staircase.svg",
    "Accuracy changes in jumps: its slope is zero almost everywhere, so it gives no direction to move the weights.",
    "P2-04. Motivates a smooth loss."))

add("## Binary cross-entropy\n\n" + figpanel("s01_f05b_bce.svg",
    eqp(r"\begin{aligned}\text{loss} = -\big[\,&y\log\hat y \\ +\,&(1-y)\log(1-\hat y)\,\big]\end{aligned}", "equation 5") + '''
- y = 1: loss = −log ŷ
- y = 0: loss = −log(1 − ŷ)
- a confident wrong ŷ costs without bound
''', note="P2-05, equation 5. Read the curves first: for y = 1 the loss grows without bound as ŷ → 0, and symmetrically for y = 0."))

add("## Confident errors\n\n" + video("E2_PuntajeProbabilidad_v3.mp4", "s01_e2_v3_poster.png",
    "A confident wrong prediction costs far more than an uncertain one.",
    "P2-06. Three acts: a sure hit, a sure miss, then the true label flips without moving the point."))

add("## The cost function\n\n" + eq_cards(r"L(\theta) = \frac{1}{n}\sum_{i=1}^{n}\text{loss}(\hat y_i, y_i)", [
    ("θ", "all the weights and biases of the model"),
    ("loss", "the error on one example (binary cross-entropy)"),
    ("L", "the average over the n examples — the cost"),
], "The cost is a single number for every choice of the parameters; training means making it small.",
    "P2-07, equation 6. In PyTorch, the loss returned for a batch is already this average."))

add("## The cost as a function of the parameters\n\n" + fig("s01_f27_loss_landscape.svg",
    "Each choice of the parameters gives one value of the cost; training looks for the lowest point.",
    "P2-08."))

add("## The derivative as local slope\n\n" + build(["s01_f20a_point.svg", "s01_f20b_slope.svg", "s01_f20c_step.svg"],
    "The sign of the slope indicates the direction in which the cost decreases.",
    "P2-09. Build in three steps: at w = 1 the cost is 4; the slope is −4, so the cost decreases if w grows; a small step to the right gives w = 1.4 and a cost of 2.56."))

add("## Gradient descent\n\n" + figpanel("s01_f20c_step_panel.svg",
    eqp(r"w \;\leftarrow\; w - \eta \,\frac{\partial L}{\partial w}", "equation 7") + '''
the slope gives the direction; η, the **learning rate**, gives the size of the step.

[η = 0.1, from w = 1:]{.rotulo}

[w = 1.4, L = 2.56]{.fragment}<br>
[w = 1.72, L = 1.64]{.fragment}<br>
[… → w ≈ 3]{.fragment}
''', note="P2-10, equation 7. L(w) = (w − 3)², ∂L/∂w = 2(w − 3). Same numbers as the previous build and as notebook 1.3."))

add("## Effect of the learning rate {.prediccion}\n\n" + prediction(
    "Six steps from w = 1. Which η reaches the minimum?",
    ["η = 0.05", "η = 0.4", "η = 1.1"], "Write down your answer. You will check it in notebook 1.3.",
    visual=img("s01_f20a_point_panel.svg")) + notes(
    "P2-11, prediction 3. Same cost L(w) = (w − 3)². Do not reveal; E4 closes the loop after the practice."))

add("## The computational graph\n\n" + fig("s01_f42_forward.svg",
    "The forward pass computes and records every intermediate value.",
    "P2-12."))

add("## Automatic differentiation\n\n" + code_fig('''
w = torch.tensor(1.0, requires_grad=True)
z = w * 2 - 2                              # x = 2, b = −2
L = -torch.nn.functional.logsigmoid(z)     # binary loss for y = 1
L.backward()
w.grad                                     # tensor(-1.)
''', "s01_f42s_backward_strip.svg",
    "`backward()` traverses the recorded graph in reverse and stores ∂L/∂w in `w.grad`.",
    "P2-13. Here the classifier gives w.grad = −1. For the quadratic in P2-09, the corresponding slope was −4."))

add("## Guided practice 1.3 · Automatic differentiation {.practica}\n\n" + practice(
    "1.3", "Autograd y descenso de gradiente", 12,
    ["`w.grad` for L(w) = (w − 3)²: check −4.",
     "Check your answer to the prediction: η = 0.05, 0.4 and 1.1.",
     "Train the sigmoid neuron by hand: forward, cost, backward, step.",
     "*Tu turno:* how many steps until 100 % accuracy?"],
    "sesion_01_3_autograd.ipynb", "s01_f20c_step.svg") + notes("P2-14."))

add("## Learning-rate regimes\n\n" + video("E4_TasaAprendizaje_v3.mp4", "s01_e4_v3_poster.png",
    "η = 0.05 converges slowly, η = 0.4 quickly, η = 1.1 diverges.",
    "P2-15, answers P2-11. These thresholds belong to this function; they are not a recipe for networks."))

add("## The gradient of a layer\n\n" + build(['s01_f31_row0.svg', 's01_f31_row1.svg', 's01_f31_row2.svg', 's01_f31_row3.svg'],
    "The gradient has one slope per parameter, arranged with the same shape as W.",
    "P2-16. Row i of the gradient tells neuron i how to change its weights."))

add("## Gradient descent in two parameters\n\n" + video("E3_DescensoGradiente_v3.mp4", "s01_e3_v3_poster.png",
    "Each step follows the gradient at the current point across the level curves of the cost.",
    "P2-17. The one-weight part is the F20 build; this animation is the two-weight case: the gradient is perpendicular to the level curves."))

add('''## Mini-batch gradient descent

```{python}
#| fig-align: center
import json, sys
from pathlib import Path
raiz = Path.cwd().parents[2]
sys.path.insert(0, str(raiz))
import matplotlib.pyplot as plt
from tools.paleta import usar_estilo, ROLES
usar_estilo()

r = json.loads(Path("../figures/resultados_1_4.json").read_text())   # written by notebook 1.4
fig, ax = plt.subplots(figsize=(11, 4.4))
for clave, etiqueta, rol in [("costo_lote_completo", "full batch", "referencia"),
                             ("costo_mini_lote_32", "mini-batches of 32", "cambio")]:
    h = r[clave]
    ax.plot(range(len(h)), h, **ROLES[rol])
    ax.annotate(etiqueta, (len(h) - 1, h[-1]), xytext=(8, 0),
                textcoords="offset points", va="center", color=ROLES[rol]["color"], fontsize=17)
ax.set_xlabel("epoch")
ax.set_ylabel("training cost (BCE)")
ax.set_xlim(0, r["epocas"])
ax.set_xticks(range(0, r["epocas"] + 1, 3))
plt.show()
```

[One update per **batch**; one **epoch** = one pass over the data. With batches of 32: sixteen updates per epoch instead of one.]{.pie}
''' + notes("P2-18. Drawn from resultados_1_4.json (notebook 1.4): logistic regression on the half moons, η = 0.5, 15 epochs, training cost on the whole training set after each epoch. Full batch: 1 update per epoch; batches of 32: 16."))

add("## Effect of the batch size {.prediccion}\n\n" + prediction(
    "Batch of 8 or batch of 128: which reaches the lower cost?",
    ["batch of 8", "batch of 128", "about the same"], "Write down your answer. You will check it in notebook 1.4.",
    setup="the same model<br>the same η<br>ten epochs over 512 examples") + notes(
    "P2-19, prediction 4. Batch 8 makes 16× more updates per epoch (lower cost, noisier curve)."))

add("## The training loop in PyTorch\n\n" + code_fig('''
for epoca in range(num_epocas):
    for x, y in cargador:                     # one mini-batch at a time
        logits = modelo(x)                    # 1. forward: z = W x + b
        perdida = F.binary_cross_entropy_with_logits(logits, y)   # 2. cost
        optimizador.zero_grad()
        perdida.backward()                    # 3. one slope per parameter
        optimizador.step()                    # 4. w ← w − η ∂L/∂w
''', "s01_f28_training_loop.svg",
    "Forward, cost, backward, update: the same four steps in every model of the course.",
    "P2-20. Notebook 1.4 wraps it as entrenar_epoca(...), reused by every later notebook."))

add("## Training and validation data\n\n" + fig("s01_f43_data_split.svg",
    "A model is judged on examples it did not train on.",
    "P2-21. Overfitting and curves are S02; here only the split and the validation accuracy."))

add("## Guided practice 1.4 · Logistic regression in PyTorch {.practica}\n\n" + practice(
    "1.4", "Regresión logística en PyTorch", 12,
    ["`DataLoader`: 16 batches of 32 per epoch.",
     "`entrenar_epoca`: the four steps of the loop.",
     "Full batch vs mini-batches of 32: which cost drops faster?",
     "*Tu turno:* batch 8 vs 128 — check your answer to the prediction."],
    "sesion_01_4_regresion_logistica.ipynb", "s01_f28_training_loop.svg") + notes("P2-22."))

add('''## Results on the half moons

```{python}
#| fig-align: center
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parents[2]))
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from tools.paleta import usar_estilo, C
usar_estilo()

r = json.loads(Path("../figures/resultados_1_4.json").read_text())   # written by notebook 1.4
X, y = make_moons(n_samples=640, noise=0.2, random_state=1)            # the data and split of 1.4
_, X_val, _, y_val = train_test_split(X, y, test_size=0.2, random_state=1, stratify=y)
w, b = np.array(r["w"]), r["b"]
acierto = ((X_val @ w + b > 0) == y_val).mean()
assert abs(acierto - r["exactitud_val"]) < 1e-9, (acierto, r["exactitud_val"])

fig, ax = plt.subplots(figsize=(11, 4.6))
g1, g2 = np.meshgrid(np.linspace(-1.7, 2.7, 300), np.linspace(-1.3, 1.8, 300))
ax.contourf(g1, g2, w[0] * g1 + w[1] * g2 + b, levels=[-1e9, 0, 1e9], colors=[C["azul"], C["naranja"]], alpha=0.12)
ax.plot(*X_val[y_val == 0].T, "D", ms=7, color=C["azul"], label="class 0")
ax.plot(*X_val[y_val == 1].T, "^", ms=8, color=C["naranja"], label="class 1")
x1 = np.array([-1.7, 2.7])
ax.plot(x1, -(w[0] * x1 + b) / w[1], color=C["teal"], lw=3.4)
ax.set(xlim=(-1.7, 2.7), ylim=(-1.3, 1.8), xlabel="$x_1$", ylabel="$x_2$")
ax.legend(loc="upper right")
ax.text(-1.6, 1.62, f"validation accuracy: {acierto:.0%}", fontsize=18, va="top", color=C["teal"])
plt.show()
```

[A single neuron draws a straight boundary: 81 % on validation. The half moons need a curved one.]{.pie}
''' + notes("P2-23. Drawn from resultados_1_4.json (w, b and the validation accuracy of notebook 1.4); the chunk checks that the line reproduces the saved accuracy. Bridge to Part 3."))

add("## Exercises 2.A–2.C\n\n" + exercises([
    ("2.A", "The learning rate", "2A_tasa_aprendizaje", "1.3",
     "Find the largest η that still converges on L(w) = (w − 3)²; plot w step by step for three values."),
    ("2.B", "Standardization", "2B_estandarizacion", "1.4",
     "Train without and with standardized features and compare the cost curves."),
    ("2.C", "Banknote authentication", "2C_billetes", "1.4",
     "Replace the half moons by the banknote data (4 features) and report validation accuracy."),
], "P2-24. 2.B and 2.C are adapted from Raschka & Lightning AI, Deep Learning Fundamentals."))

# ---------------------------------------------------------------- part 3
add(divider(3, "Nonlinear models", "one neuron learns a straight boundary with gradient descent.",
            "curved boundaries, and a trained model ready to use.", "P3-01."))

add("## The XOR problem\n\n" + fig("s01_f44_xor.svg",
    "No straight line separates the XOR classes (Minsky & Papert, 1969).",
    "P3-02. The same limit seen on the half moons in P2-23."))

add("## Composition of linear layers\n\n" + video("E5_Activacion_v3.mp4", "s01_e5_v3_poster.png",
    "A linear layer after a linear layer is still linear: stacking alone adds no new boundaries.",
    "P3-03. Three hidden units without activation: their weighted sum is again a line, f(x) = −1.5 x + 3.25."))

add("## Activation functions\n\n" + fig("s01_f29_activations.svg",
    "An activation φ applied after each linear layer bends the output; ReLU keeps positive values and zeroes negative ones.",
    "P3-04. Only the shapes; choosing an activation is S02."))

add("## The ReLU unit as a building block\n\n" + fig("s01_f12_relu_components.svg",
    "Two shifted and scaled ReLUs add up to a function with two bends.",
    "P3-05."))

add("## Approximation with ReLU units\n\n" + video("E7_AproximacionReLU_v3.mp4", "s01_e7_v3_poster.png",
    "Enough ReLU units can approximate any continuous curve on an interval.",
    "P3-06. Named, not taught: universal approximation → Further reading."))

add("## The hidden layer\n\n" + figpanel("s01_f30phi_hidden.svg",
    eqp(r"\mathbf{h} = \varphi(W\mathbf{x} + \mathbf{b})", "equation 8") + '''
the linear layer of Part 1, then the same activation φ on each of its outputs.

**h** is a new representation of **x**: the input of the next layer.
''', note="P3-07, equation 8. Each affine output passes through the same scalar activation."))

add("## The multilayer perceptron\n\n" + fig("s01_f45_mlp_shapes.svg",
    "A multilayer perceptron stacks layers with an activation between them.",
    "P3-08."))

add("## The multilayer perceptron in PyTorch\n\n" + code_panel('''
modelo = nn.Sequential(
    nn.Linear(2, 8),     # hidden layer
    nn.ReLU(),           # φ
    nn.Linear(8, 1),     # output
)

sum(p.numel() for p in modelo.parameters())
''', '''
[hidden layer]{.rotulo}
W₁ (8 × 2) + b₁ (8) = 24

[output layer]{.rotulo}
W₂ (1 × 8) + b₂ (1) = 9

::: {.fragment .cifra}
33
:::
''', "The training loop of Part 2 does not change: only the model does.", "P3-09."))

MEDIAS_LUNAS = '''```{python}
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parents[2]))
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from tools.paleta import usar_estilo, C
usar_estilo()
X, y = make_moons(n_samples=640, noise=0.2, random_state=1)
fig, ax = plt.subplots(figsize=(6, 4.6))
ax.plot(*X[y == 0].T, "D", ms=5, color=C["azul"], label="class 0")
ax.plot(*X[y == 1].T, "^", ms=6, color=C["naranja"], label="class 1")
ax.set(xlabel="$x_1$", ylabel="$x_2$")
ax.legend(loc="upper right")
plt.show()
```'''

add("## Width of the hidden layer {.prediccion}\n\n" + prediction(
    "How many hidden units does an MLP need to separate the half moons well?",
    ["1", "2", "8"], "Write down your answer. You will check it in notebook 1.5.", visual=MEDIAS_LUNAS) + notes(
    "P3-10, prediction 5."))

add("## Hidden representations\n\n" + video("E6_TransformacionEspacio_v3.mp4", "s01_e6_v3_poster.png",
    "The hidden layer bends the input space until a straight line separates the classes.",
    "P3-11. Trained 2–2–1 MLP: affine map, ReLU fold, linear boundary in the hidden space, V-shaped boundary back in x."))

add("## The computational graph of an MLP\n\n" + fig("s01_f47_mlp_graph.svg",
    "The graph of P2-12, now for the MLP of notebook 1.5: the forward pass computes and stores every tensor.",
    "P3-13a. Same drawing as F42, scaled to the network: parameters enter their Linear the way w and b did. Backward (next slide) reads this graph from right to left."))

add("## Backpropagation\n\n" + video("E10_GrafoForwardBackward_v3.mp4", "s01_e10_v3_poster.png",
    "Values flow forward; the error signal flows backward and `backward()` fills a gradient for every W.",
    "P3-13. Backward arrows carry ∂L/∂(value); each block multiplies by one factor; the boxes are what backward() fills. The chain rule step by step is in Further reading."))

add("## Layers as building blocks\n\n" + fig("s01_f48_layer_blocks.svg",
    "Each layer: input → output going forward; gradient of its output → gradients of its input and parameters going back. You write forward, autograd does backward.",
    "P3-13b. The Lego view: any block that knows its forward and backward can be stacked. This is why nn.Module only asks for forward. Same factors as E10 (× Wᵀ, × 1 where z > 0)."))

add("## Guided practice 1.5 · MLP on XOR and the half moons {.practica}\n\n" + practice(
    "1.5", "MLP: XOR y media luna", 12,
    ["Build `MLP` and count its 33 parameters.",
     "XOR: logistic regression vs an MLP with 4 hidden units.",
     "Check your answer to the prediction: 1, 2 or 8 hidden units on the half moons.",
     "Compare the boundaries with the straight line of 1.4."],
    "sesion_01_5_mlp.ipynb", "s01_f45_mlp_shapes.svg") + notes("P3-14."))

add("## Effect of hidden-layer width\n\n" + fig("s01_r04_widths.svg",
    "With 1 or 2 hidden units the boundary stays almost straight; with 8 it bends to follow the moons: 98 % on validation.",
    "P3-15, answers P3-10 (C: 8). Real run of notebook 1.5: make_s01_r04_widths.py re-trains with its code and seeds and checks the accuracies against resultados_1_5.json (81 / 84 / 83 / 98 %)."))

add("## From training to prediction\n\n" + fig("s01_f46_pipeline.svg",
    "A trained model is a file of parameters that can be loaded elsewhere to make predictions.",
    "P3-16."))

add("## Saving and loading a model\n\n" + code_panel('''
torch.save(modelo.state_dict(), "mlp.pt")
torch.save({"media": media, "desv": desv},
           "preparacion.pt")

nuevo = MLP(num_entradas=2, num_ocultas=8)
nuevo.load_state_dict(torch.load("mlp.pt"))
nuevo.eval()

x = (np.array([0.5, -0.2]) - media) / desv  # prepare
x = torch.tensor(x, dtype=torch.float32)
with torch.no_grad():
    p = torch.sigmoid(nuevo(x))       # P(class 1)
''', '''
[1 · save]{.rotulo}
the parameters (W, b) and the preparation (mean, std of training)

[2 · define again]{.rotulo}
the same architecture, in code

[3 · prepare, load, predict]{.rotulo}
a raw input goes through the same preparation; same outputs as the trained model
''', "Two files: the parameters and the data preparation. The architecture is defined again in code before loading.",
    "P3-17. As notebook 1.6: mlp.pt holds the state_dict, preparacion.pt the training mean and std; predecir() applies the preparation to raw inputs. Forgetting it is the classic deployment bug (exercise 3.C asks about it)."))

add("## Guided practice 1.6 · From training to prediction {.practica}\n\n" + practice(
    "1.6", "Del entrenamiento a la predicción", 12,
    ["Train the 8-unit MLP of 1.5.",
     "Save the `state_dict` and the data preparation.",
     "Load them into a new model: check that the outputs are identical.",
     "*Tu turno:* predict five points typed by hand."],
    "sesion_01_6_prediccion.ipynb", "s01_f46_pipeline.svg") + notes("P3-18."))

add("## Exercises 3.A–3.C\n\n" + exercises([
    ("3.A", "Changing the layers", "3A_cambiar_capas", "1.5",
     "Two hidden layers instead of one; compare the boundary and the accuracy."),
    ("3.B", "Another activation", "3B_otra_activacion", "1.5",
     "tanh and sigmoid instead of ReLU; compare the boundaries."),
    ("3.C", "Tabular data", "3C_datos_tabulares", "1.6",
     "The breast cancer data (30 features): train, save, reload and predict five held-out rows."),
], "P3-19. 3.A is adapted from Raschka & Lightning AI, Deep Learning Fundamentals."))

# ---------------------------------------------------------------- closing
add("## Summary: the learning loop\n\n" + fig("s01_f01_learning_loop_v3.svg",
    "Layer → cost → gradient → update, repeated over mini-batches and epochs.",
    "C-01. The four steps of every training iteration, in the v3 notation; adapted from the v2 learning-loop figure."))

add('''## Exit question

::: {.salida}
Why can a single neuron not separate the half moons, and what changes with a hidden layer?
:::

[Answer in one or two sentences.]{.pie}
''' + notes("C-02."))

add('''## Further reading

:::: {.lecturas}
::: {}
**Backpropagation step by step**<br>
3Blue1Brown, [What is backpropagation really doing?](https://3blue1brown.com/lessons/backpropagation) and [Backpropagation calculus](https://3blue1brown.com/lessons/backpropagation-calculus)
:::
::: {}
**Forward and backward propagation, computational graphs**<br>
[Dive into Deep Learning, §5.3](https://d2l.ai/chapter_multilayer-perceptrons/backprop.html)
:::
::: {}
**Neural networks, visually; universal approximation**<br>
3Blue1Brown, [Neural networks series](https://3blue1brown.com/neural-networks)
:::
::: {}
**The source of several notebooks of this session**<br>
S. Raschka & Lightning AI, [Deep Learning Fundamentals](https://lightning.ai/courses/deep-learning-fundamentals/)
:::
::::

[*Para leer más*: optional, not evaluated.]{.pie}
''' + notes("C-03."))

Path(sys.argv[1]).write_text("\n".join(out))
print("ok", sys.argv[1], sum(1 for o in out if o.startswith("## ")), "slides (+ title)")
