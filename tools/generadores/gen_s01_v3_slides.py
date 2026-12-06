"""Generates sessions/01_learning/slides/S01_v3_slides.qmd (SI7011 v3, Session 01, plan rev. 4).

Run from sessions/01_learning/slides:  python ../../../tools/generadores/gen_s01_v3_slides.py S01_v3_slides.qmd
Edit the deck here, not in the .qmd, or regenerate and lose hand edits."""
import sys
from pathlib import Path

REPO = "EAFIT-IA/si7011-DeepLearning"
NB = "sessions/01_learning/notebooks"
LIGHTNING = "https://lightning.ai/jdmartinev-org/vision-model/studios/si7011-sesion01/code"
out = []


def add(t):
    out.append(t.strip("\n") + "\n")


def notes(t):
    return f"\n::: notes\n{t.strip()}\n:::\n"


def badges(path):
    blob = f"https://github.com/{REPO}/blob/main/{path}"
    return (f"[Colab](https://colab.research.google.com/github/{REPO}/blob/main/{path}) · "
            f"[Kaggle](https://kaggle.com/kernels/welcome?src={blob}) · "
            f"[Lightning]({LIGHTNING})")


def fig(f, h=500, cap=None, note=None):
    t = f"![](../figures/{f}){{height=\"{h}\" fig-align=\"center\"}}\n"
    if cap:
        t += f"\n[{cap}]{{.pie}}\n"
    return t + (notes(note) if note else "")


def build(files, h=500, cap=None, note=None):
    t = "::: {.r-stack}\n"
    for i, f in enumerate(files):
        frag = "" if i == 0 else ".fragment "
        t += f"![](../figures/{f}){{{frag}height=\"{h}\"}}\n\n"
    t = t.rstrip() + "\n:::\n"
    if cap:
        t += f"\n[{cap}]{{.pie}}\n"
    return t + (notes(note) if note else "")


def pending(fid, what, cap=None, note=None):
    t = f"::: {{.pendiente}}\n**Figure S01-{fid} · pending**\n\n{what}\n:::\n"
    if cap:
        t += f"\n[{cap}]{{.pie}}\n"
    return t + (notes(note) if note else "")


def video(mp4, poster, cap, note=None):
    t = ("::: {.animacion}\n```{=html}\n"
         f'<video controls preload="none" poster="../figures/{poster}">\n'
         f'  <source src="../figures/{mp4}" type="video/mp4">\n</video>\n'
         f'<img class="poster-pdf" src="../figures/{poster}" alt="final frame of the animation">\n'
         "```\n\n"
         f"[{cap}](../figures/{mp4}){{.enlace}}\n:::\n")
    return t + (notes(note) if note else "")


def practice(num, title_es, time, objective, file):
    path = f"{NB}/{file}"
    return (f"::: {{.practica-caja}}\n**Notebook {num} · {title_es}** · [{time} min]{{.tiempo}}\n\n"
            f"{badges(path)}\n:::\n\n**Objective:** {objective}\n")


def prediction(question, options, cap):
    t = f"{question}\n\n::::: {{.opciones}}\n"
    for letter, txt in zip("ABC", options):
        t += f"::: {{}}\n[{letter}]{{.letra}} {txt}\n:::\n"
    return t + f":::::\n\n[{cap}]{{.pie}}\n"


def exercises(items, note=None):
    t = "::: {.ejercicios}\n"
    for eid, folder, start, task in items:
        path = f"{NB}/ejercicios/{folder}"
        t += f"- **{eid}** · from notebook {start} — {task} · [folder](https://github.com/{REPO}/tree/main/{path})\n"
    t += ":::\n\n[About 5 minutes each. Solutions in `notebooks/soluciones/` after class.]{.pie}\n"
    return t + (notes(note) if note else "")


def divider(part, title, so_far, now, sid):
    return (f"## {title} {{.divisor}}\n\n[Part {part}]{{.parte}}\n\n"
            f"[So far: {so_far}<br>Now: {now}]{{.hasta}}\n" + notes(sid))


def eq(tex):
    return f"::: {{.ecuacion}}\n$$\n{tex}\n$$\n:::\n"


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
    margin: 0.06
    slide-number: c/t
    transition: none
    controls: false
    html-math-method: mathjax
    pdf-separate-fragments: true
    pdf-max-pages-per-slide: 8
    highlight-style: github
    code-line-numbers: false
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

add("## Learning from examples\n\n" + build(["s01_f32a_examples.svg", "s01_f32b_learning.svg"], 500,
    note="P1-02. We do not write the rule; we give examples (x, y) and let the model's numbers θ change until its predictions ŷ agree with the targets y."))

add("## Supervised learning: terminology\n\n" + pending("F33",
    "Annotated table of examples: one row = an *example*; columns x₁…x_d = *features*; last column y = *target*; "
    "a model's output ŷ = *prediction*. One line below: classification (y is a class) vs regression (y is a number).",
    "Each example pairs features x with a target y; the model produces a prediction ŷ.",
    "P1-03. Vocabulary used for the rest of the course. S01 is classification throughout."))

add("## Data as tensors\n\n" + pending("F34",
    "Scalar → vector → matrix → batch, each with its shape. A dataset is X with shape (n, d) and y with shape (n,).",
    "A dataset of n examples with d features is a matrix X of shape (n, d).",
    "P1-04. Notebook 1.1 starts by printing X.shape and np.bincount(y), as in the v1 notebooks."))

add("## Historical note: from the perceptron to deep learning\n\n" + pending("F35",
    "Timeline: perceptron (Rosenblatt, 1958) · limits of single-layer networks, XOR (Minsky & Papert, 1969) · "
    "backpropagation (Rumelhart, Hinton & Williams, 1986) · AlexNet (2012) · the Transformer (2017).",
    "The artificial neuron of today is the direct descendant of the perceptron.",
    "P1-05. One minute. The XOR point comes back in Part 3 (P3-02); the Transformer in S06."))

add("## The artificial neuron\n\n" + '''::: {.r-stack}
![](../figures/s01_f22a_inputs.svg){height="450"}

![](../figures/s01_f22b_weights.svg){.fragment fragment-index=1 height="450"}

![](../figures/s01_f22c_bias.svg){.fragment fragment-index=2 height="450"}

![](../figures/s01_f22d_activation.svg){.fragment fragment-index=3 height="450"}
:::

::: {.fragment fragment-index=4 .ecuacion}
$$
z = w_1x_1 + w_2x_2 + w_3x_3 + b \\;=\\; \\mathbf{w}\\cdot\\mathbf{x} + b
$$
:::
''' + notes("P1-06, equation 1. Inputs (data, blue) → one weight per input (the model's numbers, teal) → sum → bias → the score z → activation φ (chosen in Part 2). The equation appears after the picture."))

add("## Worked example: the score of a neuron\n\n" + fig("s01_f22e_numbers.svg", 480,
    "With x = (2, 1, −1), w = (0.5, −1, 2) and b = 0.5, the score is z = −1.5.",
    "P1-07. Ask the class to compute z before revealing the last line. Notebook 1.1 starts with exactly these numbers."))

add("## The dot product\n\n" + pending("F36",
    "Three panels with the same w: x aligned with w (w·x large and positive), x orthogonal (w·x = 0), x opposed (w·x negative).",
    "The dot product w·x measures how much x points in the direction of w.",
    "P1-08. Prepares the geometric reading of the boundary: w points to the positive side."))

add("## Weights and bias\n\n" + build(["s01_f23a_line.svg", "s01_f23b_weights_turn.svg", "s01_f23c_bias_shifts.svg"], 500,
    "The weights rotate the decision boundary z = 0; the bias translates it.",
    "P1-09. (1) w = (1, 1), b = 0. (2) Change only w: the line turns; w always points to the positive side. (3) Change only b: the line moves without turning."))

add("## The decision boundary\n\n" + pending("F37",
    "Left: the toy data with a hand-chosen line z = 0 and the two sides. Right: with three inputs, z = 0 is a plane.",
    "The points where z = 0 form a line in 2-D, a plane in 3-D and a hyperplane in d dimensions.",
    "P1-10. A single neuron can only separate classes with a flat boundary — the limitation Part 3 removes."))

add("## Classification by a single neuron {.prediccion}\n\n" + prediction(
    "A neuron with w = (1, 1) and b = −1. Which points does it classify as positive (z > 0)?<br>"
    "P = (2, 1) · Q = (0, 0) · R = (1, 0.5)",
    ["P only", "P and R", "P, Q and R"],
    "Write down your answer. You will check it in notebook 1.1.") + notes(
    "P1-11, prediction 1. z_P = 2, z_Q = −1, z_R = 0.5 → P and R. Do not reveal."))

add("## Guided practice 1.1 · The artificial neuron {.practica}\n\n" + practice(
    "1.1", "La neurona artificial", 12,
    "build a `Neurona` class step by step, compute z for the example of P1-07, and draw its decision boundary on the toy data.",
    "sesion_01_1_neurona.ipynb") + notes("P1-12."))

add("## From one neuron to a layer\n\n" + build(["s01_f30a_layer.svg", "s01_f30b_row1.svg", "s01_f30c_row2.svg", "s01_f30d_row3.svg"], 500,
    "Each neuron has its own weights; row i of W holds the weights of neuron i.",
    "P1-13. Light the neurons one at a time. w_ij = weight from input j to neuron i."))

add("## Matrix form of a layer\n\n" + '''![](../figures/s01_f30e_all.svg){height="400" fig-align="center"}

''' + eq(r"\underbrace{z = \mathbf{w}\cdot\mathbf{x} + b}_{\text{one neuron}}\qquad\longrightarrow\qquad\underbrace{\mathbf{z} = W\mathbf{x} + \mathbf{b}}_{\text{a layer}}")
    + notes("P1-14, equation 2. The vector w of one neuron becomes the matrix W of the layer by stacking the neurons' weights as rows; b becomes one bias per neuron, z one score per neuron."))

add("## Dimensions of a layer\n\n" + pending("F38",
    "Blocks drawn to scale: W (m × d) · x (d) + b (m) = z (m), with m = 4 neurons and d = 3 inputs.",
    "W has one row per neuron (m) and one column per input (d).",
    "P1-15. The shapes students will print in notebook 1.2."))

add("## Processing a batch\n\n" + pending("F39",
    "X (n × d) times Wᵀ (d × m) plus b gives Z (n × m): one row per example, one column per neuron. Row k of X highlighted with row k of Z.",
    note="P1-16, equation 3. PyTorch puts the batch first, hence X Wᵀ.") + "\n" + eq(r"Z = X\,W^{\top} + \mathbf{b}"))

add('''## The linear layer in PyTorch

```python
capa = nn.Linear(3, 4)       # 3 inputs, 4 neurons

X = torch.randn(5, 3)        # a batch: 5 examples, 3 features
Z = capa(X)                  # Z = X Wᵀ + b

Z.shape                      # torch.Size([5, 4])   one row per example
```

[`nn.Linear` stores W and b and computes X Wᵀ + b for a whole batch at once.]{.pie}
''' + notes("P1-17."))

add("## Parameters of a linear layer {.prediccion}\n\n" + prediction(
    "How many numbers does `nn.Linear(3, 4)` learn — a layer with **3 inputs** and **4 neurons**?",
    ["7", "12", "16"], "Write down your answer. You will check it in notebook 1.2.") + notes(
    "P1-18, prediction 2. Typical answers: 7 (3 + 4), 12 (only the weights). Do not reveal."))

add("## Guided practice 1.2 · The linear layer {.practica}\n\n" + practice(
    "1.2", "La capa lineal", 12,
    "stack three neurons as the rows of W, check `W @ x + b` neuron by neuron, process a batch, and count the parameters of `nn.Linear(3, 4)`.",
    "sesion_01_2_capa.ipynb") + notes("P1-19."))

add('''## Parameter count of `nn.Linear`

```python
capa = nn.Linear(3, 4)          # 3 inputs, 4 neurons

capa.weight.shape               # torch.Size([4, 3])   one row per neuron
capa.bias.shape                 # torch.Size([4])      one bias per neuron

sum(p.numel() for p in capa.parameters())   # 16 = 4 × 3 + 4
```

[W has one row per neuron: shape (4, 3). Training adjusts these 16 parameters (Part 2).]{.pie}
''' + notes("P1-20, answers P1-18."))

add("## Exercises 1.A–1.C\n\n" + exercises([
    ("1.A · Random weights", "1A_pesos_aleatorios", "1.1",
     "initialize w and b at random (five seeds) and compare the boundaries and accuracies"),
    ("1.B · A layer by hand", "1B_capa_a_mano", "1.2",
     "write `capa(X, W, b)` for a batch and check it against `nn.Linear`"),
    ("1.C · Counting parameters", "1C_contar_parametros", "1.2",
     "parameters of `nn.Linear(784, 10)` and of a stack 784 → 128 → 10, by formula and with `numel()`"),
], "P1-21. 1.A motivates Part 2: random weights rarely separate the data — we need a way to learn them."))

# ---------------------------------------------------------------- part 2
add(divider(2, "Learning by gradient descent", "a layer computes z = W x + b for any W and b.",
            "how to find good ones — a cost, its slope, and the loop that repeats.", "P2-01."))

add("## The sigmoid function\n\n" + pending("F26",
    "Build on the same axes: identity f(z) = z → step (1 if z > 0) → sigmoid; mark σ(0) = 0.5 and the range (0, 1).",
    note="P2-02, equation 4. The v1 sequence: three activations side by side, then the sigmoid alone.") + "\n" +
    eq(r"\sigma(z) = \frac{1}{1 + e^{-z}}"))

add("## Logistic regression\n\n" + pending("F40",
    "The F22 neuron with σ as its activation: ŷ = σ(w·x + b) is the probability of class 1; threshold ŷ > 0.5.",
    "Logistic regression is one neuron with a sigmoid: ŷ > 0.5 exactly when z > 0.",
    "P2-03. Same boundary as Part 1; what changes is that the output is now a probability."))

add("## Accuracy as a training criterion\n\n" + pending("F41",
    "Accuracy on the toy data as a function of one weight: a staircase, flat almost everywhere (real values).",
    "Accuracy changes in jumps: its slope is zero almost everywhere, so it gives no direction to move the weights.",
    "P2-04. Motivates a smooth loss."))

add("## Binary cross-entropy\n\n" + fig("s01_f05b_binary_cross_entropy_curves.svg", 380) + "\n" +
    eq(r"\text{loss} = -\big[\,y\log\hat y + (1-y)\log(1-\hat y)\,\big]") + notes(
    "P2-05, equation 5. Read the curves first: for y = 1 the loss grows without bound as ŷ → 0, and symmetrically for y = 0."))

add("## Confident errors\n\n" + video("E2_PuntajeProbabilidad_v3.mp4", "s01_e2_v3_poster.png",
    "A confident wrong prediction costs far more than an uncertain one. Animation E2 plays from the PC.",
    "P2-06. Three acts: a sure hit, a sure miss, then the true label flips without moving the point."))

add("## The cost function\n\n" + eq(r"L(\theta) = \frac{1}{n}\sum_{i=1}^{n}\text{loss}(\hat y_i, y_i)") + '''
- **θ**: all the weights and biases of the model
- **loss**: the error on one example (binary cross-entropy)
- **L**: the average over the n examples — the cost

[The cost is a single number for every choice of the parameters; training means making it small.]{.pie}
''' + notes("P2-07, equation 6. In PyTorch, the loss returned for a batch is already this average."))

add("## The cost as a function of the parameters\n\n" + pending("F27",
    "Toy data, logistic regression: the cost as a function of one weight (curve), and as a function of (w, b) (level curves).",
    "Each choice of the parameters gives one value of the cost; training looks for the lowest point.",
    "P2-08."))

add('''## The derivative as local slope

::: {.r-stack}
![](../figures/s01_f20a_point.svg){height="480"}

![](../figures/s01_f20b_slope.svg){.fragment height="480"}

![](../figures/s01_f20c_step.svg){.fragment height="480"}
:::

[The sign of the slope indicates the direction in which the cost decreases.]{.pie}
''' + notes("P2-09. Build in three steps: at w = 1 the cost is 4; the slope is −4, so the cost decreases if w grows; a small step to the right gives w = 1.4 and a cost of 2.56."))

add("## Gradient descent\n\n" + eq(r"w \;\leftarrow\; w - \eta \,\frac{\partial L}{\partial w}") + '''
[The slope gives the direction of the step; η, the **learning rate**, gives its size.]{.pie}

::: {.numeros}
η = 0.1, from w = 1:
[w = 1.4, L = 2.56]{.fragment} [→ w = 1.72, L = 1.64]{.fragment} [→ … → w ≈ 3]{.fragment}
:::
''' + notes("P2-10, equation 7. L(w) = (w − 3)², ∂L/∂w = 2(w − 3). Same numbers as the previous build and as notebook 1.3."))

add("## Effect of the learning rate {.prediccion}\n\n" + prediction(
    "Same cost L(w) = (w − 3)², same start w = 1, six steps of gradient descent. Which learning rate reaches the minimum?",
    ["η = 0.05", "η = 0.4", "η = 1.1"], "Write down your answer. You will check it in notebook 1.3.") + notes(
    "P2-11, prediction 3. Do not reveal; E4 closes the loop after the practice."))

add("## The computational graph\n\n" + pending("F42",
    "x, w, b → z = w·x + b → ŷ = σ(z) → loss, with the numeric value of each node written on it (forward pass).",
    "The forward pass computes and records every intermediate value.",
    "P2-12."))

add('''## Automatic differentiation

```python
w = torch.tensor(1.0, requires_grad=True)

L = (w - 3) ** 2        # forward: PyTorch records the graph
L.backward()            # backward: slopes flow back through the graph

w.grad                  # tensor(-4.)  = 2(w − 3) at w = 1
```

[`backward()` traverses the recorded graph in reverse and stores ∂L/∂w in `w.grad`.]{.pie}
''' + notes("P2-13. Same number as the slope of P2-09. With F42 (pending), the same graph is shown read backwards."))

add("## Guided practice 1.3 · Automatic differentiation {.practica}\n\n" + practice(
    "1.3", "Autograd y descenso de gradiente", 12,
    "compute ∂L/∂w with autograd, compare η = 0.05, 0.4 and 1.1 on L(w) = (w − 3)², and train the neuron of 1.1 by gradient descent.",
    "sesion_01_3_autograd.ipynb") + notes("P2-14."))

add("## Learning-rate regimes\n\n" + video("E4_TasaAprendizaje_v3.mp4", "s01_e4_v3_poster.png",
    "η = 0.05 converges slowly, η = 0.4 quickly, η = 1.1 diverges. Animation E4 plays from the PC.",
    "P2-15, answers P2-11. These thresholds belong to this function; they are not a recipe for networks."))

add("## The gradient of a layer\n\n" + pending("F31",
    "Build: W (3 × 3) next to its gradient (3 × 3); row i of the gradient highlighted with neuron i; `W.grad.shape == W.shape`.",
    "The gradient has one slope per parameter, arranged with the same shape as W.",
    "P2-16. Row i of the gradient tells neuron i how to change its weights."))

add("## Gradient descent in two parameters\n\n" + video("E3_DescensoGradiente_v3.mp4", "s01_e3_v3_poster.png",
    "Each step follows the gradient at the current point across the level curves of the cost. Animation E3 plays from the PC.",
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

r = json.loads(Path("../figures/resultados_s01_minibatch.json").read_text())
N = r["full_batch"]["examples_seen"][1]
fig, ax = plt.subplots(figsize=(11, 4.0))
for clave, etiqueta, rol in [("full_batch", "full batch", "referencia"),
                             ("mini_batch_32", "mini-batch of 32", "cambio")]:
    h = r[clave]
    epocas = [v / N for v in h["examples_seen"]]
    ax.plot(epocas, h["loss"], **ROLES[rol])
    ax.annotate(etiqueta, (epocas[-1], h["loss"][-1]), xytext=(8, 0),
                textcoords="offset points", va="center", color=ROLES[rol]["color"], fontsize=15)
ax.set_xlabel("epochs (passes over the data)")
ax.set_ylabel("training cost (BCE)")
ax.set_xlim(0, r["epochs"])
plt.show()
```

[One update per **batch**; one **epoch** = one pass over the data. With batches of 32: sixteen updates per epoch instead of one.]{.pie}
''' + notes("P2-18. Drawn from resultados_s01_minibatch.json; in v3 notebook 1.4 writes that file (numpy stand-in until then). Same η and epochs for both runs."))

add("## Effect of the batch size {.prediccion}\n\n" + prediction(
    "Same model, same η, ten epochs. Batch of 8 or batch of 128: which reaches the lower cost?",
    ["batch of 8", "batch of 128", "about the same"], "Write down your answer. You will check it in notebook 1.4.") + notes(
    "P2-19, prediction 4. Batch 8 makes 16× more updates per epoch (lower cost, noisier curve)."))

add('''## The training loop in PyTorch

```python
for epoca in range(num_epocas):
    for x, y in cargador_entrenamiento:          # one mini-batch at a time
        logits = modelo(x)                        # forward: z = W x + b
        perdida = F.binary_cross_entropy_with_logits(logits, y)   # cost of the batch
        optimizador.zero_grad()
        perdida.backward()                        # one slope per parameter
        optimizador.step()                        # w ← w − η ∂L/∂w
```

[Forward, cost, backward, update: the same four steps in every model of the course.]{.pie}
''' + notes("P2-20. F28 (pending) will draw this loop next to the code. Notebook 1.4 wraps it as entrenar_epoca(...), reused by every later notebook."))

add("## Training and validation data\n\n" + pending("F43",
    "The dataset split before training: training part (used to update θ) and validation part (used only to measure).",
    "A model is judged on examples it did not train on.",
    "P2-21. Overfitting and curves are S02; here only the split and the validation accuracy."))

add("## Guided practice 1.4 · Logistic regression in PyTorch {.practica}\n\n" + practice(
    "1.4", "Regresión logística en PyTorch", 12,
    "train logistic regression on the half moons with the PyTorch loop, compare full batch and mini-batches, and measure validation accuracy.",
    "sesion_01_4_regresion_logistica.ipynb") + notes("P2-22."))

add("## Results on the half moons\n\n" + pending("R03",
    "Drawn from resultados_1_4.json: the straight boundary of logistic regression on the half moons, with its validation accuracy (≈ 85 %).",
    "A single neuron draws a straight boundary; the half moons need a curved one.",
    "P2-23. Needs notebook 1.4. Bridge to Part 3."))

add("## Exercises 2.A–2.C\n\n" + exercises([
    ("2.A · The learning rate", "2A_tasa_aprendizaje", "1.3",
     "find the largest η that still converges on the toy data; plot the cost for three values"),
    ("2.B · Standardization", "2B_estandarizacion", "1.4",
     "train without and with standardized features and compare the cost curves"),
    ("2.C · Banknote authentication", "2C_billetes", "1.4",
     "replace the half moons by the banknote data (4 features) and report validation accuracy"),
], "P2-24. 2.B and 2.C are adapted from Raschka & Lightning AI, Deep Learning Fundamentals."))

# ---------------------------------------------------------------- part 3
add(divider(3, "Nonlinear models", "one neuron learns a straight boundary with gradient descent.",
            "curved boundaries, and a trained model ready to use.", "P3-01."))

add("## The XOR problem\n\n" + pending("F44",
    "The four XOR points (0,0), (1,1) in one class and (0,1), (1,0) in the other; two candidate lines, each misclassifying a point.",
    "No straight line separates the XOR classes (Minsky & Papert, 1969).",
    "P3-02. The same limit seen on the half moons in P2-23."))

add("## Composition of linear layers\n\n" + video("E5_Activacion_v3.mp4", "s01_e5_v3_poster.png",
    "A linear layer after a linear layer is still linear: stacking alone adds no new boundaries. Animation E5 plays from the PC.",
    "P3-03. Three hidden units without activation: their weighted sum is again a line, f(x) = −1.5 x + 3.25."))

add("## Activation functions\n\n" + pending("F29",
    "ReLU, sigmoid and tanh on the same axes, z from −4 to 4.",
    "An activation φ applied after each linear layer bends the output; ReLU keeps positive values and zeroes negative ones.",
    "P3-04. Only the shapes; choosing an activation is S02."))

add("## The ReLU unit as a building block\n\n" + fig("s01_f12_two_relu_components.png", 430,
    "Two shifted and scaled ReLUs add up to a function with two bends.",
    "P3-05."))

add("## Approximation with ReLU units\n\n" + video("E7_AproximacionReLU.mp4", "s01_e7_poster.png",
    "Enough ReLU units can approximate any continuous curve on an interval. Animation E7 plays from the PC.",
    "P3-06. Named, not taught: universal approximation → Further reading."))

add("## The hidden layer\n\n" + '''![](../figures/s01_f30e_all.svg){height="380" fig-align="center"}

''' + eq(r"\mathbf{h} = \varphi(W\mathbf{x} + \mathbf{b})") +
    "\n[The linear layer of Part 1 followed by an activation φ on each output.]{.pie}\n" +
    notes("P3-07, equation 8. A variant of F30e with φ on each output is registered as pending."))

add("## The multilayer perceptron\n\n" + pending("F45",
    "2 → 8 → 1: input, hidden layer (W₁: 8 × 2, b₁: 8, ReLU), output (W₂: 1 × 8, b₂: 1, σ); parameter count 24 + 9 = 33.",
    "A multilayer perceptron stacks layers with an activation between them.",
    "P3-08."))

add('''## The multilayer perceptron in PyTorch

```python
modelo = nn.Sequential(
    nn.Linear(2, 8),     # hidden layer: W₁ (8 × 2), b₁ (8)
    nn.ReLU(),           # φ
    nn.Linear(8, 1),     # output: W₂ (1 × 8), b₂ (1)
)

sum(p.numel() for p in modelo.parameters())   # 33
```

[The training loop of Part 2 does not change: only the model does.]{.pie}
''' + notes("P3-09."))

add("## Width of the hidden layer {.prediccion}\n\n" + prediction(
    "How many hidden units does an MLP need to separate the half moons well?",
    ["1", "2", "8"], "Write down your answer. You will check it in notebook 1.5.") + notes(
    "P3-10, prediction 5."))

add("## Hidden representations\n\n" + video("E6_TransformacionEspacio.mp4", "s01_e6_poster.png",
    "The hidden layer bends the input space until a straight line separates the classes. Animation E6 plays from the PC.",
    "P3-11. Trained 2–2–1 MLP: affine map, ReLU fold, linear boundary in the hidden space, V-shaped boundary back in x."))

add("## Successive transformations of the input space\n\n" + video("E8_CapasTransformanEspacio.mp4", "s01_e8_poster.png",
    "Each layer of a deeper network bends the space again. Animation E8 plays from the PC.",
    "P3-12."))

add("## Backpropagation\n\n" + video("E10_GrafoForwardBackward_v3.mp4", "s01_e10_v3_poster.png",
    "Values flow forward; the error signal flows backward and `backward()` fills a gradient for every W. Animation E10 plays from the PC.",
    "P3-13. Backward arrows carry ∂L/∂(value); each block multiplies by one factor; the boxes are what backward() fills. The chain rule step by step is in Further reading."))

add("## Guided practice 1.5 · MLP on XOR and the half moons {.practica}\n\n" + practice(
    "1.5", "MLP: XOR y media luna", 12,
    "add a hidden layer with ReLU to the model of 1.4, solve XOR, and compare 1, 2 and 8 hidden units on the half moons.",
    "sesion_01_5_mlp.ipynb") + notes("P3-14."))

add("## Effect of hidden-layer width\n\n" + pending("R04",
    "Drawn from resultados_1_5.json: decision boundaries and validation accuracy for 1, 2 and 8 hidden units on the half moons.",
    "With enough hidden units the boundary bends to follow the data.",
    "P3-15, answers P3-10. Needs notebook 1.5."))

add("## From training to prediction\n\n" + pending("F46",
    "Pipeline: data → training → saved model (file) → prediction on new inputs. The notebooks of S01 marked along it.",
    "A trained model is a file of parameters that can be loaded elsewhere to make predictions.",
    "P3-16."))

add('''## Saving and loading a model

```python
torch.save(modelo.state_dict(), "mlp_lunas.pt")        # after training

nuevo = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 1))
nuevo.load_state_dict(torch.load("mlp_lunas.pt"))
nuevo.eval()

with torch.no_grad():
    p = torch.sigmoid(nuevo(torch.tensor([[0.5, -0.2]])))   # probability of class 1
```

[The file stores only the parameters; the architecture is defined again in code before loading them.]{.pie}
''' + notes("P3-17."))

add("## Guided practice 1.6 · From training to prediction {.practica}\n\n" + practice(
    "1.6", "Del entrenamiento a la predicción", 12,
    "save the trained MLP, load it into a new model, check that the outputs are identical, and predict new points.",
    "sesion_01_6_prediccion.ipynb") + notes("P3-18."))

add("## Exercises 3.A–3.C\n\n" + exercises([
    ("3.A · Changing the layers", "3A_cambiar_capas", "1.5",
     "two hidden layers instead of one; compare the boundary and the accuracy"),
    ("3.B · Another activation", "3B_otra_activacion", "1.5",
     "tanh and sigmoid instead of ReLU"),
    ("3.C · Tabular data", "3C_datos_tabulares", "1.6",
     "the breast cancer data (30 features): train, save, reload and predict five held-out rows"),
], "P3-19. 3.A is adapted from Raschka & Lightning AI, Deep Learning Fundamentals."))

# ---------------------------------------------------------------- closing
add("## Summary: the learning loop\n\n" + fig("s01_f01_learning_loop.svg", 470,
    "Layer → cost → gradient → update, repeated over mini-batches and epochs.",
    "C-01. v2 figure; check its labels against the v3 notation."))

add('''## Exit question

::: {.practica-caja}
Why can a single neuron not separate the half moons, and what changes with a hidden layer?
:::

[Answer in one or two sentences.]{.pie}
''' + notes("C-02."))

add('''## Further reading

- **Backpropagation step by step** — 3Blue1Brown, [What is backpropagation really doing?](https://3blue1brown.com/lessons/backpropagation) and [Backpropagation calculus](https://3blue1brown.com/lessons/backpropagation-calculus)
- **Forward and backward propagation, computational graphs** — [Dive into Deep Learning, §5.3](https://d2l.ai/chapter_multilayer-perceptrons/backprop.html)
- **Neural networks, visually; universal approximation** — 3Blue1Brown, [Neural networks series](https://3blue1brown.com/neural-networks)
- **The source of several notebooks of this session** — S. Raschka & Lightning AI, [Deep Learning Fundamentals](https://lightning.ai/courses/deep-learning-fundamentals/)

[*Para leer más*: optional, not evaluated.]{.pie}
''' + notes("C-03."))

Path(sys.argv[1]).write_text("\n".join(out))
print("ok", sys.argv[1], sum(1 for o in out if o.startswith("## ")), "slides (+ title)")
