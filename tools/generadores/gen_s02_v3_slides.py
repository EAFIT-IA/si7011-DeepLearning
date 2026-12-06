"""Generates sessions/02_deep_training/slides/S02_v3_slides.qmd (SI7011 v3, Session 02, plan rev. 2).

Run from sessions/02_deep_training/slides:  python ../../../tools/generadores/gen_s02_v3_slides.py S02_v3_slides.qmd
Edit the deck here, not in the .qmd. Layouts and helpers are those of gen_s01_v3_slides.py
(style_guide.md §2b); a figure whose file does not exist yet is drawn as a dashed placeholder
with its ID from FIGS, so the deck renders while figures are produced.
"""
import sys
from pathlib import Path

REPO = "EAFIT-IA/si7011-DeepLearning"
NB = "sessions/02_deep_training/notebooks"
FIGDIR = Path(__file__).resolve().parents[2] / "sessions/02_deep_training/figures"
out = []


def add(t):
    out.append(t.strip("\n") + "\n")


def notes(t):
    return f"\n::: notes\n{t.strip()}\n:::\n"


def cap_(c):
    return f"\n[{c}]{{.pie}}\n" if c else ""


def img(f, frag=None):
    """The figure if its file exists; otherwise a dashed placeholder with its ID (FIGS)."""
    a = "" if frag is None else (f"{{.fragment fragment-index={frag}}}" if frag else "{.fragment}")
    if (FIGDIR / f).exists():
        return f"![](../figures/{f}){a}"
    fid, what = FIGS.get(f, ("?", f))
    cls = ".pendiente" + ("" if frag is None else " .fragment") + (f" fragment-index={frag}" if frag else "")
    return f"\n\n::: {{{cls}}}\n**Figure S02-{fid} · pending** · `{f}`\n\n{what}\n:::\n\n"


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
    t = f"::: {{.pendiente}}\n**Figure S02-{fid} · pending**\n\n{what}\n:::\n"
    return t + cap_(cap) + (notes(note) if note else "")


def video(mp4, poster, cap, note=None):
    t = ("::: {.animacion}\n```{=html}\n"
         f'<video controls preload="none" poster="../figures/{poster}">\n'
         f'  <source src="../figures/{mp4}" type="video/mp4">\n</video>\n'
         f'<img class="poster-pdf" src="../figures/{poster}" alt="final frame of the animation">\n'
         "```\n:::\n")
    return t + f"\n[{cap} [Animation]({'../figures/' + mp4}).]{{.pie}}\n" + (notes(note) if note else "")


def figpanel_video(mp4, poster, panel, cap=None, note=None):
    """Layout 2 with an animation on the left: the video on the PC, its poster in the PDF."""
    izq = ("::: {.fig .animacion}\n```{=html}\n"
           f'<video controls preload="none" poster="../figures/{poster}">\n'
           f'  <source src="../figures/{mp4}" type="video/mp4">\n</video>\n'
           f'<img class="poster-pdf" src="../figures/{poster}" alt="final frame of the animation">\n'
           "```\n:::")
    return (f":::: {{.figpanel}}\n{izq}\n\n::: {{.panel}}\n{panel.strip()}\n:::\n::::\n"
            + cap_(cap) + (notes(note) if note else ""))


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


# ---------------------------------------------------------------- figure register (file → ID, what it shows)
FIGS = {
    "s02_f30_fashion_grid.svg": ("F30", "10 classes × 6 images of Fashion-MNIST with class names"),
    "s02_f31_image_to_vector.svg": ("F31", "28 × 28 grid → a row of 784 numbers; a batch is (n, 784)"),
    "s02_f32_ten_scores.svg": ("F32", "the S01 layer drawing with 10 outputs: x (784) → W (10 × 784) → z (10 logits)"),
    "s02_f33a_logits.svg": ("F33a", "logits z as bars (some negative)"),
    "s02_f33b_exp.svg": ("F33b", "e^z: all bars positive"),
    "s02_f33c_probs.svg": ("F33c", "divided by their sum: bars add to 1"),
    "s02_f34_cross_entropy.svg": ("F34", "−log p of the true class vs p, marks at p = 0.8 / 0.5 / 0.2"),
    "s02_f35_confidence.svg": ("F35", "three probability vectors for true class 2: losses 0.22 / 0.69 / 1.61"),
    "s02_f36_loss_inputs.svg": ("F36", "BCEWithLogitsLoss (one logit, float target) vs CrossEntropyLoss (B × 10 logits, long class index)"),
    "s02_f37_softmax_regression.svg": ("F37", "784 → 10 softmax regression with shapes and 7 850 parameters"),
    "s02_f37s_mlp_dropout_strip.svg": ("F37s", "strip: Linear → ReLU → Dropout → Linear → ReLU → Dropout → Linear"),
    "s02_f38_dataset_loader.svg": ("F38", "index i → dataset[i] → transform → DataLoader stacks 64 → batch (64, 784)"),
    "s02_f39_three_sets.svg": ("F39", "train / validation / test blocks with their roles"),
    "s02_f40a_remedies.svg": ("F40a", "remedies for overfitting: more data · smaller model · regularization · early stopping"),
    "s02_f40_regularization.svg": ("F40", "three fits of the same noisy points: no penalty, moderate, too strong"),
    "s02_f41a_step1.svg": ("F41a", "dropout, training step t: some units switched off"),
    "s02_f41b_step2.svg": ("F41b", "training step t+1: other units off"),
    "s02_f41c_step3.svg": ("F41c", "training step t+2"),
    "s02_f41d_inference.svg": ("F41d", "inference: all units on"),
    "s02_f42_adaptive_steps.svg": ("F42", "two parameters with very different gradient sizes get steps of similar size"),
    "s02_f43_optimizer_paths.svg": ("F43", "SGD · momentum · Adam trajectories on the same narrow valley"),
    "s02_f44_schedules.svg": ("F44", "η per epoch: constant (gray dashed) vs cosine (teal)"),
    "s02_f44s_schedules_strip.svg": ("F44s", "strip: cosine η per epoch"),
    "s02_f45_activations.svg": ("F45", "sigmoid, tanh, ReLU with their derivatives; saturation shaded"),
    "s02_f46_batchnorm.svg": ("F46", "per feature over the batch: standardize, then scale and shift"),
    "s02_f47_gradient_depth.svg": ("F47", "gradient size per layer, 8-layer MLP, sigmoid vs ReLU (real run)"),
    "s02_f48_zero_init.svg": ("F48", "training loss, all-zero weights vs PyTorch default (real run)"),
    "s02_f49_diagnostics.svg": ("F49", "symptom → what to check → what to try, five rows"),
    "s02_f50_recipe.svg": ("F50", "data → model → loss → optimizer → checks → best checkpoint → prediction"),
    "s02_f51a_two_scores.svg": ("F51a", "two classes, scores (z, 0) → softmax"),
    "s02_f51b_sigmoid.svg": ("F51b", "the same probability is σ(z)"),
    "s02_f52a_index.svg": ("F52a", "label 3 as a class index"),
    "s02_f52b_onehot.svg": ("F52b", "label 3 as a one-hot vector; only the true class term survives"),
    "s02_f53_sgd_valley.svg": ("F53", "SGD zig-zags across a narrow valley (from the A02 data)"),
    "s02_r01_confusion.svg": ("R01", "confusion matrix on validation, nb 2.1 (resultados_2_1.json)"),
    "s02_r02_curves.svg": ("R02", "train / validation loss per epoch, nb 2.2 (resultados_2_2.json)"),
    "s02_r02_fit_a.svg": ("R02b", "softmax regression: both curves level off together (2.2)"),
    "s02_r02_fit_b.svg": ("R02c", "wide MLP with dropout: small gap (2.4)"),
    "s02_r02_fit_c.svg": ("R02d", "wide MLP, 2 000 images: validation turns up (2.3)"),
    "s02_r03_early_stopping.svg": ("R03", "2.3 curves, best epoch 23 marked, patience 10 → stop at 33"),
    "s02_r04a_weight_norms.svg": ("R04a", "weight norm: none 20.1 vs weight decay 10.9 (2.4)"),
    "s02_r04_regularization.svg": ("R04", "validation loss: none (gray dashed) vs dropout vs weight decay (2.4)"),
    "s02_r05_eta_curves.svg": ("R05", "training loss for η = 0.001 / 0.03 / 1 (2.5)"),
    "s02_r05a_eta_search.svg": ("R05a", "validation loss after 3 epochs vs η, log axis (2.5)"),
    "s02_r06_optimizers.svg": ("R06", "validation loss: SGD · momentum · Adam · Adam + cosine (2.5)"),
    "s02_r07_overfit_batch.svg": ("R07", "loss on one batch of 64: MLP → 0, softmax bug stalls at 1.5 (2.6)"),
}

# ---------------------------------------------------------------- front matter
add('''---
# SI7011 v3 · Session 02 deck, generated from the plan course/plans/v3_S02_plan.md (rev. 2).
# Slide IDs (O-xx, P1-xx, P2-xx, P3-xx, C-xx) are in the speaker notes.
# Missing figures appear as dashed placeholders and are registered in ../figures/figures.md.
# Render: quarto render S02_v3_slides.qmd  ·  PDF: python tools/quarto_pdf.py sessions/02_deep_training/slides/S02_v3_slides.html
title: "Session 02 · Training well"
subtitle: "How do we train a network that generalizes?"
footer: "SI7011 · Deep Learning · Session 02"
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
---
''')

# ---------------------------------------------------------------- opening
add('''## Course overview {#O-02}

:::: {.mapa}
::: {}
**S01 · Learning**
How does a neural network learn?
:::
::: {.hoy}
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

[Session 01: one neuron → a layer → gradient descent → an MLP that we save and reuse.]{.pie}
''' + notes("O-02."))

add('''## Session outline

| | Part | Time | Practice |
|---|---|---|---|
| 1 | Multiclass classification | 0:00 – 1:20 | notebooks 2.1, 2.2 · exercises 1.A–1.C |
| | *Break* | 1:20 – 1:30 | |
| 2 | Overfitting and regularization | 1:30 – 2:50 | notebooks 2.3, 2.4 · exercises 2.A–2.C |
| 3 | A training recipe | 2:50 – 4:00 | notebooks 2.5, 2.6 · exercises 3.A–3.C |

[Each part: about 40 minutes of lecture followed by about 40 minutes of notebooks.]{.pie}
''' + notes("O-03."))

# ---------------------------------------------------------------- part 1
add(divider(1, "Multiclass classification", "one output, the sigmoid and binary cross-entropy, on two classes.",
            "ten classes, and data that arrives through a Dataset.", "P1-01."))

add("## The Fashion-MNIST dataset\n\n" + fig("s02_f30_fashion_grid.svg",
    "70 000 grayscale images of 28 × 28 pixels, 10 classes. We use 10 000 for training, 2 000 for validation, 2 000 for test.",
    "P1-02. Zalando's drop-in replacement for MNIST: harder (shirts vs T-shirts), same format. It comes back in S04 (autoencoders)."))

add("## Images as vectors\n\n" + fig("s02_f31_image_to_vector.svg",
    "An MLP takes a vector: the 28 × 28 grid becomes 784 numbers, and a batch of n images is a matrix (n, 784).",
    "P1-03. Flattening throws away which pixel is next to which; S03 (convolutions) gets it back."))

add("## One score per class\n\n" + figpanel("s02_f32_ten_scores.svg", '''
[the layer of S01, with 10 outputs]{.rotulo}
x: 784 numbers<br>
W: 10 × 784<br>
z = W x + b: 10 numbers

[logits]{.rotulo}
one score per class; the largest score is the predicted class
''', "Ten neurons, one per class: each row of W scores how much the image looks like that class.",
    "P1-04. Same object as S01 P1-13 (F30). The scores are called logits."))

add("## The softmax function\n\n" + figpanel(["s02_f33a_logits.svg", "s02_f33b_exp.svg", "s02_f33c_probs.svg"],
    eqp(r"\text{softmax}(\mathbf{z})_k = \frac{e^{z_k}}{\sum_j e^{z_j}}", "equation 1") + '''
exponentiate: every score becomes positive

divide by the sum: the numbers add to 1
''', "Softmax turns any scores into probabilities: positive, adding to 1, and the largest score keeps the largest share.",
    "P1-05, equation 1. Build: logits → e^z → normalized. Notebook 2.1 computes it by hand and compares with torch.softmax."))

add("## Worked example: softmax\n\n" + code_panel('''
z = torch.tensor([2.0, 1.0, 0.1])
torch.exp(z)               # 7.39, 2.72, 1.11
torch.exp(z).sum()         # 11.21
torch.softmax(z, dim=0)    # ?
''', '''
[compute p before the reveal]{.rotulo}

::: {.fragment}
7.39 / 11.21 = **0.66**<br>
2.72 / 11.21 = **0.24**<br>
1.11 / 11.21 = **0.10**
:::
''', "The scores 2, 1 and 0.1 become 66 %, 24 % and 10 %.",
    "P1-06. Ask the class to divide before revealing."))

add("## Softmax of shifted scores {.prediccion}\n\n" + prediction(
    "We add 10 to every score. What happens to the probabilities?",
    ["they all grow", "they stay the same", "they become uniform"],
    "Write down your answer. You will check it in notebook 2.1.",
    setup="z = (2.0, 1.0, 0.1) → p = (0.66, 0.24, 0.10)<br><br>z + 10 = (12.0, 11.0, 10.1) → p = ?") + notes(
    "P1-07, prediction 1. Answer B: e^(z+10) = e^10 · e^z, the factor cancels. Only differences between scores matter. Do not reveal."))

add("## Softmax and the sigmoid\n\n" + dos(("two classes, scores (z, 0)", "s02_f51a_two_scores.svg"),
    ("the probability of class 1 is σ(z)", "s02_f51b_sigmoid.svg"),
    "With two classes softmax gives e^z / (e^z + 1) = σ(z): the S01 neuron is the two-class case.",
    "P1-08. Connects to S01 P2-02. No derivation: one line on the board if asked."))

add("## Softmax regression\n\n" + figpanel("s02_f37_softmax_regression.svg", '''
[the model]{.rotulo}
one linear layer, 784 → 10, then softmax

[parameters]{.rotulo}
[784 · 10 + 10 = 7 850]{.cifra}
''', "Logistic regression with ten outputs: one linear layer and softmax.",
    "P1-09. The parameter count as in S01 exercise 1.C."))

add("## Cross-entropy\n\n" + figpanel("s02_f34_cross_entropy.svg",
    eqp(r"\text{loss} = -\log p_y", "equation 2") + '''
p_y: the probability the model gives to the **true** class

p_y → 1: loss → 0<br>
p_y → 0: loss grows without limit
''', "Cross-entropy only looks at the probability of the true class, and punishes confident mistakes hardest.",
    "P1-10, equation 2. Same curve as the y = 1 branch of BCE in S01 (F05B). The cost L is still the average over the batch."))

add("## Confidence and cross-entropy\n\n" + fig("s02_f35_confidence.svg",
    "More probability on the true class means a lower loss; a confident wrong answer costs the most.",
    "P1-11. Multiclass half of v2 F05D. 0.22 = −log 0.8; 0.69 = −log 0.5; 1.61 = −log 0.2."))

add("## Loss of an untrained model {.prediccion}\n\n" + prediction(
    "Ten classes, random small weights. What is the loss before any training?",
    ["about 0", "about 1", "about 2.3"],
    "Write down your answer. You will check it in notebook 2.1; we use it again in Part 3.",
    setup="an untrained network gives almost the same score to every class") + notes(
    "P1-12, prediction 2. Answer C: p ≈ 1/10 for every class → −log(1/10) = ln 10 ≈ 2.30. The first sanity check of P3-17."))

add("## Class labels and one-hot encoding\n\n" + dos(("the label as a class index", "s02_f52a_index.svg"),
    ("the label as a one-hot vector", "s02_f52b_onehot.svg"),
    "With a one-hot target, the sum over classes keeps only the true class: the same −log p_y. PyTorch takes the index.",
    "P1-12a. v1 2_1 built the one-hot version; we only need to recognize it in other code."))

add("## Cross-entropy in PyTorch\n\n" + code_fig('''
loss_fn = nn.CrossEntropyLoss()
logits = model(x)            # (B, 10), float — no softmax in the model
loss = loss_fn(logits, y)    # y: (B,), long — class indices 0…9
''', "s02_f36_loss_inputs.svg",
    "CrossEntropyLoss applies softmax inside: the model returns raw scores, the target is the class index.",
    "P1-13. Next to S01's BCEWithLogitsLoss. Putting a softmax in the model too is the bug planted in notebook 2.6."))

add("## Predicted class and accuracy\n\n" + code_panel('''
logits = model(x)                    # (B, 10)
pred = logits.argmax(dim=1)          # (B,)
accuracy = (pred == y).float().mean()
''', '''
[argmax]{.rotulo}
the position of the largest score

softmax does not change which score is largest, so it is not needed to pick the class
''', "The predicted class is the one with the largest score.",
    "P1-14. Same accuracy as in S01, with argmax instead of z > 0."))

add("## Guided practice 2.1 · Softmax regression {.practica}\n\n" + practice(
    "2.1", "Regresión softmax", 12,
    ["Softmax and cross-entropy by hand, then compared with PyTorch.",
     "Check your answers to the two predictions: shifted scores, initial loss.",
     "Train with the loop of session 01; one line changes.",
     "*Tu turno:* which pair of classes is confused most?"],
    "sesion_02_1_regresion_softmax.ipynb", "s02_f33c_probs.svg") + notes("P1-15."))

add("## The confusion matrix\n\n" + fig("s02_r01_confusion.svg",
    "Row: true class; column: predicted. Pullover, coat and shirt are mixed up most; trousers and bags almost never.",
    "P1-16. From notebook 2.1 (84 % on validation). Largest off-diagonal cell: pullover → coat (52 images)."))

add("## The `Dataset` class\n\n" + code_panel('''
class Prendas(Dataset):
    def __init__(self, X, y, transformar):
        self.X, self.y = X, y
        self.transformar = transformar

    def __getitem__(self, i):
        return self.transformar(self.X[i]), int(self.y[i])

    def __len__(self):
        return len(self.y)
''', '''
[`__init__`]{.rotulo}
keep the raw data and the preparation

[`__getitem__`]{.rotulo}
one example, prepared when it is asked for

[`__len__`]{.rotulo}
how many examples there are
''', "A Dataset answers two questions: how many examples, and what is example i.",
    "P1-17. Notebook 2.2 builds it in three steps. The transform is where S03 adds data augmentation."))

add("## `Dataset` and `DataLoader`\n\n" + fig("s02_f38_dataset_loader.svg",
    "The DataLoader asks the Dataset for examples, stacks them into batches and reshuffles every epoch.",
    "P1-18. 10 000 / 64 → 157 iterations per epoch (the last batch is smaller)."))

add("## Guided practice 2.2 · Dataset y DataLoader {.practica}\n\n" + practice(
    "2.2", "Dataset y DataLoader", 12,
    ["Build `Prendas` cell by cell: `__init__` → `__getitem__` → `__len__`.",
     "The preparation uses the training mean and std (session 01).",
     "Train the 2.1 model through it: same result.",
     "*Tu turno:* iterations per epoch with `batch_size=256`."],
    "sesion_02_2_dataset.ipynb", "s02_f38_dataset_loader.svg") + notes("P1-19."))

add("## Exercises 1.A–1.C\n\n" + exercises([
    ("1.A", "Softmax by hand", "1A_softmax_a_mano", "2.1", "Write softmax and cross-entropy for a batch; compare with PyTorch."),
    ("1.B", "Dry beans", "1B_frijoles", "2.2", "The same Dataset with tabular data: 16 measurements, 7 varieties."),
    ("1.C", "A hidden layer", "1C_capa_oculta", "2.2", "A hidden layer of 128 instead of softmax regression."),
], "P1-20. 1.B is the multiclass tabular exercise moved from S01. 1.C is adapted from Raschka & Lightning AI."))

# ---------------------------------------------------------------- part 2
add(divider(2, "Overfitting and regularization", "a model that fits Fashion-MNIST.",
            "does it work on images it has not seen, and what to do when it does not.", "P2-01."))

add("## Training, validation and test sets\n\n" + fig("s02_f39_three_sets.svg",
    "Train to fit θ, validation to choose (epochs, p, λ), test once at the end to report.",
    "P2-02. S01 had train and validation; the test set is new."))

add("## Learning curves\n\n" + fig("s02_r02_curves.svg",
    "The loss per epoch on training (blue) and validation (orange). Read both curves together.",
    "P2-03. Notebook 2.2, softmax regression on 10 000 images."))

add("## Underfitting and overfitting\n\n" + build(["s02_r02_fit_a.svg", "s02_r02_fit_b.svg", "s02_r02_fit_c.svg"],
    "The gap between the curves, not the training loss alone, tells whether the model generalizes.",
    "P2-04. Three real runs: softmax regression (simple model, curves together and high), wide MLP with dropout (small gap), wide MLP on 2 000 images (validation turns up)."))

add("## Overfitting and dataset size {.prediccion}\n\n" + prediction(
    "The same wide MLP, trained on 2 000 or on 8 000 images. Which run has the larger gap between the curves?",
    ["2 000 images", "8 000 images", "the same gap"],
    "Write down your answer. You will check it in exercise 2.B.",
    setup="MLP 784 → 512 → 512 → 10, about 670 000 parameters, same η, same epochs") + notes(
    "P2-05, prediction 3. Answer A: more data, smaller gap."))

add("## Remedies for overfitting\n\n" + fig("s02_f40a_remedies.svg",
    "More data, a smaller model, a penalty on the weights, noise in training, or stopping in time. Augmentation: Session 03.",
    "P2-06. Data augmentation is taught in S03, on images."))

add("## Early stopping\n\n" + fig("s02_r03_early_stopping.svg",
    "Keep the model of the epoch with the lowest validation loss; stop after a few epochs without improvement (patience).",
    "P2-07. Notebook 2.3: best epoch 23; with patience 10 the run would stop at epoch 33."))

add("## Checkpoint of the best model\n\n" + code_panel('''
if val_loss < best:
    best = val_loss
    torch.save(model.state_dict(), "mejor.pt")

# at the end
model.load_state_dict(torch.load("mejor.pt"))
''', '''
[notebook 2.3]{.rotulo}
last epoch: validation loss 0.68

best epoch: [0.52]{.cifra}
''', "Save the weights whenever validation improves; at the end, reload the best ones.",
    "P2-08. v1 used Lightning's ModelCheckpoint; here it is three lines of PyTorch."))

add("## Model selection\n\n" + eq_cards(r"\text{train} \;\rightarrow\; \text{choose on validation} \;\rightarrow\; \text{test once}", [
    ("choose by validation", "epochs, dropout p, weight decay λ, η: every decision"),
    ("report test once", "the number you would publish, measured at the end"),
    ("never tune on test", "a test set used for decisions stops measuring new data"),
], "Every decision uses validation; the test set is opened once.",
    "P2-09. Notebook 2.3 evaluates the test set once, with the model chosen by validation (83 %)."))

add("## Guided practice 2.3 · Sobreajuste y early stopping {.practica}\n\n" + practice(
    "2.3", "Sobreajuste y early stopping", 12,
    ["A wide MLP on 2 000 images: watch the validation loss turn up.",
     "`ajustar` keeps the history and saves `mejor.pt`.",
     "Where would patience 10 stop the run?",
     "*Tu turno:* best epoch vs last epoch: which model would you deliver?"],
    "sesion_02_3_sobreajuste.ipynb", "s02_r03_early_stopping.svg") + notes("P2-10."))

add("## Regularization\n\n" + fig("s02_f40_regularization.svg",
    "A penalty on large weights prefers smoother functions: too little fits the noise, too much fits nothing.",
    "P2-11. Adapted from v2 F14 (illustration on synthetic points, not a claim about our data)."))

add("## Weight decay\n\n" + figpanel("s02_r04a_weight_norms.svg",
    eqp(r"w \leftarrow w - \eta\left(\frac{\partial L}{\partial w} + \lambda w\right)", "equation 3") + '''
each step also shrinks every weight by a fraction ηλ

λ: how strong the pull toward zero is
''', "With λ = 0.01 the weights of the same network end up about half as large.",
    "P2-12, equation 3. Notebook 2.4 checks one step by hand against SGD(weight_decay=λ)."))

add("## Weight decay in PyTorch\n\n" + code_panel('''
optimizer = torch.optim.SGD(model.parameters(),
                            lr=0.01,
                            weight_decay=0.01)
''', '''
[one argument]{.rotulo}
the update of equation 3 is done inside `step()`

[λ]{.rotulo}
chosen on validation, like η
''', "Weight decay is one argument of the optimizer.",
    "P2-13. For Adam, use AdamW (P3-07)."))

add("## Dropout\n\n" + build(["s02_f41a_step1.svg", "s02_f41b_step2.svg", "s02_f41c_step3.svg", "s02_f41d_inference.svg"],
    "In training, each step switches off a random half of the units; no unit can rely on another. At inference all are on.",
    "P2-14. p = probability of dropping a unit. PyTorch rescales the kept units during training, so nothing changes at inference."))

add("## Training and evaluation modes\n\n" + code_panel('''
model.train()      # dropout on
...training...

model.eval()       # dropout off
with torch.no_grad():
    logits = model(x_val)
''', '''
[`train()`]{.rotulo}
random: two calls, two outputs

[`eval()`]{.rotulo}
deterministic: same input, same output

BatchNorm (P3-14) follows the same switch
''', "Always call model.eval() before validating, testing or predicting.",
    "P2-15. Exercise 2.C shows what happens when you forget it; the integrator's TODO 3 needs it."))

add("## Dropout in PyTorch\n\n" + code_fig('''
nn.Sequential(
    nn.Linear(784, 512), nn.ReLU(), nn.Dropout(0.5),
    nn.Linear(512, 512), nn.ReLU(), nn.Dropout(0.5),
    nn.Linear(512, 10),
)
''', "s02_f37s_mlp_dropout_strip.svg",
    "A Dropout layer after each hidden layer; none after the output.",
    "P2-16. The MLP of notebook 2.4."))

add("## Effect of dropout {.prediccion}\n\n" + prediction(
    "With dropout p = 0.5, what happens to the training loss and to the gap?",
    ["training loss lower, gap larger", "training loss higher, gap smaller", "both unchanged"],
    "Write down your answer. You will check it in notebook 2.4.",
    setup="the wide MLP of notebook 2.3, same data, same η; only Dropout(0.5) is added") + notes(
    "P2-17, prediction 4. Answer B."))

add("## Guided practice 2.4 · Dropout y weight decay {.practica}\n\n" + practice(
    "2.4", "Dropout y weight decay", 12,
    ["`train()` vs `eval()` on the same input.",
     "One weight-decay step by hand.",
     "Three runs, one change each: none, dropout, weight decay.",
     "*Tu turno:* dropout and weight decay together."],
    "sesion_02_4_regularizacion.ipynb", "s02_r04_regularization.svg") + notes("P2-18."))

add("## Effect of regularization\n\n" + fig("s02_r04_regularization.svg",
    "Both regularizers delay the turn and keep the validation loss lower at the end: 0.56 and 0.53 against 0.68.",
    "P2-19. Notebook 2.4. Best validation loss: 0.52 (none), 0.50 (dropout), 0.51 (weight decay)."))

add("## Exercises 2.A–2.C\n\n" + exercises([
    ("2.A", "Dropout probability", "2A_probabilidad_dropout", "2.4", "p = 0.2, 0.5 and 0.8: compare the validation curves."),
    ("2.B", "More data", "2B_mas_datos", "2.3", "8 000 images instead of 2 000 (answers the prediction)."),
    ("2.C", "Forgetting model.eval()", "2C_olvidar_eval", "2.4", "Evaluate in train() mode and in eval() mode."),
], "P2-20."))

# ---------------------------------------------------------------- part 3
add(divider(3, "A training recipe", "a model that generalizes.",
            "train it faster, and catch the bugs before a long run.", "P3-01."))

add("## Effect of the learning rate\n\n" + fig("s02_r05_eta_curves.svg",
    "Too small crawls, a good η drops fast, too large jumps around and never settles.",
    "P3-02. Notebook 2.5: SGD with η = 0.001, 0.03 and 1 on the 784 → 256 → 10 MLP. Same regimes as S01 (E4)."))

add("## Learning-rate search\n\n" + fig("s02_r05a_eta_search.svg",
    "Try values a factor of about 3 apart for a few epochs; the best η sits just below where training breaks.",
    "P3-02a. Notebook 2.5, section 8: 7 values × 3 epochs. Best at 0.1; at 1 it breaks."))

add("## Gradient descent in a narrow valley\n\n" + fig("s02_f53_sgd_valley.svg",
    "When the cost is steep in one direction and flat in another, SGD zig-zags across and crawls along.",
    "P3-03. The valley L = ½(u² + 20 v²) of the v2 animation."))

add("## Momentum\n\n" + figpanel_video("s02_a02_momentum_valley_v3.mp4", "s02_a02_v3_poster.png",
    eqp(r"v \leftarrow \beta v + \frac{\partial L}{\partial w}, \quad w \leftarrow w - \eta v", "equation 4") + '''
v: a velocity that sums past gradients

the zig-zags cancel; the steady direction adds up
''', "Momentum remembers the direction of past steps, so it keeps moving along the valley.",
    "P3-04, equation 4. β = 0.9 is the usual value. Notebook 2.5 checks two steps by hand. Play the animation (A02v3)."))

add("## Adaptive learning rates\n\n" + fig("s02_f42_adaptive_steps.svg",
    "Divide each step by the recent size of that parameter's gradient: every parameter moves at a similar pace (RMSProp).",
    "P3-05. Named: RMSProp is Adam's second half. No formula."))

add("## Adam\n\n" + fig("s02_f43_optimizer_paths.svg",
    "Adam combines momentum with a step size per parameter; η = 10⁻³ is a good default.",
    "P3-06. Adapted from v2 F09 (RMSProp panel dropped)."))

add("## Optimizers in PyTorch\n\n" + code_panel('''
torch.optim.SGD(params, lr=0.01)
torch.optim.SGD(params, lr=0.01, momentum=0.9)
torch.optim.Adam(params, lr=1e-3)
torch.optim.AdamW(params, lr=1e-3, weight_decay=0.01)
''', '''
[one line changes]{.rotulo}
the loop, the model and the data stay the same

[AdamW]{.rotulo}
Adam with weight decay applied correctly: the default for large models
''', "Changing the optimizer is changing one line.",
    "P3-07. With Adam, weight_decay= mixes the penalty with the per-parameter scaling; AdamW keeps them apart. Exercise 3.B and the integrator use it."))

add("## Comparison of optimizers {.prediccion}\n\n" + prediction(
    "Same MLP, same start, 10 epochs. Which reaches the lowest validation loss?",
    ["SGD, η = 0.01", "SGD + momentum, η = 0.01", "Adam, η = 10⁻³"],
    "Write down your answer. You will check it in notebook 2.5.",
    setup="MLP 784 → 256 → 10, 10 000 images, batches of 64") + notes(
    "P3-08, prediction 5. Real run: SGD 0.49, momentum 0.42, Adam 0.42 — momentum and Adam tie, both far below SGD."))

add("## Learning-rate schedules\n\n" + fig("s02_f44_schedules.svg",
    "Large steps early to move fast, small steps late to settle. Transformers add a short warmup first (exercise 3.A).",
    "P3-09. One schedule taught: cosine. Step and plateau schedules exist; warmup is exercise 3.A and S06."))

add("## The cosine schedule in PyTorch\n\n" + code_fig('''
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
for epoch in range(epochs):
    train_one_epoch(model, loader, optimizer)
    scheduler.step()          # once per epoch, after the batches
''', "s02_f44s_schedules_strip.svg",
    "The scheduler changes η inside the optimizer; call step() once per epoch.",
    "P3-10."))

add("## Guided practice 2.5 · Tasa de aprendizaje y optimizadores {.practica}\n\n" + practice(
    "2.5", "Tasa de aprendizaje y optimizadores", 12,
    ["Three values of η: slow, good, unstable.",
     "Two momentum steps by hand.",
     "SGD → momentum → Adam → Adam + cosine: check your prediction.",
     "*Tu turno:* the largest η that still works for Adam."],
    "sesion_02_5_optimizadores.ipynb", "s02_r06_optimizers.svg") + notes("P3-11."))

add("## Results of the optimizers\n\n" + fig("s02_r06_optimizers.svg",
    "Momentum and Adam reach in 3 epochs what SGD reaches in 10; the cosine schedule adds a last improvement.",
    "P3-12. Notebook 2.5. Final validation loss: SGD 0.49, momentum 0.42, Adam 0.42, Adam + cosine 0.37 (87 %)."))

add("## Choice of activation function\n\n" + fig("s02_f45_activations.svg",
    "Sigmoid and tanh flatten out, and their slope vanishes there; ReLU keeps slope 1. Use ReLU in hidden layers; GELU in Transformers (S06).",
    "P3-13. The output layer has no activation: the loss applies softmax. S01 exercise 3.B compared them on the moons."))

add("## Batch normalization\n\n" + figpanel("s02_f46_batchnorm.svg", '''
[in the model]{.rotulo}
`nn.Linear(784, 256)`<br>
`nn.BatchNorm1d(256)`<br>
`nn.ReLU()`

[train vs eval]{.rotulo}
statistics of the batch in `train()`; stored averages in `eval()`
''', "Standardize each unit over the batch, then let the network learn the scale and shift it needs.",
    "P3-14. One slide; details → Further reading. Exercise 3.C: plain SGD goes from 0.49 to 0.42 with BatchNorm. CNNs in S03 use BatchNorm2d."))

add("## Vanishing and exploding gradients\n\n" + figpanel("s02_f47_gradient_depth.svg", '''
[the problem]{.rotulo}
backpropagation multiplies one factor per layer: the signal can shrink or grow with depth

[what practice does]{.rotulo}
ReLU, PyTorch's default initialization, BatchNorm, residual connections (S03)

[*Para leer más →* D2L §5.4]{.rotulo}
''', "In a deep network with sigmoid the first layers get almost no gradient; with ReLU they still learn.",
    "P3-15. Named, not taught: not in Part A. Link on Further reading."))

add("## Weight initialization\n\n" + figpanel("s02_f48_zero_init.svg", '''
[the problem]{.rotulo}
if all weights start equal, all units compute and learn the same thing

[what PyTorch does]{.rotulo}
`nn.Linear` already starts from small random weights at a scale suited to its size (Kaiming-style)

[*Para leer más →* deeplearning.ai, Initializing neural networks]{.rotulo}
''', "All-zero weights never break the symmetry: the loss stays flat. The default initialization just works.",
    "P3-16. Named, not taught: not in Part A."))

add("## Sanity checks\n\n" + figpanel("s02_r07_overfit_batch.svg", '''
1. the initial loss is ≈ ln C
2. the shapes and the parameter count are what you expect
3. the model memorizes one batch: loss → 0
4. every gradient is finite and non-zero
''', "Seconds of checks before hours of training. Here a softmax put in the model by mistake passes check 1 and fails check 3.",
    "P3-17. Notebook 2.6: the healthy MLP reaches 0.0005 on 64 examples; with the extra softmax the loss cannot go below about 1.46."))

add("## Diagnosing a training run\n\n" + fig("s02_f49_diagnostics.svg",
    "Read the symptom, measure, then change one thing at a time.",
    "P3-18. Adapted from v2 F19, cut to the topics of S01–S02."))

add("## Reproducibility\n\n" + code_panel('''
def una_epoca(semilla=None):
    if semilla is not None:
        torch.manual_seed(semilla)
    modelo = MLP()                          # initial weights
    cargador = DataLoader(..., shuffle=True)  # batch order
    ...
una_epoca(0), una_epoca(0)   # (0.8429, 0.8429)
una_epoca(), una_epoca()     # (0.8410, 0.8564)
''', '''
[a seed fixes]{.rotulo}
the initial weights, the order of the batches, dropout

[still varies]{.rotulo}
some GPU operations, other library versions
''', "Fix the seed before building the model and the DataLoader, and record it with the run.",
    "P3-19. Notebook 2.6, section 8. The integrator logs the seed in MLflow."))

add("## Guided practice 2.6 · Depurar y reproducir {.practica}\n\n" + practice(
    "2.6", "Depurar y reproducir", 12,
    ["The four checks on a healthy MLP.",
     "A planted bug: which check catches it?",
     "Same seed, same number; no seed, different numbers.",
     "*Tu turno:* remove `zero_grad()` — which check catches it?"],
    "sesion_02_6_depurar.ipynb", "s02_r07_overfit_batch.svg") + notes("P3-20."))

add("## Exercises 3.A–3.C\n\n" + exercises([
    ("3.A", "Warmup + cosine", "3A_warmup_coseno", "2.5", "Two epochs of warmup before the cosine schedule."),
    ("3.B", "AdamW", "3B_adamw", "2.5", "Adam → AdamW with weight decay."),
    ("3.C", "BatchNorm", "3C_batchnorm", "2.5", "Add BatchNorm1d to the MLP trained with plain SGD."),
], "P3-21. 3.A and 3.B are adapted from Raschka & Lightning AI, Deep Learning Fundamentals."))

# ---------------------------------------------------------------- closing
add("## Summary: a training recipe\n\n" + fig("s02_f50_recipe.svg",
    "Prepare the data, pick a model and a loss, train with Adam and a schedule, check first, keep the best, then predict.",
    "C-01."))

add('''## Exit question

::: {.salida}
Your validation loss starts rising at epoch 8 while the training loss keeps falling. Name two things you would try, and how you would know which one helped.
:::

[Answer in one or two sentences.]{.pie}
''' + notes("C-02. Discussed in class, not collected."))

add('''## Evaluation event 1

:::: {.tres}
::: {}
[Part A · in class]{.rotulo}
six short questions on figures from real runs · 30 min · individual, no computer · next session
:::
::: {}
[Part B · at home]{.rotulo}
the Covertype integrator: your model, your optimizer, prediction on raw rows · pairs · one week
:::
::: {}
[delivery]{.rotulo}
one private GitHub repo per pair for the whole course, folder `evento1/`
:::
::::

[Details in `evaluations/event_1/README.md`. Only what was taught is asked; named topics are not.]{.pie}
''' + notes("C-03. 40 % Part A, 60 % Part B."))

add('''## Further reading

:::: {.lecturas}
::: {}
**Vanishing gradients and initialization**<br>
[Dive into Deep Learning, §5.4](https://d2l.ai/chapter_multilayer-perceptrons/numerical-stability-and-init.html) · deeplearning.ai, [Initializing neural networks](https://www.deeplearning.ai/ai-notes/initialization/)
:::
::: {}
**The optimizer family**<br>
S. Ruder, [An overview of gradient descent optimization algorithms](https://www.ruder.io/optimizing-gradient-descent/) · Distill, [Why momentum really works](https://distill.pub/2017/momentum/)
:::
::: {}
**Batch normalization**<br>
[Dive into Deep Learning, §8.5](https://d2l.ai/chapter_convolutional-modern/batch-norm.html)
:::
::: {}
**A practical recipe**<br>
A. Karpathy, [A recipe for training neural networks](https://karpathy.github.io/2019/04/25/recipe/)
:::
::::

[*Para leer más*: optional, not evaluated. Several notebooks adapt S. Raschka & Lightning AI, [Deep Learning Fundamentals](https://lightning.ai/courses/deep-learning-fundamentals/).]{.pie}
''' + notes("C-04."))

Path(sys.argv[1]).write_text("\n".join(out))
print("ok", sys.argv[1], sum(1 for o in out if o.startswith("## ")), "slides (+ title)")
