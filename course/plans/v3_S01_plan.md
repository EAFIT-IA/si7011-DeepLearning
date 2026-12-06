# SI7011 v3 — Session 01 · Learning

## Slide-by-slide plan (draft)

> **How does a neural network learn?**

Instructor planning document for v3 (rules in `CLAUDE.md`, course map in `v3_plan.md`, look in `style_guide.md`). It fixes the deck, the figures and animations, and the notebook chain before anything is built. Folder: `sessions/01_learning/` (v2 material stays there as reference until v3 is merged).

**Status: draft.** First built piece: the Quarto pilot of Part 2 (`sessions/01_learning/slides/S01_part2_pilot.qmd` → `.pdf`), waiting for the tablet check.

---

## 0. Promises

S01 is the first session, so no earlier session promises it anything. The table lists what the **later v3 sessions take for granted from S01** (from `v3_plan.md` §3–4). S01 must deliver these, and must not take their topics.

| Later session | Takes for granted from S01 | Delivered in |
|---|---|---|
| S02 Part 1 (softmax + cross-entropy) | one neuron gives a score; sigmoid turns it into a probability; BCE as the loss for two classes | P2-03, P2-04, notebooks 1.2–1.3 |
| S02 Part 2–3 (curves, optimizers, schedulers) | the PyTorch loop (forward → loss → backward → step), mini-batches, η as the step size | P2-05 … P2-14, notebook 1.3 (`entrenar_epoca`) |
| S02 Part 3 (choosing an activation, sigmoid vs ReLU) | ReLU and sigmoid exist and look different; the *choice* between them is S02's | P3-04 only shows both shapes |
| S02 named topic (vanishing / exploding gradients) | backprop is a signal that flows back through the layers | P3-09 (one animated slide) |
| S02 named topic (initialization) | weights start somewhere and training moves them | 1.1 starts from zeros, 1.3–1.4 use PyTorch's default init — no slide |
| S03 (images as tensors) | tensors, shapes, `requires_grad` | notebook 1.2 |
| S05 named topic (BPTT) | the backprop picture of P3-09 | P3-09 |
| S02–S06 notebooks | "the same loop as session 01" | notebook 1.3 defines it once; 1.4 reuses it unchanged |

What S01 **does not** cover, so later sessions own it: softmax and multiclass, train/val curves and overfitting, optimizers other than SGD, checkpoints, `Dataset`/`DataLoader` classes of one's own (1.3 only wraps tensors in `TensorDataset`).

---

## 1. What changes from v2

| | v2 S01 | v3 S01 |
|---|---|---|
| Slides | ~70, 5 parts | **40**, 3 parts |
| Display equations | 42 | **6** (list in §4) |
| Notation | L, L_i, J(θ), J_B, δ, ∇L, ℒ | x, ŷ, θ, L, η, φ, σ — everything else in words |
| Regression thread (MSE, residuals, E1) | Part 1 | **cut**: S01 is classification from the first slide (v1 spine: perceptron → logistic regression → MLP) |
| Chain rule, δ signals, per-parameter gradients | 6 slides | **one animated slide** (P3-09) + *Para leer más* |
| Notebooks | 1 long tutorial (60 min) + 1 exercise | **4 short worked notebooks**, one change each |

---

## 2. Deck

Skeleton of `style_guide.md` §1. A build sequence counts as one slide. **P** = prediction slide, **★** = practice slide. Figure IDs: existing v2 IDs where reused, **F20+** for new v3 figures, **R0x** for figures drawn in the deck from a notebook's `resultados_*.json`.

### Opening (2)

| # | Title (a claim) | Visual | Source |
|---|---|---|---|
| O-01 | Session 01 · How does a neural network learn? | — | — |
| O-02 | Six sessions, one question each — today: learning | course map, S01 highlighted | new F21 (reused by every deck) |

### Part 1 · A first classifier (9)

*So far: nothing. Now: a model that learns a rule from examples.*

| # | Title | Visual | Eq. | Source |
|---|---|---|---|---|
| P1-01 | divider | — | | |
| P1-02 | Learning means fitting a rule to examples, not writing it by hand | data → model → prediction | | F01A (reuse; check labels) |
| P1-03 | A neuron scores a point with a weighted sum | neuron diagram, build: inputs → weights → sum → output | **1** z = w·x + b | new F22 (the neuron drawing for the whole course) |
| P1-04 | The sign of the score draws a straight line | toy data + boundary z = 0, build: points → line → the two sides | | new F23 (v1 `perceptron_toydata`) |
| P1-05 | The perceptron moves the line only when it makes a mistake | build of 3 frames from a real run: a misclassified point, the update, the new line | **2** w ← w + (y − ŷ) x | new F24 (from `resultados_1_1.json`) |
| P1-06 | **P** Will the perceptron stop on these two datasets? | left: separable toy data · right: XOR points; options *both / only left / neither* | | new F25 |
| P1-07 | Training changes the weights; inference only uses them | training vs inference | | F04 (reuse) |
| P1-08 | ★ Notebook 1.1 · Perceptrón a mano · 20 min | | | |
| P1-09 | When no line exists, the perceptron never stops | errors per epoch: toy data → 0, XOR → oscillates | | R01 from `resultados_1_1.json` |

### Part 2 · Learning by gradient descent (14)

*So far: a neuron that draws a line and a rule that fixes mistakes. Now: a smooth score, a loss, and a way to go downhill on it.* **Piloted in Quarto** (slides P2-01, -05, -06, -07, -09, -10, -12).

| # | Title | Visual | Eq. | Source |
|---|---|---|---|---|
| P2-01 | divider | — | | |
| P2-02 | A sigmoid turns the score into a probability | build: identity → step → sigmoid, same axes (the v1 sequence) | **3** σ(z) = 1 / (1 + e^(−z)) | new F26 |
| P2-03 | BCE punishes confident mistakes the most | E2 re-rendered: a point crosses the boundary, z → σ(z) → loss | **4** BCE | A02 (relabel: drop L_i) + F05B as poster |
| P2-04 | The loss is one number for every choice of weights | loss vs one weight on the toy data, real values | | new F27 |
| P2-05 | The slope of the loss says which way is downhill | build: point → slope → step | | **F20** (done) |
| P2-06 | Gradient descent: take a small step against the slope | equation, then 1 → 1.4 → 1.72 as fragments | **5** w ← w − η ∂L/∂w | — |
| P2-07 | **P** Which step size reaches the bottom? | η = 0.05 / 0.4 / 1.1 | | — |
| P2-08 | Autograd computes the slope for us | 4 lines of code: `loss.backward()`, `w.grad` = 2(w − 3) | | code slide |
| P2-09 | ★ Notebook 1.2 · Autograd y descenso de gradiente · 20 min | | | |
| P2-10 | Too small crawls, too large bounces | E4 | | A04 (reuse; re-render without the baked-in title) |
| P2-11 | With many weights, every step goes downhill on all of them at once | E3, last part only (two weights, level curves) | | A03 re-rendered: ∇J → "slope", J → L |
| P2-12 | A mini-batch gives a cheap, noisy estimate of the slope | full batch vs mini-batch of 32 | | **R02** (piloted; becomes `resultados_1_3.json`) |
| P2-13 | The PyTorch loop: four lines that repeat | `ŷ = model(x)` → `loss` → `backward()` → `step()`, next to the drawing of P2-05 | | F16 redrawn without J (new F28) |
| P2-14 | ★ Notebook 1.3 · Regresión logística en PyTorch · 25 min | | | |

### Part 3 · Going nonlinear (12)

*So far: one neuron learns a straight line with gradient descent. Now: curved boundaries.*

| # | Title | Visual | Eq. | Source |
|---|---|---|---|---|
| P3-01 | divider | — | | |
| P3-02 | No straight line separates the half moons | the 1.3 boundary on the moons, its accuracy | | R03 from `resultados_1_3.json` (replaces F11) |
| P3-03 | Stacking linear layers still gives a straight line | E5, first part (three lines add up to a line) | | A05 (relabel) |
| P3-04 | ReLU keeps positives and zeros out negatives | ReLU and sigmoid side by side | | new F29 |
| P3-05 | A sum of ReLUs can draw a curve | E7 | | A07/F12B (reuse). *Named*: universal approximation → link |
| P3-06 | A hidden layer is many neurons side by side, then φ | neuron → layer | **6** h = φ(W x + b) | F11A (reuse) |
| P3-07 | **P** How many hidden units does the half moon need: 1, 2 or 8? | three empty boundary plots | | — |
| P3-08 | The hidden layer bends the space until a line works | E6 | | A06 (reuse) |
| P3-09 | Backprop: the error signal flows back through the same graph | E10 re-rendered: values forward, "signal" backward, no δ / ∇L labels | | A10 (relabel) |
| P3-10 | ★ Notebook 1.4 · MLP: XOR y media luna · 25 min | | | |
| P3-11 | 1, 2 or 8 hidden units: what you found | boundaries for the three widths | | R04 from `resultados_1_4.json` |
| P3-12 | A trained model is a file: save, load, predict | `torch.save` → `load_state_dict` → `predecir(x_nuevo)` | | code slide |

### Closing (3)

| # | Title | Visual | Source |
|---|---|---|---|
| C-01 | Mental model: score → loss → slope → step, repeated | learning loop | F01 (check: θ only) |
| C-02 | Exit question: *Why can't one neuron separate the half moons, and what fixes it?* | — | |
| C-03 | *Para leer más* | links §5 | |

**Count:** 2 + 9 + 14 + 12 + 3 = **40 slides** (the limit; if a slide must go, P2-04 folds into the F20 build), 3 predictions (P1-06, P2-07, P3-07), 4 practice blocks.

---

## 3. Animations and figures

### Manim scenes (this project's `escenas_s01.py` and siblings)

| Scene | v3 | Change |
|---|---|---|
| E1 ParametrosPerdida | **cut** | regression thread is gone |
| E2 PuntajeProbabilidad | P2-03 | relabel L_i → L; keep the three acts (sure hit, sure miss, flip the label) |
| E3 DescensoGradiente | P2-11 | keep only the two-weight ending; ∇J → "slope", J → L. The 1-D part is now the F20 build |
| E4 TasaAprendizaje | P2-10 | as is; drop the baked-in title "Learning rate" (the slide has one) |
| E5 Activacion | P3-03 | first part only (lines add up to a line); the ReLU vs sigmoid ending → F29 still |
| E6 TransformacionEspacio | P3-08 | as is |
| E7 AproximacionReLU | P3-05 | as is |
| E8 CapasTransformanEspacio | **cut** | E6 already makes the point |
| E9 EjemploActivaciones | **cut** | |
| E10 GrafoForwardBackward | P3-09 | relabel: no δ, no ∇L; the backward arrows say "how much this value moved the loss" |
| E11 PerillasGradiente | **cut** | uses J; P2-11 covers it |

Six animations remain, all where motion is the idea. In the PDF each one shows its poster (final frame) without player controls; the video plays from the PC.

### Static figures

- **Reused as is:** F01, F04, F05B, F11A, F12B (= E7).
- **Redrawn:** F11 → R03 (real 1.3 boundary instead of three schematic panels whose red/blue clash with the color roles); F16 → F28 (no J); F15 (δ) **cut**; F10 (J_B, L_i) → R02.
- **New, by script** (`make_s01_fYY_<name>.py`, `tools/paleta.py`): F20 (done), F21 course map, F22 neuron, F23–F25 perceptron, F26 activations build, F27 loss vs weight, F29 ReLU vs sigmoid.
- **Drawn in the deck from results** (Quarto code chunks reading `resultados_*.json`): R01–R04. If the deck stays in Marp, the same code goes into `make_s01_rXX_*.py` scripts.
- No image-generator figures are needed for S01.

---

## 4. Equations (6 of ≤ 8)

| # | Equation | Slide | Used in notebook |
|---|---|---|---|
| 1 | z = w·x + b | P1-03 | 1.1 (by hand), 1.3 (`nn.Linear`) |
| 2 | w ← w + (y − ŷ) x | P1-05 | 1.1 |
| 3 | σ(z) = 1 / (1 + e^(−z)) | P2-02 | 1.2 |
| 4 | L = −[y log ŷ + (1 − y) log(1 − ŷ)] | P2-03 | 1.2 (by hand) → 1.3 (`BCEWithLogitsLoss`) |
| 5 | w ← w − η ∂L/∂w | P2-06 | 1.2 (by hand) → 1.3 (`optimizer.step()`) |
| 6 | h = φ(W x + b) | P3-06 | 1.4 |

---

## 5. *Para leer más* (C-03)

v3 S01 names two topics without teaching them:

| Named, not taught | Slide | Link |
|---|---|---|
| Backpropagation step by step (chain rule, gradients per weight) | P3-09 | [3Blue1Brown — What is backpropagation really doing?](https://3blue1brown.com/lessons/backpropagation) and [Backpropagation calculus](https://3blue1brown.com/lessons/backpropagation-calculus) · [D2L §5.3 Forward Propagation, Backward Propagation, and Computational Graphs](https://d2l.ai/chapter_multilayer-perceptrons/backprop.html) |
| Universal approximation (why sums of ReLUs can draw any curve) | P3-05 | [3Blue1Brown — Neural networks series](https://3blue1brown.com/neural-networks) (chapter 1 for intuition) |

Add these to `v3_plan.md` §4b. (Nielsen's *Neural Networks and Deep Learning*, the usual link for the visual proof of universal approximation, is no longer online.)

---

## 6. Notebooks

Each notebook adds **one** change to the previous one. ≤ 15 code cells, ≤ ~150 lines, < 10 min on a T4 (all four run on CPU in < 2 min). Spanish, comments that point to the slide (`# P2-06: w ← w − η ∂L/∂w`), Colab / Kaggle / Lightning badges. Each one saves a `resultados_1_X.json` that a slide figure reads.

| Notebook | The one change | Data | Worked content | *Tu turno* | Saves | From |
|---|---|---|---|---|---|---|
| **1.1 Perceptrón a mano** | — (start) | v1 toy data (2-D, separable) | numpy perceptron: score, prediction, update rule, boundary after each epoch, errors per epoch | run it on the four XOR points: does it stop? (answers P1-06) | errors per epoch, toy and XOR; boundary per epoch (→ F24, R01) | v1 `perceptron.ipynb` (26 → ~10 cells) |
| **1.2 Autograd y descenso de gradiente** | the update comes from the **slope computed by autograd**, not from a rule | L(w) = (w − 3)², then the same toy data | tensors and shapes (3 cells); `requires_grad`, `backward()`, check `w.grad` = 2(w − 3); gradient descent by hand with η = 0.05 / 0.4 / 1.1 (answers P2-07); one neuron + sigmoid + BCE on the toy data, still by hand | change η on the toy data and find the largest one that still converges | loss per step for the three η | v1 `what-is-pytorch` + `automatic-differentiation` (merged, 26 → ~12 cells) |
| **1.3 Regresión logística en PyTorch** | the hand-written update becomes **the PyTorch loop**: `nn.Linear`, `BCEWithLogitsLoss`, `torch.optim.SGD`, `DataLoader` | half moons (`make_moons`, 1 000 points, train/val split) | the loop as a function `entrenar_epoca(modelo, datos, perdida, optimizador)` — the one later sessions call "the loop of session 01"; full batch vs mini-batch of 32 with the same η; boundary on the moons (~85 %: a line is not enough) | change the mini-batch size (8, 128) and compare the curves | loss per update for both runs (→ R02); boundary and accuracy (→ R03) | v1 `logreg-part` / `1_3-LogisticRegression-HalfMoon` (318 → ~140 lines) |
| **1.4 MLP: XOR y media luna** | **a hidden layer + ReLU** between input and output; the loop of 1.3 is unchanged | XOR, then the half moons of 1.3 | 2-2-1 on XOR; 1, 2 and 8 hidden units on the moons (answers P3-07), boundaries next to 1.3's line; **pipeline end**: `torch.save(state_dict)`, reload into a fresh model, `predecir()` on new points | add noise to the moons (`noise=0.35`) and find the smallest width that still gets > 90 % on validation | boundary and accuracy per width (→ R04) | v1 `mlp-pytorch-xor` (206 → ~130 lines) |

**Pipeline thread** (CLAUDE.md asks to insist on it): 1.1 data → rule; 1.2 data → loss → update; 1.3 split → loop → validation accuracy; 1.4 the same plus save → load → predict. Each notebook opens with the same three-box figure (data → training → use) and highlights the box it adds to.

---

## 7. Changes to `v3_plan.md` (made in this conversation)

1. **Notebook 1.4 *Tu turno*:** the course map gave it "the v2 multiclass tabular exercise". Multiclass needs softmax, which is S02 Part 1, so that exercise moves to the *Tu turno* of **2.1** (Fashion-MNIST with DataLoaders), and 1.4 gets the noisy-moons width task above. *To confirm.*
2. **Notebook titles:** 1.2 becomes *Autograd y descenso de gradiente* (it now holds the gradient-descent experiment, not just tensors).
3. **§4b:** the two S01 *Para leer más* rows of §5.
4. **§8 Slide tool:** pilot built; the decision waits for your tablet check.

---

## 8. Open questions for S01

1. **Marp or Quarto** — check `S01_part2_pilot.pdf` on the tablet (13 pages: each build step is a page, the animation shows its poster). Things to look at: legibility of plot text at tablet size, whether one page per fragment reads well in your PDF viewer, the look of the theme.
2. **1.4 *Tu turno*** — confirm that the multiclass tabular exercise moves to S02 (§7.1).
3. **F01A** (data → model → prediction) is an image-generator PNG from v2. Keep it, or redraw it by script with the F22 neuron so the course has one drawing style?
4. **Exit question** — one sentence answer, collected how (paper, form)? v2 left it open.
