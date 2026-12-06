# SI7011 v3 — Session 01 · Learning

## Slide-by-slide plan (draft)

> **How does a neural network learn?**

Instructor planning document for v3 (rules in `CLAUDE.md`, course map in `v3_plan.md`, look in `style_guide.md`). It fixes the deck, the figures and animations, and the notebook chain before anything is built. Folder: `sessions/01_learning/` (v2 material stays there as reference until v3 is merged).

**Status: draft, revised 2026-12-05** after the instructor's request: S01 opens with the equation of one neuron (weights and bias), goes from one neuron to a layer (w·x → Wx, each row of W is one neuron), and only then ties it to the cost, the learning loop and the gradients. The perceptron is dropped. First built piece: the Quarto pilot of Part 2 (`sessions/01_learning/slides/S01_part2_pilot.qmd` → `.pdf`), waiting for the tablet check.

---

## 0. Promises

S01 is the first session, so no earlier session promises it anything. The table lists what the **later v3 sessions take for granted from S01** (from `v3_plan.md` §3–4). S01 must deliver these, and must not take their topics.

| Later session | Takes for granted from S01 | Delivered in |
|---|---|---|
| S02 Part 1 (softmax + cross-entropy) | a layer gives one score per output (z = W x + b); sigmoid turns one score into a probability; BCE as the loss for two classes | P1-06, P2-02, P2-03, notebooks 1.1–1.3 |
| S02 Part 2–3 (curves, optimizers, schedulers) | the PyTorch loop (forward → loss → backward → step), mini-batches, η as the step size | P2-05 … P2-14, notebook 1.3 (`entrenar_epoca`) |
| S02 Part 3 (choosing an activation, sigmoid vs ReLU) | ReLU and sigmoid exist and look different; the *choice* between them is S02's | P3-04 only shows both shapes |
| S02 named topic (vanishing / exploding gradients) | backprop is a signal that flows back through the layers | P3-09 (one animated slide) |
| S02 named topic (initialization) | weights start somewhere and training moves them | 1.1 sets weights by hand, 1.3–1.4 use PyTorch's default init — no slide |
| S03 (images as tensors), S03–S06 (layer shapes) | tensors and shapes; a layer is W x + b with W of shape (out, in) | P1-05 … P1-09, notebook 1.1 |
| S05 named topic (BPTT) | the backprop picture of P3-09 | P3-09 |
| S02–S06 notebooks | "the same loop as session 01" | notebook 1.3 defines it once; 1.4 reuses it unchanged |

What S01 **does not** cover, so later sessions own it: softmax and multiclass, train/val curves and overfitting, optimizers other than SGD, checkpoints, `Dataset`/`DataLoader` classes of one's own (1.3 only wraps tensors in `TensorDataset`).

---

## 1. What changes from v2

| | v2 S01 | v3 S01 |
|---|---|---|
| Slides | ~70, 5 parts | **40**, 3 parts |
| Display equations | 42 | **7** (list in §4) |
| Notation | L, L_i, J(θ), J_B, δ, ∇L, ℒ | x, ŷ, θ, L, η, φ, σ — everything else in words |
| Regression thread (MSE, residuals, E1) | Part 1 | **cut**: S01 is classification from the first slide (v1 spine: one neuron → logistic regression → MLP) |
| Perceptron and its update rule (v1 L1) | — | **skip**: one sentence of history in the notes of P1-02 |
| One neuron → a layer (w·x → W x) | 2 slides | **the spine of Part 1**: 5 slides, build sequences, notebook 1.1 |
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

### Part 1 · One neuron, then a layer (9)

*So far: nothing. Now: what one neuron computes, and what many neurons compute together.*

| # | Title | Visual | Eq. | Source |
|---|---|---|---|---|
| P1-01 | divider | — | | |
| P1-02 | Learning means fitting a rule to examples, not writing it by hand | data → model → prediction | | F01A (reuse; check labels). Notes: the perceptron (1958) in one sentence |
| P1-03 | A neuron weighs each input, adds them up and adds a bias | build F22: inputs → weights → sum + bias → z → φ; last step fills in numbers (x = (2, 1, −1), w = (0.5, −1, 2), b = 0.5 → z = −1.5) | **1** z = w₁x₁ + w₂x₂ + w₃x₃ + b = w·x + b | new F22 (the neuron drawing for the whole course) |
| P1-04 | The weights tilt the boundary; the bias shifts it | build F23 in the plane (x₁, x₂): the line z = 0 → change w → change b (gray dashed before, teal after) | | new F23 |
| P1-05 | Many neurons read the same input, each with its own weights | build F30: 3 inputs → 3 neurons; neuron 1 lights up with **row 1 of W**, then neuron 2 with row 2, then neuron 3 | | new F30 |
| P1-06 | A layer in one line: each row of W is one neuron | the full product written out: W (3 × 3) times x plus b gives z, row i ↔ neuron i | **2** z = W x + b | F30e (last frame) |
| P1-07 | **P** `nn.Linear(3, 4)`: how many numbers does it learn? | options 7 / 12 / 16 | | — |
| P1-08 | ★ Notebook 1.1 · Una neurona y una capa · 20 min | | | |
| P1-09 | A layer of 4 neurons on 3 inputs learns 16 numbers | `weight.shape == (4, 3)`, `bias.shape == (4,)`; *training means changing these 16 numbers* | | code slide (answers P1-07) |

### Part 2 · Learning by gradient descent (14)

*So far: a layer computes z = W x + b for any W and b. Now: how to find good ones — a cost, its slope, and the loop that repeats.* **Piloted in Quarto** (slides P2-01, -05, -06, -07, -09, -10, -12).


| # | Title | Visual | Eq. | Source |
|---|---|---|---|---|
| P2-01 | divider | — | | |
| P2-02 | A sigmoid turns the score into a probability | build: identity → step → sigmoid, same axes (the v1 sequence) | **3** σ(z) = 1 / (1 + e^(−z)) | new F26 |
| P2-03 | BCE punishes confident mistakes the most | E2 re-rendered: a point crosses the boundary, z → σ(z) → loss | **4** BCE | A02 (relabel: drop L_i) + F05B as poster |
| P2-04 | The cost is the average loss over all examples: one number for every W and b | cost vs one weight on the toy data, real values; θ said in words as "all the weights and biases" | **5** L(θ) = (1/n) Σ loss(ŷᵢ, yᵢ) | new F27 |
| P2-05 | The slope of the loss says which way is downhill | build: point → slope → step | | **F20** (done) |
| P2-06 | Gradient descent: take a small step against the slope | equation, then 1 → 1.4 → 1.72 as fragments | **6** w ← w − η ∂L/∂w | — |
| P2-07 | **P** Which step size reaches the bottom? | η = 0.05 / 0.4 / 1.1 | | — |
| P2-08 | Autograd computes the slope for us | 4 lines of code: `loss.backward()`, `w.grad` = 2(w − 3) | | code slide |
| P2-09 | ★ Notebook 1.2 · Autograd y descenso de gradiente · 20 min | | | |
| P2-10 | Too small crawls, too large bounces | E4 | | A04 (reuse; re-render without the baked-in title) |
| P2-11 | The gradient has one slope per parameter: the same shape as W | build F31: W next to its gradient, row i of the gradient ↔ neuron i; `W.grad.shape == W.shape` | | new F31 (E3's two-weight ending as an optional link) |
| P2-12 | A mini-batch gives a cheap, noisy estimate of the slope | full batch vs mini-batch of 32 | | **R02** (piloted; becomes `resultados_1_3.json`) |
| P2-13 | The PyTorch loop: four lines that repeat | `ŷ = model(x)` → `loss` → `backward()` fills `.grad` for W and b → `step()` moves them | | F16 redrawn without J (new F28) |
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
| P3-06 | A hidden layer is the layer of Part 1, followed by φ | F30e + φ on each output | **7** h = φ(W x + b) | F30 (reuse; replaces F11A) |
| P3-07 | **P** How many hidden units does the half moon need: 1, 2 or 8? | three empty boundary plots | | — |
| P3-08 | The hidden layer bends the space until a line works | E6 | | A06 (reuse) |
| P3-09 | Backprop: `backward()` sends the error signal back and fills a gradient for every W | E10 re-rendered: values forward, "signal" backward, no δ / ∇L labels | | A10 (relabel) |
| P3-10 | ★ Notebook 1.4 · MLP: XOR y media luna · 25 min | | | |
| P3-11 | 1, 2 or 8 hidden units: what you found | boundaries for the three widths | | R04 from `resultados_1_4.json` |
| P3-12 | A trained model is a file: save, load, predict | `torch.save` → `load_state_dict` → `predecir(x_nuevo)` | | code slide |

### Closing (3)

| # | Title | Visual | Source |
|---|---|---|---|
| C-01 | Mental model: layer → cost → gradient → step, repeated | learning loop | F01 (check: θ only) |
| C-02 | Exit question: *Why can't one neuron separate the half moons, and what fixes it?* | — | |
| C-03 | *Para leer más* | links §5 | |

**Count:** 2 + 9 + 14 + 12 + 3 = **40 slides** (the limit; if a slide must go, P2-04 folds into the F20 build), 3 predictions (P1-07, P2-07, P3-07), 4 practice blocks.

---

## 3. Animations and figures

### Manim scenes (this project's `escenas_s01.py` and siblings)

| Scene | v3 | Change |
|---|---|---|
| E1 ParametrosPerdida | **cut** | regression thread is gone |
| E2 PuntajeProbabilidad | P2-03 | relabel L_i → L; keep the three acts (sure hit, sure miss, flip the label) |
| E3 DescensoGradiente | optional link from P2-11 | the 1-D part is now the F20 build; if kept, relabel ∇J → "slope", J → L |
| E4 TasaAprendizaje | P2-10 | as is; drop the baked-in title "Learning rate" (the slide has one) |
| E5 Activacion | P3-03 | first part only (lines add up to a line); the ReLU vs sigmoid ending → F29 still |
| E6 TransformacionEspacio | P3-08 | as is |
| E7 AproximacionReLU | P3-05 | as is |
| E8 CapasTransformanEspacio | **cut** | E6 already makes the point |
| E9 EjemploActivaciones | **cut** | |
| E10 GrafoForwardBackward | P3-09 | relabel: no δ, no ∇L; the backward arrows say "how much this value moved the loss" |
| E11 PerillasGradiente | **cut** | uses J; P2-11 covers it |

Six animations remain on slides (E2, E4, E5, E6, E7, E10) and E3 becomes an optional link, all where motion is the idea. In the PDF each one shows its poster (final frame) without player controls; the video plays from the PC.

### Static figures

- **Reused as is:** F01, F05B, F12B (= E7). F04 and F11A are no longer needed (P1-09 and F30 cover them).
- **Redrawn:** F11 → R03 (real 1.3 boundary instead of three schematic panels whose red/blue clash with the color roles); F16 → F28 (no J); F15 (δ) **cut**; F10 (J_B, L_i) → R02.
- **New, by script** (`make_s01_fYY_<name>.py`, `tools/paleta.py`): F20 slope build (done), F21 course map, F22 neuron build, F23 weights tilt / bias shifts, F26 activations build, F27 cost vs one weight, F29 ReLU vs sigmoid, F30 neurons → rows of W, F31 W and its gradient. F24–F25 (perceptron) dropped.
- **Drawn in the deck from results** (Quarto code chunks reading `resultados_*.json`): R01–R04. If the deck stays in Marp, the same code goes into `make_s01_rXX_*.py` scripts.
- No image-generator figures are needed for S01.

---

## 4. Equations (7 of ≤ 8)

| # | Equation | Slide | Used in notebook |
|---|---|---|---|
| 1 | z = w₁x₁ + w₂x₂ + w₃x₃ + b = w·x + b | P1-03 | 1.1 (by hand, then `w @ x + b`) |
| 2 | z = W x + b | P1-06 | 1.1 (`W @ x + b`, then `nn.Linear`) |
| 3 | σ(z) = 1 / (1 + e^(−z)) | P2-02 | 1.2 |
| 4 | loss = −[y log ŷ + (1 − y) log(1 − ŷ)] | P2-03 | 1.2 (by hand) → 1.3 (`BCEWithLogitsLoss`) |
| 5 | L(θ) = (1/n) Σ loss(ŷᵢ, yᵢ) | P2-04 | 1.2 (`.mean()`), 1.3 (the loss PyTorch returns is already this average) |
| 6 | w ← w − η ∂L/∂w | P2-06 | 1.2 (by hand) → 1.3 (`optimizer.step()`) |
| 7 | h = φ(W x + b) | P3-06 | 1.4 |

Notation stays inside the minimal set: L is the cost (the average); the loss of one example is written as the word *loss*, never L_i.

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
| **1.1 Una neurona y una capa** | — (start) | the slide's numbers, then v1 toy data (2-D) | tensors and shapes; one neuron by hand with the numbers of P1-03 (z = −1.5); `w @ x + b`; three neurons as the rows of W, checked row by row against the by-hand neuron; `nn.Linear(3, 4)`: shapes and parameter count (answers P1-07); copy our W into `nn.Linear` and get the same z; a batch X (n × 3) → `X @ W.T + b` is what PyTorch computes | choose w and b **by hand** for `nn.Linear(2, 1)` so the sign of z separates the toy points — how would a computer find them? (opens Part 2) | — | v1 `what-is-pytorch` (tensors) + new |
| **1.2 Autograd y descenso de gradiente** | the update comes from the **slope computed by autograd**, not from a rule | L(w) = (w − 3)², then the same toy data | tensors and shapes (3 cells); `requires_grad`, `backward()`, check `w.grad` = 2(w − 3); gradient descent by hand with η = 0.05 / 0.4 / 1.1 (answers P2-07); the neuron of 1.1's *Tu turno*, now with sigmoid + BCE averaged over the toy data, trained by hand; `W.grad.shape == W.shape` (P2-11) | change η on the toy data and find the largest one that still converges | loss per step for the three η; cost vs one weight (→ F27) | v1 `automatic-differentiation` (adapt, ~12 cells) |
| **1.3 Regresión logística en PyTorch** | the hand-written update becomes **the PyTorch loop**: `nn.Linear`, `BCEWithLogitsLoss`, `torch.optim.SGD`, `DataLoader` | half moons (`make_moons`, 1 000 points, train/val split) | the loop as a function `entrenar_epoca(modelo, datos, perdida, optimizador)` — the one later sessions call "the loop of session 01"; full batch vs mini-batch of 32 with the same η; boundary on the moons (~85 %: a line is not enough) | change the mini-batch size (8, 128) and compare the curves | loss per update for both runs (→ R02); boundary and accuracy (→ R03) | v1 `logreg-part` / `1_3-LogisticRegression-HalfMoon` (318 → ~140 lines) |
| **1.4 MLP: XOR y media luna** | **a hidden layer + ReLU** between input and output; the loop of 1.3 is unchanged | XOR, then the half moons of 1.3 | 2-2-1 on XOR; 1, 2 and 8 hidden units on the moons (answers P3-07), boundaries next to 1.3's line; **pipeline end**: `torch.save(state_dict)`, reload into a fresh model, `predecir()` on new points | add noise to the moons (`noise=0.35`) and find the smallest width that still gets > 90 % on validation | boundary and accuracy per width (→ R04) | v1 `mlp-pytorch-xor` (206 → ~130 lines) |

**Pipeline thread** (CLAUDE.md asks to insist on it): 1.1 data → layer → scores; 1.2 data → loss → update; 1.3 split → loop → validation accuracy; 1.4 the same plus save → load → predict. Each notebook opens with the same three-box figure (data → training → use) and highlights the box it adds to.

---

## 7. Changes to `v3_plan.md` (made in this conversation)

1. **Notebook 1.4 *Tu turno*:** the course map gave it "the v2 multiclass tabular exercise". Multiclass needs softmax, which is S02 Part 1, so that exercise moves to the *Tu turno* of **2.1** (Fashion-MNIST with DataLoaders), and 1.4 gets the noisy-moons width task above. *To confirm.*
2. **Notebook titles:** 1.1 becomes *Una neurona y una capa* (tensors move here; the perceptron is dropped); 1.2 becomes *Autograd y descenso de gradiente*.
5. **Course map, S01 row and Part 1:** spine is one neuron → layer → logistic regression → MLP; the perceptron is dropped.
3. **§4b:** the two S01 *Para leer más* rows of §5.
4. **§8 Slide tool:** pilot built; the decision waits for your tablet check.

---

## 8. Open questions for S01

1. **Marp or Quarto** — check `S01_part2_pilot.pdf` on the tablet (13 pages: each build step is a page, the animation shows its poster). Things to look at: legibility of plot text at tablet size, whether one page per fragment reads well in your PDF viewer, the look of the theme.
2. **1.4 *Tu turno*** — confirm that the multiclass tabular exercise moves to S02 (§7.1).
3. **F01A** (data → model → prediction) is an image-generator PNG from v2. Keep it, or redraw it by script with the F22 neuron so the course has one drawing style?
4. **Exit question** — one sentence answer, collected how (paper, form)? v2 left it open.
