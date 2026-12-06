# SI7011 v3 — Session 01 · Learning

## Slide-by-slide plan (draft)

> **How does a neural network learn?**

Instructor planning document for v3 (rules in `CLAUDE.md`, course map in `v3_plan.md`, look in `style_guide.md`). It fixes the deck, the figures and animations, and the notebooks before anything is built. Folder: `sessions/01_learning/` (v2 material stays there as reference until v3 is merged).

**Status: draft, revision 3 (2026-12-05).**
- Rev. 2: S01 opens with one neuron (weights and bias), goes to a layer (w·x → W x, each row of W is a neuron), then cost, loop and gradients. Perceptron dropped.
- Rev. 3: a 4-hour session needs more than 40 slides. **~2 h lecture + ~2 h practice, 70 slides, 6 worked notebooks + 3 exercise notebooks** (solutions public). Density rules unchanged: one idea per slide, ≤ 25 words, ≤ 8 equations.
- Built so far: Opening + Part 1 of rev. 2 (`slides/S01_v3_slides.qmd`), Part 2 pilot (`slides/S01_part2_pilot.qmd`); both get the new slides of rev. 3.

---

## 0. Promises

S01 is the first session, so no earlier session promises it anything. The table lists what the **later v3 sessions take for granted from S01**. S01 must deliver these, and must not take their topics.

| Later session | Takes for granted from S01 | Delivered in |
|---|---|---|
| S02 Part 1 (softmax + cross-entropy) | a layer gives one score per output (z = W x + b); sigmoid turns one score into a probability; BCE for two classes | P1-14, P2-02 … P2-06, notebooks 1.2–1.4 |
| S02 Part 2–3 (curves, optimizers, schedulers) | the PyTorch loop, mini-batches and epochs, η as the step size, a validation split | P2-10 … P2-22, notebook 1.4 (`entrenar_epoca`) |
| S02 Part 3 (choosing an activation) | ReLU, sigmoid and tanh exist and look different; the *choice* between them is S02's | P3-05 shows the shapes only |
| S02 named topics (vanishing gradients, initialization) | backprop is a signal that flows back through the layers; weights start somewhere and training moves them | P3-14; notebooks 1.1–1.2 set weights by hand, 1.4–1.6 use PyTorch's default init |
| S03 (images as tensors), S03–S06 (layer shapes) | tensors and shapes; a layer is W x + b with W of shape (out, in); a batch is X Wᵀ + b | P1-04, P1-13 … P1-20, notebooks 1.1–1.2 |
| S05 named topic (BPTT) | the backprop picture | P3-14 |
| S02–S06 notebooks | "the same loop as session 01"; save → load → predict | notebook 1.4 defines the loop; 1.6 the end of the pipeline |

What S01 **does not** cover, so later sessions own it: softmax and multiclass, train/val curves and overfitting, optimizers other than SGD, checkpoints of the best model, custom `Dataset` classes (S01 only wraps tensors in `TensorDataset`).

---

## 1. What changes from v2

| | v2 S01 | v3 S01 |
|---|---|---|
| Time | 4 h | 4 h: 3 parts × (~40 min slides + ~40 min notebooks) |
| Slides | ~70, 5 parts | **70**, 3 parts, one idea per slide |
| Display equations | 42 | **8** (§4) |
| Notation | L, L_i, J(θ), J_B, δ, ∇L, ℒ | x, ŷ, θ, L, η, φ, σ — everything else in words |
| Regression thread (MSE, residuals, E1) | Part 1 | **cut**: S01 is classification from the first slide |
| Perceptron and its update rule | — | **skip**: one historical slide (P1-05) |
| One neuron → a layer (w·x → W x, batches) | 2 slides | **the spine of Part 1** (12 slides, 2 notebooks, 1 exercise) |
| Chain rule, δ signals, per-parameter gradients | 6 slides | computational graph + autograd (2 slides), backprop as one animated slide + *Para leer más* |
| Notebooks | 1 long tutorial (60 min) + 1 exercise | **6 short worked notebooks + 3 exercises** with solutions |

---

## 2. Deck

Skeleton of `style_guide.md` §1. Titles are academic noun phrases; the takeaway of each slide goes in its caption. A build sequence counts as one slide. **P** = prediction slide, **★** = guided practice, **✎** = exercise. Figure IDs: v2 IDs where reused, **F20+** new scripted figures, **R0x** drawn in the deck from a notebook's `resultados_*.json`, **Ex** = Manim scene. ✓ = already built.

### Opening (3)

| # | Title | Visual and caption | Source |
|---|---|---|---|
| O-01 ✓ | Session 01 · Learning | subtitle: the guiding question | — |
| O-02 ✓ | Course overview | the six sessions, S01 highlighted | HTML (theme `.mapa`) |
| O-03 | Session outline | the three parts with times: Part 1 0:00–1:20 · break · Part 2 1:30–2:50 · Part 3 2:50–4:00 | HTML |

### Part 1 · The neuron and the linear layer (21) · ~80 min

*So far: nothing yet. Now: what one neuron computes, and what many neurons compute together.*

| # | Title | Visual and caption | Eq. | Source |
|---|---|---|---|---|
| P1-01 ✓ | divider · The neuron and the linear layer | — | | |
| P1-02 ✓ | Learning from examples | build F32: examples → model with unknown θ → predictions next to targets | | F32 |
| P1-03 | Supervised learning: terminology | an annotated table: *example*, *features* x, *target* y, *prediction* ŷ; classification vs regression in one line | | new F33 |
| P1-04 | Data as tensors | scalar → vector → matrix → batch, with shapes; a dataset is X of shape (n, d) and y of shape (n,) | | new F34 |
| P1-05 | Historical note: from the perceptron to deep learning | timeline: perceptron (1958) · XOR limits (1969) · backpropagation (1986) · AlexNet (2012) · Transformer (2017) | | new F35 |
| P1-06 ✓ | The artificial neuron | build F22 a–d: inputs → weights → sum + bias → z → φ | **1** z = w₁x₁ + w₂x₂ + w₃x₃ + b = w·x + b | F22 |
| P1-07 | Worked example: the score of a neuron | F22e; the class computes z before the reveal (z = −1.5) | | F22e (split from P1-06) |
| P1-08 | The dot product | w·x is large when x points like w, zero when orthogonal, negative when opposed (three arrows) | | new F36 |
| P1-09 ✓ | Weights and bias | build F23: w rotates the boundary, b translates it | | F23 |
| P1-10 | The decision boundary | z = 0 is a line in 2-D, a plane in 3-D, a hyperplane in d dimensions; the toy data with a hand-chosen boundary | | new F37 |
| P1-11 | **P** Classification by a single neuron | given w, b and three points: which are classified as positive? | | — |
| P1-12 | ★ Guided practice 1.1 · The artificial neuron · 12 min | | | |
| P1-13 ✓ | From one neuron to a layer | build F30 a–d: neuron i lights up with row i of W | | F30 |
| P1-14 ✓ | Matrix form of a layer | F30e; one neuron → a layer | **2** z = W x + b | F30e |
| P1-15 | Dimensions of a layer | blocks with shapes: W (m × d) · x (d) + b (m) = z (m) | | new F38 |
| P1-16 | Processing a batch | X (n × d) times Wᵀ (d × m) plus b gives Z (n × m): one row per example, one column per neuron | **3** Z = X Wᵀ + b | new F39 |
| P1-17 | The linear layer in PyTorch | `nn.Linear(3, 4)` applied to a batch of 5 examples → shape (5, 4) | | code |
| P1-18 | **P** Parameters of a linear layer | `nn.Linear(3, 4)`: 7, 12 or 16? | | ✓ built |
| P1-19 | ★ Guided practice 1.2 · The linear layer · 12 min | | | |
| P1-20 ✓ | Parameter count of `nn.Linear` | `weight.shape == (4, 3)`, 16 parameters | | code |
| P1-21 | ✎ Exercise 1 · A linear layer by hand · 15 min | | | |

### Part 2 · Learning by gradient descent (24) · ~80 min

*So far: a layer computes z = W x + b for any W and b. Now: how to find good ones — a cost, its slope, and the loop that repeats.* Piloted in Quarto: P2-01, -09, -10, -11, -14, -15, -18.

| # | Title | Visual and caption | Eq. | Source |
|---|---|---|---|---|
| P2-01 ✓ | divider · Learning by gradient descent | — | | |
| P2-02 | The sigmoid function | build: identity → step → sigmoid on the same axes (the v1 sequence); σ(0) = 0.5, range (0, 1) | **4** σ(z) = 1 / (1 + e^(−z)) | new F26 |
| P2-03 | Logistic regression | the F22 neuron with σ as its activation: ŷ is the probability of class 1; ŷ > 0.5 ⇔ z > 0 | | F22 variant (F40) |
| P2-04 | Accuracy as a training criterion | accuracy vs one weight on the toy data is a staircase: zero slope almost everywhere | | new F41 (real values) |
| P2-05 | Binary cross-entropy | build: the loss for y = 1 and for y = 0 as functions of ŷ → equation | **5** loss = −[y log ŷ + (1 − y) log(1 − ŷ)] | F05B + eq |
| P2-06 | Confident errors | E2: a point crosses the boundary; z → σ(z) → loss | | E2 (relabel) |
| P2-07 | The cost function | the average loss over the n examples; θ = all weights and biases | **6** L(θ) = (1/n) Σ loss(ŷᵢ, yᵢ) | — |
| P2-08 | The cost as a function of the parameters | the cost vs one weight (curve) and vs (w, b) (contours), toy data | | new F27 |
| P2-09 ✓ | The derivative as local slope | build F20: point → slope → step | | F20 |
| P2-10 ✓ | Gradient descent | equation, then 1 → 1.4 → 1.72 as fragments | **7** w ← w − η ∂L/∂w | — |
| P2-11 ✓ | **P** Effect of the learning rate | η = 0.05 / 0.4 / 1.1 | | — |
| P2-12 | The computational graph | x, w, b → z → σ → loss, values written on the nodes (forward pass) | | new F42 |
| P2-13 | Automatic differentiation | the same graph read backwards; `requires_grad`, `loss.backward()`, `w.grad` | | F42 + code |
| P2-14 ✓ | ★ Guided practice 1.3 · Automatic differentiation · 12 min | | | |
| P2-15 ✓ | Learning-rate regimes | E4 | | E4 |
| P2-16 | The gradient of a layer | build F31: W next to its gradient, row i ↔ neuron i; `W.grad.shape == W.shape` | | new F31 |
| P2-17 | Gradient descent in two parameters | E3, two-weight ending: steps across the contours of the cost | | E3 (relabel) |
| P2-18 ✓ | Mini-batch gradient descent | full batch vs mini-batch of 32, same η; caption defines *batch*, *iteration*, *epoch* | | R02 |
| P2-19 | **P** Effect of the batch size | batch 8 vs 128: which curve is noisier, which reaches a lower cost per epoch? | | — (answered in Exercise 2) |
| P2-20 | The training loop in PyTorch | `ŷ = model(x)` → `loss` → `backward()` fills `.grad` → `step()` moves W and b | | new F28 (F16 without J) |
| P2-21 | Training and validation data | the model is judged on examples it did not train on; split before training | | new F43 |
| P2-22 | ★ Guided practice 1.4 · Logistic regression in PyTorch · 12 min | | | |
| P2-23 | Results on the half moons | boundary and validation accuracy of 1.4 (≈ 85 %): a line is not enough | | R03 |
| P2-24 | ✎ Exercise 2 · Banknote authentication · 15 min | | | |

### Part 3 · Nonlinear models (19) · ~70 min

*So far: one neuron learns a straight boundary with gradient descent. Now: curved boundaries, and a trained model you can use.*

| # | Title | Visual and caption | Eq. | Source |
|---|---|---|---|---|
| P3-01 | divider · Nonlinear models | — | | |
| P3-02 | The XOR problem | four points no line separates; Minsky & Papert (1969) | | new F44 |
| P3-03 | Composition of linear layers | E5, first part: linear after linear is still linear | | E5 (relabel) |
| P3-04 | Activation functions | ReLU, sigmoid and tanh, same axes | | new F29 |
| P3-05 | The ReLU unit as a building block | two shifted ReLUs and their sum | | F12A (reuse) |
| P3-06 | Approximation with ReLU units | E7 (*named*: universal approximation → link) | | E7 |
| P3-07 | The hidden layer | F30e followed by φ on each output | **8** h = φ(W x + b) | F30 variant |
| P3-08 | The multilayer perceptron | 2 → 8 → 1 with the shape of every W and b and the parameter count | | new F45 |
| P3-09 | The multilayer perceptron in PyTorch | `nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 1))` | | code |
| P3-10 | **P** Width of the hidden layer | how many hidden units does the half moon need: 1, 2 or 8? | | — |
| P3-11 | Hidden representations | E6: the hidden layer bends the space until a line separates the classes | | E6 |
| P3-12 | Successive transformations of the input space | E8: each layer of a deeper network bends the space again | | E8 (restored) |
| P3-13 | Backpropagation | E10: values forward, the error signal backward; `backward()` fills a gradient for every W | | E10 (relabel) |
| P3-14 | ★ Guided practice 1.5 · MLP on XOR and the half moons · 12 min | | | |
| P3-15 | Effect of hidden-layer width | boundaries and validation accuracy for 1, 2 and 8 units | | R04 |
| P3-16 | From training to prediction | the pipeline: data → training → saved model → prediction on new inputs | | new F46 |
| P3-17 | Saving and loading a model | `torch.save(state_dict)` → new model → `load_state_dict` → `predecir(x_nuevo)` | | code |
| P3-18 | ★ Guided practice 1.6 · From training to prediction · 12 min | | | |
| P3-19 | ✎ Exercise 3 · An MLP on tabular data · 15 min | | | |

### Closing (3)

| # | Title | Visual | Source |
|---|---|---|---|
| C-01 | Summary: the learning loop | layer → cost → gradient → step, repeated | F01 (check: θ only) |
| C-02 | Exit question | *Why can a single neuron not separate the half moons, and what changes with a hidden layer?* | |
| C-03 | Further reading (*Para leer más*) | links §5 | |

**Count:** 3 + 21 + 24 + 19 + 3 = **70 slides**; 5 predictions (P1-11, P1-18, P2-11, P2-19, P3-10); 6 guided practices; 3 exercises. In the PDF, with build steps as pages, roughly 110–120 pages.

---

## 3. Animations and figures

### Manim scenes (`figures/escenas_s01.py` and siblings)

| Scene | v3 slide | Change |
|---|---|---|
| E1 ParametrosPerdida | **cut** | the regression thread is gone |
| E2 PuntajeProbabilidad | P2-06 | relabel L_i → loss; keep the three acts (sure hit, sure miss, flip the label) |
| E3 DescensoGradiente | P2-17 | two-weight ending only (the 1-D part is the F20 build); relabel ∇J → gradient, J → L |
| E4 TasaAprendizaje | P2-15 | as is; drop the baked-in title |
| E5 Activacion | P3-03 | first part only; the ReLU vs sigmoid ending → F29 still |
| E6 TransformacionEspacio | P3-11 | as is |
| E7 AproximacionReLU | P3-06 | as is |
| E8 CapasTransformanEspacio | P3-12 | **restored** (room in the 70-slide deck) |
| E9 EjemploActivaciones | **cut** | |
| E10 GrafoForwardBackward | P3-13 | relabel: no δ, no ∇L |
| E11 PerillasGradiente | **cut** | P2-16 and P2-17 cover it |

Eight animations. In the PDF each one shows its poster without player controls; the video plays from the PC.

### Static figures

- **Built (rev. 2):** F20, F22, F23, F30, F32.
- **Reused:** F01, F05B, F12A.
- **New, by script** (`make_s01_fYY_<name>.py`, `tools/paleta.py`, `tools/diagramas.py`): F26 sigmoid build, F27 cost vs parameters, F28 training loop, F29 activations, F31 gradient of a layer, F33 terminology, F34 tensors, F35 timeline, F36 dot product, F37 decision boundary, F38 layer dimensions, F39 batch product, F40 logistic neuron, F41 accuracy staircase, F42 computational graph, F43 train/validation split, F44 XOR, F45 MLP shapes, F46 pipeline.
- **Drawn from results:** R02 (1.4 mini-batch), R03 (1.4 boundary), R04 (1.5 widths).
- **Cut from v2:** F01A (→ F32), F04, F10 (→ R02), F11 (→ R03), F11A (→ F30), F15 (δ), F16 (→ F28).
- No image-generator figures are needed for S01.

---

## 4. Equations (8 of ≤ 8)

| # | Equation | Slide | Used in notebook |
|---|---|---|---|
| 1 | z = w₁x₁ + w₂x₂ + w₃x₃ + b = w·x + b | P1-06 | 1.1 |
| 2 | z = W x + b | P1-14 | 1.2 |
| 3 | Z = X Wᵀ + b | P1-16 | 1.2, Exercise 1 |
| 4 | σ(z) = 1 / (1 + e^(−z)) | P2-02 | 1.3 |
| 5 | loss = −[y log ŷ + (1 − y) log(1 − ŷ)] | P2-05 | 1.3 → 1.4 (`BCEWithLogitsLoss`) |
| 6 | L(θ) = (1/n) Σ loss(ŷᵢ, yᵢ) | P2-07 | 1.3 (`.mean()`), 1.4 |
| 7 | w ← w − η ∂L/∂w | P2-10 | 1.3 → 1.4 (`optimizer.step()`) |
| 8 | h = φ(W x + b) | P3-07 | 1.5 |

L is the cost (the average); the loss of one example is the word *loss*, never L_i.

---

## 5. *Para leer más* (C-03)

| Named, not taught | Slide | Link |
|---|---|---|
| Backpropagation step by step (chain rule, gradients per weight) | P3-13 | [3Blue1Brown — What is backpropagation really doing?](https://3blue1brown.com/lessons/backpropagation) and [Backpropagation calculus](https://3blue1brown.com/lessons/backpropagation-calculus) · [D2L §5.3 Forward Propagation, Backward Propagation, and Computational Graphs](https://d2l.ai/chapter_multilayer-perceptrons/backprop.html) |
| Universal approximation | P3-06 | [3Blue1Brown — Neural networks series](https://3blue1brown.com/neural-networks) |

---

## 6. Notebooks

Per part: two worked notebooks (~12 min each) and one exercise notebook (~15 min). Each worked notebook adds **one** change to the previous one. All ≤ 15 code cells, ≤ ~150 lines, CPU in < 2 min. Spanish, comments that point to the slide (`# P2-10: w ← w − η ∂L/∂w`), Colab / Kaggle / Lightning badges.

**Files:** `sessions/01_learning/notebooks/sesion_01_X_<tema>.ipynb` (worked), `sesion_01_ejercicio_X_<tema>.ipynb` (exercise), `soluciones/sesion_01_ejercicio_X_<tema>_solucion.ipynb`.

### Part 1

| Notebook | The one change | Data | Content | Answers | From |
|---|---|---|---|---|---|
| **1.1 La neurona artificial** | — (start) | the slide's numbers, then 2-D toy data | tensors and shapes; the neuron of P1-06 by hand (z = −1.5); `w @ x + b`; the dot product for aligned / orthogonal / opposed vectors; a hand-chosen boundary drawn over the toy data; which points are positive. *Tu turno*: move w and b until the boundary separates the toy data | P1-11 | v1 `what-is-pytorch` (tensors) + new |
| **1.2 La capa lineal** | **many neurons at once**: rows of W | same toy data | three neurons as the rows of W, checked against 1.1 row by row; a batch: `X @ W.T + b` with its shapes; `nn.Linear(3, 4)`: shapes, parameter count, copy our W in and get the same Z. *Tu turno*: `nn.Linear(784, 10)` — how many parameters? | P1-18 | new |
| ✎ **Ejercicio 1 · Una capa lineal a mano** | | toy data | TODO 1: write `capa(X, W, b)` for a batch; TODO 2: check it against `nn.Linear` with copied weights; TODO 3: choose W (2 × 2) and b by hand so that each neuron draws one of two given boundaries; TODO 4: count the parameters of three layers | | new |

### Part 2

| Notebook | The one change | Data | Content | Answers | From |
|---|---|---|---|---|---|
| **1.3 Autograd y descenso de gradiente** | the parameters **learn**: autograd gives the slope, the update moves them | L(w) = (w − 3)², then the toy data | `requires_grad`, `backward()`, `w.grad` = 2(w − 3); gradient descent by hand with η = 0.05 / 0.4 / 1.1; the 1.1 neuron with σ and the BCE cost, trained by hand; `W.grad.shape == W.shape`. *Tu turno*: the largest η that still converges on the toy data | P2-11 | v1 `automatic-differentiation` (adapt) |
| **1.4 Regresión logística en PyTorch** | the hand-written update becomes **the PyTorch loop** | half moons (`make_moons`, 1 000 points, train/validation split) | `nn.Linear`, `BCEWithLogitsLoss`, `torch.optim.SGD`, `DataLoader`; the loop as `entrenar_epoca(...)`, reused by every later notebook; full batch vs mini-batch of 32; validation accuracy (≈ 85 %); saves `resultados_1_4.json` (→ R02, R03). *Tu turno*: batch of 8 and of 128 | — | v1 `logreg-part` / `1_3-LogisticRegression-HalfMoon` |
| ✎ **Ejercicio 2 · Autenticación de billetes** | | banknote authentication (4 features, 1 372 rows; the v1 exercise data) | the 1.4 loop on a new dataset: TODO 1 split and standardize; TODO 2 define the model; TODO 3 train with batch 8 and 128 (answers P2-19); TODO 4 report validation accuracy | P2-19 | v1 `excercises/banknotes` (adapt) |

### Part 3

| Notebook | The one change | Data | Content | Answers | From |
|---|---|---|---|---|---|
| **1.5 MLP: XOR y media luna** | **a hidden layer + ReLU**; the loop of 1.4 is unchanged | XOR, then the moons of 1.4 | 2-2-1 on XOR; 1, 2 and 8 hidden units on the moons; boundaries next to 1.4's line; saves `resultados_1_5.json` (→ R04). *Tu turno*: tanh instead of ReLU | P3-10 | v1 `mlp-pytorch-xor` (adapt) |
| **1.6 Del entrenamiento a la predicción** | **the trained model leaves the notebook**: save → load → predict | the moons | train the 8-unit MLP of 1.5; `torch.save(model.state_dict())`; a fresh model + `load_state_dict`; `predecir(x_nuevo)` returning class and probability; check that a reloaded model gives identical outputs. *Tu turno*: predict five points typed by hand | — | new (pipeline thread) |
| ✎ **Ejercicio 3 · Un MLP en datos tabulares** | | breast cancer (`sklearn.datasets.load_breast_cancer`, 30 features, no download) | TODO 1 logistic regression (Exercise 2 code) as baseline; TODO 2 an MLP with one hidden layer; TODO 3 compare validation accuracy; TODO 4 save the better model and predict five held-out rows | | new |

**Pipeline thread:** each notebook opens with the same three-box figure (data → training → use) and highlights what it adds. 1.1–1.2 data → scores; 1.3 → learning; 1.4 → split, loop, validation; 1.5 → a better model; 1.6 → save, load, predict.

---

## 7. Changes to `v3_plan.md` (made in this conversation)

1. **Course rules** (also in `CLAUDE.md` and `style_guide.md`): 4-hour sessions, ≤ 70 slides, ≤ 6 predictions, per part 2 worked notebooks + 1 exercise notebook, solutions public in `notebooks/soluciones/`; academic slide titles.
2. **S01 row and notebooks:** spine one neuron → layer → logistic regression → MLP; perceptron dropped; notebooks 1.1–1.6 and exercises 1–3 as in §6.
3. **1.4 *Tu turno* of rev. 1** (multiclass tabular exercise) moved to S02 2.1 — multiclass needs softmax. *To confirm.*
4. **§4b:** the two S01 *Para leer más* rows.
5. **§8 Slide tool:** pilot built; waiting for the tablet check.

---

## 8. Open questions for S01

1. **Marp or Quarto** — the pilot and Part 1 are in Quarto. Check `S01_part2_pilot.pdf` and `S01_v3_slides.pdf` on the tablet.
2. **Multiclass tabular exercise** in S02 (§7.3).
3. **Exercise datasets:** banknotes (v1, file in the repo) and breast cancer (scikit-learn, no download) — fine, or a dataset closer to the students' fields?
4. **Exit question** — one sentence, collected how (paper, form)?
