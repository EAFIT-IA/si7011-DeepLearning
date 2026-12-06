# SI7011 v3 — Session 02 · Training well

## Slide-by-slide plan (draft)

> **How do we train a network that generalizes?**

Instructor planning document for v3 (rules in `CLAUDE.md`, course map in `v3_plan.md`, look in `style_guide.md`). It fixes the deck, the figures, the notebooks and Evaluation Event 1 before anything is built. Folder: `sessions/02_deep_training/` (v2 material stays there as reference; new v3 files get new names).

**Status: approved plan, rev. 2 (2026-12-06).** Nothing built yet. Rev. 2 applies the instructor's answers to §9: integrator TODOs and cosine as proposed; **no data files in the repo** (every dataset is downloaded at run time from its source); Part A texts written by Claude into a git-ignored folder; the two spare slides used (P1-12a, P3-02a). Decisions already taken by the instructor: augmentation moves to S03; BatchNorm stays in S02 as one slide; v2 F05C–F05E (softmax and multiclass cross-entropy) are candidates for Part 1. The three proposals to evaluate are answered in §1b.

---

## 0. Promises

### What S01 promised S02

From §0 of `v3_S01_plan.md`, the S01 deck (`S01_v3_slides.qmd`) and the S01 notebooks. S02 must keep each row.

| Where in S01 | What it promises S02 | Kept in |
|---|---|---|
| §0 row 1 · P1-14, P2-02 … P2-06, nb 1.2–1.4 | a layer gives one score per output; sigmoid turns one score into a probability; BCE for two classes → **S02 goes to many classes** with softmax and cross-entropy | P1-04 … P1-13, nb 2.1, ex. 1.A |
| §0 row 2 · P2-10 … P2-22, nb 1.4 (`entrenar_epoca`) | the PyTorch loop, mini-batches, epochs, η, a validation split → **curves, optimizers, schedulers** build on it | every notebook reuses `entrenar_epoca` / `calcular_exactitud` (changed only for multiclass in 2.1); P3-02 … P3-11, nb 2.5 |
| §0 row 3 · P3-04 speaker note *"Only the shapes; choosing an activation is S02"* | **the choice of activation** | P3-13 (one slide), S01 ex. 3.B recalled |
| §0 row 4 · P3-13 (backprop as a signal) | vanishing / exploding gradients and initialization are **named** in S02 | P3-15, P3-16 (named-and-linked), *Para leer más* |
| P2-21 speaker note *"Overfitting and curves are S02; here only the split and the validation accuracy"* | **train/val curves, overfitting**, a test set used once | P2-02 … P2-10, nb 2.3 |
| §0 row 7 · nb 1.4, 1.6 | "the same loop as session 01"; save → load → predict | nb 2.3 saves the best checkpoint and reloads it; integrator TODO 3 (`predecir_crudo`) |
| §0 row 8 · ex. 2.B, nb 1.5–1.6 (`preparar`) | standardize with the training mean and std only; save the preparation with the model | nb 2.2 (the transform uses training statistics), integrator (scaler inside the checkpoint) |
| §0 *does not cover* | softmax and multiclass, curves and overfitting, optimizers other than SGD, **checkpoints of the best model**, **custom `Dataset` classes** | P1, P2-07 … P2-08, P3-03 … P3-08, nb 2.2 (`Dataset` built step by step) |
| §7.3 and open question 2 | the **multiclass tabular exercise** (v2 Dry Bean) moves to S02 | exercise 1.B (cut to one change: the dataset) |
| O-02 course map | S02's guiding question: *How do we train one that generalizes?* | title slide |

### What S02 promises later sessions (to keep in mind now)

| Later session | Takes for granted from S02 | Delivered in |
|---|---|---|
| S03 (augmentation, CNN training on CIFAR-10/EuroSAT) | a `Dataset` with a `transform` argument, applied per example → augmentation is one more transform | P1-17, nb 2.2 |
| S03 (CNN anatomy) | `nn.BatchNorm1d` exists; `model.train()` / `model.eval()` change Dropout and BatchNorm | P2-15, P3-14, ex. 2.C, 3.C |
| S03 (residual block) | gradients can shrink with depth (named) | P3-15; v2 F16, F17, A03 left for S03 (§3) |
| S03–S06 notebooks | the S02 recipe: Adam/AdamW + one scheduler, early stopping on validation, the best checkpoint, sanity checks before a long run | nb 2.3–2.6 |
| S05 | gradient clipping is **not** in S02 (S05 owns it with recurrent nets) | — |
| S06 | **not taught in S02** (v2 promised them): LayerNorm, GELU as default, warmup. S02 only names GELU (P3-13) and warmup (P3-10 caption, ex. 3.A) | flag for the S06 plan (§8) |

---

## 1. What changes from v2

| | v2 S02 | v3 S02 |
|---|---|---|
| Guiding question | Why can we train deep neural networks? | How do we train a network that generalizes? |
| Time / parts | 4 h, 5 parts, 77 slides | 4 h, **3 parts**, **70 slides** |
| Display equations | 51 | **4** (§4) |
| Softmax and multiclass cross-entropy | S01 (V17–V19) | **Part 1** (with `Dataset`/`DataLoader`) |
| Signal propagation, initialization (Xavier/He derivations, variance math) | Parts 1–2, 20 slides | **named and linked**: 2 slides (P3-15, P3-16) |
| Optimization | SGD, batch noise, momentum, RMSProp, Adam, 4 schedules, clipping | learning rate, **SGD → momentum → Adam**, AdamW in code, RMSProp named, **one** scheduler (cosine); batch size stays in S01; clipping → S05 |
| Normalization | BatchNorm train/inference details, LayerNorm | **BatchNorm in one slide**; LayerNorm → S06 |
| Regularization | weight decay, AdamW, dropout, early stopping, augmentation | curves, early stopping **+ checkpoint of the best model**, dropout, weight decay; augmentation → S03 |
| Residuals | Part 5 | → S03 |
| Diagnostics | map + sanity checks | sanity checks (initial loss, overfit one batch, gradients), the map cut to v3 topics, **reproducibility** |
| Tooling | MLflow + Optuna notebook | **no Optuna**; MLflow only inside the integrator |
| Notebooks | 5 worked (30–54 cells) + integrator with 4 TODOs | **6 worked + 9 exercises** (v1 skeleton) + integrator with **3 TODOs** |

### 1b. The three proposals

| Proposal | Verdict | Why / what changes |
|---|---|---|
| **Lighten Part 3** to the learning rate, SGD → momentum → Adam (AdamW and RMSProp named), one scheduler, sanity checks | **Adopt, with one adjustment.** AdamW is not only named: it gets one line on the optimizer slide (P3-07), exercise 3.B and the integrator's TODO 2, because the integrator needs it and Part 2 already taught weight decay. RMSProp stays named (P3-05: "Adam's second half"). The scheduler is **cosine** (`CosineAnnealingLR`): one line in PyTorch, used again in S03 and S06; warmup is exercise 3.A (v1 exercise 1). BatchNorm (decided) and the two named topics also live in Part 3, so Part 3 stays at 21 slides | v1 L2 covered exactly this list; v2 Part 3 (batch noise, 4 schedules, clipping) was where students lost the thread |
| **Reproducibility as one cell** of the debugging notebook | **Adopt.** One cell in nb 2.6 (same seed twice → identical loss; no seed → different) plus **one** slide (P3-19, code + panel). No separate notebook, no `use_deterministic_algorithms` beyond a caption line | the integrator logs the seed; the project needs it; v1 spent a whole section on it, which is too much |
| **Choice of activation as one slide** | **Adopt.** P3-13: the S01 activations drawing (F29) extended with its derivatives; ReLU for hidden layers, sigmoid/tanh saturate (derivative ≤ 0.25 for the sigmoid), GELU named for S06; the output layer gives logits because the loss applies softmax | S01 ex. 3.B already compared ReLU / tanh / sigmoid on the moons; the slide only adds *why* and the rule |

---

## 2. Deck

Skeleton of `style_guide.md` §1, layouts of §2b (named in the table: **full**, **fig+panel**, **two**, **code+fig**, **code+panel**, **eq**, **pred**, **card**, **ex**). Titles are academic noun phrases; the takeaway goes in the caption. A build sequence counts as one slide. **P** = prediction, **★** = guided practice, **✎** = exercises. Figure IDs: **F30+** new or adapted v3 figures (v2 S02 used F01–F26 in the same folder), **R0x** drawn from a notebook's `resultados_2_X.json`, **A02v3** Manim scene. Sources of each figure in §3.

### Opening (3)

| # | Title | Layout | Visual and caption | Source |
|---|---|---|---|---|
| O-01 | Session 02 · Training well | title | guiding question | — |
| O-02 | Course overview | `.mapa` | six sessions, S02 highlighted; recall line: *"S01: one neuron → a layer → gradient descent → an MLP that we save and reuse."* | HTML |
| O-03 | Session outline | HTML | Part 1 0:00–1:20 · break · Part 2 1:30–2:50 · Part 3 2:50–4:00 | HTML |

### Part 1 · Multiclass classification (21) · ~80 min

*So far: one output, the sigmoid and binary cross-entropy, on two classes. Now: ten classes, and data that arrives through a `Dataset`.*

| # | Title | Layout | Visual and caption | Eq. | Source |
|---|---|---|---|---|---|
| P1-01 | divider · Multiclass classification | | | | |
| P1-02 | The Fashion-MNIST dataset | full | 10 classes × 6 images, class names; 28 × 28 grayscale; we use 10 000 training, 2 000 validation, 2 000 test images | | new F30 (from the data file) |
| P1-03 | Images as vectors | full | 28 × 28 grid → row of 784 numbers; a batch is (n, 784); the caption names `flatten` | | new F31 (v1 *mnist-reshape* idea) |
| P1-04 | One score per class | fig+panel | the S01 layer drawing with 10 outputs: x (784) → W (10 × 784) → z (10); the panel: *z are logits*; the largest wins | | F32 (variant of S01 F30) |
| P1-05 | The softmax function | fig+panel | build: logits as bars → eᶻ (all positive) → divided by their sum (bars add to 1) | **1** softmax(z)ₖ = e^{zₖ} / Σⱼ e^{zⱼ} | F33 (adapt v2 F05C, first half) |
| P1-06 | Worked example: softmax | code+panel | z = (2.0, 1.0, 0.1) → p = (0.66, 0.24, 0.10); the class computes before the reveal | | numbers |
| P1-07 | **P** Softmax of shifted scores | pred | add 10 to every logit: the probabilities (A) grow, (B) stay the same, (C) become uniform? | | answered in nb 2.1 §4 |
| P1-08 | Softmax and the sigmoid | two | two classes with scores (z, 0) give softmax = σ(z): S01's neuron is the two-class case | | new F51 |
| P1-09 | Softmax regression | fig+panel | 784 → 10, one linear layer + softmax; parameters 784·10 + 10 = 7 850 (S01 count) | | new F37 (S01 F45 style) |
| P1-10 | Cross-entropy | fig+panel | −log p of the true class as a curve; marks at p = 0.8 / 0.5 / 0.2 | **2** loss = −log p_y | new F34 (one curve of v2 F05C, second half) |
| P1-11 | Confidence and cross-entropy | full | three probability vectors for true class 2: correct and sure (0.22), correct and unsure (0.69), wrong and sure (1.61) | | F35 (adapt v2 F05D, multiclass half) |
| P1-12 | **P** Loss of an untrained model | pred | 10 classes, random weights: initial loss ≈ 0, ≈ 1 or ≈ 2.3? | | answered in nb 2.1 §6; reused by the sanity checks (P3-17) |
| P1-12a | Class labels and one-hot encoding | two | the label *3* as an index and as a one-hot vector (0, 0, 0, 1, 0, …); with one-hot, −log p_y is the sum of y·(−log p) over classes; PyTorch takes the index | | new F52 (v1 2_1 one-hot slides) |
| P1-13 | Cross-entropy in PyTorch | code+fig | `nn.CrossEntropyLoss()(logits, y)`: logits (B, 10) float, y (B,) long with class indices (no one-hot, no softmax in the model); next to S01's `BCEWithLogitsLoss` | | F36 (adapt v2 F05E, two rows) |
| P1-14 | Predicted class and accuracy | code+panel | `logits.argmax(dim=1)`; softmax is not needed to pick the class; accuracy as in S01 | | code |
| P1-15 | ★ Guided practice 2.1 · Softmax regression · 12 min | card | | | |
| P1-16 | The confusion matrix | full | 10 × 10 from nb 2.1 on validation; shirt ↔ T-shirt ↔ pullover are the confusions | | R01 |
| P1-17 | The `Dataset` class | code+panel | build: `__init__` (load, keep the transform) → `__getitem__` (one example, transform applied) → `__len__` | | code (v1 2_1 "Paso 1") |
| P1-18 | `Dataset` and `DataLoader` | full | index → `dataset[i]` → transform → `DataLoader` stacks 64 into a batch, reshuffles each epoch | | new F38 (v1 "¿Cómo trabajan juntos?") |
| P1-19 | ★ Guided practice 2.2 · Dataset y DataLoader · 12 min | card | | | |
| P1-20 | ✎ Exercises 1.A–1.C · 15 min | ex | softmax by hand · Dry Bean (7 classes, tabular) · a hidden layer | | |

### Part 2 · Overfitting and regularization (20) · ~80 min

*So far: a model that fits Fashion-MNIST. Now: does it work on images it has not seen, and what to do when it does not.*

| # | Title | Layout | Visual and caption | Eq. | Source |
|---|---|---|---|---|---|
| P2-01 | divider · Overfitting and regularization | | | | |
| P2-02 | Training, validation and test sets | full | three blocks: train (fit θ), validation (choose epochs, p, λ), test (once, at the end) | | F39 (adapt S01 F43 to three sets) |
| P2-03 | Learning curves | full | loss per epoch, training blue and validation orange, from nb 2.2's MLP (ex. 1.C model) | | R02a |
| P2-04 | Underfitting and overfitting | full | build, three panels from real runs: softmax regression (both high), MLP 128 (healthy), wide MLP on 2 000 images (val turns up) | | R02 (redraws v2 F13 from 2.1–2.3) |
| P2-05 | **P** Overfitting and dataset size | pred | the same wide MLP on 2 000 vs 8 000 images: which gap is larger? | | answered in ex. 2.B |
| P2-06 | Remedies for overfitting | full | more data · a smaller model · regularization (dropout, weight decay) · early stopping; augmentation → S03 | | new F40a (list figure) |
| P2-07 | Early stopping | full | R02 overfitting panel with the best validation epoch marked and *patience* shaded | | R03 |
| P2-08 | Checkpoint of the best model | code+panel | in the loop: if val loss improves → `torch.save(model.state_dict(), "mejor.pt")`; at the end load it; panel: last epoch vs best epoch accuracy | | code (v1 2_2 ModelCheckpoint, ported to PyTorch) |
| P2-09 | Model selection | eq | cards: *choose by validation* · *report test once* · *never tune on test* | | — |
| P2-10 | ★ Guided practice 2.3 · Sobreajuste y early stopping · 12 min | card | | | |
| P2-11 | Regularization | full | three fits of the same noisy points: no penalty (wiggly), moderate (smooth), too strong (flat) | | F40 (adapt v2 F14, plots only) |
| P2-12 | Weight decay | fig+panel | weight-norm bars from nb 2.4 (none vs λ = 1e-3); the panel holds the update | **3** w ← w − η (∂L/∂w + λ w) | R04a + eq |
| P2-13 | Weight decay in PyTorch | code+panel | `optim.SGD(model.parameters(), lr=0.1, weight_decay=1e-3)`: one argument | | code |
| P2-14 | Dropout | full | build: three training steps with different units switched off → inference with all units | | F41 (adapt v2 F15) |
| P2-15 | Training and evaluation modes | code+panel | `model.train()` → dropout on; `model.eval()` → off, deterministic; the same rule holds for BatchNorm (P3-14) | | code |
| P2-16 | Dropout in PyTorch | code+fig | `nn.Sequential(Linear, ReLU, Dropout(0.5), Linear …)` above the MLP strip | | code + F37 strip |
| P2-17 | **P** Effect of dropout | pred | with p = 0.5: does the training loss go up or down? does the gap grow or shrink? | | answered in nb 2.4 |
| P2-18 | ★ Guided practice 2.4 · Dropout y weight decay · 12 min | card | | | |
| P2-19 | Effect of regularization | full | validation loss: 2.3 (gray dashed) vs dropout vs weight decay (teal) | | R04 |
| P2-20 | ✎ Exercises 2.A–2.C · 15 min | ex | dropout probability · more data · forgetting `model.eval()` | | |

### Part 3 · A training recipe (22) · ~70 min

*So far: a model that generalizes. Now: train it faster, and catch the bugs before a long run.*

| # | Title | Layout | Visual and caption | Eq. | Source |
|---|---|---|---|---|---|
| P3-01 | divider · A training recipe | | | | |
| P3-02 | Effect of the learning rate | full | SGD with η = 0.001 / 0.1 / 2 on Fashion-MNIST: too slow, good, diverges | | R05 |
| P3-02a | Learning-rate search | full | final validation loss vs η on a log axis (0.001 … 3), one point per short run; the best η sits just below where training breaks | | R05a |
| P3-03 | Gradient descent in a narrow valley | full | SGD zig-zags across the steep direction and crawls along the valley | | A02v3 first half (poster) |
| P3-04 | Momentum | fig+panel | A02v3: a velocity that accumulates past gradients; SGD vs momentum, same start | **4** v ← β v + ∂L/∂w ; w ← w − η v | A02v3 (adapt v2 A02) |
| P3-05 | Adaptive learning rates | full | two parameters with gradients of very different size get steps of similar size; caption names RMSProp ("Adam's second half") | | new F42 |
| P3-06 | Adam | full | trajectories on the same valley: SGD · momentum · Adam | | F43 (adapt v2 F09, 3 panels) |
| P3-07 | Optimizers in PyTorch | code+panel | `SGD(lr)` · `SGD(lr, momentum=0.9)` · `Adam(lr=1e-3)` · `AdamW(lr, weight_decay)`; panel: AdamW is Adam with weight decay applied correctly | | code |
| P3-08 | **P** Comparison of optimizers | pred | same MLP, 10 epochs: which reaches the lowest validation loss: SGD, momentum or Adam? | | answered in nb 2.5 |
| P3-09 | Learning-rate schedules | full | η per epoch: constant (gray dashed) vs cosine (teal); caption: large steps first, small steps at the end; warmup named → ex. 3.A | | F44 (adapt v2 F10) |
| P3-10 | The cosine schedule in PyTorch | code+fig | `CosineAnnealingLR(opt, T_max=epochs)`; `scheduler.step()` once per epoch, after the loop over batches | | code + F44 strip |
| P3-11 | ★ Guided practice 2.5 · Tasa de aprendizaje y optimizadores · 12 min | card | | | |
| P3-12 | Results of the optimizers | full | validation loss per epoch: SGD · momentum · Adam · Adam + cosine | | R06 |
| P3-13 | Choice of activation function | full | sigmoid, tanh, ReLU with their derivatives below; saturation regions shaded; caption: ReLU for hidden layers, GELU in Transformers (S06), no activation on the output | | F45 (extends S01 F29) |
| P3-14 | Batch normalization | fig+panel | per feature, over the batch: standardize, then learn a scale and a shift; panel: `nn.BatchNorm1d(256)` after `Linear`, before `ReLU`; uses batch statistics in `train()`, stored ones in `eval()` | | F46 (adapt v2 F11) |
| P3-15 | Vanishing and exploding gradients | named | gradient size per layer in an 8-layer MLP, sigmoid vs ReLU; line: ReLU, PyTorch's default init, BatchNorm and residual connections (S03) keep it in range; *Para leer más →* | | new F47 (script, real run) |
| P3-16 | Weight initialization | named | training loss with all-zero weights (flat) vs PyTorch's default; line: `nn.Linear` already uses a Kaiming-style init; *Para leer más →* | | new F48 (script, real run) |
| P3-17 | Sanity checks | fig+panel | overfitting one batch of 64 to loss ≈ 0 (nb 2.6); panel: (1) initial loss ≈ ln C, (2) shapes and parameter count, (3) one batch can be memorized, (4) gradients finite and non-zero | | R07 |
| P3-18 | Diagnosing a training run | full | symptom → what to check → what to try, five rows: diverges · does not move · gap grows · noisy curve · initial loss far from ln C | | F49 (adapt v2 F19) |
| P3-19 | Reproducibility | code+panel | `torch.manual_seed(0)` before building the model and the `DataLoader`: same loss twice; panel: what still varies (GPU, workers) | | code |
| P3-20 | ★ Guided practice 2.6 · Depurar y reproducir · 12 min | card | | | |
| P3-21 | ✎ Exercises 3.A–3.C · 15 min | ex | warmup + cosine · AdamW · BatchNorm | | |

### Closing (4)

| # | Title | Visual | Source |
|---|---|---|---|
| C-01 | Summary: a training recipe | data (`Dataset`, three sets) → model (MLP, dropout, BN) → loss (cross-entropy) → optimizer (Adam/AdamW + cosine) → checks → best checkpoint → prediction | new F50 (reuses the S01 F28 loop and F46 pipeline drawings) |
| C-02 | Exit question | *Your validation loss starts rising at epoch 8 while the training loss keeps falling: name two things you would try, and how you would know which one helped.* | |
| C-03 | Evaluation event 1 | Part A (6 short questions, 30 min, in class, next session) · Part B (Covertype notebook, pairs, one week, the pair's private repo) | HTML |
| C-04 | Further reading (*Para leer más*) | links §5 | |

**Count:** 3 + 21 + 20 + 22 + 4 = **70 slides**. **5 predictions** (P1-07, P1-12, P2-05, P2-17, P3-08); 6 guided practices; 9 exercises on 3 slides; 2 named-and-linked slides. With build steps as pages the PDF should be ~95–105 pages.

---

## 3. Figures and animations

Decisions follow `style_guide.md` §4b. Every decision goes into `sessions/02_deep_training/figures/figures.md` (new v3 section above the v2 inventory, as S01 did) when building. Scripts: `make_s02_fYY_<name>.py`, `tools/paleta.py`, `tools/diagramas.py`, drawn for their layout frame.

### v2 and S01 figures: reuse, adapt or redraw

| Candidate | Slide | Decision | Reason (§4b) |
|---|---|---|---|
| S01 **F05C** multiclass logits → softmax → CE | P1-05, P1-10 | **Adapt** → F33 (softmax build) + F34 (CE curve) | composition right, but four ideas in one picture and a baked title; editable SVG, no script → re-made as a script copying the composition, split into two slides |
| S01 **F05D** cross-entropy confidence | P1-11 | **Adapt** → F35 | keep the multiclass half only (the binary half is S01's F05B); drop the baked title |
| S01 **F05E** PyTorch loss expectations | P1-13 | **Adapt** → F36 | drop the MSE row (no regression in S02) and the baked title; binary vs multiclass as two rows |
| S01 **F30** layer drawing | P1-04 | **Adapt** → F32 | the course's layer object (§4 *same object*); run its script with 10 outputs |
| S01 **F43** train/validation split | P2-02 | **Adapt** → F39 | add the test block |
| S01 **F29** activations | P3-13 | **Adapt** → F45 | add the derivative row and the saturation shading; it is the course's drawing of the object |
| S01 **F45** MLP shapes | P1-09, P2-16 | **Adapt** → F37 | 784 → 10 and 784 → 128 → 10 versions |
| v2 **F01** learning → deep training | — | not used | image-generator PNG, J/θ notation, several ideas |
| v2 **F02**, **F07**, **A01** signal propagation / init variance | — | not used | variance math and δ; the topic is named (link) |
| v2 **F04** gradient norm vs depth | P3-15 | **Redraw** → F47 | δ notation; synthetic schematic; the claim must come from a real run (sigmoid vs ReLU, computed in the script) |
| v2 **F05** activation derivatives | P3-13 | **Redraw** (via F45) | the course already draws activations (S01 F29); borrow the "saturates / near-zero gradient" shading |
| v2 **F06** initialization symmetry | — | not used | J notation; the named slide uses a curve (F48) |
| v2 **F09** optimizer trajectories | P3-06 | **Adapt** → F43 | composition right (same valley, panels per optimizer); drop the RMSProp panel, the baked title and J(u, v) |
| v2 **F10** LR schedules (script exists) | P3-09, P3-10 | **Adapt** → F44 | two curves (constant, cosine) instead of four; two outputs (full frame and code strip) |
| v2 **F11** BatchNorm transform | P3-14 | **Adapt** → F46 | keep the three-panel composition; drop μ_B, s_B², γ ⊙ ẑ + β formulas (words instead); figure + panel frame |
| v2 **F12** BatchNorm train/eval | — | not used | BN details cut; one line on P3-14 and P2-15 |
| v2 **F13** train/validation dynamics | P2-04, P2-07 | **Redraw** → R02, R03 | it claims a training result and is synthetic; J_train notation |
| v2 **F14** weight decay effect | P2-11 | **Adapt** → F40 | the three fits are the right composition (an illustration, not a claim about our data); drop J_λ and the bar chart |
| v2 **F15** dropout subnetworks | P2-14 | **Adapt** → F41 | composition right; split into a 4-step build; drop the r ~ Bernoulli formula |
| v2 **F16** depth degradation, **F17** residual block, **A03** residual gradient path | — | → **S03** | residuals are S03 |
| v2 **F19** diagnostics map | P3-18 | **Adapt** → F49 | keep symptom → check → try; drop He init, LayerNorm, warmup, clipping, augmentation, J_val |
| v2 **F20** deep training summary | — | not used | init/residual-centred; C-01 uses F50 |
| v2 **F21** file (contains a forward/backward diagram with δ, not ReLU variants) | — | not used | δ notation; note the file/name mismatch in the inventory |
| v2 **F22** batch-size noise | — | not used | batch size is S01 (P2-18, P2-19); J notation |
| v2 **F23** BatchNorm vs LayerNorm | — | → **S06** | LayerNorm is S06 |
| v2 **F24** data augmentation | — | → **S03** | image-generator PNG; S03 decides |
| v2 **F25**, **F26** deep MLP forward, Jacobians | — | not used | superscript and δ notation; derivation |
| v2 **A02** momentum valley | P3-03, P3-04 | **Adapt** → A02v3 | movement is the idea; Manim source in `escenas_s02.py`; relabel J → L, remove the baked title and the equation, render for the fig+panel frame |

### New figures (scripted)

F30 Fashion-MNIST grid · F31 image → vector · F34 cross-entropy curve · F37 softmax regression / MLP shapes · F38 `Dataset` → `DataLoader` → batch · F40a remedies for overfitting · F42 adaptive step sizes · F47 gradient size per layer (sigmoid vs ReLU, real run in the script) · F48 zero init vs default (real run in the script) · F50 summary recipe · F51 softmax with two classes = sigmoid · F52 index vs one-hot label.

### Drawn from notebook results

| ID | Slide | File | What |
|---|---|---|---|
| R01 | P1-16 | `resultados_2_1.json` | confusion matrix on validation |
| R02a, R02 | P2-03, P2-04 | `resultados_2_1.json`, `_2_2`/ex. 1.C, `_2_3` | train/val curves of the three models |
| R03 | P2-07 | `resultados_2_3.json` | wide MLP curves, best epoch, patience |
| R04a, R04 | P2-12, P2-19 | `resultados_2_4.json` | weight norms; validation curves with/without dropout and weight decay |
| R05, R05a, R06 | P3-02, P3-02a, P3-12 | `resultados_2_5.json` | η curves; final validation loss vs η (7 values, 3 epochs each); SGD / momentum / Adam / Adam + cosine |
| R07 | P3-17 | `resultados_2_6.json` | loss when overfitting one batch |

No image-generator figures for S02.

---

## 4. Equations (4 of ≤ 8)

| # | Equation | Slide | Used in notebook |
|---|---|---|---|
| 1 | softmax(z)ₖ = e^{zₖ} / Σⱼ e^{zⱼ} | P1-05 | 2.1 (by hand, then `torch.softmax`), ex. 1.A |
| 2 | loss = −log p_y | P1-10 | 2.1 (by hand vs `nn.CrossEntropyLoss`), ex. 1.A |
| 3 | w ← w − η (∂L/∂w + λ w) | P2-12 | 2.4 (one step by hand vs `SGD(weight_decay=λ)`) |
| 4 | v ← β v + ∂L/∂w ; w ← w − η v | P3-04 | 2.5 (one step by hand vs `SGD(momentum=β)`) |

Adam, BatchNorm, cosine and dropout are explained with pictures and words, no formulas. Notation as in S01: L is the cost, *loss* is one example's loss; no J, L_i, δ, ∇θ.

---

## 5. *Para leer más* (C-04)

| Named, not taught | Slide | Link |
|---|---|---|
| Vanishing / exploding gradients; initialization (Xavier, Kaiming) | P3-15, P3-16 | [D2L §5.4 Numerical Stability and Initialization](https://d2l.ai/chapter_multilayer-perceptrons/numerical-stability-and-init.html) · [deeplearning.ai — Initializing neural networks](https://www.deeplearning.ai/ai-notes/initialization/) |
| The optimizer family (Nesterov, AdaGrad, RMSProp, Adam variants) | P3-05 … P3-07 | [Ruder — An overview of gradient descent optimization algorithms](https://www.ruder.io/optimizing-gradient-descent/) · [Distill — Why Momentum Really Works](https://distill.pub/2017/momentum/) |
| BatchNorm in depth (train vs inference statistics) | P3-14 | [D2L §8.5 Batch Normalization](https://d2l.ai/chapter_convolutional-modern/batch-norm.html) |
| A practical recipe | P3-17, P3-18 | [Karpathy — A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/) |

(The D2L section numbers changed between editions; check each link when building. `v3_plan.md` §4b cites §4.4 for the first one.)

---

## 6. Notebooks

### Format

As S01 (§6 of `v3_S01_plan.md`): the v1 skeleton *1) Librerías · 2) Cargar los datos · 3) Visualizar los datos · 4) Implementar el modelo · 5) DataLoader · 6) Ciclo de entrenamiento · 7) Evaluar · 8) Opcional* (S02 uses section 8 for the experiment of the notebook, e.g. the η sweep, since there is no 2-D boundary); short inspection cells; the model class re-declared as it grows; comments that name the slide (`# P2-12: w ← w − η(∂L/∂w + λw)`); ≤ ~250 lines; < 2 min on CPU each (the session target is < 10 min on a T4). Generated by `tools/generadores/gen_s02_v3_notebooks.py`; exercises and solutions are copies with one cell replaced. Colab and Kaggle badges.

**Data: never committed** (rule of `CLAUDE.md`, decided 2026-12-06: small files such as S01's stay in the repo; public datasets do not). Section 2 of each notebook looks under `/kaggle/input` first (the dataset attached with *Add Input* on Kaggle) and otherwise downloads from the source in Colab, into a local `data/` folder (already git-ignored as `sessions/*/notebooks/data/`); a fixed seed picks the subset, so every student gets the same images. Each notebook's first cell names the Kaggle dataset to attach:
- **Fashion-MNIST:** `torchvision.datasets.FashionMNIST(download=True)`; 10 000 train + 2 000 validation from the training split, 2 000 test from the test split, indices from `torch.Generator().manual_seed(0)`.
- **Dry Bean** (ex. 1.B): the UCI zip (`archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip`, CC BY 4.0) read with `pandas` + `zipfile`.
- **Covertype** (integrator): `sklearn.datasets.fetch_covtype(as_frame=True)` (CC BY 4.0), then a stratified 100 000-row sample.

**Shared code**, copied into each notebook (not a module, so a notebook runs alone): `entrenar_epoca` and `calcular_exactitud` from S01, changed once in 2.1 for multiclass (`F.cross_entropy`, `argmax`); `evaluar(...)` returns loss and accuracy; `ajustar(...)` (from 2.3 on) keeps the per-epoch history and the best checkpoint.

**Attribution** (first cell): 2.1, 2.2, 2.3, 2.5, 2.6, 1.C, 3.A and 3.B adapt v1 notebooks from Raschka & Lightning AI, *Deep Learning Fundamentals* (Units 4, 6), ported from Lightning to plain PyTorch.

**Files:**
```
sessions/02_deep_training/notebooks/
  sesion_02_1_regresion_softmax.ipynb … sesion_02_6_depurar.ipynb
  sesion_02_integrador_covertype.ipynb          (v2 file sesion_02_6_integrador_covertype.ipynb stays as reference)
  ejercicios/1A_softmax_a_mano/{README.md, ejercicio_1A.ipynb} … 3C_batchnorm/
  soluciones/ejercicio_1A_solucion.ipynb …
```

### Worked notebooks (one change each)

| Notebook | The one change | Data | Content | Answers | From |
|---|---|---|---|---|---|
| **2.1 Regresión softmax** | **ten outputs** and cross-entropy (from 1.4) | Fashion-MNIST, train / val | 2) load the npz, shapes, `np.bincount`; 3) a grid of images with class names; 4) `nn.Linear(784, 10)`; logits of 3 images → softmax by hand → sums to 1 → `torch.softmax`; shift test (+10); −log p_y by hand vs `nn.CrossEntropyLoss`; initial loss vs ln 10; 5) `TensorDataset` + `DataLoader` (as S01); 6) the S01 loop with `F.cross_entropy`; 7) accuracy with `argmax`, confusion matrix (→ R01). *Tu turno*: which pair of classes is confused most, and why might that be? | P1-07, P1-12 | v1 `mlp-pytorch-mnist` (Raschka 4.3, without the hidden layer) |
| **2.2 Dataset y DataLoader** | the data arrives through **our own `Dataset`** with a `transform` | same | 5) `FashionMNIST(Dataset)` built cell by cell: `__init__` → `__getitem__` → `__len__`; `ds[0]`, `len(ds)`; a `transform` that scales to [0, 1], standardizes with the **training** mean and std and flattens; `DataLoader(shuffle=True)`: one batch, its shapes, iterations per epoch; 6–7) the 2.1 model trained through it: same accuracy as 2.1 (the change is only how data arrives); curves per epoch (→ R02a). *Tu turno*: `batch_size=64` vs `256`, iterations per epoch | — | v1 `dataloaders-define-and-run` (Raschka 4.4) |
| **2.3 Sobreajuste y early stopping** | **validation every epoch, and keep the best** | 2 000 training images (subset), same validation | 4) a wide MLP 784 → 512 → 512 → 10; 6) `ajustar(...)`: history of train/val loss and accuracy per epoch, `torch.save` of the best `state_dict`, patience; 7) curves (→ R02, R03); last vs best epoch; load `mejor.pt` into a new model, same accuracy; evaluate **test once**. *Tu turno*: which epoch was saved, and how much accuracy did early stopping keep? | — | v1 `part3-checkpointing` (Raschka 6.x, Lightning → PyTorch) |
| **2.4 Dropout y weight decay** | **regularization** on the 2.3 setup | as 2.3 | 4) the 2.3 MLP + `nn.Dropout(0.5)`, re-declared; `model.train()` vs `model.eval()` on the same input (outputs differ / agree); one SGD step by hand with λ vs `weight_decay=λ` (eq. 3); 6) three runs: none (2.3, gray dashed), dropout, weight decay (teal); 7) validation curves and weight norms (→ R04a, R04). *Tu turno*: dropout **and** weight decay together | P2-17 | v2 2.3 sections 1–3 (cut) |
| **2.5 Tasa de aprendizaje y optimizadores** | **the optimizer line** | 10 000 training images (back to the full set: the question is speed, not overfitting) | 4) MLP 784 → 256 → 10; one momentum step by hand vs `SGD(momentum=0.9)` (eq. 4); 8) SGD with η = 0.001 / 0.1 / 2 (→ R05); a short sweep of 7 values × 3 epochs (→ R05a); SGD → momentum → Adam, 10 epochs each; Adam + `CosineAnnealingLR`, η printed per epoch (→ R06). *Tu turno*: the largest η for which Adam still converges | P3-08 | v2 2.2 sections 1–3, 5 (cut); v1 `part5-*-scheduler-cosine` |
| **2.6 Depurar y reproducir** | **checks before training** | as 2.5 | 4) the 2.5 model; model summary: shapes and parameter count; initial loss vs ln 10; overfit one batch of 64 (→ R07); gradient norm of each layer finite and non-zero; a planted bug (softmax inside the model before `CrossEntropyLoss`) caught by the checks; **reproducibility cell**: seed → two identical runs, no seed → two different ones. *Tu turno*: remove `optimizer.zero_grad()` — which check catches it? | — | v1 `4_debugging` (model summary, overfit batches) + `3_reproducibility` (Lightning → PyTorch) |

**Pipeline thread:** 2.1 a multiclass model → 2.2 data through a `Dataset` with its preparation → 2.3 validation, best checkpoint, test once → 2.4 a regularized model → 2.5 faster training → 2.6 checks before a long run. The integrator puts them together on new data and ends with prediction on raw rows.

### Exercises (v1 format, one change each, ~5 min)

| Exercise | Starts from | The one change asked | From |
|---|---|---|---|
| **1.A Softmax a mano** | 2.1 | write `softmax(z)` and `entropia_cruzada(z, y)` for a batch; check against `torch.softmax` and `F.cross_entropy` | new |
| **1.B Fríjoles (datos tabulares)** | 2.2 | swap Fashion-MNIST for Dry Bean (16 features, 7 classes) in the `Dataset`; report validation accuracy | v2 S01 multiclass exercise, cut to one change (S01 §7.3) |
| **1.C Una capa oculta** | 2.2 | a hidden layer of 128 instead of softmax regression; compare accuracy and parameter count | v1 L2 exercise 1 *changing layers* (Raschka) |
| **2.A Probabilidad de dropout** | 2.4 | p = 0.2 / 0.5 / 0.8; plot the validation curves | new |
| **2.B Más datos** | 2.3 | 8 000 training images instead of 2 000 (answers P2-05) | new (v1 slide *"más datos"*) |
| **2.C Olvidar `model.eval()`** | 2.4 | evaluate in training mode twice: why do the numbers change? | new (the bug the integrator's TODO 3 guards against) |
| **3.A Warmup + coseno** | 2.5 | `LinearLR` warmup for 1 epoch then cosine (`SequentialLR`); plot η per step | v1 L2 tips exercise 1 (Raschka; Lightning Bolts → plain PyTorch) |
| **3.B AdamW** | 2.5 | `Adam` → `AdamW(weight_decay=0.01)`; compare validation loss | v1 L2 tips exercise 2 (Raschka) |
| **3.C BatchNorm** | 2.5 | add `nn.BatchNorm1d` after each hidden `Linear` with plain SGD; compare the curves | new (the only BatchNorm code students write before the integrator) |

---

## 7. Evaluation Event 1 (S01–S02, 20 %)

Structure as in `CLAUDE.md`: Part A (40 %) and Part B (60 %), weights as in v2 (`evaluations/event_1/README.md`). The student README is rewritten when Event 1 is built. **Question texts, the answer key and the rubric live in `evaluations/event_1/privado/`, which is git-ignored** (`evaluations/*/privado/` in `.gitignore`); this plan only fixes the blueprint. Draft texts: `privado/parte_a_borrador.md`, with the figures and numbers filled in from the notebook runs when S02 is built. The exam PDF goes into `evaluations/event_1/parte_a/` after the event, as v2 did.

### Part A · six short questions (30 min, individual, no computer)

Each question is built on a figure or a number from a real run of the S01–S02 notebooks (v2 style), answered in one or two sentences. Roughly 40 % conceptual, 60 % reading evidence (`evaluation_strategy.md`).

| Q | Skill | Evidence shown | Where students saw it |
|---|---|---|---|
| 1 | shapes and parameters of an MLP; what a hidden layer adds | an `nn.Sequential` and a boundary | S01 P1-15 … P1-18, P3-08 … P3-15; nb 1.2, 1.5; ex. 1.C |
| 2 | softmax and cross-entropy: which prediction has the larger loss; the initial loss ≈ ln C | three probability vectors, or a first-epoch loss | P1-05 … P1-12; nb 2.1, 2.6 |
| 3 | read train/val curves: underfitting, overfitting, the epoch to keep | a pair of curves | P2-03 … P2-08; nb 2.3 |
| 4 | effect of dropout / weight decay; `train()` vs `eval()` | curves with and without regularization | P2-11 … P2-19; nb 2.4; ex. 2.C |
| 5 | learning rate and optimizers: too small / too large; what momentum changes | three loss curves | P3-02 … P3-12; nb 2.5 |
| 6 | debugging: what a failed sanity check means and what to try | a run that cannot overfit one batch, or a symptom from the map | P3-17 … P3-19; nb 2.6 |

**Not asked** (named only): initialization, vanishing/exploding gradients, RMSProp, BatchNorm internals, warmup.

### Part B · Covertype integrator (pairs, one week)

Adapted from v2 `sesion_02_6_integrador_covertype.ipynb` into `sesion_02_integrador_covertype.ipynb`, ~60 min of work, 3 runs in ~3 min on CPU. Same pipeline (contract → split → MLflow runs → choose by validation → test once → predict raw rows), cut to what v3 S01–S02 taught.

| Section | Status | Change from v2 |
|---|---|---|
| 1. Data: contract and data card | ready | `fetch_covtype` + stratified 100 000-row sample in the notebook (no Kaggle dataset step, nothing in the repo) |
| 2. Stratified split, scaler fitted on train, only on the 10 numeric columns | **ready** (was TODO 1) | S01 ex. 2.B and nb 1.6, 2.2 already graded this skill; it stays visible with its asserts |
| 3. The loop and MLflow (`run`) | ready | one short Spanish paragraph explains an MLflow run (students have not seen MLflow); loop without clipping; early stopping and best checkpoint as nb 2.3 |
| 4. Run 1 · baseline | ready | a plain MLP with SGD and no regularization (exact architecture fixed after a test run: it must leave room to improve without diverging) |
| 5. **TODO 1 · Tu modelo** | TODO | MLP with `BatchNorm1d` and `Dropout` (P3-14, nb 2.4, ex. 3.C); checks from nb 2.6: initial loss ≈ ln 7, overfit one batch. He init and residual blocks removed |
| 6. **TODO 2 · Tu optimizador** | TODO | `AdamW` + `CosineAnnealingLR` (ex. 3.B, nb 2.5); warmup optional (ex. 3.A); clipping removed |
| 7. Run 3 · change one thing | required, not a TODO | as v2: write the prediction first |
| 8–9. Compare in MLflow, test once | ready | as v2 |
| 10. **TODO 3 · Predecir sobre filas crudas** | TODO (was TODO 4) | `predecir_crudo(ckpt, frame)`: contract → scaler → model in `eval()` → softmax → class 1–7 (S01 nb 1.6, P2-15) |
| 11. Questions | 5 → **4** | (1) did the baseline do what you predicted, with which MLflow number; (2) which change of your recipe mattered most and the one extra run that would prove it; (3) accuracy vs macro F1 on these classes; (4) what happens in production without `model.eval()` |

Grading: TODOs and a notebook that runs end to end 60 %, answers backed by their runs' numbers 40 % (as v2); rubric, `formato_evaluacion.xlsx` and evaluator-agent instructions in the private package.

---

## 8. Changes to `v3_plan.md` (made 2026-12-06)

1. **§3 course map, S02 row:** "Brought in from v2" adds *BatchNorm (one slide)*; "Cut from v2" adds *LayerNorm (→ S06), gradient clipping (→ S05), batch-size noise (S01), four schedules → one*.
2. **§4 S02:** Part 1 title *Multiclass classification*; Part 3 as §2 here; notebook table expanded to 2.1–2.6 + 9 exercises + integrator (as §6–7).
3. **§4b:** add the BatchNorm and Karpathy links; fix the D2L section number after checking it.
4. **§6 Event 1:** Part B with 3 TODOs (model, optimizer, raw-row prediction), split ready; 4 questions.
5. **Flag for S06:** LayerNorm, GELU and warmup are no longer taught in S02 (v2's S06 plan assumed them); S06 introduces LayerNorm and warmup where the Transformer block needs them.
6. **Flag for S03:** v2 F16, F17, F24 and A03 are candidates there.

---

## 9. Open questions for S02

Resolved in rev. 2: integrator TODOs (model · optimizer · raw-row prediction), scheduler (cosine), data (downloaded, not committed), Part A texts (git-ignored `privado/`), spare slides (P1-12a, P3-02a). Exit question (C-02): asked and discussed in class, **not collected**; only the evaluation events are collected.

Also resolved: `CLAUDE.md` data rule changed course-wide (2026-12-06): public datasets are attached on Kaggle or downloaded in Colab, never committed; small files stay in the repo.
