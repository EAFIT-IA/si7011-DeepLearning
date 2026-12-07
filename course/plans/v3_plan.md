# SI7011 — Version 3 of the course

## Course redesign plan (draft)

> **Take the 2026-1 course students liked (v1, `jdmartinev/SI7011-DeepLearning`), keep the parts of the 2026-2 course (v2, this repo) that are worth it, and cut the rest.**

Instructor planning document, same role as `S04_plan.md`–`S06_plan.md`, at course level. Nothing is built from it yet. Branch: `v3-plan`.

**Status: draft.** Decisions below are proposals; open questions are at the end.

---

## 1. What went wrong in v2, in numbers

| | v1 (2026-1) | v2 (2026-2) | v3 target |
|---|---|---|---|
| Slides per session | long PDFs, but mostly incremental builds of one figure; almost no derivations | 70–84 Marp slides, 5 parts | **≤ 70 slides, 3 parts**, one idea each (4-hour session: ~2 h lecture + ~2 h practice) |
| Display equations per deck | a handful | S01: 42 · S02: 51 · S03: 22 · S04–S06: 12–16 | **≤ 8**, only the ones students use in a notebook |
| Notebooks per session | many, short (120–250 lines, 8–26 one-line-ish code cells), one change each, plus 5+ tiny exercises per lecture | 5 worked + 1 integrating, 30–54 cells, 230–360 lines each | **6 worked notebooks + 6–9 tiny exercises** (2 + 2–3 per part, v1 format, solutions public) + an integrating exercise only where it is graded |
| Tooling | PyTorch (+ Lightning) | PyTorch + MLflow + Optuna + HF + TRL | PyTorch; MLflow only inside graded integrators; HF/TRL only in S06; **no Optuna** |

The three things you flagged as the problem: **math/notation density, too many ideas per session, notebook load.** Every rule in section 2 attacks one of them.

What v2 got right and stays: the guiding question per session, prediction-before-experiment slides, reusing the same datasets across sessions (EuroSAT, Bike Sharing, IMDB) so results have a reference, the animations, the evaluation events, and three topics — **Vision Transformers, self-supervised / representation learning, foundation models.**

---

## 2. Design rules for v3

1. **One idea per slide, intuition first.** A formula appears only after the picture, and only if a notebook uses it.
2. **Three tiers per topic, so nothing valuable is lost:**
   - **Teach** — slides + notebook + can be asked in an exam.
   - **Name it, show it, link it** — at most 2 slides: the problem in words, one figure or curve, what PyTorch / practice does about it, and a *Para leer más* link. No derivation, no notebook, not in Part A. Students know the problem exists and where to read about it.
   - **Skip** — not in the deck.

   Each deck ends with one *Para leer más* slide that collects that session's links (section 4b).
3. **Three parts per session** of ~80 min: ~40 min of slides (~23), then ~40 min of notebooks. ≤ 2 prediction slides per part. *(Revised 2026-12-05: the first draft's 40 slides were too little for a 4-hour session; the fix for v2 is density per slide, not fewer slides.)*
4. **Minimal notation.** Keep x, ŷ, θ, L, η, φ (activation), σ (sigmoid only). Drop J(θ), J_B, L_i, δ as slide notation; say it in words ("the loss of the batch", "the signal that flows back").
5. **Notebooks in v1 style** (rules in `CLAUDE.md`): the same numbered skeleton in every notebook, short inspection cells, models built step by step, ≤ ~250 lines, < 10 min on a Colab T4, each adding **one** change to the previous one. Each part closes with **2–3 tiny exercises**, each changing one thing in a worked notebook (README + marked copy, solution in the git-ignored `notebooks/soluciones/`, shared after class). Material adapted from Raschka & Lightning AI's *Deep Learning Fundamentals* carries an attribution line.
6. **Integrating exercises only where graded** (S02, S03, S06 — the Part B of each event), in addition to the small exercises.
7. **Every taught topic must be used later or graded.** If it does not feed a notebook, an exam question or a later session, it drops to *name it* or *skip*.

---

## 3. Course map

| Session | Guiding question | Spine comes from | Brought in from v2 | Cut from v2 |
|---|---|---|---|---|
| **S01 · Learning** | How does a neural network learn? | v1 L1 (one neuron → a layer → logistic regression → PyTorch); perceptron dropped | gradient-descent and ReLU-building-block animations, decision-boundary figures | regression/MSE thread (E1), dataset objective formalism, chain-rule derivation, δ signals, per-parameter gradients |
| **S02 · Training well** | How do we train a network that generalizes? | v1 L2 (softmax, regularization, LR, **optimizers: momentum, Adam**, activation functions, checkpoints, debugging) | diagnostics map, train/val curve reading, BatchNorm (one slide), Covertype + MLflow integrator; *named + linked*: vanishing/exploding gradients, initialization | Xavier/He derivations, variance-propagation math, BN train/inference details, LayerNorm (→ S06), gradient clipping (→ S05), batch-size noise (S01 has batch size), four schedules → one (cosine), residuals (→ S03), Optuna |
| **S03 · Vision** | How does image structure shape the network? | v1 L3-04 (CNN, augmentation, ResNet, transfer) | **ViT** (patches → tokens → pretrained ViT), EuroSAT integrator | equivariance formalism, 1×1 conv, params-vs-compute, ViT from scratch, no-position ablation |
| **S04 · Learning without labels** | Can a network learn useful features with no labels? | v2 S04, trimmed (v1 only had SimCLR) | **autoencoders, denoising, SimCLR, k-NN / linear probe / few labels** | linear AE = PCA, pretext-task zoo, MAE part (one bridge slide only), InfoNCE derivation, temperature, collapse, negatives/batch size, S04 integrator |
| **S05 · Sequences** | How does a network remember the past? | v1 L5 (windows, RNN, LSTM, Bike Sharing) | leakage/temporal split, baseline, text as sequence (tokens, embeddings) | BPTT math, truncated BPTT, recurrent regularization, seq2seq + Bahdanau attention (its intuition opens S06), S05 integrator |
| **S06 · Transformers & foundation models** | What if we keep only attention, and pretrain at scale? | v1 L6 (Transformer figures, DistilBERT/LoRA notebooks) | **foundation models: CLIP zero-shot on EuroSAT, Chronos on Bike Sharing, SFT with LoRA**, loss-on-the-answer figures | √d_k, attention cost, parameter counting, pre/post-norm, scaling/compute-optimal, sampling, Transformer-from-scratch notebook |

---

## 4. Session by session

> The per-session tables below were drafted for 4 notebooks per session. Each session's own plan (`v3_S0X_plan.md`) expands them to 6 worked notebooks + 6–9 small exercises and ~70 slides; S01 is done. v1 exercises to reuse are listed in each session plan.

Notebook sources: **v1** = `jdmartinev/SI7011-DeepLearning`, **v2** = this repo. "Adapt" means rewrite to the rules in section 2.

### S01 · Learning

Detailed plan: [`v3_S01_plan.md`](v3_S01_plan.md).

| Part | Content |
|---|---|
| 1 · One neuron, then a layer | what learning from data is; one neuron: weights and bias (z = w·x + b); several neurons: w·x becomes W x, each row of W is one neuron; shapes in `nn.Linear` |
| 2 · Learning by gradient descent | sigmoid, BCE, the cost as the average loss, gradient descent, learning rate, the gradient has the shape of W, mini-batches; the PyTorch loop (v1 1_2–1_3 + v2 GD animations) |
| 3 · Going nonlinear | why stacking linear layers is not enough, ReLU, hidden layers and decision boundaries, the computational graph of the MLP, backprop as *one* animated slide, layers as building blocks (forward and backward per layer), autograd does it for us |

| Notebook | Source |
|---|---|
| 1.1 La neurona artificial | v1 `what-is-pytorch` (tensors) + new, built in the v1 perceptron notebook's style |
| 1.2 La capa lineal | new |
| ✎ 1.A–1.C | random weights (v1 ex. 2 idea) · a layer by hand · counting parameters |
| 1.3 Autograd y descenso de gradiente | v1 `automatic-differentiation` (adapt) |
| 1.4 Regresión logística en PyTorch | v1 `logreg-part` (Raschka, unit 3.6; adapt + attribution) |
| ✎ 2.A–2.C | learning rate (v1 ex. 3 idea) · standardization (v1) · banknotes (v1) |
| 1.5 MLP: XOR y media luna | v1 `mlp-pytorch-xor` (Raschka, unit 4; adapt + attribution) |
| 1.6 Del entrenamiento a la predicción | new: save → load → predict |
| ✎ 3.A–3.C | changing the layers (v1) · another activation · a tabular dataset (breast cancer) |

### S02 · Training well

Detailed plan: [`v3_S02_plan.md`](v3_S02_plan.md).

| Part | Content |
|---|---|
| 1 · Multiclass classification | Fashion-MNIST, images as vectors, softmax, cross-entropy, one-hot vs class indices, the initial loss ≈ ln C, `Dataset` (with a `transform`) and `DataLoader` (v1 2_1 + S01 F05C–F05E adapted) |
| 2 · Overfitting and regularization | train/validation/test, reading train/val curves, early stopping + checkpoint of the best model, weight decay, dropout, `train()` vs `eval()` (v1 2_2 + v2 figures redrawn from real runs); augmentation is left to S03, where it is taught on images (decided 2026-12-06) |
| 3 · A training recipe | learning rate and a search over η; **optimizers as in v1**: SGD → momentum → Adam (RMSProp named as Adam's second half), AdamW in code; **one scheduler (cosine)**, warmup as an exercise; choosing an activation (one slide); BatchNorm (one slide); sanity checks, diagnostics map, reproducibility (one slide + one cell) |
| *Named + linked* (2 slides) | **Gradients can vanish or explode with depth** — gradient size per layer, sigmoid vs ReLU (real run), one sentence on why ReLU, BatchNorm and residuals help. **Initialization matters** — all-zeros vs default curve (real run), "PyTorch already uses Kaiming-style init in `nn.Linear`", no formulas. Links in 4b |

| Notebook | Source |
|---|---|
| 2.1 Regresión softmax | v1 `mlp-pytorch-mnist` without the hidden layer (Raschka 4.3) |
| 2.2 Dataset y DataLoader | v1 `dataloaders-define-and-run` (Raschka 4.4) |
| ✎ 1.A–1.C | softmax by hand · Dry Bean (the v2 S01 multiclass tabular exercise, moved from 1.4) · a hidden layer (v1 ex. 1) |
| 2.3 Sobreajuste y early stopping | v1 `part3-checkpointing` (Lightning → PyTorch) |
| 2.4 Dropout y weight decay | v2 2.3, cut to dropout / weight decay |
| ✎ 2.A–2.C | dropout probability · more data · forgetting `model.eval()` |
| 2.5 Tasa de aprendizaje y optimizadores | v2 2.2 cut to SGD → momentum → Adam + cosine; v1 `part5-*` scheduler notebooks as reference |
| 2.6 Depurar y reproducir | v1 `4_debugging` + `3_reproducibility` (port from Lightning) |
| ✎ 3.A–3.C | warmup + cosine (v1) · AdamW (v1) · BatchNorm |
| **Integrador** (Evento 1, Parte B) | v2 2.6 Covertype + MLflow, 3 TODOs: model, optimizer, prediction on raw rows (the split comes ready) |

Data is not committed (decided 2026-12-06, rule in `CLAUDE.md`): attached as a Kaggle dataset input, or downloaded in Colab (torchvision, UCI, `sklearn.fetch_covtype`).

### S03 · Vision

| Part | Content |
|---|---|
| 1 · Convolution | image as tensor, why flattening fails, kernel as pattern detector, channels, padding/stride, pooling, receptive field (v1 CNN deck visuals + v2 kernel figures) |
| 2 · CNNs that work | anatomy of a CNN, residual block (intuition: a shortcut for the signal), augmentation, **transfer learning**: linear probe vs fine-tuning (v1 + v2) |
| 3 · From patches to attention | image as a sequence of patches, self-attention in one slide, position must be added, ViT, inductive bias vs data (v2 Part 5) |

| Notebook | Source |
|---|---|
| 3.1 MLP frente a CNN en CIFAR-10 | v1 `part-1-mlp` + `part-2-cnn` (merge) |
| 3.2 ResNet y data augmentation | v1 `part-4/5-resnet` + `2_data_aug` baseline vs augmented |
| 3.3 Transfer learning | v1 `3_transfer` last-layer → fine-tune all → two stages, as one chain |
| 3.4 ViT preentrenado | v2 3.5, keep sections 1 (patches), 5 (pretrained ViT), 6 (`[CLS]` attention); drop ViT from scratch |
| **Integrador** (Evento 2, Parte B) | v2 3.6 EuroSAT, 3 TODOs |

### S04 · Learning without labels

| Part | Content |
|---|---|
| 1 · Representations and autoencoders | a representation as new coordinates, encoder–bottleneck–decoder, latent space, denoising |
| 2 · Self-supervised learning | labels from the data itself; contrastive learning with SimCLR (two views, pull/push), masked prediction in one bridge slide → BERT/MAE in S06 |
| 3 · Is the representation any good? | k-NN, linear probe, few labels, t-SNE look |

| Notebook | Source |
|---|---|
| 4.1 Autoencoder en Fashion-MNIST | v2 4.1, keep sections 1, 4, 5 |
| 4.2 Denoising autoencoder | v2 4.2, keep section 2 |
| 4.3 SimCLR | v2 4.4 (with the pre-trained checkpoint) / v1 `part-4-SimCLR` |
| 4.4 Evaluar representaciones | v2 4.5, keep sections 1, 3, 4; *Tu turno*: SimCLR vs ImageNet features on EuroSAT with 10 labels/class (the idea of the v2 integrator, as one short task) |

### S05 · Sequences

| Part | Content |
|---|---|
| 1 · Sequences as data | order matters, windows, temporal split and leakage, common-sense baseline (v2 Part 1) |
| 2 · Recurrent networks | the recurrent cell unrolled, vanishing gradients in one slide + clipping, LSTM and GRU with v1 RNN figures and v2 animations |
| 3 · Text as a sequence | tokens, vocabulary, embeddings, padding; LSTM classifier; the single-vector bottleneck as a teaser for S06 |

| Notebook | Source |
|---|---|
| 5.1 Ventanas y línea base | v2 5.1 (Jena) or v1 `rnns/part-1..3` |
| 5.2 RNN → LSTM → GRU | v1 `part-4/5/6` (three near-identical 318-line copies) collapsed into one chain |
| 5.3 Bike Sharing con LSTM | v1 `excercise/` (adapt); the dataset S06 comes back to |
| 5.4 Texto: embeddings y LSTM en IMDB | v2 5.4, keep sections 1, 3, 5, 8 |

### S06 · Transformers and foundation models

| Part | Content |
|---|---|
| 1 · Attention and the Transformer | from "look back" to self-attention, Q/K/V, multi-head, causal mask, positions, the block as one figure, encoder (BERT) vs decoder (GPT) — **v1 Clase06b figures + v2 F-figures** |
| 2 · Pretraining and foundation models | subword tokens, next-token and masked prediction, what a foundation model is, zero-shot as a claim to check, beyond text (CLIP, Chronos) |
| 3 · Using a pretrained model | frozen features, fine-tuning, LoRA, from a language model to an assistant, loss only on the answer |

| Notebook | Source |
|---|---|
| 6.1 Autoatención en pocas líneas | v2 6.1, keep sections 1, 2, 4, 5 |
| 6.2 Modelos fundacionales sin entrenar | v2 6.4: CLIP zero-shot on EuroSAT, Chronos on Bike Sharing |
| 6.3 Congelar, ajustar o LoRA | v2 6.5 / v1 `Lecture06/rnns` part 2–5 (IMDB DistilBERT) |
| 6.4 Ajuste supervisado con TRL | v2 6.3 (Dolly-15k español) |
| **Integrador** (Evento 3, Parte B) | v2 6.6, 3 TODOs |

### 4b · *Para leer más* — what gets named and linked

| Session | Named, not taught (≤ 2 slides each) | Link |
|---|---|---|
| S01 | backpropagation step by step (chain rule, gradients per weight) | [3Blue1Brown — What is backpropagation really doing?](https://3blue1brown.com/lessons/backpropagation) · [Backpropagation calculus](https://3blue1brown.com/lessons/backpropagation-calculus) · [D2L §5.3 Forward/Backward Propagation and Computational Graphs](https://d2l.ai/chapter_multilayer-perceptrons/backprop.html) |
| S01 | universal approximation (sums of ReLUs draw curves) | [3Blue1Brown — Neural networks series](https://3blue1brown.com/neural-networks) |
| S02 | vanishing / exploding gradients; initialization (Xavier, Kaiming) | [D2L §4.4 Numerical Stability and Initialization](https://d2l.ai/chapter_multilayer-perceptrons/numerical-stability-and-init.html) · [deeplearning.ai — Initializing neural networks](https://www.deeplearning.ai/ai-notes/initialization/) (interactive) |
| S02 | the optimizer family in depth (Nesterov, AdaGrad, RMSProp, Adam variants) | [Ruder — An overview of gradient descent optimization algorithms](https://www.ruder.io/optimizing-gradient-descent/) · [Distill — Why Momentum Really Works](https://distill.pub/2017/momentum/) |
| S02 | BatchNorm in depth; a practical training recipe | [D2L §8.5 Batch Normalization](https://d2l.ai/chapter_convolutional-modern/batch-norm.html) · [Karpathy — A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/) |
| S04 | InfoNCE, temperature, collapse, other contrastive methods | [Lilian Weng — Contrastive Representation Learning](https://lilianweng.github.io/posts/2021-05-31-contrastive/) |
| S05 | backpropagation through time and why gradients vanish over long windows | [D2L §8.5 Backpropagation Through Time](https://d2l.ai/chapter_recurrent-neural-networks/bptt.html) |
| S06 | the Transformer step by step (scaled dot product, √d_k, positions) | [Jay Alammar — The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) |

The *named* topics can show up in the integrative project (a student who hits exploding gradients knows the word and where to read), but not in Part A of an event.

---

## 5. Notebook count

| | v2 | v3 |
|---|---:|---:|
| Worked notebooks | 30 | 36 (6 per session) |
| Exercises (ungraded, v1 format, solutions public) | — | 36–54 (6–9 per session) |
| Integrating exercises | 6 | 3 |
| Typical size | 30–50 cells | ≤ 15 code cells |

---

## 6. Evaluation

Structure unchanged (Part A short questions in class, Part B integrator in pairs, one repo per pair). What changes:

- **Event 1 (S01–S02):** questions rewritten to the trimmed content: curves, regularization, optimizers and learning rate are in; initialization and vanishing gradients are only named, so they are not asked; still 6 questions, 30 min. Part B: the Covertype integrator with 3 TODOs (model, optimizer, prediction on raw rows) and 4 questions. Blueprint in `v3_S02_plan.md` §7; question texts, key and rubric in the git-ignored `evaluations/event_1/privado/`.
- **S06 note (from S02):** LayerNorm, GELU and warmup are no longer taught in S02 (v2's S06 assumed them); S06 introduces them where the Transformer block needs them. v2 F16, F17, F24 and A03 are figure candidates for S03.
- **Event 2 (S03–S04):** add 1–2 questions on autoencoders / SimCLR / linear probe, since S04 is now in scope; Part B stays EuroSAT.
- **Event 3 (S05–S06):** drop questions on seq2seq, Transformer parameters and attention cost; 6 questions instead of 8, 30 min.
- Evaluator-agent packages (rubric, xlsx, instructions) updated per event after its sessions are rebuilt; rubrics stay private.

---

## 7. Build order

1. Approve this plan (or edit it).
2. Course-level files: `course_structure.md`, root `README.md`, `evaluation_strategy.md`.
3. Per session, in order S01 → S06: slide deck cut to ≤ 40 + *Para leer más* slide, then notebook chain, then the event that closes the pair.
4. Old v2 material stays in git history; nothing is deleted from `main` until the v3 branch is merged.

Rough effort: S01–S02 and S05 are mostly **adaptation of v1** (port Lightning parts to PyTorch, rewrite to the notebook rules). S03, S04, S06 are mostly **cutting v2** — less new writing, more deletion.

---

## 8. Open questions

1. **Slide language.** v1 decks were in Spanish; v2 are in English. Keep English, or go back to Spanish to lower the load?
2. **Old v1 PDF decks.** Reuse them as they are for S01–S02 (fast, proven) or rebuild in Marp in the v2 visual style (consistent, slower)?
3. **Deployment.** v1 had a FastAPI/inference notebook in L03-04 and L06; v2 left it out. Keep out, or add one optional notebook in S06?
4. ~~**Slide tool: Marp or Quarto (Reveal.js).**~~ **Decided 2026-12-06: Quarto.** The instructor presents the HTML deck from the PC with a pen digitizer instead of a PDF on a tablet, so the tablet check is no longer needed; the Quarto chalkboard (`chalkboard: true`) is for writing over slides. The S01 deck (`sessions/01_learning/slides/S01_v3_slides.qmd`, generated by `tools/generadores/gen_s01_v3_slides.py`) is the reference for S02–S06; PDF export with `tools/quarto_pdf.py` is the handout.
5. **Integrative project (35 %).** Keep as in `evaluation_strategy.md`, or simplify its checkpoints in line with the lighter course?
