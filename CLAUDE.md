# SI7011 — Deep Learning · working rules for v3

This branch (`v3-plan`) rebuilds the course as **v3**: the spine of the 2026-1 course (v1, `jdmartinev/SI7011-DeepLearning`, read-only reference) plus the parts of the 2026-2 course (v2, `main` of this repo) worth keeping — **Vision Transformers, self-supervised / representation learning, foundation models.**

v2 was too hard to follow for this audience (master's students, many not from CS). The three problems to avoid: **math/notation density, too many ideas per session, notebook load.**

**Style of decks and plots:** [`course/style_guide.md`](course/style_guide.md) — deck skeleton, slide types, color roles, plot rules; plots use `tools/si7011.mplstyle` via `tools/paleta.py`.

**Source of truth for content:** [`course/plans/v3_plan.md`](course/plans/v3_plan.md) — course map, session-by-session sources, the *Para leer más* links, evaluation changes, open questions. Read it before planning or building anything.

## Workflow

- **One conversation per session, in order S01 → S06.** Each session gets its own plan in `course/plans/v3_S0X_plan.md` before anything is built.
- Each session plan starts with a table of **what earlier sessions promised it** (forward references in their plans, slides or notebooks), as in `course/plans/S06_plan.md`.
- If a session plan moves, adds or drops a topic, **update the course map in `v3_plan.md` in the same conversation**.
- Evaluation events are planned in the conversation of the second session of their pair: Event 1 with S02, Event 2 with S04, Event 3 with S06.
- Work on `v3-plan` (or a branch from it). Nothing is deleted from `main` until v3 is merged. v2 material is reference: cut and adapt it, do not rewrite from zero what already works.

## Three levels per topic

| Level | What it gets |
|---|---|
| **Teach** | slides + notebook; can be asked in Part A of an event |
| **Name it, show it, link it** | ≤ 2 slides: the problem in words, one figure or curve, what PyTorch / practice already does about it, a link. No derivation, no notebook, not in Part A |
| **Skip** | not in the deck |

Every taught topic must feed a notebook, an exam question or a later session; otherwise it drops a level. Each deck ends with one *Para leer más* slide with that session's links.

## Budgets

| | Limit |
|---|---|
| Session | **4 hours: ~2 h lecture + ~2 h practice**, in **3 parts** of ~80 min (~40 min slides → ~40 min notebooks) |
| Slides per session | ≤ 70 (~23 per part); a build sequence counts as one slide |
| Display equations per deck | ≤ 8, only ones a notebook uses; picture first, formula after |
| Prediction-before-experiment slides | ≤ 6 per session (≤ 2 per part) |
| Notebooks per session | per part: **2 worked notebooks + 1 exercise notebook** → 6 worked + 3 exercises |
| Notebook size | ≤ 15 code cells, ≤ ~150 lines, < 10 min on a Colab T4 (worked and exercise alike) |
| Exercise notebooks | 3–5 TODOs, ungraded; solutions in the public repo, `notebooks/soluciones/` |
| Integrating exercises | only where graded: S02 (Event 1), S03 (Event 2), S06 (Event 3); 3 TODOs each; in addition to the exercises |

## Conventions

- **Language:** slides in English, notebooks and student READMEs in Spanish (open question in `v3_plan.md`, section 8).
- **Notation, minimal:** x, ŷ, θ, L, η; φ for a generic activation, σ only for the sigmoid. Do not use J(θ), J_B, L_i or δ on slides; say it in words.
- **Slide tool — pending decision, Marp or Quarto:** v2 decks are Marp. Since v3 rewrites every deck, it is the moment to move to **Quarto (Reveal.js)** if it is worth it: native fragments for v1-style builds, one shared `.scss` theme, figures drawn in the deck from saved notebook results, a path to a course book. **First task of the S01 conversation:** convert one cut-down part of S01 to Quarto as a pilot, with `pdf-separate-fragments: true`, and export the PDF; the instructor checks it on the tablet (the PDF is what is presented). Decide then, record the decision here and in `v3_plan.md` §8, and build all v3 decks with the chosen tool. Until decided, write slide content as plain Markdown and keep Marp-only syntax (`![bg]`, `_class`) to a minimum so either tool works.
- **Slide titles are academic:** short noun phrases, as textbook section headings ("The artificial neuron", "Gradient descent", "Matrix form of a layer"). No claim-sentences, catchy or conversational titles; the takeaway goes in the caption under the figure (`style_guide.md` §2).
- **Slides:** one idea per slide; more slides is fine, denser slides are not (v2 failed on density: equations, several figures and derivations per slide). Animations are kept where they show something a still figure cannot; the PDF is presented from a tablet, animations from the PC.
- **Notebooks:** v1-style chains — each worked notebook adds **one** change to the previous one. Worked (solved) examples with a short *Tu turno* at the end; each part closes with an **exercise notebook** (TODOs on a new dataset or variation, solution in `notebooks/soluciones/`). Code comments link the code to the slide. Insist on the data → training → deployment pipeline. Pure PyTorch (no Lightning); Hugging Face / TRL / peft only in S06; MLflow only inside graded integrators; no Optuna. Every notebook has open-in Colab, Kaggle and Lightning badges (`tools/add_open_in_badges.py`).
- **Datasets reused across sessions** so each result has a reference: Fashion-MNIST, CIFAR-10, EuroSAT, Bike Sharing, IMDB.
- **Figures:** `figures/figure_prompts.md` holds only figures for an image generator; figures and animations made by script do not go there.
- **Student-facing READMEs** are written for students: no instructor or maintenance notes.

## Evaluation

- Each event is two things only: **Part A** short questions in class (≤ 6, 30 min, individual, no computer) and **Part B** the integrating notebook (pairs, one week). Students complain about long assessments — keep them short.
- Part B goes to **one private GitHub repo per pair for the whole course**, with `jdmartinev` as collaborator.
- Part B is graded by an evaluator agent: per event, a rubric `.md`, a `formato_evaluacion.xlsx` with weights and formula, and agent instructions. **Rubrics and the Part A answer key never go in this public repo.**
