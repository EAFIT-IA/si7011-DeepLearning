# SI7011 v3 — Style guide for decks and plots

Instructor document. It applies the budgets in `CLAUDE.md` to how a deck and a figure look. When a rule here and `CLAUDE.md` disagree, `CLAUDE.md` wins.

The one idea behind every rule: **a student who missed a sentence of the lecture can still follow the slide.** v1 worked because each slide showed one picture and built it up step by step. v2 lost students when slides carried a derivation, two figures and a table at once.

---

## 1. Deck structure

Every session deck has the same skeleton, so students always know where they are.

| Block | Slides | What it has |
|---|---:|---|
| Title | 1 | session number, guiding question |
| Where we are | 1 | the course map with today's session highlighted; one line recalling last session |
| Session outline | 1 | the three parts with their times (4 h: ~2 h lecture + ~2 h practice) |
| **Part 1–3**, each: | ~22 | divider slide → idea slides → (≤ 2) prediction slides → 2 guided-practice slides → 1 exercises slide (the part's 2–3 small exercises) |
| Mental model | 1 | one figure that summarizes the session |
| Exit question | 1 | one question students answer in a sentence |
| *Para leer más* | 1 | the links of that session's *named* topics (`v3_plan.md` §4b) |

Total ≤ 70 slides; each part is ~40 min of slides followed by ~40 min of notebooks (two worked notebooks, ~12 min each, and 2–3 small exercises, ~5 min each). A **build sequence** — the same figure revealed in 2–4 steps on consecutive pages, the way v1 did it — counts as **one slide** in the budget. Builds are encouraged: they are how a complex figure becomes digestible.

### Divider slide
Part number and an academic title ("Learning by gradient descent"), plus one line: *"So far: …  Now: …"*. No content.

---

## 2. Slide types

### Idea slide (most slides)
- **Academic title**: a short noun phrase, the way a textbook names a section — "The artificial neuron", "Matrix form of a layer", "Dropout", "Effect of the learning rate". No sentences, no conversational or catchy phrasing ("Too small crawls, too large bounces"), no questions except on prediction slides.
- **One figure**, taking most of the slide.
- **The takeaway goes in the caption**, not in the title: ≤ 25 words below the figure ("The weights rotate the decision boundary; the bias translates it."), or ≤ 3 short bullets. No paragraphs.
- At most **one** equation, and only after the picture. If the notebook does not use it, it does not go on the slide.
- Instructor notes go in Marp speaker notes (`<!-- ... -->`), not on the slide.

### Prediction slide (≤ 3 per session)
- Title: "Prediction · " + the topic as a noun phrase ("Prediction · Effect of the learning rate").
- Shows the setup of an experiment students will run in the next practice block.
- Asks **one** question with 2–3 options: *"Which curve will go lower: A, B or C?"*
- The answer is revealed in the notebook, not on the next slide.

### Practice slide
- Title: "Guided practice 1.X · " + the notebook's topic for worked notebooks, "Exercises 1.A–1.C" for the exercises slide, one line per exercise.
- Notebook name, the open-in badges, the time (e.g. *25 min*), and **one** sentence of what to look at.

### Named-and-linked slide (level 2 topics, ≤ 2 slides each)
Fixed template:
1. **Title:** the topic's name ("Vanishing and exploding gradients"); the problem is stated in the one-line caption.
2. **One figure** (usually a curve from a run, reused from v2).
3. **One line:** what PyTorch or common practice already does about it.
4. **Footer:** *Para leer más →* link. No derivation, never in Part A.

## 2b. Slide layouts

Every slide uses one of these layouts (classes in `course/quarto/si7011.scss`, helpers in `tools/generadores/gen_s01_v3_slides.py`). They exist so the figure fills the slide and the text sits next to what it explains; a slide that leaves half the page empty uses the wrong layout. The S01 deck is the reference.

| Layout | Class / helper | Use it for | Example (S01) |
|---|---|---|---|
| **Full figure** | `.lienzo` · `fig()`, `build()` | one diagram or plot that carries the idea; builds go here (`.r-stack`) | the artificial neuron, the decision boundary |
| **Figure + side panel** (64 / 36) | `.figpanel` + `.panel` · `figpanel()` | a figure with its equation, its numbers or 2–3 short points; this is where display equations go | worked example, sigmoid, gradient descent, hidden layer |
| **Two panels** | `.dos` · `dos()` | a comparison (before / after, change A / change B), each panel with a short label; the second as a fragment | weights and bias |
| **Code above a wide figure** | `.codigoarriba` · `code_fig()` | code (≤ 8 lines) whose result is a wide diagram | `nn.Linear`, the training loop, autograd |
| **Code + panel** | `.codigo-panel` · `code_panel()` | code whose point is a number or a few steps; the panel holds them, the key number as `.cifra` | parameter count, saving and loading |
| **Equation-led** | `.ecuacion-grande` + `.tres` · `eq_cards()` | an equation without a natural picture, with ≤ 3 definition cards | the cost function |
| **Prediction** | `.prediccion-cuerpo` · `prediction()` | the setup drawn (or written in an orange panel) on the left, the options as tiles on the right | P1-11, P2-11, P3-10 |
| **Practice card** | `.tarjeta` · `practice()` | notebook name, time, open buttons, a thumbnail of the slide figure it implements, and a numbered *What to look at* (≤ 4 items) | guided practices |
| **Exercise cards** | `.ejercicio-tarjetas` · `exercises()` | one card per exercise: id, title, the task in one sentence, source notebook, folder link | exercises slides |

Rules that go with them:
- The **caption** (`.pie`) is a band with a teal bar right under the figure, ≤ 25 words. It is the only text under a figure.
- **Display equations** sit in a side panel or in the caption band, never alone under a small figure.
- **Figures are drawn to fill their frame**: elements and text sized for a full slide, little empty canvas (see §3). A figure that looks small in the full-figure layout needs redrawing, not a bigger frame.

---

## 3. Plots

All plots — slide figures and notebook outputs — use the same style, so a curve in the notebook looks like the curve on the slide.

```python
from tools.paleta import usar_estilo, C, curvas
usar_estilo()            # loads tools/si7011.mplstyle
```

### Colors have fixed roles

| Role | Color | Use |
|---|---|---|
| Main series / training | blue `#1f6fb4` | the thing we are looking at |
| Compared series / validation | orange `#d9631e` | the thing it is compared against |
| **The one change** / model / "new" | teal `#167d78`, thicker | the variant introduced on this slide |
| Error, loss, leakage, what fails | red `#c0392b` | only for something going wrong |
| Reference / baseline / "before" | gray `#9aa0a6`, dashed | earlier results, common-sense baseline |

Blue–orange is safe for color-blind readers; never put red and green side by side. A plot that compares "before vs after" is **gray dashed vs teal thick**, always (`curvas(..., rol="referencia")` / `rol="cambio"`).

### Rules
1. **One message per plot.** The slide caption states it; the plot itself has no title.
2. **≤ 4 series.** More than that becomes two plots or a table.
3. **Label lines at their end, not with a legend**, when there are ≤ 4 (`curvas` does it).
4. **Axes say what and in which unit:** "MAE (°C)", "accuracy (%)", "época". Integer ticks for epochs.
5. **Same axis range** on plots that are compared side by side or across a build sequence.
6. **Real runs over synthetic data** whenever the plot claims something about training. Notebooks save their results (`resultados_*.json`, as in v2) and slide figures are drawn from those files, so the number on the slide is the number students get.
7. **Text is readable from the back of the room:** ≥ 14 pt at slide size (the style sets 14–17 pt for an 11 × 5.5 in figure).
8. **Language:** slide figures in English, notebook figures in Spanish.

### Files
- One script per figure: `sessions/0X_*/figures/make_s0X_fYY_<name>.py`, run from the repo root, fixed seeds.
- Output next to the script: `s0X_fYY_<name>.svg` for plots and diagrams, `.png` at 200 dpi for images and photos. White background, no spaces in filenames.
- Each session's `figures/figures.md` lists every figure: ID, slide, purpose, file, status.

---

## 4. Diagrams and animations

- **Diagrams** (architectures, data flows) use the same palette: teal for the model, gray for fixed or reused parts, orange for what is highlighted. Boxes and arrows, no 3-D, no decorative icons.
- **The same object is drawn the same way all course long:** a neuron, a layer, a residual block, an attention head look identical in S01 and in S06. Reuse the figure instead of redrawing it.
- **Animations** (manim) only when movement *is* the idea: gradient descent stepping, a kernel sliding, attention weights forming. The PDF gets a poster frame; the animation plays from the PC.
- **Image-generator figures** are listed in `figures/figure_prompts.md`; everything made by script is not.
- **Draw for the frame.** A figure is drawn for the layout frame it goes in (§2b): canvas with the frame's aspect (full figure 11 × 5.5 in, figure + panel 7.5 × 5.5, two panels 6 × 5.5 each, strip under code 11 × 2.8), content filling at least ~60 % of the canvas, every label ≥ 14 px at slide size. A figure used in two frames gets two outputs from the same script.

## 4b. Reuse, adapt or redraw

Earlier versions (v1 decks, v2 figures, other sessions) are the first place to look for a figure, but a figure is reused only if it meets today's rules. For each figure on the pending list, check the candidate against the questions below, in order, and record the decision and the file it starts from in the session's `figures/figures.md`.

| Decision | When | What it means |
|---|---|---|
| **Reuse as is** | **all** of these hold: it shows exactly the slide's one idea · notation is v3 (§5: no J, J_B, L_i, δ, ∇θ, g, θ′) · no title or slide text baked in · not an image-generator picture (unless the session plan asks for one) · it fills its layout frame (fill ≥ ~60 %, labels ≥ 14 px at slide size) · for a result: drawn from the current notebook's saved results | link the file; nothing to produce |
| **Adapt** | the **composition** (what is drawn, where, in what order) is right for the slide, and what fails is local: notation, a label, a baked title, font size, colours not by role, the canvas aspect for a different frame, missing build steps | keep the composition and change only what fails. The source must be a script or an editable SVG; a PNG without source is re-made as a script that copies its composition. Name the starting file in the inventory |
| **Redraw** | any of: the composition carries several ideas, a derivation or a removed topic (δ signals, the regression thread, J_B) · the course already has its own drawing of that object (the F22 neuron, the F30 layer: §4, *same object drawn the same way*) · the content is small and enlarging it needs a new layout · it is an image-generator picture and the plan asks for none · it claims a training result that is not from the current notebook run | a new `make_s0X_fYY_*.py`; it may borrow numbers or ideas from the old figure, which the inventory names |

Rules of thumb:
- **A good composition is worth adapting even when everything else is wrong** (v2 F01 → the v3 training loop strip; v2 F04 → the v3 pipeline). A correct figure with the wrong composition is not worth keeping.
- **Never reuse a figure with forbidden notation unchanged**, even for one slide: students meet the symbol and ask.
- **Results are never reused across versions.** A curve or a boundary is redrawn from the JSON the current notebook writes, so the number on the slide is the number students get (§3, rule 6).
- **Figures that do not fit this session can fit another.** Note them in the inventory with where they could go (e.g. v2 F05C–F05E, softmax and multiclass cross-entropy → S02 Part 1).

---

## 5. Math and notation on slides

- Minimal set: x, ŷ, θ, L, η, φ (generic activation), σ (sigmoid only).
- ≤ 8 display equations per deck, each used in a notebook.
- Any symbol on a slide is said in words the first time ("η, the learning rate").
- Derivations are never on a slide; if a topic needs one, it is a *named* topic with a link.

---

## 6. Checklist before a deck is done

- [ ] ≤ 70 slides (build sequences count once), 3 parts, ≤ 6 prediction slides, 2 guided practices + 1 exercise per part
- [ ] Every title is an academic noun phrase; every takeaway is in a caption
- [ ] No slide has more than one figure, ~25 words, one equation
- [ ] Every plot uses `usar_estilo()` and the color roles; before/after is gray vs teal
- [ ] Every figure in `figures.md`, every script reruns from the repo root
- [ ] Every taught topic appears in a notebook; every named topic has its link on *Para leer más*
