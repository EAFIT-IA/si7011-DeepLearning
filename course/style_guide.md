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
