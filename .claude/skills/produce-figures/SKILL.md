---
name: produce-figures
description: Complete pending SI7011 v3 session figures in a batch, with reproducible source, mathematical and visual QA, slide integration and consolidated review. Use for production, not for redesigning completed figures.
---

# Batch figure production

Read CLAUDE.md, course/style_guide.md, course/plans/v3_plan.md,
the requested session plan and tools/FIGURE_WORKFLOW.md from repository root.
Default to the explicitly requested session; if none is specified, use the
session whose inventory and plan the user is actively working on. Never
invent a plan for a session without an approved v3 plan.

## Preflight

1. Inspect git status, current branch, remote and upstream. Never discard or
   stash another agent's changes without permission. Work on main (v3-plan
   is retired) unless the instructor names another branch; fetch it and
   fast-forward a clean working tree only when appropriate. Do not force
   push or rebase shared history. Never delete or overwrite a v2 asset that
   a v2 deck still references: give the v3 version a new name.
2. Locate sessions/0X_*/figures/figures.md and the actual v3 deck and generator.
   Run the validators in the workflow guide. Use the v3 inventory (not legacy
   v2 "pending production") and reconcile placeholder IDs with actual assets,
   existing source scripts and slide references. An existing candidate file
   may need integration rather than regeneration; inspect it first.
3. Build a queue of only genuinely pending entries, in slide order. Include
   entries with provisional code or reused visuals (e.g. S01 F28, F30φ),
   even if there is no dashed placeholder. Keep a separate queue of
   notebook-dependent results and mark any missing prerequisites as blocked.
   A pilot is not an experimental result. A completed entry is not work.

## Per-figure loop

- Read the exact specification, adjacent slides and shared notation. Apply
  course/style_guide.md §4b (reuse, adapt or redraw) using the decision and
  "start from" file recorded in the inventory; if the inventory has none,
  decide with §4b and record it before producing. Reuse the course's own
  neuron/layer/architecture primitives. Adapt only what fails.
- Draw for the layout frame the deck puts the figure in (style_guide §2b and
  §4, the frame table in the session's figures.md): canvas aspect, content
  fill ≥ ~60 %, labels ≥ 14 px at slide size. A figure used in two frames gets
  two outputs from one script.
- Select the tool based on content: NumPy/Matplotlib for exact curves and
  numeric examples; programmatic SVG/Matplotlib (or Graphviz where suitable)
  for diagrams; Manim only when motion is the concept; actual notebook runs
  for experiment results. Use an image generator only if the session plan
  calls for an illustrative image and the tool is available; otherwise mark
  that task blocked. S01 v3 explicitly uses no image-generator figures.
- Create reproducible source and final assets next to the session inventory.
  Use shared palette and drawing helpers, fixed seeds, a white canvas sized for its frame (default 11 × 5.5 in);
  canvas, English labels, course notation, readable typography, no title
  duplicating the slide heading. Preserve frame sizes and axes across builds.
  Use the approved experiment's actual saved results, and record provenance.
- Run the source from the repo root, check mathematics (assertions, shapes,
  numerical values and edge cases) and render each output to a preview.
  Inspect each preview at slide size; correct overlaps, cropping, unreadable
  text, misleading colors or arrows. Automated file checks are not a
  substitute for visual or semantic inspection. If vision is unavailable,
  state that manual review is required; do not claim visual validation.
- Edit the slide generator, not just the generated QMD; preserve caption,
  notes, equations and fragment sequence. Regenerate QMD using the session's
  documented command. Mark the inventory entry done only after assets,
  source and slide integration exist; update pending counts and notes.
- Run preflight/validators again. If possible render the slide/deck with
  Quarto; inspect the affected slides, including PDF fragment pages.
- Review git diff and stage only the current figure and its integration.
  Commit with the figure ID and concise message. If pushing is authorized,
  fetch before pushing, use normal fast-forward pushes, and reconcile a
  non-fast-forward conflict without overwriting anyone else's work. Refresh
  the queue from the new branch state. Continue without asking for approval.
  If a figure is blocked, record the reason and continue.

## Final review

After completing all feasible figures, regenerate the full deck and PDF
using the course's Quarto export tool, if installed. Generate contact sheets
from the actual referenced still assets (or only the figures changed during
the batch). Validate all references and report pending entries, pilots,
notebook prerequisites, commits, and any render or visual-QA limitations.
Do not mark the batch complete or claim PDF export if prerequisites failed.
Only use strict validation when all intended pending work has been completed.
Do not commit large temporary preview or contact-sheet files unless requested.
