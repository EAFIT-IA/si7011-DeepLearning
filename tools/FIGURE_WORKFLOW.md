# SI7011 v3 — batch figure workflow

The coding agent is the orchestrator. These utilities provide read-only
preflight, machine-readable queue, file validation, generator drift checking
and contact-sheet rendering; they do **not** generate new pedagogical content
or certify mathematical correctness automatically. The canonical agent skill
is [produce-figures](../.claude/skills/produce-figures/SKILL.md).

## Start a session batch

From the repository root, in Claude Code or Codex, request:

> Use the produce-figures skill to complete all pending figures for S01 on
> v3-plan. Commit and push each validated figure. Do not stop for intermediate
> approval. Report notebook-dependent blockers and show a final contact sheet.

Replace S01 with an approved later v3 session. Existing session plans,
generators, and inventories must be present; a missing plan is a blocker,
not permission to invent one. Future v3 inventories should use the same
`### v3 inventory by production method` section with four columns
(ID, Slide, Figure, Status). A pending row that temporarily shows code or
another asset should say "meanwhile" in its purpose.

## Preflight and validation

Run from the repository root:

```bash
python tools/validadores/validate_figures.py S01
python tools/validadores/validate_figures.py S01 --json
python tools/validadores/validate_slide_references.py S01 --check-generated
```

The first command reports pending entries, pilots and candidate existing
assets. Pending work alone is not an error; inconsistent inventory,
missing/empty references, malformed SVG/JSON or invalid PNG signatures are
errors. Descriptive legacy/reused statuses are reported as warnings.
The second form emits a JSON queue for agents. The slide-reference validator
checks relative references (including video posters and notebook-result
JSONs); its optional generator check writes to a temporary directory and
reports drift without overwriting the checked-in deck.

After all pending figures and pilots have been resolved:

```bash
python tools/validadores/validate_figures.py S01 --strict
```

Strict mode rejects remaining pending or pilot rows. It does not prove
visual quality, mathematical accuracy or successful PDF export. Inspect
every new figure and run source assertions before marking it done.

## Regenerate and export S01

Use the actual generator, not hand-edited QMD:

```bash
python tools/generadores/gen_s01_v3_slides.py sessions/01_learning/slides/S01_v3_slides.qmd
quarto render sessions/01_learning/slides/S01_v3_slides.qmd
python tools/quarto_pdf.py sessions/01_learning/slides/S01_v3_slides.html
```

Install Quarto, the required Python plot dependencies and Playwright/Chromium
as appropriate. For another session, follow that session's actual build
instructions rather than assuming its generator exists. Do not claim a PDF
was regenerated if the render failed.

## Contact sheet

Install Pillow and CairoSVG in the project's virtual environment (CairoSVG
requires system Cairo). Generate paginated PNG review sheets; by default only
still images referenced by the v3 deck are included, in deck order. Video
poster images are included but playback and actual PDF fragment rendering
must be checked separately.

```bash
python tools/reportes/generate_contact_sheet.py S01 --out-dir /tmp/si7011-s01-review
python tools/reportes/generate_contact_sheet.py S01 --out-dir /tmp/si7011-s01-review-new --files s01_f27_loss_landscape.svg
```

Pass multiple filenames after --files to review only changed figures, including
every build frame. Use a fresh output directory to avoid stale review pages.
Rendering failures are visibly flagged and return a nonzero exit code.
Contact sheets are review artifacts, not course source; keep them outside
the repository unless explicitly requested.

## Safety and scope

Fetch before committing/pushing. Never overwrite concurrent changes or force
push shared branches. Keep the session plan and course style authoritative.
When a figure requires unavailable notebook results, a missing tool or an
unapproved concept, document the blocker and proceed to the next feasible
item. A single final review replaces individual approvals.
