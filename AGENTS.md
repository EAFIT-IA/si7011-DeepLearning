# SI7011 v3 — agent instructions

Read [CLAUDE.md](CLAUDE.md) first; it defines the course rules for **all** agents.
Also read [course/style_guide.md](course/style_guide.md), the course map and the
session plan before editing. Keep v1 read-only. Work on `main` (v3-plan is retired)
or on a branch explicitly requested by the instructor; keep v2 files as reference.

## Batch figure production

For requests such as "Produce all pending figures for S01", follow the shared
[produce-figures skill](.claude/skills/produce-figures/SKILL.md). It is the
canonical workflow for Claude Code, Codex and other coding agents. Do not ask
for approval after each figure when the instructor requests a batch. Do not
produce figures marked complete or silently substitute fabricated results.
Use the session-specific plan, inventory, actual asset files and generated deck
as the sources of truth; reconcile any conflict before modifying files.

Use [tools/FIGURE_WORKFLOW.md](tools/FIGURE_WORKFLOW.md) for the preflight,
validation and contact-sheet commands. The generated slide source must stay
synchronized with its generator. Preserve unrelated and concurrent changes.
