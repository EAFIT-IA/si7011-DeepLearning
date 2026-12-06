"""Shared discovery for SI7011 v3 figure preflight (standard library only)."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSET_RE = re.compile(
    r"\.\./figures/([^)\s\"'<>]+\.(?:svg|png|jpe?g|webp|gif|mp4|json))"
    r"(?=[)\s\"'<>]|$)", re.I
)
PLACEHOLDER_RE = re.compile(r"\*\*Figure S\d{2}-([^ ]+) · pending\*\*")


def session_paths(session, root=ROOT):
    """Resolve one session; never silently select a legacy deck."""
    match = re.fullmatch(r"S?(\d{2})", session.upper())
    if not match:
        raise ValueError("Session must be S01, S02, etc.")
    number = match.group(1)
    base = Path(root)
    matches = sorted((base / "sessions").glob(number + "_*"))
    if len(matches) != 1:
        raise ValueError(f"Expected one session directory for S{number}: {matches}")
    folder = matches[0]
    deck = folder / "slides" / f"S{number}_v3_slides.qmd"
    inventory = folder / "figures" / "figures.md"
    generator = base / "tools" / "generadores" / f"gen_s{number}_v3_slides.py"
    for path in (deck, inventory):
        if not path.is_file():
            raise ValueError(f"Missing v3 input: {path}")
    return folder, deck, inventory, generator


def asset_refs(text):
    """Relative figure references in Markdown, HTML and code, in deck order."""
    return list(dict.fromkeys(ASSET_RE.findall(text)))


def inventory_rows(text):
    """Read the authoritative v3 production table, ignoring legacy inventory."""
    marker = re.search(r"^#{2,6}\s+v3 inventory by production method\b.*$", text, re.M | re.I)
    if not marker:
        raise ValueError("Missing 'v3 inventory by production method' heading")
    tail = text[marker.end():]
    next_section = re.search(r"^#{1,2}\s+", tail, re.M)
    if next_section:
        tail = tail[:next_section.start()]
    rows = {}
    for line in tail.splitlines():
        cols = [v.strip() for v in line.strip().strip("|").split("|")]
        if len(cols) != 4 or not re.fullmatch(r"[FR]\d+[A-Za-zφ]*", cols[0]):
            continue
        fid, slide, purpose, status = cols
        if fid in rows:
            raise ValueError(f"Duplicate v3 inventory ID: {fid}")
        rows[fid] = dict(slide=slide, purpose=purpose, status=status)
    if not rows:
        raise ValueError("No F/R rows found in the v3 production inventory")
    return rows, tail


def status_kind(status):
    value = status.lower().strip("* ")
    if value.startswith(("to do", "pending", "needs notebook", "blocked")):
        return "pending"
    if value.startswith(("pilot", "provisional")):
        return "pilot"
    if value.startswith(("done", "as is", "included", "reused")):
        return "done"
    return "unknown"
