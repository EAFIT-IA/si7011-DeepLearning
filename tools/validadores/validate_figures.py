#!/usr/bin/env python3
"""Check v3 inventory, asset integrity and queue; no edits or training."""
import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET

from figure_common import ROOT, PLACEHOLDER_RE, asset_refs, inventory_rows, session_paths, status_kind


def validate(session, root=ROOT, strict=False):
    folder, deck, inventory, _ = session_paths(session, root)
    rows, section = inventory_rows(inventory.read_text(encoding="utf-8"))
    text = deck.read_text(encoding="utf-8")
    placeholders = set(PLACEHOLDER_RE.findall(text))
    refs = set(asset_refs(text))
    figures = folder / "figures"
    errors, warnings = [], []
    pending, pilots = {}, {}
    for fid, row in rows.items():
        kind = status_kind(row["status"])
        if kind == "unknown":
            # Reused v2 assets may have a descriptive note in the status column.
            if fid in placeholders:
                errors.append(f"{fid}: placeholder with unrecognized status")
            else:
                warnings.append(f"{fid}: descriptive/unrecognized status: {row['status']}")
        if kind == "pending":
            pending[fid] = row
            if fid not in placeholders:
                if "meanwhile" in row["purpose"].lower():
                    warnings.append(f"{fid}: pending with documented temporary slide visual")
                else:
                    errors.append(f"{fid}: pending but no slide placeholder or documented fallback")
            prefix = f"{folder.name[:2]}_{fid.lower()}"
            # Candidate files can predate integration; do not regenerate blindly.
            candidates = sorted(p.name for p in figures.glob(f"s{prefix}*")
                                if p.suffix.lower() in {".svg", ".png", ".jpg", ".jpeg", ".webp"})
            if candidates:
                warnings.append(f"{fid}: candidate files already exist: {', '.join(candidates)}")
        elif kind == "pilot":
            pilots[fid] = row
            warnings.append(f"{fid}: provisional result; replace with real notebook output")
        elif kind == "done" and fid in placeholders:
            errors.append(f"{fid}: marked done but still has a placeholder")
        for linked in re.findall(r"\]\(([^)]+)\)", row["status"]):
            if "://" not in linked and not (figures / linked).is_file():
                errors.append(f"{fid}: missing inventory link {linked}")
        if kind == "done":
            for linked in re.findall(r"\]\(([^)]+)\)", row["status"]):
                if linked.lower().endswith((".svg", ".png", ".jpg", ".jpeg", ".webp", ".gif")) and linked not in refs:
                    errors.append(f"{fid}: completed asset not referenced by deck: {linked}")
    for fid in sorted(placeholders - set(rows)):
        errors.append(f"Placeholder {fid} has no inventory row")
    for name in sorted(refs):
        path = figures / name
        if not path.is_file() or not path.stat().st_size:
            errors.append(f"Missing/empty referenced asset: {name}")
            continue
        try:
            if path.suffix.lower() == ".svg":
                if ET.parse(path).getroot().tag.split("}")[-1] != "svg":
                    raise ValueError("root element is not svg")
            elif path.suffix.lower() == ".json":
                json.loads(path.read_text(encoding="utf-8"))
            elif path.suffix.lower() == ".png":
                with path.open("rb") as stream:
                    if stream.read(8) != b"\x89PNG\r\n\x1a\n":
                        raise ValueError("invalid PNG signature")
        except (ET.ParseError, OSError, ValueError) as exc:
            errors.append(f"Invalid {name}: {exc}")
    counts = re.search(r"Pending:\s*(\d+)\s+scripted figures and\s+(\d+)\s+from notebook results", section)
    actual = (sum(fid.startswith("F") for fid in pending), sum(fid.startswith("R") for fid in pending))
    if counts and tuple(map(int, counts.groups())) != actual:
        errors.append(f"Inventory summary counts do not match pending rows: expected {actual}")
    if strict and (pending or pilots):
        errors.append("Strict mode: unresolved pending figures or provisional results")
    # P1-02, P2-03, etc. sort in presentation order.
    queue = sorted(pending, key=lambda fid: (pending[fid]["slide"], fid))
    return dict(session=session.upper(), pending=[dict(id=fid, **pending[fid]) for fid in queue],
                pilots=[dict(id=fid, **row) for fid, row in pilots.items()],
                referenced_assets=len(refs), errors=errors, warnings=warnings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", help="e.g. S01")
    parser.add_argument("--root", type=type(ROOT), default=ROOT)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()
    try:
        report = validate(args.session, args.root, args.strict)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"{report['session']}: {len(report['pending'])} pending; "
              f"{len(report['pilots'])} pilot; {report['referenced_assets']} referenced assets")
        for item in report["pending"]:
            print(f"  {item['id']} | {item['slide']} | {item['purpose']} | {item['status']}")
        for severity in ("warnings", "errors"):
            for message in report[severity]:
                print(f"{severity.upper()}: {message}")
    return int(bool(report["errors"]))


if __name__ == "__main__":
    sys.exit(main())
