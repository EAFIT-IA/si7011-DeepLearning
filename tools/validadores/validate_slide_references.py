#!/usr/bin/env python3
"""Check deck figure paths and optionally verify generator/QMD synchronization."""
import argparse
import difflib
import subprocess
import sys
import tempfile
from pathlib import Path

from figure_common import ROOT, asset_refs, session_paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--check-generated", action="store_true",
                        help="Run the repository's generator into a temporary file and compare")
    args = parser.parse_args()
    try:
        folder, deck, _, generator = session_paths(args.session, args.root)
        source = deck.read_text(encoding="utf-8")
        refs = asset_refs(source)
        missing = [name for name in refs if not (folder / "figures" / name).is_file()]
        if not refs:
            raise ValueError(f"No relative figure references found in {deck}")
        if missing:
            for name in missing:
                print(f"ERROR: missing ../figures/{name}")
            return 1
        print(f"OK: {len(refs)} referenced assets exist")
        if args.check_generated:
            if not generator.is_file():
                raise ValueError(f"No session generator at {generator}; use the documented build command")
            with tempfile.TemporaryDirectory() as tmp:
                generated = Path(tmp) / deck.name
                subprocess.run([sys.executable, str(generator.resolve()), str(generated)],
                               cwd=deck.parent, check=True, timeout=120)
                new = generated.read_text(encoding="utf-8")
                if source != new:
                    print("ERROR: generated deck differs from the checked-in QMD")
                    diff = difflib.unified_diff(source.splitlines(), new.splitlines(),
                                                fromfile="checked-in", tofile="generated", lineterm="")
                    for line in list(diff)[:100]:
                        print(line)
                    return 1
                print("OK: checked-in QMD matches generator exactly")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
