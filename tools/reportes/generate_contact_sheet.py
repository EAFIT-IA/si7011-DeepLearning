#!/usr/bin/env python3
"""Render referenced still figures as paginated PNG review sheets."""
import argparse
import io
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validadores"))
from figure_common import ROOT, asset_refs, session_paths

STILL = {".svg", ".png", ".jpg", ".jpeg", ".webp", ".gif"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--files", nargs="+", help="Optional explicit filenames from the figures directory")
    args = parser.parse_args()
    try:
        from PIL import Image, ImageDraw, ImageFont
        import cairosvg
        folder, deck, _, _ = session_paths(args.session, args.root)
        refs = args.files or asset_refs(deck.read_text(encoding="utf-8"))
        names = list(dict.fromkeys(name for name in refs if Path(name).suffix.lower() in STILL))
        if not names:
            raise ValueError("No still images selected")
        base = folder / "figures"
        args.out_dir.mkdir(parents=True, exist_ok=True)
        tiles_per_page, cols, tile_w, tile_h = 6, 2, 900, 520
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", 20)
        except OSError:
            font = ImageFont.load_default()
        failed = []
        for start in range(0, len(names), tiles_per_page):
            batch = names[start:start + tiles_per_page]
            rows = math.ceil(len(batch) / cols)
            sheet = Image.new("RGB", (cols * tile_w, rows * tile_h), "#eef2f6")
            draw = ImageDraw.Draw(sheet)
            for idx, name in enumerate(batch):
                left, top = (idx % cols) * tile_w, (idx // cols) * tile_h
                path = (base / name).resolve()
                draw.rectangle((left + 8, top + 8, left + tile_w - 8, top + tile_h - 8), fill="white", outline="#c4cbd5")
                draw.text((left + 20, top + 16), name, fill="#172033", font=font)
                try:
                    if not path.is_relative_to(base.resolve()) or not path.is_file():
                        raise ValueError("missing image or path outside figures directory")
                    if path.suffix.lower() == ".svg":
                        raw = cairosvg.svg2png(url=str(path), output_width=tile_w - 40)
                        image = Image.open(io.BytesIO(raw)).convert("RGBA")
                    else:
                        with Image.open(path) as src:
                            image = src.convert("RGBA")
                    image.thumbnail((tile_w - 40, tile_h - 66), Image.Resampling.LANCZOS)
                    x = left + (tile_w - image.width) // 2
                    y = top + 48 + (tile_h - 66 - image.height) // 2
                    sheet.paste(image, (x, y), image)
                except Exception as exc:
                    failed.append(f"{name}: {exc}")
                    draw.text((left + 20, top + 70), "RENDER FAILED — see terminal", fill="#c0392b", font=font)
            page = start // tiles_per_page + 1
            output = args.out_dir / f"{args.session.upper()}_contact_{page:02d}.png"
            sheet.save(output)
            print(output)
        for failure in failed:
            print(f"ERROR: {failure}", file=sys.stderr)
        return int(bool(failed))
    except (ImportError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}. Install Pillow and CairoSVG (with system Cairo) if missing.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
