#!/usr/bin/env python3
"""Zero-dep stdlib CLI for typography-picker (reads static fonts.json).

`--export-woff2` optionally uses `fontTools` + `brotli` (`--extra build`).

Usage:
    python3 src/pick_font.py --list-moods [--json]
    python3 src/pick_font.py --info "Space Grotesk" [--json]
    python3 src/pick_font.py --mood "cool,restrained,grounded,trust" --pair --require-inr --max-kb 100
    python3 src/pick_font.py --mood "warm,inviting,soft" --subset devanagari --role body
    python3 src/pick_font.py --pair-with "Fraunces" --role body --require-tnum --require-inr
    python3 src/pick_font.py --export-woff2 "Plus Jakarta Sans" --out ./dist-fonts
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SRC_DIR)
CACHE_DIR = os.path.join(ROOT_DIR, ".cache", "gf")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from type_emotion import TypeEmotionModel, load_mood_vocab, resolve_mood  # noqa: E402

GF_RAW = "https://raw.githubusercontent.com/google/fonts/main"
CATEGORIES = ("SANS_SERIF", "SERIF", "DISPLAY", "HANDWRITING", "MONOSPACE")


def _fmt_font(f: dict, score: float | None = None) -> str:
    g = f["geometry"]
    p = f["pad"]
    sc = f"{score:5.1f}  " if score is not None else ""
    flags = ("tnum " if f["has_tnum"] else "") + ("₹" if f["has_inr"] else "no₹")
    return (
        f"{sc}{f['family']:<22} [{f['category']:<11}] "
        f"xh={g['x_height_ratio']:.2f} cr={g['curve_ratio']:.2f} sc={g['stroke_contrast']:.2f} "
        f"kb={f['woff2_latin_kb']:>4.1f} {flags:<6} "
        f"PAD({p['pleasure']:+.2f},{p['arousal']:+.2f},{p['dominance']:+.2f}|s={p['sharpness']:+.2f}) "
        f"[{f['pad_source']}]"
    )


def _export_woff2(entry: dict, out_dir: str) -> tuple[str, float, str]:
    """Subset font to latin + ₹ as .woff2 and return (path, kb, @font-face css)."""
    try:
        from fontTools.subset import Options, Subsetter
        from fontTools.ttLib import TTFont
    except ImportError as exc:
        raise RuntimeError(
            "export-woff2 requires build extras: run `uv sync --extra build`"
        ) from exc

    os.makedirs(CACHE_DIR, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    cached = os.path.join(CACHE_DIR, f"{entry['license_dir']}_{entry['slug']}_{entry['font_file']}")
    if not os.path.exists(cached):
        url = f"{GF_RAW}/{entry['license_dir']}/{entry['slug']}/{entry['font_file']}"
        req = urllib.request.Request(url, headers={"User-Agent": "typography-picker/0.1"})
        with urllib.request.urlopen(req, timeout=25) as resp:
            with open(cached, "wb") as f:
                f.write(resp.read())

    tt = TTFont(cached)
    opts = Options()
    opts.flavor = "woff2"
    opts.desubroutinize = True
    subsetter = Subsetter(options=opts)
    unicodes = (
        list(range(0x0020, 0x007F))
        + list(range(0x00A0, 0x0100))
        + [0x2013, 0x2014, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2026, 0x20B9]
    )
    subsetter.populate(unicodes=unicodes)
    subsetter.subset(tt)

    out_name = f"{entry['slug']}.woff2"
    out_path = os.path.join(out_dir, out_name)
    tt.save(out_path)
    kb = round(os.path.getsize(out_path) / 1024.0, 1)
    wt = f"{entry['weight_min']} {entry['weight_max']}" if entry["weight_min"] != entry["weight_max"] else str(entry["weight_min"])
    css = (
        f"@font-face {{\n"
        f"  font-family: '{entry['family']}';\n"
        f"  src: url('{out_name}') format('woff2');\n"
        f"  font-weight: {wt};\n"
        f"  font-style: normal;\n"
        f"  font-display: swap;\n"
        f"}}"
    )
    return out_path, kb, css


def _run(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pick empirical Google Fonts by PAD + SHARP mood.")
    ap.add_argument("--list-moods", action="store_true", help="Print the 27 canonical mood terms.")
    ap.add_argument("--info", type=str, help="Inspect one font's full measured record.")
    ap.add_argument("--export-woff2", type=str, help="Export latin+₹ subsetted .woff2 + @font-face CSS.")
    ap.add_argument("--out", type=str, default=".", help="Output directory for --export-woff2.")
    ap.add_argument("--mood", type=str, default="neutral", help="Canonical moods or 'pad=P,A,D'.")
    ap.add_argument("--role", choices=["heading", "body", "mono"], help="Filter by role.")
    ap.add_argument("--category", choices=CATEGORIES, help="Filter by font category.")
    ap.add_argument("--subset", action="append", default=[], help="Require script subset (repeatable).")
    ap.add_argument("--max-kb", type=float, help="Max latin+₹ woff2 size in KB.")
    ap.add_argument("--pair", action="store_true", help="Return Heading + Body + Mono pairs.")
    ap.add_argument("--pair-with", type=str, help="Find best body fonts for an existing heading.")
    ap.add_argument("--require-tnum", action="store_true", help="Require tabular numerals.")
    ap.add_argument("--require-inr", action="store_true", help="Require U+20B9 (₹) glyph.")
    ap.add_argument("--include-common", action="store_true", help="Include generic defaults (Roboto etc.).")
    ap.add_argument("--limit", type=int, default=5, help="Max results.")
    ap.add_argument("--json", action="store_true", help="Emit JSON.")
    args = ap.parse_args(argv)

    vocab = load_mood_vocab()
    if args.list_moods:
        if args.json:
            print(json.dumps({
                k: {"p": v.pleasure, "a": v.arousal, "d": v.dominance, "sharp": v.sharpness}
                for k, v in sorted(vocab.items())
            }, indent=2))
        else:
            print(f"{'MOOD':<16} {'P':>6} {'A':>6} {'D':>6} {'SHARP':>6}")
            for k in sorted(vocab):
                v = vocab[k]
                print(f"{k:<16} {v.pleasure:>+6.2f} {v.arousal:>+6.2f} {v.dominance:>+6.2f} {v.sharpness:>+6.2f}")
        return 0

    data_path = os.path.join(ROOT_DIR, "fonts.json")
    with open(data_path, encoding="utf-8") as f:
        fonts = json.load(f)["fonts"]
    model = TypeEmotionModel(fonts, vocab)

    if args.info:
        entry = model.get_font(args.info)
        if args.json:
            print(json.dumps(entry, indent=2))
        else:
            print(_fmt_font(entry))
            print(f"  license: {entry['license']} | weights: {entry['weight_min']}..{entry['weight_max']} | axes: {', '.join(entry['axes']) or 'static'}")
            print(f"  subsets: {', '.join(entry['subsets'])}")
        return 0

    if args.export_woff2:
        entry = model.get_font(args.export_woff2)
        out_path, kb, css = _export_woff2(entry, args.out)
        if args.json:
            print(json.dumps({"family": entry["family"], "path": out_path, "kb": kb, "css": css}, indent=2))
        else:
            print(f"Wrote {out_path} ({kb} KB)\n\n{css}")
        return 0

    if args.pair_with:
        heading = model.get_font(args.pair_with)
        res = model.pair_body(
            heading,
            subsets=args.subset or None,
            max_kb=args.max_kb,
            require_tnum=args.require_tnum,
            require_inr=args.require_inr,
            include_common=args.include_common,
            limit=args.limit,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(f"Pairing body fonts for: {heading['family']} (xh={heading['geometry']['x_height_ratio']:.2f})")
            for r in res:
                print("  " + _fmt_font(r["font"], r["score"]) + f"  Δxh={r['xh_gap']:.3f}")
        return 0

    target, tokens = resolve_mood(args.mood, vocab)
    if args.pair:
        res = model.pick_pairs(
            target,
            category=args.category,
            subsets=args.subset or None,
            max_kb=args.max_kb,
            require_tnum=args.require_tnum,
            require_inr=args.require_inr,
            include_common=args.include_common,
            limit=args.limit,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(f"Mood: {'+'.join(tokens)}  PAD({target.pleasure:+.2f},{target.arousal:+.2f},{target.dominance:+.2f}|s={target.sharpness:+.2f})")
            for i, p in enumerate(res, 1):
                print(f"\nPair {i} (~{p['est_pair_woff2_kb']} KB latin woff2):")
                print("  H: " + _fmt_font(p["heading"], p["heading_score"]))
                if p["body"]:
                    print("  B: " + _fmt_font(p["body"]) + f"  Δxh={p['body_xh_gap']:.3f}")
                if p["mono"]:
                    print("  M: " + _fmt_font(p["mono"]))
        return 0

    res = model.rank(
        target,
        role=args.role,
        category=args.category,
        subsets=args.subset or None,
        max_kb=args.max_kb,
        require_tnum=args.require_tnum,
        require_inr=args.require_inr,
        include_common=args.include_common,
        limit=args.limit,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"Mood: {'+'.join(tokens)}  PAD({target.pleasure:+.2f},{target.arousal:+.2f},{target.dominance:+.2f}|s={target.sharpness:+.2f})")
        for r in res:
            print("  " + _fmt_font(r["font"], r["score"]))
    return 0


def main() -> int:
    try:
        return _run()
    except (ValueError, KeyError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
