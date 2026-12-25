#!/usr/bin/env python3
"""Zero-dep stdlib CLI for typography-picker (reads static fonts.json).

Usage:
    python3 src/pick_font.py --list-moods
    python3 src/pick_font.py --mood "cool,restrained,grounded,trust" --pair --limit 5
    python3 src/pick_font.py --mood "pad=0.29,-0.22,0.35" --role heading --limit 5 --json
    python3 src/pick_font.py --pair-with "Fraunces" --role body --require-tnum --require-inr
"""

from __future__ import annotations

import argparse
import json
import os
import sys

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SRC_DIR)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from type_emotion import TypeEmotionModel, load_mood_vocab, resolve_mood  # noqa: E402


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


def main() -> int:
    ap = argparse.ArgumentParser(description="Pick empirical Google Fonts by PAD + SHARP mood.")
    ap.add_argument("--list-moods", action="store_true", help="Print the 27 canonical mood terms.")
    ap.add_argument("--mood", type=str, default="neutral", help="Canonical moods or 'pad=P,A,D'.")
    ap.add_argument("--role", choices=["heading", "body", "mono"], help="Filter by role.")
    ap.add_argument("--pair", action="store_true", help="Return Heading + Body + Mono pairs.")
    ap.add_argument("--pair-with", type=str, help="Find best body fonts for an existing heading.")
    ap.add_argument("--require-tnum", action="store_true", help="Require OpenType tabular numerals.")
    ap.add_argument("--require-inr", action="store_true", help="Require U+20B9 (₹) glyph.")
    ap.add_argument("--include-common", action="store_true", help="Include generic defaults (Roboto etc.).")
    ap.add_argument("--limit", type=int, default=5, help="Max results.")
    ap.add_argument("--json", action="store_true", help="Emit JSON.")
    args = ap.parse_args()

    vocab = load_mood_vocab()
    if args.list_moods:
        print(f"{'MOOD':<16} {'P':>6} {'A':>6} {'D':>6} {'SHARP':>6}")
        for k in sorted(vocab):
            v = vocab[k]
            print(f"{k:<16} {v.pleasure:>+6.2f} {v.arousal:>+6.2f} {v.dominance:>+6.2f} {v.sharpness:>+6.2f}")
        return 0

    data_path = os.path.join(ROOT_DIR, "fonts.json")
    with open(data_path, encoding="utf-8") as f:
        fonts = json.load(f)["fonts"]
    model = TypeEmotionModel(fonts, vocab)

    if args.pair_with:
        matches = [x for x in fonts if x["family"].lower() == args.pair_with.lower()]
        if not matches:
            print(f"Font not found in fonts.json: {args.pair_with!r}", file=sys.stderr)
            return 1
        res = model.pair_body(
            matches[0],
            require_tnum=args.require_tnum,
            require_inr=args.require_inr,
            include_common=args.include_common,
            limit=args.limit,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(f"Pairing body fonts for: {matches[0]['family']} (xh={matches[0]['geometry']['x_height_ratio']:.2f})")
            for r in res:
                print("  " + _fmt_font(r["font"], r["score"]) + f"  Δxh={r['xh_gap']:.3f}")
        return 0

    target, tokens = resolve_mood(args.mood, vocab)
    if args.pair:
        res = model.pick_pairs(
            target,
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


if __name__ == "__main__":
    raise SystemExit(main())
