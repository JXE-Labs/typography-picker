#!/usr/bin/env python3
"""Zero-dep stdlib CLI for typography-picker (reads static fonts.json).

`--export-woff2` optionally uses `fontTools` + `brotli` (`--extra build`).

Usage:
    python3 src/pick_font.py --list-moods [--json]
    python3 src/pick_font.py --info "IBM Plex Mono" [--json]
    python3 src/pick_font.py --mood "cool,restrained,grounded,trust" --pair --require-inr
    python3 src/pick_font.py --mood "cool,restrained,grounded,trust" --single-family --require-inr
    python3 src/pick_font.py --mood "cool,restrained,grounded,trust" --pair --exclude-category SANS_SERIF
    python3 src/pick_font.py --mood "warm,inviting,soft" --require-weight 400,600 --require-inr
    python3 src/pick_font.py --export-woff2 "IBM Plex Mono" --weight 500 --out ./dist-fonts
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

from type_emotion import TypeEmotionModel, load_mood_vocab, resolve_mood, supports_weight  # noqa: E402

GF_RAW = "https://raw.githubusercontent.com/google/fonts/main"
CATEGORIES = ("SANS_SERIF", "SERIF", "DISPLAY", "HANDWRITING", "MONOSPACE")


def _split_csv(vals: list[str] | None) -> list[str] | None:
    if not vals:
        return None
    out = [part.strip() for item in vals for part in item.split(",") if part.strip()]
    return out or None


def _parse_weights(vals: list[str] | None) -> list[int] | None:
    parts = _split_csv(vals)
    if not parts:
        return None
    return sorted({int(p) for p in parts})


def _fmt_weights(f: dict) -> str:
    if f.get("is_variable") or "wght" in f.get("axes", []):
        return f"var:{f['weight_min']}..{f['weight_max']}"
    avail = f.get("available_weights") or []
    if avail:
        return ",".join(str(w) for w in avail)
    return f"{f['weight_min']}..{f['weight_max']}"


def _fmt_delta(delta: dict | None) -> str:
    if not delta:
        return ""
    wa = delta["worst_axis"][0].upper()
    return (
        f" Δ(P{delta['pleasure']:+.2f},A{delta['arousal']:+.2f},"
        f"D{delta['dominance']:+.2f},S{delta['sharpness']:+.2f}|worst={wa}{delta['worst_delta']:+.2f})"
    )


def _fmt_font(f: dict, score: float | None = None, delta: dict | None = None) -> str:
    g = f["geometry"]
    p = f["pad"]
    sc = f"{score:5.1f}  " if score is not None else ""
    flags = ("tnum " if f["has_tnum"] else "") + ("₹" if f["has_inr"] else "no₹")
    return (
        f"{sc}{f['family']:<22} [{f['category']:<11}] "
        f"xh={g['x_height_ratio']:.2f} cr={g['curve_ratio']:.2f} sc={g['stroke_contrast']:.2f} "
        f"kb={f['woff2_latin_kb']:>5.1f} {flags:<6} "
        f"PAD({p['pleasure']:+.2f},{p['arousal']:+.2f},{p['dominance']:+.2f}|s={p['sharpness']:+.2f}) "
        f"[{f['pad_source']}]{_fmt_delta(delta)}"
    )


def _export_woff2(entry: dict, out_dir: str, weight: int | None = None) -> tuple[str, float, str]:
    """Subset font (optional static weight) to latin + ₹ as .woff2 + @font-face CSS."""
    try:
        from fontTools.subset import Options, Subsetter
        from fontTools.ttLib import TTFont
    except ImportError as exc:
        raise RuntimeError(
            "export-woff2 requires build extras: run `uv sync --extra build`"
        ) from exc

    font_file = entry["font_file"]
    is_var = bool(entry.get("is_variable") or "wght" in entry.get("axes", []))
    wt_css = (
        f"{entry['weight_min']} {entry['weight_max']}"
        if entry["weight_min"] != entry["weight_max"] and is_var
        else str(weight or entry.get("default_weight", 400))
    )
    suffix = ""
    if weight is not None:
        if not supports_weight(entry, weight):
            raise ValueError(
                f"{entry['family']} does not provide weight {weight} (available: {_fmt_weights(entry)})"
            )
        if not is_var:
            wf = entry.get("weight_files", {})
            font_file = wf.get(str(weight), font_file)
            wt_css = str(weight)
            suffix = f"-{weight}"

    os.makedirs(CACHE_DIR, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    cached = os.path.join(CACHE_DIR, f"{entry['license_dir']}_{entry['slug']}_{font_file}")
    if not os.path.exists(cached):
        url = f"{GF_RAW}/{entry['license_dir']}/{entry['slug']}/{font_file}"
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

    out_name = f"{entry['slug']}{suffix}.woff2"
    out_path = os.path.join(out_dir, out_name)
    tt.save(out_path)
    kb = round(os.path.getsize(out_path) / 1024.0, 1)
    css = (
        f"@font-face {{\n"
        f"  font-family: '{entry['family']}';\n"
        f"  src: url('{out_name}') format('woff2');\n"
        f"  font-weight: {wt_css};\n"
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
    ap.add_argument("--weight", type=int, help="Specific weight for --export-woff2 (static families).")
    ap.add_argument("--out", type=str, default=".", help="Output directory for --export-woff2.")
    ap.add_argument("--mood", type=str, default="neutral", help="Canonical moods or 'pad=P,A,D'.")
    ap.add_argument("--role", choices=["heading", "body", "mono"], help="Filter by role.")
    ap.add_argument("--category", choices=CATEGORIES, help="Filter by font category.")
    ap.add_argument("--exclude-category", action="append", default=[], help="Ban category (repeatable/CSV).")
    ap.add_argument("--exclude-family", action="append", default=[], help="Ban family name/slug (repeatable/CSV).")
    ap.add_argument("--subset", action="append", default=[], help="Require script subset (repeatable).")
    ap.add_argument("--script", type=str, default="Latn", help="Primary script ISO code (default: Latn; use 'any' to disable).")
    ap.add_argument("--max-kb", type=float, help="Max latin+₹ woff2 size in KB.")
    ap.add_argument("--pair", action="store_true", help="Return Heading + Body + Mono pairs.")
    ap.add_argument("--single-family", action="store_true", help="Return self-sufficient 1-family systems (400+700).")
    ap.add_argument("--pair-with", type=str, help="Find best body fonts for an existing heading.")
    ap.add_argument("--require-tnum", action="store_true", help="Require tabular numerals.")
    ap.add_argument("--require-inr", action="store_true", help="Require U+20B9 (₹) glyph.")
    ap.add_argument("--require-weight", action="append", default=[], help="Require weight(s), e.g. 400,600.")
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
        payload = json.load(f)
    fonts = payload["fonts"]
    cv_report = payload.get("meta", {}).get("cv_report", {})
    mae_note = ""
    if cv_report:
        mae_note = (
            f"Note: ridge_calibrated 5-fold MAE ±"
            f"P={cv_report['pleasure']['mae_cv']:.2f},"
            f"A={cv_report['arousal']['mae_cv']:.2f},"
            f"D={cv_report['dominance']['mae_cv']:.2f},"
            f"S={cv_report['sharpness']['mae_cv']:.2f}"
        )
    model = TypeEmotionModel(fonts, vocab)
    excl_cats = _split_csv(args.exclude_category)
    excl_fams = _split_csv(args.exclude_family)
    req_weights = _parse_weights(args.require_weight)

    if args.info:
        entry = model.get_font(args.info)
        if args.json:
            print(json.dumps(entry, indent=2))
        else:
            print(_fmt_font(entry))
            print(f"  license: {entry['license']} | script: {entry.get('primary_script', 'Latn')} | weights: {_fmt_weights(entry)} | italic: {entry.get('has_italic', False)} | axes: {', '.join(entry['axes']) or 'static'}")
            print(f"  subsets: {', '.join(entry['subsets'])}")
        return 0

    if args.export_woff2:
        entry = model.get_font(args.export_woff2)
        out_path, kb, css = _export_woff2(entry, args.out, weight=args.weight)
        if args.json:
            print(json.dumps({"family": entry["family"], "weight": args.weight, "path": out_path, "kb": kb, "css": css}, indent=2))
        else:
            print(f"Wrote {out_path} ({kb} KB)\n\n{css}")
        return 0

    if args.pair_with:
        heading = model.get_font(args.pair_with)
        res = model.pair_body(
            heading,
            exclude_categories=excl_cats,
            exclude_families=excl_fams,
            subsets=args.subset or None,
            primary_script=args.script,
            max_kb=args.max_kb,
            require_tnum=args.require_tnum,
            require_inr=args.require_inr,
            require_weights=req_weights,
            include_common=args.include_common,
            limit=args.limit,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(f"Pairing body fonts for: {heading['family']} (xh={heading['geometry']['x_height_ratio']:.2f})")
            for r in res:
                print("  " + _fmt_font(r["font"], r["score"]) + f"  Δxh={r['xh_gap']:.3f} [{r['contrast_basis']}]")
        return 0

    target, tokens = resolve_mood(args.mood, vocab)
    if args.single_family:
        res = model.pick_single_family(
            target,
            category=args.category,
            exclude_categories=excl_cats,
            exclude_families=excl_fams,
            subsets=args.subset or None,
            primary_script=args.script,
            max_kb=args.max_kb,
            require_tnum=args.require_tnum,
            require_inr=args.require_inr,
            require_weights=req_weights,
            include_common=args.include_common,
            limit=args.limit,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(f"Mood: {'+'.join(tokens)}  PAD({target.pleasure:+.2f},{target.arousal:+.2f},{target.dominance:+.2f}|s={target.sharpness:+.2f}) [single-family]")
            for r in res:
                print("  " + _fmt_font(r["font"], r["score"], r["delta"]) + f" [{r['contrast_basis']}] wts={_fmt_weights(r['font'])}")
        return 0

    if args.pair:
        res = model.pick_pairs(
            target,
            category=args.category,
            exclude_categories=excl_cats,
            exclude_families=excl_fams,
            subsets=args.subset or None,
            primary_script=args.script,
            max_kb=args.max_kb,
            require_tnum=args.require_tnum,
            require_inr=args.require_inr,
            require_weights=req_weights,
            include_common=args.include_common,
            limit=args.limit,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(f"Mood: {'+'.join(tokens)}  PAD({target.pleasure:+.2f},{target.arousal:+.2f},{target.dominance:+.2f}|s={target.sharpness:+.2f})")
            for i, p in enumerate(res, 1):
                basis = p.get("contrast_basis") or "none"
                print(f"\nPair {i} (~{p['est_pair_woff2_kb']} KB latin woff2, contrast={basis}):")
                print("  H: " + _fmt_font(p["heading"], p["heading_score"], p["heading_delta"]))
                if p["body"]:
                    print("  B: " + _fmt_font(p["body"]) + f"  Δxh={p['body_xh_gap']:.3f}")
                if p["mono"]:
                    mb = f" [{p['mono_basis']}]" if p.get("mono_basis") else ""
                    print("  M: " + _fmt_font(p["mono"]) + f"  wts={_fmt_weights(p['mono'])}{mb}")
            if mae_note and any(p["heading"]["pad_source"] == "ridge_calibrated" for p in res):
                print(f"\n{mae_note}")
        return 0

    res = model.rank(
        target,
        role=args.role,
        category=args.category,
        exclude_categories=excl_cats,
        exclude_families=excl_fams,
        subsets=args.subset or None,
        max_kb=args.max_kb,
        require_tnum=args.require_tnum,
        require_inr=args.require_inr,
        require_weights=req_weights,
        include_common=args.include_common,
        limit=args.limit,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"Mood: {'+'.join(tokens)}  PAD({target.pleasure:+.2f},{target.arousal:+.2f},{target.dominance:+.2f}|s={target.sharpness:+.2f})")
        for r in res:
            print("  " + _fmt_font(r["font"], r["score"], r["delta"]))
        if mae_note and any(r["font"]["pad_source"] == "ridge_calibrated" for r in res):
            print(f"\n{mae_note}")
    return 0


def main() -> int:
    try:
        return _run()
    except (ValueError, KeyError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
