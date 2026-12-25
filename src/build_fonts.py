#!/usr/bin/env python3
"""Build static fonts.json from google/fonts METADATA.pb + .ttf + O'Donovan (2014).

Run once via `uv`:
    uv sync --extra build
    uv run python src/build_fonts.py

Downloads are cached under gitignored `.cache/`. Runtime CLI `pick_font.py`
reads `fonts.json` with zero network access and zero external dependencies.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import sys
import urllib.error
import urllib.request
import zipfile
from typing import Any

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SRC_DIR)
CACHE_DIR = os.path.join(ROOT_DIR, ".cache")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from fontTools.pens.recordingPen import RecordingPen  # noqa: E402
from fontTools.subset import Options, Subsetter  # noqa: E402
from fontTools.ttLib import TTFont  # noqa: E402

from type_emotion import (  # noqa: E402
    GENERIC_DEFAULTS,
    feature_vector,
    fit_ridge,
    heuristic_pad_from_geometry,
    predict_linear,
)

GF_RAW = "https://raw.githubusercontent.com/google/fonts/main"
ODONOVAN_URL = "https://www.dgp.toronto.edu/~donovan/font/attribute.zip"

# Transparent mapping from O'Donovan et al. (2014) EXACT 37 column names
# -> standardized (Pleasure, Arousal, Dominance, Sharpness) targets.
ODONOVAN_MAP: dict[str, list[tuple[str, float]]] = {
    "warm": [("pleasure", 1.0), ("sharpness", -0.6)],
    "friendly": [("pleasure", 1.0), ("sharpness", -0.4)],
    "gentle": [("pleasure", 0.7), ("dominance", -0.4), ("sharpness", -0.8)],
    "charming": [("pleasure", 0.7)],
    "happy": [("pleasure", 1.0), ("arousal", 0.5)],
    "graceful": [("pleasure", 0.6), ("sharpness", -0.3)],
    "attractive": [("pleasure", 0.8)],
    "fresh": [("pleasure", 0.5), ("arousal", 0.3)],
    "calm": [("pleasure", 0.5), ("arousal", -1.0), ("sharpness", -0.5)],
    "bad": [("pleasure", -0.8)],
    "clumsy": [("pleasure", -0.6)],
    "sloppy": [("pleasure", -0.6)],
    "attention-grabbing": [("arousal", 1.0)],
    "dramatic": [("arousal", 1.0), ("dominance", 0.5)],
    "playful": [("arousal", 0.8), ("pleasure", 0.5)],
    "complex": [("arousal", 0.5)],
    "disorderly": [("arousal", 0.4), ("pleasure", -0.4)],
    "boring": [("arousal", -0.9)],
    "strong": [("dominance", 1.0), ("sharpness", 0.4)],
    "formal": [("dominance", 0.7), ("arousal", -0.4), ("sharpness", 0.3)],
    "pretentious": [("dominance", 0.6)],
    "wide": [("dominance", 0.5)],
    "delicate": [("dominance", -1.0), ("sharpness", -0.4)],
    "thin": [("dominance", -0.8), ("sharpness", 0.3)],
    "soft": [("dominance", -0.6), ("sharpness", -1.0), ("pleasure", 0.4)],
    "sharp": [("sharpness", 1.0)],
    "angular": [("sharpness", 1.0)],
    "modern": [("sharpness", 0.5)],
    "technical": [("sharpness", 0.8), ("pleasure", -0.2)],
    "cursive": [("sharpness", -0.8), ("pleasure", 0.3)],
}


def _download(url: str, dest: str) -> bytes | None:
    if os.path.exists(dest):
        return open(dest, "rb").read()
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "typography-picker-builder/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = resp.read()
        with open(dest, "wb") as f:
            f.write(data)
        return data
    except (urllib.error.URLError, TimeoutError, OSError):
        return None


def _parse_metadata_pb(text: str) -> dict[str, Any]:
    """Minimal parser for google/fonts METADATA.pb textproto fields."""
    name_m = re.search(r'^name:\s*"([^"]+)"', text, re.M)
    cat_m = re.search(r'^category:\s*"([^"]+)"', text, re.M)
    lic_m = re.search(r'^license:\s*"([^"]+)"', text, re.M)
    subsets = re.findall(r'^subsets:\s*"([^"]+)"', text, re.M)
    axes = re.findall(r'axes\s*\{[^}]*tag:\s*"([^"]+)"', text, re.S)
    fonts = []
    for block in re.findall(r'fonts\s*\{([^}]*)\}', text, re.S):
        fn = re.search(r'filename:\s*"([^"]+)"', block)
        st = re.search(r'style:\s*"([^"]+)"', block)
        wt = re.search(r'weight:\s*(\d+)', block)
        if fn:
            fonts.append({
                "filename": fn.group(1),
                "style": st.group(1) if st else "normal",
                "weight": int(wt.group(1)) if wt else 400,
            })
    return {
        "name": name_m.group(1) if name_m else "",
        "category": cat_m.group(1) if cat_m else "SANS_SERIF",
        "license": lic_m.group(1) if lic_m else "OFL",
        "subsets": sorted(set(subsets)),
        "axes": sorted(set(axes)),
        "fonts": fonts,
    }


def _pick_regular_font(font_entries: list[dict[str, Any]]) -> dict[str, Any] | None:
    normals = [f for f in font_entries if f["style"] == "normal"]
    pool = normals or font_entries
    if not pool:
        return None
    # Prefer weight 400 static or variable [wght] font containing 400.
    exact = [f for f in pool if f["weight"] == 400]
    return exact[0] if exact else sorted(pool, key=lambda f: abs(f["weight"] - 400))[0]


def _extract_weight_inventory(font_entries: list[dict[str, Any]]) -> tuple[dict[str, str], list[int], bool]:
    """Return (weight_files map for normal style, sorted static weights, has_italic)."""
    weight_files: dict[str, str] = {}
    has_italic = False
    for f in font_entries:
        if f["style"] == "italic":
            has_italic = True
            continue
        if f["style"] == "normal":
            key = str(f["weight"])
            weight_files.setdefault(key, f["filename"])
    weights = sorted(int(k) for k in weight_files)
    return weight_files, weights, has_italic


def _scan_run_lengths(xs: list[float], tol: float) -> list[float]:
    """Estimate painted stroke widths from sorted x/y contour intersections."""
    if len(xs) < 2:
        return []
    xs_s = sorted(xs)
    dedup = [xs_s[0]]
    for x in xs_s[1:]:
        if x - dedup[-1] > tol:
            dedup.append(x)
    if len(dedup) < 2 or len(dedup) % 2 == 1:
        return []
    return [dedup[i + 1] - dedup[i] for i in range(0, len(dedup), 2) if dedup[i + 1] > dedup[i]]


def _glyph_stem_contrast(tt: TTFont, cmap: dict[int, str], upm: float, x_height: float) -> float:
    """Midpoint horizontal vs vertical slice scan on H and O outlines."""
    glyf_set = tt.getGlyphSet()
    tol = upm * 0.002

    def collect_crossings(glyph_name: str, coord: str, val: float) -> list[float]:
        if glyph_name not in glyf_set:
            return []
        pen = RecordingPen()
        glyf_set[glyph_name].draw(pen)
        cur: tuple[float, float] = (0.0, 0.0)
        start: tuple[float, float] = (0.0, 0.0)
        edges: list[tuple[tuple[float, float], tuple[float, float]]] = []
        for op, args in pen.value:
            if op == "moveTo":
                cur = start = args[0]
            elif op == "lineTo":
                edges.append((cur, args[0]))
                cur = args[0]
            elif op in ("qCurveTo", "curveTo"):
                for p in args:
                    edges.append((cur, p))
                    cur = p
            elif op == "closePath":
                if cur != start:
                    edges.append((cur, start))
                cur = start
        hits = []
        for (x1, y1), (x2, y2) in edges:
            if coord == "y":
                if (y1 <= val < y2) or (y2 <= val < y1):
                    t = (val - y1) / (y2 - y1)
                    hits.append(x1 + t * (x2 - x1))
            else:
                if (x1 <= val < x2) or (x2 <= val < x1):
                    t = (val - x1) / (x2 - x1)
                    hits.append(y1 + t * (y2 - y1))
        return hits

    v_widths: list[float] = []
    h_widths: list[float] = []
    g_h = cmap.get(ord("H"))
    g_o = cmap.get(ord("O"))
    if g_h:
        try:
            pen_h = RecordingPen()
            glyf_set[g_h].draw(pen_h)
            xs = [p[0] for _, args in pen_h.value for p in args if isinstance(p, tuple)]
            ys = [p[1] for _, args in pen_h.value for p in args if isinstance(p, tuple)]
            if xs and ys:
                mid_y = (min(ys) + max(ys)) * 0.25
                mid_x = (min(xs) + max(xs)) * 0.50
                v_widths.extend(_scan_run_lengths(collect_crossings(g_h, "y", mid_y), tol))
                h_widths.extend(_scan_run_lengths(collect_crossings(g_h, "x", mid_x), tol))
        except Exception:
            pass
    if g_o:
        try:
            pen_o = RecordingPen()
            glyf_set[g_o].draw(pen_o)
            xs = [p[0] for _, args in pen_o.value for p in args if isinstance(p, tuple)]
            ys = [p[1] for _, args in pen_o.value for p in args if isinstance(p, tuple)]
            if xs and ys:
                mid_y = (min(ys) + max(ys)) * 0.50
                mid_x = (min(xs) + max(xs)) * 0.50
                v_widths.extend(_scan_run_lengths(collect_crossings(g_o, "y", mid_y), tol))
                h_widths.extend(_scan_run_lengths(collect_crossings(g_o, "x", mid_x), tol))
        except Exception:
            pass

    if not v_widths or not h_widths:
        return 1.25
    v_med = sorted(v_widths)[len(v_widths) // 2]
    h_med = sorted(h_widths)[len(h_widths) // 2]
    if h_med <= 0:
        return 1.25
    return round(max(1.0, min(8.0, v_med / h_med)), 2)


def measure_ttf(ttf_path: str) -> dict[str, Any]:
    """Extract objective typography metrics + tnum/INR + real woff2 subset KB."""
    tt = TTFont(ttf_path)
    upm = float(tt["head"].unitsPerEm)
    cmap = tt.getBestCmap() or {}
    os2 = tt["OS/2"] if "OS/2" in tt else None
    x_height = float(getattr(os2, "sxHeight", 0) or 0)
    if x_height <= 0 and ord("x") in cmap:
        glyf_set = tt.getGlyphSet()
        pen = RecordingPen()
        glyf_set[cmap[ord("x")]].draw(pen)
        ys = [p[1] for _, args in pen.value for p in args if isinstance(p, tuple)]
        x_height = float(max(ys) - min(ys)) if ys else upm * 0.50
    x_height_ratio = round(max(0.25, min(0.85, x_height / upm)), 3)

    hmtx = tt["hmtx"].metrics
    widths = [hmtx[cmap[ord(ch)]][0] / upm for ch in "abcdefghijklmnopqrstuvwxyz" if ord(ch) in cmap]
    width_ratio = round(sum(widths) / len(widths), 3) if widths else 0.52

    glyf_set = tt.getGlyphSet()
    curves = lines = 0
    for ch in "aegnosHRMS":
        gn = cmap.get(ord(ch))
        if not gn or gn not in glyf_set:
            continue
        pen = RecordingPen()
        glyf_set[gn].draw(pen)
        for op, _ in pen.value:
            if op in ("qCurveTo", "curveTo"):
                curves += 1
            elif op == "lineTo":
                lines += 1
    curve_ratio = round(curves / max(curves + lines, 1), 3)
    stroke_contrast = _glyph_stem_contrast(tt, cmap, upm, x_height)

    has_tnum = False
    if "GSUB" in tt:
        feats = tt["GSUB"].table.FeatureList
        if feats:
            has_tnum = any(fr.FeatureTag == "tnum" for fr in feats.FeatureRecord)
    digit_widths = {hmtx[cmap[ord(d)]][0] for d in "0123456789" if ord(d) in cmap}
    if len(digit_widths) == 1:
        has_tnum = True
    sample_mono = {hmtx[cmap[ord(c)]][0] for c in "ilmwMW01" if ord(c) in cmap}
    is_monospace = len(sample_mono) == 1 and bool(sample_mono)
    has_inr = 0x20B9 in cmap

    is_variable = "fvar" in tt
    w_min = w_max = default_w = int(getattr(os2, "usWeightClass", 400) or 400)
    if is_variable:
        for ax in tt["fvar"].axes:
            if ax.axisTag == "wght":
                w_min, w_max, default_w = int(ax.minValue), int(ax.maxValue), int(ax.defaultValue)

    woff2_kb = 0.0
    try:
        sub_tt = TTFont(ttf_path)
        opts = Options()
        opts.flavor = "woff2"
        opts.desubroutinize = True
        subsetter = Subsetter(options=opts)
        latin_cps = list(range(0x0020, 0x007F)) + list(range(0x00A0, 0x0100)) + [0x2013, 0x2014, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2026, 0x20B9]
        subsetter.populate(unicodes=latin_cps)
        subsetter.subset(sub_tt)
        buf = io.BytesIO()
        sub_tt.save(buf)
        woff2_kb = round(len(buf.getvalue()) / 1024.0, 1)
    except Exception:
        woff2_kb = round(os.path.getsize(ttf_path) / 1024.0 * 0.45, 1)

    return {
        "x_height_ratio": x_height_ratio,
        "width_ratio": width_ratio,
        "curve_ratio": curve_ratio,
        "stroke_contrast": stroke_contrast,
        "is_variable": is_variable,
        "weight_min": w_min,
        "weight_max": w_max,
        "default_weight": default_w,
        "has_tnum": has_tnum,
        "has_inr": has_inr,
        "is_monospace": is_monospace,
        "woff2_latin_kb": woff2_kb,
    }


def load_odonovan_targets() -> dict[str, dict[str, float]]:
    """Download & parse O'Donovan et al. (2014) attribute.zip -> norm_name -> PAD+SHARP."""
    zip_path = os.path.join(CACHE_DIR, "attribute.zip")
    blob = _download(ODONOVAN_URL, zip_path)
    if not blob:
        print("WARN: Could not download O'Donovan attribute.zip; using heuristic priors only.")
        return {}
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        raw_text = zf.read("attributeData/estimatedAttributes.csv").decode("utf-8", errors="replace")
        raw_text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    rows = list(csv.reader(io.StringIO(raw_text)))
    if len(rows) < 2:
        return {}
    header = [h.strip().lower() for h in rows[0]]
    agg: dict[str, dict[str, list[float]]] = {}
    for row in rows[1:]:
        if len(row) < 5:
            continue
        base_name = row[0].split("-", 1)[0]
        norm_name = re.sub(r"[^a-z0-9]", "", base_name.lower())
        bucket = agg.setdefault(norm_name, {k: [] for k in ("pleasure", "arousal", "dominance", "sharpness")})
        for col_name, raw_v in zip(header[1:], row[1:]):
            if col_name not in ODONOVAN_MAP:
                continue
            try:
                val = (float(raw_v) - 50.0) / 50.0
            except ValueError:
                continue
            for axis, sign in ODONOVAN_MAP[col_name]:
                bucket[axis].append(sign * val)
    targets: dict[str, dict[str, float]] = {}
    raw_means = {
        nm: {ax: sum(vals) / len(vals) for ax, vals in b.items()}
        for nm, b in agg.items()
        if all(b.values())
    }
    for ax in ("pleasure", "arousal", "dominance", "sharpness"):
        vs = [m[ax] for m in raw_means.values()]
        mu = sum(vs) / len(vs)
        sd = math.sqrt(sum((v - mu) ** 2 for v in vs) / len(vs)) or 1.0
        for nm, m in raw_means.items():
            targets.setdefault(nm, {})[ax] = round(max(-1.0, min(1.0, (m[ax] - mu) / (2.0 * sd))), 3)
    return targets


def _r2(y_true: list[float], y_pred: list[float]) -> float:
    mean_y = sum(y_true) / len(y_true)
    ss_tot = sum((y - mean_y) ** 2 for y in y_true)
    ss_res = sum((y - p) ** 2 for y, p in zip(y_true, y_pred))
    return 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0


def _cross_val_ridge(x_rows: list[list[float]], y_vals: list[float], k: int = 5, lam: float = 2.0) -> tuple[float, float, list[float]]:
    n = len(y_vals)
    preds = [0.0] * n
    for i in range(n):
        fold = i % k
        tr_x = [x_rows[j] for j in range(n) if j % k != fold]
        tr_y = [y_vals[j] for j in range(n) if j % k != fold]
        w = fit_ridge(tr_x, tr_y, lam=lam)
        preds[i] = predict_linear(w, x_rows[i])
    mae = sum(abs(y - p) for y, p in zip(y_vals, preds)) / n
    full_w = fit_ridge(x_rows, y_vals, lam=lam)
    return round(_r2(y_vals, preds), 3), round(mae, 3), full_w


def _fetch_family(slug: str, expected_name: str) -> dict[str, Any] | None:
    slug_variants = [slug, slug.replace("_", "")]
    for lic_dir in ("ofl", "apache"):
        for sv in dict.fromkeys(slug_variants):
            meta_url = f"{GF_RAW}/{lic_dir}/{sv}/METADATA.pb"
            meta_dest = os.path.join(CACHE_DIR, "gf", f"{lic_dir}_{sv}_METADATA.pb")
            blob = _download(meta_url, meta_dest)
            if not blob:
                continue
            meta = _parse_metadata_pb(blob.decode("utf-8", errors="replace"))
            reg = _pick_regular_font(meta["fonts"])
            if not reg:
                continue
            ttf_url = f"{GF_RAW}/{lic_dir}/{sv}/{reg['filename']}"
            ttf_dest = os.path.join(CACHE_DIR, "gf", f"{lic_dir}_{sv}_{reg['filename']}")
            ttf_blob = _download(ttf_url, ttf_dest)
            if not ttf_blob:
                continue
            geom = measure_ttf(ttf_dest)
            name = meta["name"] or expected_name
            is_mono = geom.pop("is_monospace")
            is_var = geom.pop("is_variable")
            w_min = geom.pop("weight_min")
            w_max = geom.pop("weight_max")
            weight_files, static_weights, has_italic = _extract_weight_inventory(meta["fonts"])
            # For static multi-file families, expose full span from METADATA.pb.
            if not is_var and static_weights:
                w_min = min(w_min, static_weights[0])
                w_max = max(w_max, static_weights[-1])
            cat = "MONOSPACE" if is_mono else meta["category"]
            return {
                "family": name,
                "slug": sv,
                "license_dir": lic_dir,
                "license": meta["license"],
                "category": cat,
                "subsets": meta["subsets"],
                "axes": meta["axes"],
                "font_file": reg["filename"],
                "is_variable": is_var,
                "has_italic": has_italic,
                "weight_min": w_min,
                "weight_max": w_max,
                "available_weights": static_weights,
                "weight_files": weight_files,
                "has_tnum": geom.pop("has_tnum"),
                "has_inr": geom.pop("has_inr"),
                "woff2_latin_kb": geom.pop("woff2_latin_kb"),
                "is_generic_default": name.lower() in GENERIC_DEFAULTS,
                "geometry": geom,
            }
    return None


def main() -> int:
    seed_path = os.path.join(ROOT_DIR, "data", "seed_families.txt")
    seeds = []
    for line in open(seed_path, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        slug, name = [x.strip() for x in line.split("|", 1)]
        seeds.append((slug, name))

    entries: list[dict[str, Any]] = []
    missed: list[str] = []
    for slug, name in seeds:
        rec = _fetch_family(slug, name)
        if rec:
            entries.append(rec)
            wts = f"{rec['weight_min']}..{rec['weight_max']}"
            print(f"  OK  {rec['family']:24s} {rec['category']:12s} wts={wts:8s} xh={rec['geometry']['x_height_ratio']:.2f} cr={rec['geometry']['curve_ratio']:.2f} sc={rec['geometry']['stroke_contrast']:.2f} tnum={rec['has_tnum']} inr={rec['has_inr']} {rec['woff2_latin_kb']}KB")
        else:
            missed.append(name)
            print(f"  MISS {name}")

    odon = load_odonovan_targets()
    overlaps = []
    for rec in entries:
        norm = re.sub(r"[^a-z0-9]", "", rec["family"].lower())
        if norm in odon:
            overlaps.append((rec, odon[norm]))
    print(f"\nLoaded {len(entries)}/{len(seeds)} Google Fonts ({len(missed)} missed). O'Donovan overlap: n={len(overlaps)}")

    axes = ("pleasure", "arousal", "dominance", "sharpness")
    weights: dict[str, list[float]] = {}
    cv_report: dict[str, dict[str, float]] = {}
    if len(overlaps) >= 12:
        x_rows = [feature_vector(rec["geometry"], rec["category"]) for rec, _ in overlaps]
        k = min(5, len(overlaps))
        for ax in axes:
            y_vals = [t[ax] for _, t in overlaps]
            r2, mae, w = _cross_val_ridge(x_rows, y_vals, k=k, lam=1.5)
            weights[ax] = w
            cv_report[ax] = {"r2_cv": r2, "mae_cv": mae}
            print(f"  O'Donovan 5-fold CV {ax:10s}: R²={r2:+.3f}  MAE={mae:.3f}")
    else:
        print("  Too few O'Donovan overlaps for regression; using psychophysics heuristic prior.")

    for rec in entries:
        norm = re.sub(r"[^a-z0-9]", "", rec["family"].lower())
        if norm in odon:
            rec["pad"] = odon[norm]
            rec["pad_source"] = "odonovan_2014"
        elif weights:
            fv = feature_vector(rec["geometry"], rec["category"])
            rec["pad"] = {
                ax: round(max(-1.0, min(1.0, predict_linear(weights[ax], fv))), 3) for ax in axes
            }
            rec["pad_source"] = "ridge_calibrated"
        else:
            hp = heuristic_pad_from_geometry(rec["geometry"], rec["category"])
            rec["pad"] = {
                "pleasure": hp.pleasure,
                "arousal": hp.arousal,
                "dominance": hp.dominance,
                "sharpness": hp.sharpness,
            }
            rec["pad_source"] = "heuristic_prior"

    out_path = os.path.join(ROOT_DIR, "fonts.json")
    payload = {
        "meta": {
            "count": len(entries),
            "odonovan_overlap": len(overlaps),
            "cv_report": cv_report,
            "missed": missed,
        },
        "fonts": entries,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote {out_path} ({len(entries)} fonts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
