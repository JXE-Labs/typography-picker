#!/usr/bin/env python3
"""Build static fonts.json across the full Google Fonts library + O'Donovan (2014).

Run via `uv`:
    uv sync --extra build
    uv run python src/build_fonts.py            # full catalog (ofl/apache/ufl)
    uv run python src/build_fonts.py --seed-only # fast 155-family smoke build

Metadata discovery reads `.cache/gf-meta/{ofl,apache,ufl}/*/METADATA.pb`
(sparse-cloned once). TTFs are downloaded once into `.cache/gf/` in parallel.
Runtime CLI `pick_font.py` reads `fonts.json` with zero network / zero deps.
"""

from __future__ import annotations

import argparse
import csv
import glob
import io
import json
import math
import os
import re
import sys
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SRC_DIR)
CACHE_DIR = os.path.join(ROOT_DIR, ".cache")
GF_META_DIR = os.path.join(CACHE_DIR, "gf-meta")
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
LICENSE_DIRS = ("ofl", "apache", "ufl")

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

# Explicit alias table where O'Donovan naming strips spaces or appends style words.
ODONOVAN_ALIASES: dict[str, str] = {
    "liberationserif": "liberationserif",
    "liberationsans": "liberationsans",
    "ubuntu": "ubuntu",
    "ubuntumono": "ubuntumono",
    "sourcesanspro": "sourcesanspro",
    "sourcesans3": "sourcesanspro",
    "sourceserifpro": "sourceserifpro",
    "sourceserif4": "sourceserifpro",
    "robotoslab": "robotoslab",
    "robotocondensed": "robotocondensed",
    "ptsans": "ptsans",
    "ptserif": "ptserif",
    "opensans": "opensans",
}


def _download(url: str, dest: str) -> bytes | None:
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return open(dest, "rb").read()
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "typography-picker-builder/0.2"})
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = resp.read()
        tmp = dest + ".part"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, dest)
        return data
    except (urllib.error.URLError, TimeoutError, OSError):
        return None


def _parse_metadata_pb(text: str) -> dict[str, Any]:
    name_m = re.search(r'^name:\s*"([^"]+)"', text, re.M)
    cat_m = re.search(r'^category:\s*"([^"]+)"', text, re.M)
    lic_m = re.search(r'^license:\s*"([^"]+)"', text, re.M)
    ps_m = re.search(r'^primary_script:\s*"([^"]+)"', text, re.M)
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
        "primary_script": ps_m.group(1) if ps_m else "Latn",
        "subsets": sorted(set(subsets)),
        "axes": sorted(set(axes)),
        "fonts": fonts,
    }


def _pick_regular_font(font_entries: list[dict[str, Any]]) -> dict[str, Any] | None:
    normals = [f for f in font_entries if f["style"] == "normal"]
    pool = normals or font_entries
    if not pool:
        return None
    exact = [f for f in pool if f["weight"] == 400]
    return exact[0] if exact else sorted(pool, key=lambda f: abs(f["weight"] - 400))[0]


def _extract_weight_inventory(font_entries: list[dict[str, Any]]) -> tuple[dict[str, str], list[int], bool]:
    weight_files: dict[str, str] = {}
    has_italic = False
    for f in font_entries:
        if f["style"] == "italic":
            has_italic = True
            continue
        if f["style"] == "normal":
            key = str(f["weight"])
            weight_files.setdefault(key, f["filename"])
    return weight_files, sorted(int(k) for k in weight_files), has_italic


def _glyph_edges(glyf_set: Any, glyph_name: str) -> tuple[list[tuple[tuple[float, float], tuple[float, float]]], list[float], list[float]]:
    pen = RecordingPen()
    glyf_set[glyph_name].draw(pen)
    edges: list[tuple[tuple[float, float], tuple[float, float]]] = []
    xs: list[float] = []
    ys: list[float] = []
    cur = start = (0.0, 0.0)
    for op, args in pen.value:
        for p in args:
            if isinstance(p, tuple):
                xs.append(p[0])
                ys.append(p[1])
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
    return edges, xs, ys


def _crossings(edges: list[tuple[tuple[float, float], tuple[float, float]]], coord: str, val: float) -> list[float]:
    hits = []
    for (x1, y1), (x2, y2) in edges:
        if coord == "y":
            if (y1 <= val < y2) or (y2 <= val < y1):
                hits.append(x1 + ((val - y1) / (y2 - y1)) * (x2 - x1))
        else:
            if (x1 <= val < x2) or (x2 <= val < x1):
                hits.append(y1 + ((val - x1) / (x2 - x1)) * (y2 - y1))
    return hits


def _scan_run_lengths(xs: list[float], tol: float) -> list[float]:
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


def _glyph_outline_metrics(tt: TTFont, cmap: dict[int, str], upm: float, x_height: float) -> dict[str, float]:
    """Measure stroke contrast, optical stem weight, serif flare, and 'c' aperture."""
    glyf_set = tt.getGlyphSet()
    tol = upm * 0.002
    v_widths: list[float] = []
    h_widths: list[float] = []
    serif_flare = 1.0
    aperture_ratio = 0.45

    g_h = cmap.get(ord("H"))
    g_o = cmap.get(ord("O"))
    g_i = cmap.get(ord("I"))
    g_c = cmap.get(ord("c"))

    if g_h and g_h in glyf_set:
        try:
            edges, xs, ys = _glyph_edges(glyf_set, g_h)
            if xs and ys:
                mid_y = min(ys) + (max(ys) - min(ys)) * 0.25
                mid_x = (min(xs) + max(xs)) * 0.50
                v_widths.extend(_scan_run_lengths(_crossings(edges, "y", mid_y), tol))
                h_widths.extend(_scan_run_lengths(_crossings(edges, "x", mid_x), tol))
        except Exception:
            pass

    if g_o and g_o in glyf_set:
        try:
            edges, xs, ys = _glyph_edges(glyf_set, g_o)
            if xs and ys:
                mid_y = (min(ys) + max(ys)) * 0.50
                mid_x = (min(xs) + max(xs)) * 0.50
                v_widths.extend(_scan_run_lengths(_crossings(edges, "y", mid_y), tol))
                h_widths.extend(_scan_run_lengths(_crossings(edges, "x", mid_x), tol))
        except Exception:
            pass

    if g_i and g_i in glyf_set:
        try:
            edges, xs, ys = _glyph_edges(glyf_set, g_i)
            if xs and ys and max(ys) > min(ys):
                h_span = max(ys) - min(ys)
                mid_runs = _scan_run_lengths(_crossings(edges, "y", min(ys) + h_span * 0.50), tol)
                bot_runs = _scan_run_lengths(_crossings(edges, "y", min(ys) + h_span * 0.03), tol)
                if mid_runs and bot_runs:
                    serif_flare = max(1.0, min(5.0, max(bot_runs) / max(min(mid_runs), tol)))
        except Exception:
            pass

    if g_c and g_c in glyf_set and x_height > 0:
        try:
            edges, xs, ys = _glyph_edges(glyf_set, g_c)
            if xs and ys:
                probe_x = min(xs) + (max(xs) - min(xs)) * 0.85
                hits = sorted(_crossings(edges, "x", probe_x))
                if len(hits) >= 4:
                    # Gap between upper arm bottom (hits[1]) and lower arm top (hits[-2])
                    gap = max(0.0, hits[-2] - hits[1])
                    aperture_ratio = max(0.0, min(1.0, gap / x_height))
        except Exception:
            pass

    v_med = sorted(v_widths)[len(v_widths) // 2] if v_widths else upm * 0.09
    h_med = sorted(h_widths)[len(h_widths) // 2] if h_widths else v_med / 1.25
    stroke_contrast = max(1.0, min(8.0, v_med / h_med)) if h_med > 0 else 1.25
    stem_weight_ratio = max(0.01, min(0.35, v_med / upm))
    return {
        "stroke_contrast": round(stroke_contrast, 2),
        "stem_weight_ratio": round(stem_weight_ratio, 3),
        "serif_flare": round(serif_flare, 2),
        "aperture_ratio": round(aperture_ratio, 3),
    }


def measure_ttf(ttf_path: str) -> dict[str, Any]:
    tt = TTFont(ttf_path)
    upm = float(tt["head"].unitsPerEm)
    cmap = tt.getBestCmap() or {}
    os2 = tt["OS/2"] if "OS/2" in tt else None
    x_height = float(getattr(os2, "sxHeight", 0) or 0)
    if x_height <= 0 and ord("x") in cmap:
        glyf_set = tt.getGlyphSet()
        _, _, ys = _glyph_edges(glyf_set, cmap[ord("x")])
        x_height = float(max(ys) - min(ys)) if ys else upm * 0.50
    x_height = x_height or upm * 0.50
    x_height_ratio = round(max(0.25, min(0.85, x_height / upm)), 3)

    cap_h = float(getattr(os2, "sCapHeight", 0) or 0)
    if cap_h <= 0 and ord("H") in cmap:
        try:
            _, _, ys = _glyph_edges(tt.getGlyphSet(), cmap[ord("H")])
            cap_h = float(max(ys) - min(ys)) if ys else upm * 0.70
        except Exception:
            cap_h = upm * 0.70
    cap_to_x_ratio = round(max(1.0, min(2.6, (cap_h or upm * 0.70) / x_height)), 3)

    asc = float(getattr(os2, "sTypoAscender", 0) or getattr(tt["hhea"], "ascent", upm * 0.8))
    desc = float(getattr(os2, "sTypoDescender", 0) or getattr(tt["hhea"], "descent", -upm * 0.2))
    asc_desc_ratio = round(max(0.7, min(2.2, (asc - desc) / upm)), 3)

    hmtx = tt["hmtx"].metrics
    widths = [hmtx[cmap[ord(ch)]][0] / upm for ch in "abcdefghijklmnopqrstuvwxyz" if ord(ch) in cmap]
    width_ratio = round(sum(widths) / len(widths), 3) if widths else 0.52

    glyf_set = tt.getGlyphSet()
    curves = lines = 0
    for ch in "aegnosHRMS":
        gn = cmap.get(ord(ch))
        if not gn or gn not in glyf_set:
            continue
        try:
            pen = RecordingPen()
            glyf_set[gn].draw(pen)
            for op, _ in pen.value:
                if op in ("qCurveTo", "curveTo"):
                    curves += 1
                elif op == "lineTo":
                    lines += 1
        except Exception:
            pass
    curve_ratio = round(curves / max(curves + lines, 1), 3)
    om = _glyph_outline_metrics(tt, cmap, upm, x_height)

    has_tnum = False
    if "GSUB" in tt and tt["GSUB"].table.FeatureList:
        has_tnum = any(fr.FeatureTag == "tnum" for fr in tt["GSUB"].table.FeatureList.FeatureRecord)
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
        "stroke_contrast": om["stroke_contrast"],
        "stem_weight_ratio": om["stem_weight_ratio"],
        "cap_to_x_ratio": cap_to_x_ratio,
        "ascender_descender_ratio": asc_desc_ratio,
        "serif_flare": om["serif_flare"],
        "aperture_ratio": om["aperture_ratio"],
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


def _odonovan_key(family: str) -> str:
    norm = re.sub(r"[^a-z0-9]", "", family.lower())
    return ODONOVAN_ALIASES.get(norm, norm)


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


def _discover_full_catalog() -> list[tuple[str, str, str]]:
    """Return list of (lic_dir, slug, meta_path) across ofl/apache/ufl."""
    if not os.path.isdir(GF_META_DIR):
        raise RuntimeError(
            f"Missing sparse metadata repo at {GF_META_DIR}. "
            "Clone METADATA.pb first or pass --seed-only."
        )
    out = []
    for lic in LICENSE_DIRS:
        for meta_path in sorted(glob.glob(os.path.join(GF_META_DIR, lic, "*", "METADATA.pb"))):
            slug = os.path.basename(os.path.dirname(meta_path))
            out.append((lic, slug, meta_path))
    return out


def _process_candidate(lic_dir: str, slug: str, meta_path: str | None) -> tuple[dict[str, Any] | None, str | None]:
    try:
        if meta_path and os.path.exists(meta_path):
            blob = open(meta_path, "rb").read()
        else:
            meta_url = f"{GF_RAW}/{lic_dir}/{slug}/METADATA.pb"
            meta_dest = os.path.join(CACHE_DIR, "gf", f"{lic_dir}_{slug}_METADATA.pb")
            blob = _download(meta_url, meta_dest)
            if not blob:
                return None, f"{lic_dir}/{slug}: metadata download failed"
        meta = _parse_metadata_pb(blob.decode("utf-8", errors="replace"))
        if not meta["name"] or meta["license"] not in ("OFL", "APACHE2", "UFL", "APACHE"):
            return None, f"{lic_dir}/{slug}: unsupported license or empty name ({meta['license']})"
        reg = _pick_regular_font(meta["fonts"])
        if not reg:
            return None, f"{lic_dir}/{slug}: no font entries"
        ttf_url = f"{GF_RAW}/{lic_dir}/{slug}/{reg['filename']}"
        ttf_dest = os.path.join(CACHE_DIR, "gf", f"{lic_dir}_{slug}_{reg['filename']}")
        ttf_blob = _download(ttf_url, ttf_dest)
        if not ttf_blob:
            return None, f"{lic_dir}/{slug}: ttf download failed ({reg['filename']})"
        geom = measure_ttf(ttf_dest)
        name = meta["name"]
        is_mono = geom.pop("is_monospace")
        is_var = geom.pop("is_variable")
        w_min = geom.pop("weight_min")
        w_max = geom.pop("weight_max")
        weight_files, static_weights, has_italic = _extract_weight_inventory(meta["fonts"])
        if not is_var and static_weights:
            w_min = min(w_min, static_weights[0])
            w_max = max(w_max, static_weights[-1])
        cat = "MONOSPACE" if is_mono else meta["category"]
        rec: dict[str, Any] = {
            "family": name,
            "slug": slug,
            "license_dir": lic_dir,
            "license": meta["license"],
            "category": cat,
            "primary_script": meta["primary_script"],
            "subsets": meta["subsets"],
            "axes": meta["axes"],
            "font_file": reg["filename"],
            "is_variable": is_var,
            "has_italic": has_italic,
            "weight_min": w_min,
            "weight_max": w_max,
            "available_weights": [] if is_var else static_weights,
            "weight_files": {} if is_var else weight_files,
            "has_tnum": geom.pop("has_tnum"),
            "has_inr": geom.pop("has_inr"),
            "woff2_latin_kb": geom.pop("woff2_latin_kb"),
            "is_generic_default": name.lower() in GENERIC_DEFAULTS,
            "geometry": geom,
        }
        return rec, None
    except Exception as exc:
        return None, f"{lic_dir}/{slug}: {exc}"


def main() -> int:
    ap = argparse.ArgumentParser(description="Build empirical Google Fonts catalog.")
    ap.add_argument("--seed-only", action="store_true", help="Build only curated seed_families.txt.")
    ap.add_argument("--workers", type=int, default=12, help="Parallel fetch/measure workers.")
    args = ap.parse_args()

    candidates: list[tuple[str, str, str | None]] = []
    if args.seed_only:
        seed_path = os.path.join(ROOT_DIR, "data", "seed_families.txt")
        for line in open(seed_path, encoding="utf-8"):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            slug, _ = [x.strip() for x in line.split("|", 1)]
            found = False
            for lic in LICENSE_DIRS:
                for sv in dict.fromkeys([slug, slug.replace("_", "")]):
                    mp = os.path.join(GF_META_DIR, lic, sv, "METADATA.pb")
                    if os.path.exists(mp):
                        candidates.append((lic, sv, mp))
                        found = True
                        break
                if found:
                    break
            if not found:
                candidates.append(("ofl", slug.replace("_", ""), None))
    else:
        candidates = _discover_full_catalog()

    print(f"Processing {len(candidates)} Google Fonts families with {args.workers} workers...")
    entries: list[dict[str, Any]] = []
    failures: list[str] = []
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_process_candidate, lic, slug, mp) for lic, slug, mp in candidates]
        for fut in as_completed(futs):
            rec, err = fut.result()
            done += 1
            if rec:
                entries.append(rec)
            elif err:
                failures.append(err)
            if done % 200 == 0 or done == len(candidates):
                print(f"  progress: {done}/{len(candidates)}  ok={len(entries)}  failed={len(failures)}", flush=True)

    entries.sort(key=lambda r: r["family"].lower())
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(os.path.join(CACHE_DIR, "build_failures.json"), "w", encoding="utf-8") as f:
        json.dump(failures, f, indent=2)

    odon = load_odonovan_targets()
    overlaps = []
    matched_odon_keys = set()
    for rec in entries:
        ok = _odonovan_key(rec["family"])
        if ok in odon:
            overlaps.append((rec, odon[ok]))
            matched_odon_keys.add(ok)
    print(f"\nLoaded {len(entries)}/{len(candidates)} Google Fonts ({len(failures)} failed). O'Donovan overlap: n={len(overlaps)}/{len(odon)}")

    axes = ("pleasure", "arousal", "dominance", "sharpness")
    weights: dict[str, list[float]] = {}
    selected_mode: dict[str, str] = {}
    cv_report: dict[str, dict[str, Any]] = {}
    if len(overlaps) >= 12:
        x_base = [feature_vector(rec["geometry"], rec["category"], "base") for rec, _ in overlaps]
        x_exp = [feature_vector(rec["geometry"], rec["category"], "expanded") for rec, _ in overlaps]
        k = min(5, len(overlaps))
        for ax in axes:
            y_vals = [t[ax] for _, t in overlaps]
            r2_b, mae_b, w_b = _cross_val_ridge(x_base, y_vals, k=k, lam=1.5)
            r2_e, mae_e, w_e = _cross_val_ridge(x_exp, y_vals, k=k, lam=2.0)
            # Keep expanded feature set strictly when 5-fold CV R² improves.
            if r2_e > r2_b:
                weights[ax], selected_mode[ax] = w_e, "expanded"
                r2_sel, mae_sel = r2_e, mae_e
            else:
                weights[ax], selected_mode[ax] = w_b, "base"
                r2_sel, mae_sel = r2_b, mae_b
            cv_report[ax] = {
                "r2_cv": r2_sel,
                "mae_cv": mae_sel,
                "features": selected_mode[ax],
                "r2_base": r2_b,
                "r2_expanded": r2_e,
            }
            print(f"  5-fold CV {ax:10s}: base={r2_b:+.3f} (MAE={mae_b:.3f}) | expanded={r2_e:+.3f} (MAE={mae_e:.3f}) -> KEEP {selected_mode[ax]}")
    else:
        print("  Too few O'Donovan overlaps for regression; using psychophysics heuristic prior.")

    for rec in entries:
        ok = _odonovan_key(rec["family"])
        if weights:
            ridge_pad = {
                ax: round(max(-1.0, min(1.0, predict_linear(weights[ax], feature_vector(rec["geometry"], rec["category"], selected_mode[ax])))), 3)
                for ax in axes
            }
            rec["pad_ridge"] = ridge_pad
        if ok in odon:
            rec["pad"] = odon[ok]
            rec["pad_source"] = "odonovan_2014"
        elif weights:
            rec["pad"] = rec["pad_ridge"]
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
            "odonovan_total": len(odon),
            "failed_count": len(failures),
            "cv_report": cv_report,
        },
        "fonts": entries,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    size_kb = os.path.getsize(out_path) / 1024.0
    print(f"Wrote {out_path} ({len(entries)} fonts, {size_kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
