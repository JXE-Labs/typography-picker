"""Empirical PAD + SHARP typography model (zero external runtime dependencies).

Uses the exact same 27 canonical PAD + SHARP coordinates as `sanzo-wada-colors`
and `brandname-generator` (Mehrabian & Russell, 1994; Ou et al., 2004; Plutchik,
1980; *bouba–kiki* round-vs-angular correspondence).

Empirical foundations:
- Henderson, Giese & Cote (2004), *Journal of Marketing*: typeface design
  dimensions (weight, width/compression, harmony, elaborate/contrast, natural,
  flourish) predict pleasing, engaging, reassuring, and prominent impressions.
- Shaikh, Chaparro & Fox (2006), Wichita State SURL: serif, sans-serif, display,
  and monospace categories systematically carry distinct perceived personalities.
- O'Donovan, Lībeks, Agarwala & Hertzmann (2014), ACM SIGGRAPH: crowdsourced
  human ratings across 200 fonts × 37 perceptual attributes, used in
  `build_fonts.py` to fit and 5-fold cross-validate linear weights from measured
  `fonttools` geometry -> (P, A, D, SHARP).

All runtime code uses Python stdlib only.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Any

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
MOOD_VOCAB_PATH = os.path.join(DATA_DIR, "mood_vocab.json")

GENERIC_DEFAULTS = {
    "roboto",
    "open sans",
    "lato",
    "poppins",
    "montserrat",
    # OS / vendor-branded or retro-novelty faces (available via --include-common)
    "ubuntu",
    "ubuntu mono",
    "ubuntu sans",
    "ubuntu sans mono",
    "ubuntu condensed",
    "reddit mono",
    "reddit sans",
    "reddit sans condensed",
    "intel one mono",
    "geist",
    "geist mono",
    "vt323",
    "press start 2p",
    "silkscreen",
    "courier prime",
    "pixelify sans",
    "comic neue",
}
AXES = ("pleasure", "arousal", "dominance", "sharpness")
LATIN_SUBSETS = {"latin", "latin-ext", "menu", "vietnamese"}


def _effective_script(primary_script: str | None, subsets: list[str] | None) -> str | None:
    """Default to Latn unless caller explicitly asks for a non-Latin subset or 'any'."""
    if primary_script and primary_script.lower() == "any":
        return None
    if primary_script and primary_script.lower() != "latn":
        return primary_script
    if subsets and any(s.lower() not in LATIN_SUBSETS for s in subsets):
        return None
    return primary_script or "Latn"


@dataclass(frozen=True)
class MoodVector:
    pleasure: float
    arousal: float
    dominance: float
    sharpness: float

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.pleasure, self.arousal, self.dominance, self.sharpness)


def load_mood_vocab(path: str = MOOD_VOCAB_PATH) -> dict[str, MoodVector]:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return {k: MoodVector(*v) for k, v in raw.items()}


def resolve_mood(raw: str, vocab: dict[str, MoodVector] | None = None) -> tuple[MoodVector, list[str]]:
    """Parse canonical mood names (comma/+ separated) or 'pad=P,A,D'."""
    vocab = vocab or load_mood_vocab()
    s = (raw or "neutral").strip().lower()
    if s.startswith("pad="):
        parts = [float(x.strip()) for x in s[4:].split(",")]
        if len(parts) != 3:
            raise ValueError(f"Expected pad=P,A,D (3 floats), got: {raw!r}")
        p, a, d = (max(-1.0, min(1.0, v)) for v in parts)
        sharp = max(-1.0, min(1.0, 0.50 * a + 0.55 * d - 0.20 * p))
        return MoodVector(round(p, 3), round(a, 3), round(d, 3), round(sharp, 3)), [
            f"pad={p:.2f},{a:.2f},{d:.2f}"
        ]
    tokens = [t.strip() for t in s.replace("+", ",").split(",") if t.strip()]
    if not tokens:
        tokens = ["neutral"]
    unknown = [t for t in tokens if t not in vocab]
    if unknown:
        raise ValueError(
            f"Unknown mood(s): {', '.join(unknown)}. Valid: {', '.join(sorted(vocab))}"
        )
    vecs = [vocab[t] for t in tokens]
    n = float(len(vecs))
    return (
        MoodVector(
            pleasure=round(sum(v.pleasure for v in vecs) / n, 3),
            arousal=round(sum(v.arousal for v in vecs) / n, 3),
            dominance=round(sum(v.dominance for v in vecs) / n, 3),
            sharpness=round(sum(v.sharpness for v in vecs) / n, 3),
        ),
        tokens,
    )


def pad_distance(a: MoodVector, b: MoodVector) -> float:
    return math.sqrt(
        (a.pleasure - b.pleasure) ** 2
        + (a.arousal - b.arousal) ** 2
        + (a.dominance - b.dominance) ** 2
        + (a.sharpness - b.sharpness) ** 2
    )


def pad_delta(font_vec: MoodVector, target: MoodVector) -> dict[str, Any]:
    """Signed per-axis drift (font - target) plus largest-magnitude mismatch."""
    diffs = {
        "pleasure": round(font_vec.pleasure - target.pleasure, 3),
        "arousal": round(font_vec.arousal - target.arousal, 3),
        "dominance": round(font_vec.dominance - target.dominance, 3),
        "sharpness": round(font_vec.sharpness - target.sharpness, 3),
    }
    worst_axis = max(AXES, key=lambda ax: abs(diffs[ax]))
    return {**diffs, "worst_axis": worst_axis, "worst_delta": diffs[worst_axis]}


def similarity_score(dist: float) -> float:
    """Convert 4D PAD+SHARP Euclidean distance (0..4) into a 0..100 fit score."""
    return round(max(0.0, min(100.0, 100.0 * (1.0 - dist / 2.6))), 1)


def supports_weight(entry: dict[str, Any], weight: int) -> bool:
    """True when font genuinely provides `weight` (variable range or static file)."""
    if entry.get("is_variable") or "wght" in entry.get("axes", []):
        return int(entry.get("weight_min", 400)) <= weight <= int(entry.get("weight_max", 400))
    avail = entry.get("available_weights")
    if avail:
        return weight in avail
    return int(entry.get("weight_min", 400)) <= weight <= int(entry.get("weight_max", 400))


def contrast_basis(heading: dict[str, Any], body: dict[str, Any]) -> str:
    """Classify why heading and body create visual hierarchy (or warn if weak)."""
    if heading.get("category") != body.get("category"):
        return "category"
    if "wdth" in heading.get("axes", []):
        return "variable_width"
    h_sc = heading["geometry"].get("stroke_contrast", 1.2)
    b_sc = body["geometry"].get("stroke_contrast", 1.2)
    if max(h_sc, b_sc) / max(min(h_sc, b_sc), 1.0) >= 1.25:
        return "stroke_contrast"
    if supports_weight(heading, 700) and supports_weight(body, 400):
        return "weight_range"
    return "low_contrast"


def _clamp(v: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


def heuristic_pad_from_geometry(geom: dict[str, Any], category: str) -> MoodVector:
    """Psychophysics-grounded fallback prior when no O'Donovan override exists."""
    xh = geom.get("x_height_ratio", 0.50)
    wr = geom.get("width_ratio", 0.52)
    cr = geom.get("curve_ratio", 0.50)
    sc = geom.get("stroke_contrast", 1.25)
    wt = geom.get("default_weight", 400)
    cat = (category or "SANS_SERIF").upper()

    is_serif = 1.0 if cat == "SERIF" else 0.0
    is_display = 1.0 if cat == "DISPLAY" else 0.0
    is_mono = 1.0 if cat == "MONOSPACE" else 0.0
    is_hw = 1.0 if cat == "HANDWRITING" else 0.0

    xh_n = (xh - 0.50) / 0.08
    wr_n = (wr - 0.52) / 0.10
    cr_n = (cr - 0.50) / 0.22
    sc_n = (math.log(max(sc, 1.0)) - math.log(1.3)) / 0.55
    wt_n = (wt - 450.0) / 150.0

    pleasure = 0.35 * xh_n + 0.30 * cr_n + 0.20 * is_hw - 0.15 * is_mono - 0.12 * abs(sc_n)
    arousal = 0.42 * sc_n + 0.35 * is_display + 0.25 * is_hw - 0.25 * is_mono + 0.12 * wt_n
    dominance = 0.42 * wt_n + 0.28 * wr_n + 0.25 * is_serif + 0.20 * sc_n - 0.15 * is_hw
    sharpness = -0.50 * cr_n + 0.35 * sc_n + 0.30 * is_mono + 0.20 * is_serif - 0.35 * is_hw

    return MoodVector(
        pleasure=round(_clamp(pleasure), 3),
        arousal=round(_clamp(arousal), 3),
        dominance=round(_clamp(dominance), 3),
        sharpness=round(_clamp(sharpness), 3),
    )


def _solve_linear(a: list[list[float]], b: list[float]) -> list[float]:
    """Tiny stdlib Gaussian elimination with partial pivoting (no numpy)."""
    n = len(b)
    mat = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(mat[r][col]))
        mat[col], mat[pivot] = mat[pivot], mat[col]
        diag = mat[col][col] or 1e-12
        for j in range(col, n + 1):
            mat[col][j] /= diag
        for r in range(n):
            if r == col:
                continue
            factor = mat[r][col]
            for j in range(col, n + 1):
                mat[r][j] -= factor * mat[col][j]
    return [mat[i][n] for i in range(n)]


def fit_ridge(x_rows: list[list[float]], y_vals: list[float], lam: float = 2.0) -> list[float]:
    """Fit ridge regression with unpenalized intercept (last column == 1.0)."""
    p = len(x_rows[0])
    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p
    for x, y in zip(x_rows, y_vals):
        for i in range(p):
            xty[i] += x[i] * y
            for j in range(p):
                xtx[i][j] += x[i] * x[j]
    for i in range(p - 1):
        xtx[i][i] += lam
    return _solve_linear(xtx, xty)


def predict_linear(weights: list[float], x: list[float]) -> float:
    return sum(w * v for w, v in zip(weights, x))


def feature_vector(geom: dict[str, Any], category: str, mode: str = "base") -> list[float]:
    """Standard numerical features for ridge calibration (last term = intercept)."""
    cat = (category or "SANS_SERIF").upper()
    base = [
        geom.get("x_height_ratio", 0.50),
        geom.get("width_ratio", 0.52),
        geom.get("curve_ratio", 0.50),
        math.log(max(geom.get("stroke_contrast", 1.25), 1.0)),
        geom.get("default_weight", 400) / 400.0,
        1.0 if cat == "SERIF" else 0.0,
        1.0 if cat == "DISPLAY" else 0.0,
        1.0 if cat == "MONOSPACE" else 0.0,
        1.0 if cat == "HANDWRITING" else 0.0,
    ]
    if mode == "expanded":
        base.extend([
            geom.get("stem_weight_ratio", 0.09),
            geom.get("cap_to_x_ratio", 1.40),
            geom.get("ascender_descender_ratio", 1.15),
            geom.get("serif_flare", 1.0),
            geom.get("aperture_ratio", 0.45),
        ])
    base.append(1.0)
    return base


class TypeEmotionModel:
    """Queries static fonts.json for mood matches and deterministic pairings."""

    def __init__(self, fonts: list[dict[str, Any]], vocab: dict[str, MoodVector] | None = None):
        self.fonts = fonts
        self.vocab = vocab or load_mood_vocab()

    @staticmethod
    def _vec(entry: dict[str, Any]) -> MoodVector:
        p = entry["pad"]
        return MoodVector(p["pleasure"], p["arousal"], p["dominance"], p["sharpness"])

    @staticmethod
    def _rank_vec(entry: dict[str, Any]) -> MoodVector:
        # Use uniform ridge scale when ranking across mixed odonovan/ridge entries
        # to avoid shrinkage variance bias letting direct ratings hijack top slots.
        p = entry.get("pad_ridge") or entry["pad"]
        return MoodVector(p["pleasure"], p["arousal"], p["dominance"], p["sharpness"])

    @staticmethod
    def _family_stem(family: str) -> str:
        low = family.strip().lower()
        for suffix in (" sans", " serif", " text", " display", " condensed", " pro", " mono", " code"):
            if low.endswith(suffix):
                return low[: -len(suffix)].strip()
        return low

    def _eligible(
        self,
        entry: dict[str, Any],
        role: str | None = None,
        category: str | None = None,
        exclude_categories: list[str] | None = None,
        exclude_families: list[str] | None = None,
        subsets: list[str] | None = None,
        primary_script: str | None = "Latn",
        max_kb: float | None = None,
        require_tnum: bool = False,
        require_inr: bool = False,
        require_weights: list[int] | None = None,
        include_common: bool = False,
    ) -> bool:
        if not include_common and entry.get("is_generic_default"):
            return False
        cat = entry.get("category", "").upper()
        if category and cat != category.upper():
            return False
        if exclude_categories and cat in {c.upper() for c in exclude_categories}:
            return False
        if exclude_families:
            banned = {n.strip().lower() for n in exclude_families}
            if entry["family"].lower() in banned or entry.get("slug", "").lower() in banned:
                return False
        if subsets:
            have = {s.lower() for s in entry.get("subsets", [])}
            if any(s.lower() not in have for s in subsets):
                return False
        want_script = _effective_script(primary_script, subsets)
        if want_script and entry.get("primary_script", "Latn").lower() != want_script.lower():
            return False
        if max_kb is not None and entry.get("woff2_latin_kb", 0.0) > max_kb:
            return False
        if require_tnum and not entry.get("has_tnum"):
            return False
        if require_inr and not entry.get("has_inr"):
            return False
        if require_weights and any(not supports_weight(entry, w) for w in require_weights):
            return False
        if role == "body":
            g = entry["geometry"]
            if cat in ("DISPLAY", "HANDWRITING", "MONOSPACE"):
                return False
            if g["x_height_ratio"] < 0.45 or g["stroke_contrast"] > 2.4:
                return False
        elif role == "mono":
            if cat != "MONOSPACE":
                return False
        elif role == "heading":
            if cat == "MONOSPACE":
                return False
        return True

    def get_font(self, name: str) -> dict[str, Any]:
        needle = name.strip().lower()
        for entry in self.fonts:
            if entry["family"].lower() == needle or entry.get("slug", "").lower() == needle:
                return entry
        raise ValueError(f"Font not found in fonts.json: {name!r}")

    def rank(
        self,
        target: MoodVector,
        role: str | None = None,
        category: str | None = None,
        exclude_categories: list[str] | None = None,
        exclude_families: list[str] | None = None,
        subsets: list[str] | None = None,
        primary_script: str | None = "Latn",
        max_kb: float | None = None,
        require_tnum: bool = False,
        require_inr: bool = False,
        require_weights: list[int] | None = None,
        include_common: bool = False,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        scored = []
        for entry in self.fonts:
            if not self._eligible(
                entry,
                role=role,
                category=category,
                exclude_categories=exclude_categories,
                exclude_families=exclude_families,
                subsets=subsets,
                primary_script=primary_script,
                max_kb=max_kb,
                require_tnum=require_tnum,
                require_inr=require_inr,
                require_weights=require_weights,
                include_common=include_common,
            ):
                continue
            vec = self._vec(entry)
            d = pad_distance(self._rank_vec(entry), target)
            scored.append({
                "score": similarity_score(d),
                "distance": round(d, 3),
                "delta": pad_delta(vec, target),
                "font": entry,
            })
        scored.sort(key=lambda x: x["distance"])
        return scored[:limit]

    def pair_body(
        self,
        heading: dict[str, Any],
        exclude_categories: list[str] | None = None,
        exclude_families: list[str] | None = None,
        subsets: list[str] | None = None,
        primary_script: str | None = "Latn",
        max_kb: float | None = None,
        require_tnum: bool = False,
        require_inr: bool = False,
        require_weights: list[int] | None = None,
        include_common: bool = False,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Pair a calm, high-legibility body font with genuine heading contrast."""
        h_xh = heading["geometry"]["x_height_ratio"]
        h_cat = heading["category"]
        h_vec = self._vec(heading)
        candidates = []
        for entry in self.fonts:
            if entry["family"] == heading["family"]:
                continue
            if not self._eligible(
                entry,
                role="body",
                exclude_categories=exclude_categories,
                exclude_families=exclude_families,
                subsets=subsets,
                primary_script=primary_script,
                max_kb=max_kb,
                require_tnum=require_tnum,
                require_inr=require_inr,
                require_weights=require_weights,
                include_common=include_common,
            ):
                continue
            b_xh = entry["geometry"]["x_height_ratio"]
            xh_gap = abs(h_xh - b_xh)
            basis = contrast_basis(heading, entry)
            # Reward real visual separation; heavily penalize lookalike sans-sans pairs.
            if basis == "category":
                contrast_adj = -0.22 if h_cat != "SANS_SERIF" else -0.14
            elif basis == "variable_width":
                contrast_adj = -0.10
            elif basis == "stroke_contrast":
                contrast_adj = -0.08
            elif basis == "weight_range":
                contrast_adj = 0.04
            else:
                contrast_adj = 0.38
            kb_pen = max(0.0, entry.get("woff2_latin_kb", 0.0) - 90.0) * 0.002
            arousal_pen = max(0.0, self._vec(entry).arousal - 0.15) * 0.6
            mood_d = pad_distance(self._vec(entry), h_vec) * 0.30
            total_d = xh_gap * 6.0 + arousal_pen + mood_d + contrast_adj + kb_pen
            candidates.append({
                "score": similarity_score(max(0.0, total_d)),
                "xh_gap": round(xh_gap, 3),
                "contrast_basis": basis,
                "font": entry,
            })
        candidates.sort(key=lambda x: -x["score"])
        return candidates[:limit]

    def pick_single_family(
        self,
        target: MoodVector,
        category: str | None = None,
        exclude_categories: list[str] | None = None,
        exclude_families: list[str] | None = None,
        subsets: list[str] | None = None,
        primary_script: str | None = "Latn",
        max_kb: float | None = None,
        require_tnum: bool = False,
        require_inr: bool = False,
        require_weights: list[int] | None = None,
        include_common: bool = False,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Rank self-sufficient families covering both body (400) and heading (600/700)."""
        req = sorted(set((require_weights or []) + [400, 700]))
        ranked = self.rank(
            target,
            role="body",
            category=category,
            exclude_categories=exclude_categories,
            exclude_families=exclude_families,
            subsets=subsets,
            primary_script=primary_script,
            max_kb=max_kb,
            require_tnum=require_tnum,
            require_inr=require_inr,
            require_weights=req,
            include_common=include_common,
            limit=max(limit * 3, 20),
        )
        # Prefer families with variable wdth axis (gives true display/body contrast in 1 file).
        for r in ranked:
            r["contrast_basis"] = "variable_width" if "wdth" in r["font"].get("axes", []) else "weight_range"
            r["_sort"] = r["distance"] - (0.08 if r["contrast_basis"] == "variable_width" else 0.0)
        ranked.sort(key=lambda x: x["_sort"])
        for r in ranked:
            r.pop("_sort", None)
        return ranked[:limit]

    def pair_mono(
        self,
        heading: dict[str, Any],
        body: dict[str, Any] | None,
        target: MoodVector,
        exclude_families: list[str] | None = None,
        subsets: list[str] | None = None,
        primary_script: str | None = "Latn",
        max_kb: float | None = None,
        require_inr: bool = False,
        require_weights: list[int] | None = None,
        include_common: bool = False,
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Pick a monospace font harmonized with the pair (sibling superfamily first)."""
        ref = body or heading
        ref_xh = ref["geometry"]["x_height_ratio"]
        stems = {self._family_stem(ref["family"]), self._family_stem(heading["family"])}
        candidates = []
        for entry in self.fonts:
            # Allow explicit sibling mono even when vendor-branded (e.g. Geist -> Geist Mono).
            is_sibling = (
                entry.get("category") == "MONOSPACE"
                and self._family_stem(entry["family"]) in stems
                and len(self._family_stem(entry["family"])) >= 3
            )
            if not self._eligible(
                entry,
                role="mono",
                exclude_families=exclude_families,
                subsets=subsets,
                primary_script=primary_script,
                max_kb=max_kb,
                require_tnum=True,
                require_inr=require_inr,
                require_weights=require_weights,
                include_common=include_common or is_sibling,
            ):
                continue
            xh_gap = abs(ref_xh - entry["geometry"]["x_height_ratio"])
            mood_d = pad_distance(self._rank_vec(entry), target)
            # Strongly prefer exact sibling superfamily, otherwise match x-height first.
            total_d = (-2.0 if is_sibling else 0.0) + xh_gap * 6.0 + mood_d * 0.35
            candidates.append((total_d, entry, "sibling" if is_sibling else "x_height"))
        if not candidates:
            return None, None
        candidates.sort(key=lambda x: x[0])
        return candidates[0][1], candidates[0][2]

    def pick_pairs(
        self,
        target: MoodVector,
        category: str | None = None,
        exclude_categories: list[str] | None = None,
        exclude_families: list[str] | None = None,
        subsets: list[str] | None = None,
        primary_script: str | None = "Latn",
        max_kb: float | None = None,
        require_tnum: bool = False,
        require_inr: bool = False,
        require_weights: list[int] | None = None,
        include_common: bool = False,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        headings = self.rank(
            target,
            role="heading",
            category=category,
            exclude_categories=exclude_categories,
            exclude_families=exclude_families,
            subsets=subsets,
            primary_script=primary_script,
            max_kb=max_kb,
            require_inr=require_inr,
            require_weights=require_weights,
            include_common=include_common,
            limit=limit,
        )
        out = []
        for h in headings:
            bodies = self.pair_body(
                h["font"],
                exclude_categories=exclude_categories,
                exclude_families=exclude_families,
                subsets=subsets,
                primary_script=primary_script,
                max_kb=max_kb,
                require_tnum=require_tnum,
                require_inr=require_inr,
                require_weights=require_weights,
                include_common=include_common,
                limit=1,
            )
            body_pick = bodies[0]["font"] if bodies else None
            mono_pick, mono_basis = self.pair_mono(
                h["font"],
                body_pick,
                target,
                exclude_families=exclude_families,
                subsets=subsets,
                primary_script=primary_script,
                max_kb=max_kb,
                require_inr=require_inr,
                require_weights=require_weights,
                include_common=include_common,
            )
            total_kb = round(
                h["font"].get("woff2_latin_kb", 0.0)
                + (body_pick.get("woff2_latin_kb", 0.0) if body_pick else 0.0),
                1,
            )
            out.append({
                "heading": h["font"],
                "heading_score": h["score"],
                "heading_delta": h["delta"],
                "body": body_pick,
                "body_xh_gap": bodies[0]["xh_gap"] if bodies else None,
                "contrast_basis": bodies[0]["contrast_basis"] if bodies else None,
                "mono": mono_pick,
                "mono_basis": mono_basis,
                "est_pair_woff2_kb": total_kb,
            })
        return out
