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

GENERIC_DEFAULTS = {"roboto", "open sans", "lato", "poppins", "montserrat"}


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


def similarity_score(dist: float) -> float:
    """Convert 4D PAD+SHARP Euclidean distance (0..4) into a 0..100 fit score."""
    return round(max(0.0, min(100.0, 100.0 * (1.0 - dist / 2.6))), 1)


def _clamp(v: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


def heuristic_pad_from_geometry(geom: dict[str, Any], category: str) -> MoodVector:
    """Psychophysics-grounded fallback prior when no O'Donovan override exists.

    Used as the base line and compared against calibrated ridge regression in
    `build_fonts.py`. All inputs are measured directly from font outlines.
    """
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

    # Norm around typical web sans values.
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
    for i in range(p - 1):  # do not penalize intercept
        xtx[i][i] += lam
    return _solve_linear(xtx, xty)


def predict_linear(weights: list[float], x: list[float]) -> float:
    return sum(w * v for w, v in zip(weights, x))


def feature_vector(geom: dict[str, Any], category: str) -> list[float]:
    """Standard numerical features for ridge calibration (last term = intercept)."""
    cat = (category or "SANS_SERIF").upper()
    return [
        geom.get("x_height_ratio", 0.50),
        geom.get("width_ratio", 0.52),
        geom.get("curve_ratio", 0.50),
        math.log(max(geom.get("stroke_contrast", 1.25), 1.0)),
        geom.get("default_weight", 400) / 400.0,
        1.0 if cat == "SERIF" else 0.0,
        1.0 if cat == "DISPLAY" else 0.0,
        1.0 if cat == "MONOSPACE" else 0.0,
        1.0 if cat == "HANDWRITING" else 0.0,
        1.0,  # intercept
    ]


class TypeEmotionModel:
    """Queries static fonts.json for mood matches and deterministic pairings."""

    def __init__(self, fonts: list[dict[str, Any]], vocab: dict[str, MoodVector] | None = None):
        self.fonts = fonts
        self.vocab = vocab or load_mood_vocab()

    @staticmethod
    def _vec(entry: dict[str, Any]) -> MoodVector:
        p = entry["pad"]
        return MoodVector(p["pleasure"], p["arousal"], p["dominance"], p["sharpness"])

    def _eligible(
        self,
        entry: dict[str, Any],
        role: str | None = None,
        category: str | None = None,
        subsets: list[str] | None = None,
        max_kb: float | None = None,
        require_tnum: bool = False,
        require_inr: bool = False,
        include_common: bool = False,
    ) -> bool:
        if not include_common and entry.get("is_generic_default"):
            return False
        if category and entry.get("category", "").upper() != category.upper():
            return False
        if subsets:
            have = {s.lower() for s in entry.get("subsets", [])}
            if any(s.lower() not in have for s in subsets):
                return False
        if max_kb is not None and entry.get("woff2_latin_kb", 0.0) > max_kb:
            return False
        if require_tnum and not entry.get("has_tnum"):
            return False
        if require_inr and not entry.get("has_inr"):
            return False
        if role == "body":
            g = entry["geometry"]
            if entry["category"] in ("DISPLAY", "HANDWRITING", "MONOSPACE"):
                return False
            if g["x_height_ratio"] < 0.45 or g["stroke_contrast"] > 2.4:
                return False
        elif role == "mono":
            if entry["category"] != "MONOSPACE":
                return False
        elif role == "heading":
            if entry["category"] == "MONOSPACE":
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
        subsets: list[str] | None = None,
        max_kb: float | None = None,
        require_tnum: bool = False,
        require_inr: bool = False,
        include_common: bool = False,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        scored = []
        for entry in self.fonts:
            if not self._eligible(
                entry, role, category, subsets, max_kb, require_tnum, require_inr, include_common
            ):
                continue
            d = pad_distance(self._vec(entry), target)
            scored.append({"score": similarity_score(d), "distance": round(d, 3), "font": entry})
        scored.sort(key=lambda x: x["distance"])
        return scored[:limit]

    def pair_body(
        self,
        heading: dict[str, Any],
        subsets: list[str] | None = None,
        max_kb: float | None = None,
        require_tnum: bool = False,
        require_inr: bool = False,
        include_common: bool = False,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Pair a calm, high-legibility body font to a chosen heading font.

        Harmony in proportion (x-height within ±0.07), contrast in role
        (distinct family, calmer stroke contrast / category when heading is
        display/serif/handwriting).
        """
        h_xh = heading["geometry"]["x_height_ratio"]
        h_cat = heading["category"]
        h_vec = self._vec(heading)
        candidates = []
        for entry in self.fonts:
            if entry["family"] == heading["family"]:
                continue
            if not self._eligible(
                entry, "body", None, subsets, max_kb, require_tnum, require_inr, include_common
            ):
                continue
            b_xh = entry["geometry"]["x_height_ratio"]
            xh_gap = abs(h_xh - b_xh)
            # Prefer matching x-height, low arousal, sans-serif readability for UI body copy,
            # and category contrast when heading is a serif/display/handwriting font.
            cat_bonus = -0.18 if (entry["category"] != h_cat and h_cat != "SANS_SERIF") else (
                -0.08 if entry["category"] == "SANS_SERIF" else 0.14
            )
            kb_pen = max(0.0, entry.get("woff2_latin_kb", 0.0) - 90.0) * 0.003
            arousal_pen = max(0.0, self._vec(entry).arousal - 0.15) * 0.6
            mood_d = pad_distance(self._vec(entry), h_vec) * 0.35
            total_d = xh_gap * 6.0 + arousal_pen + mood_d + cat_bonus + kb_pen
            candidates.append({
                "score": similarity_score(max(0.0, total_d)),
                "xh_gap": round(xh_gap, 3),
                "font": entry,
            })
        candidates.sort(key=lambda x: -x["score"])
        return candidates[:limit]

    def pick_pairs(
        self,
        target: MoodVector,
        category: str | None = None,
        subsets: list[str] | None = None,
        max_kb: float | None = None,
        require_tnum: bool = False,
        require_inr: bool = False,
        include_common: bool = False,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        headings = self.rank(
            target,
            role="heading",
            category=category,
            subsets=subsets,
            max_kb=max_kb,
            require_inr=require_inr,
            include_common=include_common,
            limit=limit,
        )
        monos = self.rank(
            target,
            role="mono",
            subsets=subsets,
            max_kb=max_kb,
            require_tnum=True,
            require_inr=require_inr,
            include_common=True,
            limit=1,
        )
        mono_pick = monos[0]["font"] if monos else None
        out = []
        for h in headings:
            bodies = self.pair_body(
                h["font"],
                subsets=subsets,
                max_kb=max_kb,
                require_tnum=require_tnum,
                require_inr=require_inr,
                include_common=include_common,
                limit=1,
            )
            body_pick = bodies[0]["font"] if bodies else None
            total_kb = round(
                h["font"].get("woff2_latin_kb", 0.0)
                + (body_pick.get("woff2_latin_kb", 0.0) if body_pick else 0.0),
                1,
            )
            out.append({
                "heading": h["font"],
                "heading_score": h["score"],
                "body": body_pick,
                "body_xh_gap": bodies[0]["xh_gap"] if bodies else None,
                "mono": mono_pick,
                "est_pair_woff2_kb": total_kb,
            })
        return out
