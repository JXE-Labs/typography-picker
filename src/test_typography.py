"""Unit tests for typography-picker and generated fonts.json."""

import json
import math
import os
import sys
import unittest

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SRC_DIR)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from type_emotion import TypeEmotionModel, load_mood_vocab, resolve_mood, supports_weight  # noqa: E402


class TestTypographyPicker(unittest.TestCase):
    def setUp(self) -> None:
        with open(os.path.join(ROOT_DIR, "fonts.json"), encoding="utf-8") as f:
            payload = json.load(f)
        self.meta = payload["meta"]
        self.fonts = payload["fonts"]
        self.by_name = {x["family"]: x for x in self.fonts}
        self.vocab = load_mood_vocab()
        self.model = TypeEmotionModel(self.fonts, self.vocab)

    def test_vocab_matches_27_canonical_terms(self) -> None:
        self.assertEqual(len(self.vocab), 27)
        vec, toks = resolve_mood("cool,restrained,grounded,trust", self.vocab)
        self.assertEqual(toks, ["cool", "restrained", "grounded", "trust"])
        self.assertTrue(-1.0 <= vec.pleasure <= 1.0)
        pvec, _ = resolve_mood("pad=0.29,-0.22,0.35", self.vocab)
        self.assertAlmostEqual(pvec.pleasure, 0.29)

    def test_fonts_json_integrity(self) -> None:
        self.assertGreaterEqual(len(self.fonts), 1400)
        for f in self.fonts:
            self.assertIn(f["license"], ("OFL", "APACHE2", "UFL", "APACHE"))
            self.assertGreaterEqual(f["woff2_latin_kb"], 0.0)
            self.assertIn("available_weights", f)
            self.assertIn("weight_files", f)
            self.assertIn("is_variable", f)
            g = f["geometry"]
            self.assertTrue(0.25 <= g["x_height_ratio"] <= 0.85)
            self.assertTrue(0.0 <= g["curve_ratio"] <= 1.0)
            self.assertTrue(1.0 <= g["stroke_contrast"] <= 8.0)
            for v in f["pad"].values():
                self.assertTrue(math.isfinite(v) and -1.0 <= v <= 1.0)
        self.assertIn("Ubuntu", self.by_name)
        self.assertIn("Ubuntu Mono", self.by_name)
        self.assertIn("pleasure", self.meta["cv_report"])

    def test_static_weights_inventory(self) -> None:
        if "IBM Plex Mono" in self.by_name:
            ibm = self.by_name["IBM Plex Mono"]
            self.assertTrue(supports_weight(ibm, 500))
            self.assertIn("500", ibm["weight_files"])
            self.assertFalse(supports_weight(ibm, 900))

    def test_geometry_ground_truth(self) -> None:
        if "Playfair Display" in self.by_name and "Inter" in self.by_name:
            self.assertGreater(
                self.by_name["Playfair Display"]["geometry"]["stroke_contrast"],
                self.by_name["Inter"]["geometry"]["stroke_contrast"],
            )
            self.assertGreater(
                self.by_name["Inter"]["geometry"]["x_height_ratio"],
                self.by_name["Playfair Display"]["geometry"]["x_height_ratio"],
            )
        if "Nunito" in self.by_name and "Space Grotesk" in self.by_name:
            self.assertGreater(
                self.by_name["Nunito"]["geometry"]["curve_ratio"],
                self.by_name["Space Grotesk"]["geometry"]["curve_ratio"],
            )

    def test_pairing_delta_contrast_and_single_family(self) -> None:
        target, _ = resolve_mood("cool,restrained,grounded,trust", self.vocab)
        pairs = self.model.pick_pairs(target, max_kb=100.0, require_inr=True, limit=3)
        self.assertGreaterEqual(len(pairs), 1)
        for p in pairs:
            self.assertTrue(p["heading"]["has_inr"])
            self.assertLessEqual(p["heading"]["woff2_latin_kb"], 100.0)
            self.assertFalse(p["heading"]["is_generic_default"])
            self.assertIn("worst_axis", p["heading_delta"])
            if p["body"]:
                self.assertNotEqual(p["body"]["family"], p["heading"]["family"])
                self.assertTrue(p["body"]["has_inr"])
                self.assertLessEqual(p["body"]["woff2_latin_kb"], 100.0)
                self.assertIn(p["contrast_basis"], ("category", "variable_width", "stroke_contrast", "weight_range", "low_contrast"))
            if p["mono"]:
                self.assertTrue(p["mono"]["has_tnum"])

        singles = self.model.pick_single_family(target, require_inr=True, limit=3)
        self.assertGreaterEqual(len(singles), 1)
        for s in singles:
            self.assertTrue(supports_weight(s["font"], 400))
            self.assertTrue(supports_weight(s["font"], 700))

    def test_exclude_and_weight_filters(self) -> None:
        target, _ = resolve_mood("cool,restrained,grounded,trust", self.vocab)
        res = self.model.rank(
            target,
            role="heading",
            exclude_categories=["SANS_SERIF", "DISPLAY"],
            exclude_families=["Merriweather"],
            require_weights=[400, 700],
            limit=5,
        )
        self.assertGreater(len(res), 0)
        for r in res:
            self.assertNotIn(r["font"]["category"], ("SANS_SERIF", "DISPLAY"))
            self.assertNotEqual(r["font"]["family"], "Merriweather")
            self.assertTrue(supports_weight(r["font"], 400))
            self.assertTrue(supports_weight(r["font"], 700))

    def test_sibling_mono_and_branded_filter(self) -> None:
        target, _ = resolve_mood("cool,restrained,grounded,trust", self.vocab)
        monos = self.model.rank(target, role="mono", subsets=["latin"], require_tnum=True, require_inr=True, limit=10)
        names = [m["font"]["family"] for m in monos]
        self.assertNotIn("Ubuntu Mono", names)
        self.assertNotIn("Reddit Mono", names)
        self.assertNotIn("VT323", names)
        if "B612" in self.by_name and "B612 Mono" in self.by_name:
            picked, basis = self.model.pair_mono(self.by_name["Merriweather"], self.by_name["B612"], target, require_inr=True)
            self.assertEqual(picked["family"], "B612 Mono")
            self.assertEqual(basis, "sibling")
        self.assertIn("pad_ridge", self.by_name["Merriweather"])
        # Default Latn primary_script filter blocks non-Latin script-first faces.
        pairs = self.model.pick_pairs(target, require_inr=True, limit=5)
        for p in pairs:
            self.assertEqual(p["heading"].get("primary_script", "Latn"), "Latn")
            if p["body"]:
                self.assertEqual(p["body"].get("primary_script", "Latn"), "Latn")
            if p["mono"]:
                self.assertEqual(p["mono"].get("primary_script", "Latn"), "Latn")

    def test_category_subset_and_lookup(self) -> None:
        target, _ = resolve_mood("neutral", self.vocab)
        monos = self.model.rank(target, category="MONOSPACE", require_tnum=True, limit=5)
        self.assertGreater(len(monos), 0)
        for m in monos:
            self.assertEqual(m["font"]["category"], "MONOSPACE")
        deva = self.model.rank(target, subsets=["devanagari"], limit=5)
        self.assertGreater(len(deva), 0)
        for d in deva:
            self.assertIn("devanagari", d["font"]["subsets"])
        entry = self.model.get_font("Inter")
        self.assertEqual(entry["family"], "Inter")
        with self.assertRaises(ValueError):
            self.model.get_font("DefinitelyNotARealFont")


if __name__ == "__main__":
    unittest.main()
