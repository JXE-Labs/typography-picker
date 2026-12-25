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

from type_emotion import TypeEmotionModel, load_mood_vocab, resolve_mood  # noqa: E402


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
        self.assertGreaterEqual(len(self.fonts), 80)
        for f in self.fonts:
            self.assertIn(f["license"], ("OFL", "APACHE2", "UFL", "APACHE"))
            self.assertGreater(f["woff2_latin_kb"], 0.0)
            g = f["geometry"]
            self.assertTrue(0.25 <= g["x_height_ratio"] <= 0.85)
            self.assertTrue(0.0 <= g["curve_ratio"] <= 1.0)
            self.assertTrue(1.0 <= g["stroke_contrast"] <= 8.0)
            for v in f["pad"].values():
                self.assertTrue(math.isfinite(v) and -1.0 <= v <= 1.0)

    def test_geometry_ground_truth(self) -> None:
        # High-contrast serif must exceed geometric sans in stroke_contrast.
        if "Playfair Display" in self.by_name and "Inter" in self.by_name:
            self.assertGreater(
                self.by_name["Playfair Display"]["geometry"]["stroke_contrast"],
                self.by_name["Inter"]["geometry"]["stroke_contrast"],
            )
            self.assertGreater(
                self.by_name["Inter"]["geometry"]["x_height_ratio"],
                self.by_name["Playfair Display"]["geometry"]["x_height_ratio"],
            )
        # Rounded sans should have higher curve_ratio than angular display/grotesk.
        if "Nunito" in self.by_name and "Space Grotesk" in self.by_name:
            self.assertGreater(
                self.by_name["Nunito"]["geometry"]["curve_ratio"],
                self.by_name["Space Grotesk"]["geometry"]["curve_ratio"],
            )

    def test_pairing_and_filters(self) -> None:
        target, _ = resolve_mood("cool,restrained,grounded,trust", self.vocab)
        pairs = self.model.pick_pairs(target, require_inr=True, limit=3)
        self.assertEqual(len(pairs), 3)
        for p in pairs:
            self.assertTrue(p["heading"]["has_inr"])
            self.assertFalse(p["heading"]["is_generic_default"])
            if p["body"]:
                self.assertNotEqual(p["body"]["family"], p["heading"]["family"])
                self.assertTrue(p["body"]["has_inr"])
            if p["mono"]:
                self.assertTrue(p["mono"]["has_tnum"])


if __name__ == "__main__":
    unittest.main()
