# Typography Picker

Empirical Google Fonts selector and pairing engine mapping the **same `27` canonical `PAD + SHARP` coordinates** used by `sanzo-wada-colors` and `brandname-generator` onto **`2,049` free OFL / Apache / UFL Google Fonts** — measured directly from `.ttf` outlines via `fonttools` and calibrated against **O'Donovan et al. (2014)**.

- **Runtime:** Python stdlib only (`fonts.json` is static; zero network calls, zero external deps).
- **Build step (one-time):** `uv` + `fonttools` + `brotli` (`--extra build`).

## Data Sources

1. **`google/fonts`** (`METADATA.pb` + `.ttf` binaries, OFL / Apache 2.0) — category, license, subsets, variable axes, and raw glyph outlines.
2. **Measured `fonttools` geometry (per font):**
   - `x_height_ratio` (`sxHeight / unitsPerEm`) — legibility & openness
   - `width_ratio` (mean `a–z` advance width / `unitsPerEm`)
   - `curve_ratio` (Bézier curve vs straight line segments on `aegnosHRMS` — *bouba–kiki* round-vs-angular proxy)
   - `stroke_contrast` (midpoint horizontal vs vertical slice scan on `H` and `O`)
   - `has_tnum` (`GSUB` `tnum` feature **or** uniform `0–9` advance widths)
   - `has_inr` (`cmap` contains `U+20B9` `₹` — prevents fallback tofu on Indian prices)
   - `woff2_latin_kb` (real measured size after `latin` + `₹` subsetting via `pyftsubset`)
   - `category` override: detects true `MONOSPACE` by uniform glyph width (`Inconsolata`, `Red Hat Mono`, `Fragment Mono`, `Martian Mono` are mislabeled `SANS_SERIF` in upstream `METADATA.pb`).
3. **O'Donovan, Lībeks, Agarwala & Hertzmann (2014)** (*ACM SIGGRAPH* — `~donovan/font/attribute.zip`, 200 fonts × 37 crowdsourced attributes; cached in `.cache/`, **not** committed).

## Empirical Calibration (5-Fold CV on `n = 31` Overlapping Fonts)

| Axis | 5-Fold CV `R²` | CV `MAE` | Honest read |
| --- | ---: | ---: | --- |
| `sharpness` | **`+0.330`** | `0.303` | Strongest signal (`curve_ratio` + `stroke_contrast` track *bouba–kiki*) |
| `pleasure` | **`+0.318`** | `0.249` | Solid signal (`x_height` + curve openness) |
| `dominance` | `+0.140` | `0.304` | Modest (weight/width help, style nuances remain) |
| `arousal` | `+0.079` | `0.362` | Weak from static outline geometry alone |

*Overlapping Google Fonts use exact human **O'Donovan (2014)** ratings (`"pad_source": "odonovan_2014"`); non-overlapping fonts use ridge-calibrated predictions (`"pad_source": "ridge_calibrated"`). Treat CLI picks as a ranked shortlist — inspect visually on actual headings and `375px` mobile copy.*

*Real-world finds:* popular fonts like `Instrument Sans`, `Hanken Grotesk`, `Outfit`, `Sora`, `Urbanist`, `Jost`, `Syne`, `Karla`, `JetBrains Mono`, `DM Mono`, and `Open Sans` **lack `U+20B9` (`₹`)** in their primary Google Fonts master tested here — pass `--require-inr` whenever rendering INR prices.

## Research Foundations

- **Henderson, Giese & Cote (2004)**, *Journal of Marketing* — 6 typeface design dimensions predicting pleasing, engaging, reassuring, and prominent impressions.
- **Shaikh, Chaparro & Fox (2006)**, Wichita State SURL — perceived personality across serif, sans, display, and monospace.
- **O'Donovan et al. (2014)**, *ACM SIGGRAPH* — crowdsourced font attributes.
- **Mehrabian & Russell (1994)** / **Ou et al. (2004)** / **Plutchik (1980)** — shared 27-term `PAD + SHARP` coordinate system.

## Usage (Zero Runtime Deps)

```sh
python3 src/pick_font.py --list-moods [--json]
python3 src/pick_font.py --info "Space Grotesk"
python3 src/pick_font.py --mood "cool,restrained,grounded,trust" --pair --require-inr --max-kb 100 --limit 3
python3 src/pick_font.py --mood "warm,inviting,soft" --subset devanagari --role body --limit 5
python3 src/pick_font.py --mood "pad=0.29,-0.22,0.35" --role heading --limit 5 --json
python3 src/pick_font.py --pair-with "Fraunces" --role body --require-tnum --require-inr
uv run python src/pick_font.py --export-woff2 "Plus Jakarta Sans" --out ./dist-fonts
```

Generic defaults (`Roboto`, `Open Sans`, `Lato`, `Poppins`, `Montserrat`) are kept as calibration anchors (`is_generic_default: true`) and hidden unless `--include-common` is passed.

## Rebuild & Test

```sh
uv sync --extra build
uv run python src/build_fonts.py
python3 -m unittest src/test_typography.py -v
```
