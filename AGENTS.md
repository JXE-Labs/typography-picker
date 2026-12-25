# AGENTS.md — `typography-picker`

Concise operating guide for humans and coding agents using or modifying `JXE-Labs/typography-picker`.

## 1. Purpose & Architecture

Empirical Google Fonts selector and pairing engine mapping the **same `27` canonical `PAD + SHARP` coordinates** used by `sanzo-wada-colors` and `brandname-generator` onto **`2,048` free OFL / Apache / UFL Google Fonts** (sparse-cloned across `ofl/`, `apache/`, `ufl/`).

- **Zero runtime deps:** `src/pick_font.py` and `src/type_emotion.py` use Python stdlib only and read static `fonts.json` (no network calls).
- **One-time build deps (`--extra build`):** `fonttools` + `brotli` inside `src/build_fonts.py` (cached downloads live in gitignored `.cache/`).
- **Strict Unix philosophy:** zero Shopify/theme coupling, zero hardcoded brand presets, zero private repo paths.

### Files
- `data/mood_vocab.json` — canonical 27-term `PAD + SHARP` vocabulary (Plutchik 1980 + Ou et al. 2004 / Sanzo Wada). Do **not** add invented aliases (`clinical`, `editorial`, `bold`).
- `data/seed_families.txt` — optional 155-family smoke subset (`--seed-only`).
- `fonts.json` — minified static catalog (`1.55 MB`, `meta` + `2,048` `fonts[]`: measured geometry including `stem_weight_ratio`, `cap_to_x_ratio`, `ascender_descender_ratio`, `serif_flare`, `aperture_ratio`, `is_variable`, `available_weights`, `weight_files`, `has_tnum`, `has_inr`, `woff2_latin_kb`, `subsets`, `axes`, `pad`, `pad_source`).
- `src/type_emotion.py` — pure library: `MoodVector`, `load_mood_vocab`, `resolve_mood`, `pad_delta`, `supports_weight`, `contrast_basis`, `fit_ridge`, `TypeEmotionModel` (`rank`, `pair_body`, `pick_single_family`, `pick_pairs`).
- `src/build_fonts.py` — scans `.cache/gf-meta/{ofl,apache,ufl}/*/METADATA.pb`, fetches 1 regular TTF/family in parallel (`--workers 12`), measures outlines + real `latin + ₹` `.woff2` KB, matches **O'Donovan et al. (2014)** (`n=142/166`), runs 5-fold CV gate (base 9 vs expanded 14 features per axis), writes minified `fonts.json`.
- `src/pick_font.py` — thin CLI over `TypeEmotionModel` and `fonts.json`.
- `src/test_typography.py` — `unittest` suite.

## 2. Commands (`uv` + `just`)

```sh
just install          # uv sync (zero runtime deps)
just setup            # uv sync --extra build && build && test
just build            # uv run python src/build_fonts.py
just test             # uv run python -m unittest src/test_typography.py -v
just moods            # list 27 canonical PAD + SHARP terms
just pick --mood "cool,restrained,grounded,trust" --pair --require-inr --limit 3
```

Run from outside this folder via `--directory`:

```sh
uv run --directory <path/to/typography-picker> python src/pick_font.py --mood "warm,inviting,soft" --pair --require-inr --limit 3
```

## 3. CLI Reference (`src/pick_font.py`)

| Flag | Default | Purpose |
| --- | --- | --- |
| `--list-moods` | off | Print all 27 canonical `PAD + SHARP` terms and exit `0` (supports `--json`). |
| `--info` | none | Inspect one font's full measured record (supports `--json`). |
| `--export-woff2` | none | Subset font to `latin + ₹` `.woff2` + emit `@font-face` CSS (`--out <dir>`; supports `--weight`; requires `--extra build`). |
| `--weight` | none | Specific static weight for `--export-woff2` (e.g. `--weight 500` exports `IBMPlexMono-Medium.ttf`). |
| `--mood` | `neutral` | Comma/`+`-separated canonical terms (repeat to weight) **or** raw `pad=P,A,D`. |
| `--role` | none | Filter single-font ranking: `heading` / `body` / `mono`. |
| `--category` | none | Filter `SANS_SERIF` / `SERIF` / `DISPLAY` / `HANDWRITING` / `MONOSPACE`. |
| `--exclude-category` | `[]` | Ban category (repeatable/CSV, e.g. `--exclude-category SANS_SERIF`). |
| `--exclude-family` | `[]` | Ban family name or slug (repeatable/CSV, anti-clone filter). |
| `--subset` | `[]` | Require script subset (repeatable, e.g. `--subset devanagari`). |
| `--script` | `Latn` | Primary script ISO code from `METADATA.pb` (`Latn` default filters out `633` non-Latin script-first faces; auto-unlocked for non-Latin `--subset`, or pass `--script any`). |
| `--max-kb` | none | Max `woff2_latin_kb` per family. |
| `--pair` | off | Return Heading + Body + Mono pairings with `Δxh`, `contrast_basis`, `heading_delta`, and `est_pair_woff2_kb`. |
| `--single-family` | off | Return self-sufficient 1-family systems covering `400` + `700` (prefers `wdth` variable fonts). |
| `--pair-with` | none | Find calm, contrasting, x-height-matched body fonts for an existing heading family. |
| `--require-tnum` | off | Require tabular numerals (`GSUB` `tnum` **or** uniform `0–9` advance widths). |
| `--require-inr` | off | Require `U+20B9` (`₹`) glyph in `cmap`. |
| `--require-weight` | `[]` | Require genuine weight(s) (repeatable/CSV, e.g. `--require-weight 400,600`). |
| `--include-common` | off | Include generic defaults (`Roboto`, `Open Sans`, `Lato`, `Poppins`, `Montserrat`). |
| `--limit` | `5` | Max results. |
| `--json` | off | Machine-readable JSON output. |

**Exit codes:** `0` success · `2` invalid mood/font/args/build-extra/IO error (`error: ...` on `stderr`).

## 4. Library API

```python
import json
from src.type_emotion import TypeEmotionModel, resolve_mood

fonts = json.load(open("fonts.json", encoding="utf-8"))["fonts"]
model = TypeEmotionModel(fonts)
target, _ = resolve_mood("cool,restrained,grounded,trust")
pairs = model.pick_pairs(target, require_inr=True, limit=3)
```

## 5. Empirical Limits & Rules for Agents

- **Calibration honesty (`n = 142/166` O'Donovan 2014 overlaps, 5-fold CV across `2,048` families):**
  - `arousal`: `R²=+0.499`, `MAE=0.282` (`base`)
  - `dominance`: `R²=+0.370`, `MAE=0.330` (`expanded`)
  - `pleasure`: `R²=+0.287`, `MAE=0.318` (`expanded`)
  - `sharpness`: `R²=+0.223`, `MAE=0.354` (`expanded`)
  - Always treat CLI output as a ranked shortlist — render visually (e.g. specimen PNG) before locking.
- **Script-first font tip:** across the full 2,048-font catalog, regional script fonts (`Arya`, `Dhurjati`, `NATS`, `Alyamama`) include tiny Latin glyphs. Pass `--subset latin` (and optionally `--require-tnum`) for clean Latin-first D2C pairings.
- **Currency trap:** several popular fonts (`Instrument Sans`, `Hanken Grotesk`, `Outfit`, `Sora`, `Urbanist`, `Jost`, `Syne`, `Karla`, `JetBrains Mono`, `DM Mono`, `Open Sans`) lack `₹` (`U+20B9`) in the measured master file. Always pass `--require-inr` for INR pricing.
- **Do not trust `METADATA.pb` blindly for `MONOSPACE`:** `build_fonts.py` overrides category using actual uniform `hmtx` advance widths (`Inconsolata`, `Red Hat Mono`, `Fragment Mono`, `Martian Mono`).
- **Keep runtime pure:** never import `fontTools`, `argparse`, or network modules inside `src/type_emotion.py`.
- **Repo hygiene:** never commit `.cache/`, `.venv/`, `__pycache__/`, or raw O'Donovan zip files.
- **Before every commit:** run `just test` (all tests must pass).
