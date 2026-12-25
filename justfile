# Typography Picker — common tasks

default:
    @just --list

# Install runtime env (zero deps; stdlib only)
install:
    uv sync

# Install build deps (fonttools + brotli)
install-build:
    uv sync --extra build

# Full setup: install build deps, rebuild fonts.json, run tests
setup: install-build build test

# Rebuild static fonts.json from google/fonts + O'Donovan (2014)
build:
    uv run python src/build_fonts.py

# Run unit tests
test:
    uv run python -m unittest src/test_typography.py -v

# Query fonts (pass flags directly, e.g. `just pick --mood "warm,inviting,soft" --pair --require-inr`)
pick *args:
    uv run python src/pick_font.py {{args}}

# List all 27 canonical PAD + SHARP moods
moods:
    uv run python src/pick_font.py --list-moods
