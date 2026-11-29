#!/bin/bash
# Every number, table and figure of the paper, from the stage outputs in runs/ (CPU, no model is loaded).
# direction needs runs/shift*/ (saved states, on the GPU box); the others need only the per-item outputs.
cd "$(dirname "$0")/../.."
set -e
for a in releases shared_offset adapters profiles calibration mechanism protocol examples merges; do python3 -m pipeline.analysis.$a > /dev/null; done
if ls runs/shift/*.npz > /dev/null 2>&1; then python3 -m pipeline.analysis.direction > /dev/null; fi
PYTHONPATH=. python3 scripts/paper/make_figures.py
PYTHONPATH=. python3 scripts/paper/make_tables.py
PYTHONPATH=. python3 scripts/paper/make_cards.py
echo "analyses, tables and figures regenerated"
