#!/bin/sh
# Build the paper from one benchmark run:   ./build.sh ../runs/qwen7b
# Copies that run's numbers and figures into generated/ and compiles main.pdf.
set -e
RUN_DIR="${1:?usage: ./build.sh <run directory, e.g. ../runs/qwen7b>}"
cd "$(dirname "$0")"
mkdir -p generated
cp "$RUN_DIR/paper_numbers.tex" generated/
cp "$RUN_DIR"/figures/*.pdf generated/
pdflatex -interaction=nonstopmode -halt-on-error main.tex > generated/build.log
pdflatex -interaction=nonstopmode -halt-on-error main.tex > generated/build.log
echo "built $(pwd)/main.pdf from $RUN_DIR"
