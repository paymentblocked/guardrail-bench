#!/bin/sh
# Build the paper.
#   ./build.sh <reference run dir> [cross_model.tex]
#
# The reference run supplies the single-model tables and figures (its paper_numbers.tex and figures/).
# cross_model.tex holds the tables that compare every model; make it with
#   python -m guardrail_bench.evaluation.paper_tables --run "Tag=Display name=run dir" ... --out paper/generated/cross_model.tex
# and it is picked up from generated/ unless a path is given as the second argument.
set -e
RUN_DIR="${1:?usage: ./build.sh <reference run directory, e.g. ../runs/llama70b-universal> [cross_model.tex]}"
cd "$(dirname "$0")"
mkdir -p generated
cp "$RUN_DIR/paper_numbers.tex" generated/
cp "$RUN_DIR"/figures/*.pdf generated/
if [ -n "$2" ]; then cp "$2" generated/cross_model.tex; fi
if [ ! -f generated/cross_model.tex ]; then
  echo "generated/cross_model.tex is missing: run guardrail_bench.evaluation.paper_tables first (see the top of this file)"; exit 1
fi
pdflatex -interaction=nonstopmode -halt-on-error main.tex > generated/build.log
pdflatex -interaction=nonstopmode -halt-on-error main.tex > generated/build.log
echo "built $(pwd)/main.pdf from $RUN_DIR"
