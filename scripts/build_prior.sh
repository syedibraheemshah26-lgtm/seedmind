#!/bin/sh
# Build the shared birth prior for new seeds.
# Reads the shipped corpus (every data/corpus and data/code file packed into one
# seedbook) and lets the predictive core grow while it learns, then saves the
# result to runtime/priors/birth.prior. New seeds start from that file when it
# exists. Runtime is gitignored; this script is the reproducible recipe.
#
#   sh scripts/build_prior.sh [epochs]
set -e
cd "$(dirname "$0")/.."
EPOCHS="${1:-8}"
mkdir -p runtime/corpus runtime/priors
BOOK=runtime/corpus/seedbook.txt
: > "$BOOK"
for f in data/corpus/*.txt data/code/*; do
  [ -f "$f" ] || continue
  cat "$f" >> "$BOOK"
  printf '\n' >> "$BOOK"
done
OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" \
SM_PX_PRIOR_OUT=runtime/priors/birth.prior \
  bin/seedmind-core --predictbench "$BOOK" --predict-epochs "$EPOCHS" --cortex-max 1000000000
