#!/bin/sh
# From the project root. Temporary build only, no graph-library dependency.
set -eu
dir=$(mktemp -d)
trap 'rm -f "$dir/checker"; rmdir "$dir"' EXIT
"${CXX:-g++}" -std=c++17 -O3 -march=native -fopenmp scripts/quadratic_search.cpp -o "$dir/checker"
"$dir/checker" --crosscheck
python -m local_self_modeling.quadratic_four --checker "$dir/checker"
