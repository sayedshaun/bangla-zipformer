#!/usr/bin/env bash
# Fetch the icefall library at the commit this model was trained with.
set -euo pipefail
cd "$(dirname "$0")"
commit=3f848bb6d0acc970c9b294a30ca0a04a7c9c78d1
mkdir -p third_party/icefall
cd third_party/icefall
[[ -d .git ]] || git init -q
git fetch -q --depth 1 https://github.com/k2-fsa/icefall "$commit"
git checkout -q "$commit"
echo "icefall ready at $(git rev-parse --short HEAD)"
