#!/usr/bin/env bash
# Builds the CPU vision encoder (bin/strata-vision) for Linux from Strata v0.2.25 (MIT).
# Needs git, cmake, ninja and a C++ compiler. The source is fetched into a temporary folder.
set -euo pipefail
cd "$(dirname "$0")/.."

REV=781d7d55abe30e99eb9394a8601f68536cf99f6c
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

git init -q "$work/src"
git -C "$work/src" fetch -q --depth 1 https://github.com/Niko1221/Strata.git "$REV"
git -C "$work/src" checkout -q FETCH_HEAD
cmake -S "$work/src/terminal/tools/vision" -B "$work/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_PORTABLE=ON -DSTRATA_VISION_CUDA=OFF
cmake --build "$work/build" --target strata-vision -j "${JOBS:-3}"
mkdir -p bin
cp "$work/build/bin/strata-vision" bin/strata-vision
bin/strata-vision --version
