#!/usr/bin/env bash
# Build and install Wizza NemoChonk CUDA v2 on Linux (x86_64 RTX/DGX A100/H100/B200 or ARM64 DGX Spark GB10).
# Usage:
#   bash native-nemo/build-cuda-linux.sh                 # All supported RTX+DGX SMs (+PTX)
#   CUDA_ARCHS=native bash native-nemo/build-cuda-linux.sh  # Fast single-GPU native build (e.g. DGX Spark)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ARCHIVE="${WIZZA_LLAMA_ARCHIVE:-$ROOT/cache/dense-source.tar.gz}"
ARCHES="${CUDA_ARCHS:-all}"
CPU_ISA="${WIZZA_CPU_ISA:-auto}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 8)}"

if [[ ! -f "$ARCHIVE" ]]; then
  mkdir -p "$(dirname "$ARCHIVE")"
  echo "[wizza-nc] Downloading pinned llama.cpp source tarball..."
  curl -fSL --retry 2 \
    "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/414ec44fc9d2cb3577891a0d00d0991860e3f0bf" \
    -o "$ARCHIVE"
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/wizza-nemo-build.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

python3 "$SCRIPT_DIR/build_cuda.py" "$WORK/out" \
  --archive "$ARCHIVE" \
  --arches "$ARCHES" \
  --cpu-isa "$CPU_ISA" \
  --jobs "$JOBS"

OUT="$WORK/out/nemo-cuda-v2"
echo "[wizza-nc] Running on-device CUDA cache & DMA verification..."
LD_LIBRARY_PATH="$OUT${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$OUT/wizza-nc-check"

echo "[wizza-nc] Installing verified runtime into $ROOT/bin/nemo-cuda-v2..."
mkdir -p "$ROOT/bin"
rm -rf "$ROOT/bin/nemo-cuda-v2.new"
cp -a "$OUT" "$ROOT/bin/nemo-cuda-v2.new"
rm -rf "$ROOT/bin/nemo-cuda-v2"
mv "$ROOT/bin/nemo-cuda-v2.new" "$ROOT/bin/nemo-cuda-v2"
echo "[wizza-nc] Done: $ROOT/bin/nemo-cuda-v2"
