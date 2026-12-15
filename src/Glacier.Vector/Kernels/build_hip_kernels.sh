#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="${SCRIPT_DIR}/glacier_vector_kernels.hip"
OUT="${SCRIPT_DIR}/glacier_vector_kernels.hsaco"

# Code Object V5 ensures compatibility across Windows amdhip64.dll (ROCm 5.7+),
# amdhip64_6.dll / amdhip64_7.dll, and Linux ROCm 6.x / 7.x runtimes.
# Targets Wave32 RDNA (gfx1100, gfx1150, gfx1200, gfx1201) and Wave64 CDNA (gfx90a, gfx942, gfx950).
hipcc --genco -O3 -mcode-object-version=5 \
  --offload-arch=gfx1100 \
  --offload-arch=gfx1150 \
  --offload-arch=gfx1200 \
  --offload-arch=gfx1201 \
  --offload-arch=gfx90a \
  --offload-arch=gfx942 \
  --offload-arch=gfx950 \
  "${SRC}" -o "${OUT}"

ls -lh "${OUT}"
