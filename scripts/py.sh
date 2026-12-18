#!/usr/bin/env bash
# Project Python on the host (an IDE Flatpak shell cannot import torch), with a RAM cap: scripts/py.sh tests/x.py
# HOST_MEMORY_MAX changes the cap; CUDA_VISIBLE_DEVICES and HOARDWYRM_BUILD are passed on.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
command=(systemd-run --user --scope -q -p "MemoryMax=${HOST_MEMORY_MAX:-8G}" -p MemorySwapMax=0
  env ${CUDA_VISIBLE_DEVICES+"CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"}
  ${HOARDWYRM_BUILD+"HOARDWYRM_BUILD=$HOARDWYRM_BUILD"} .venv/bin/python "$@")
[ -e /.flatpak-info ] || exec "${command[@]}"
exec flatpak-spawn --host --watch-bus --directory="$PWD" "${command[@]}"
