#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)/benchmark"
mkdir -p "$ROOT"
[ -d "$ROOT/powerpc-laptop-mobo/.git" ] || git clone --depth 1 https://gitlab.com/power-progress-community/oshw-powerpc-notebook/powerpc-laptop-mobo.git "$ROOT/powerpc-laptop-mobo"
[ -d "$ROOT/ciaa-Hardware/.git" ] || git clone --depth 1 https://github.com/ciaa/Hardware.git "$ROOT/ciaa-Hardware"
printf '\nKiCad PCB files found:\n'
find "$ROOT" -type f -name '*.kicad_pcb' -print
