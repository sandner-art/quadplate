#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Build + validate the extension zip from this repository.
# usage: tools/build.sh [path/to/blender]      -> dist/quadplate-<version>.zip
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BL="${1:-${BLENDER:-blender}}"
V_NAMING="$(python3 -c "import runpy,sys; print(runpy.run_path(sys.argv[1])['VERSION'])" "$ROOT/naming.py")"
V_MANIFEST="$(python3 -c "import re,sys; print(re.search(r'^version\s*=\s*\"([^\"]+)\"', open(sys.argv[1]).read(), re.M).group(1))" "$ROOT/blender_manifest.toml")"
if [ "$V_NAMING" != "$V_MANIFEST" ]; then
  echo "version mismatch: naming.py $V_NAMING vs blender_manifest.toml $V_MANIFEST" >&2; exit 1
fi
mkdir -p "$ROOT/dist"
"$BL" --command extension build --source-dir "$ROOT" --output-dir "$ROOT/dist"
"$BL" --command extension validate "$ROOT/dist/quadplate-$V_MANIFEST.zip"
