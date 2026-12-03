#!/usr/bin/env bash
# Check a fixed-budget incumbent or the terminal candidate, in a separate directory.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
candidate=$(realpath "$1")
dest=$(realpath -m "$2")
shift 2
mkdir -p "$dest"
stage=$(mktemp -d "$dest/.checking-XXXXXX")
trap 'rm -rf "$stage"' EXIT
python3 "$src/rationalize.py" "$candidate" "$stage/certificate.json" --provenance "$stage/provenance.json"
python3 -I "$src/../verification/independent_verify.py" "$stage/certificate.json" "$@" > "$stage/verification.log"
test "$(tail -1 "$stage/verification.log")" = PASS
mv "$stage/certificate.json" "$dest/certificate.json"
mv "$stage/provenance.json" "$dest/provenance.json"
mv "$stage/verification.log" "$dest/verification.log"
