#!/usr/bin/env bash
# Remove the environment and files created by install.sh, strictly by its manifest.
set -euo pipefail

DIR="${1:-$(pwd)}"
DIR="$(cd "$DIR" && pwd)"
MANIFEST="$DIR/.sinai-install.json"

if [ ! -f "$MANIFEST" ]; then
  echo "No install manifest found at $MANIFEST" >&2
  echo "If you installed manually with pip, remove it with:"
  echo "  python3 -m pip uninstall -y sinai numpy"
  exit 0
fi

case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) NATIVE_MANIFEST="$(cygpath -w "$MANIFEST")" ;;
  *) NATIVE_MANIFEST="$MANIFEST" ;;
esac

MODE="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["mode"])' "$NATIVE_MANIFEST")"
if [ "$MODE" = "venv" ]; then
  VENV="$DIR/.venv"
  if [ "$VENV" != "$DIR/.venv" ]; then
    echo "Refusing to remove path outside install directory." >&2
    exit 1
  fi
  if [ -d "$VENV" ]; then
    rm -rf -- "$VENV"
    echo "Removed: .venv"
  fi
fi

REMAINING="$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(" ".join(x for x in d.get("created",[]) if x not in (".venv",".sinai-install.json")))' "$NATIVE_MANIFEST")"
for rel in $REMAINING; do
  target="$(cd "$DIR" && realpath -m -- "$rel")"
  case "$target" in
    "$DIR"/*) ;;
    *) echo "Refusing to remove path outside install directory: $rel" >&2; exit 1 ;;
  esac
  if [ -e "$target" ]; then
    rm -rf -- "$target"
    echo "Removed: $rel"
  fi
done

rm -f -- "$MANIFEST"
echo "Removed: .sinai-install.json"
echo "User data under checkpoints/ and data/ was left untouched."
