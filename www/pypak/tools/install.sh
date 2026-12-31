#!/usr/bin/env bash
# Install SinAI into a local .venv from SysbinPyPak and write an install manifest.
set -euo pipefail

DIR="${1:-$(pwd)}"
INDEX="${SINAI_INDEX_URL:-https://sysbin.top/pypak/simple}"
DIR="$(cd "$DIR" && pwd)"
VENV="$DIR/.venv"
MANIFEST="$DIR/.sinai-install.json"

if [ -f "$MANIFEST" ]; then
  echo "Existing SysbinPyPak install found: $MANIFEST" >&2
  echo "Run uninstall.sh first to remove it cleanly." >&2
  exit 1
fi
if [ -e "$VENV" ]; then
  echo ".venv already exists without an install manifest; refusing to overwrite." >&2
  exit 1
fi
if ! command -v python3 >/dev/null 2>&1; then
  echo "python3 not found on PATH." >&2
  exit 1
fi

case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*)
    NATIVE_DIR="$(cygpath -w "$DIR")"
    VENV_PY="$VENV/Scripts/python.exe"
    ;;
  *)
    NATIVE_DIR="$DIR"
    VENV_PY="$VENV/bin/python"
    ;;
esac

echo "Creating virtual environment: $VENV"
if ! python3 -m venv "$NATIVE_DIR/.venv"; then
  rm -rf -- "$VENV"
  exit 1
fi

echo "Installing sinai from $INDEX"
if ! "$VENV_PY" -m pip install -i "$INDEX" sinai; then
  rm -rf -- "$VENV"
  exit 1
fi

cat > "$MANIFEST" <<EOF
{
  "pkg": "sinai",
  "mode": "venv",
  "venv": ".venv",
  "index_url": "$INDEX",
  "created": [".venv", ".sinai-install.json"]
}
EOF

echo ""
echo "Installed. Use:"
if [ -x "$VENV/Scripts/sinai.exe" ]; then
  echo "  $VENV/Scripts/sinai.exe ask \"你好\""
else
  echo "  $VENV/bin/sinai ask \"你好\""
fi
echo "To remove everything created by this script, run uninstall.sh in this directory."
