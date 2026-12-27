#!/bin/sh
# One-line install:  sh install.sh
# Puts the global command "slipstream" on your computer using pipx.
set -eu
cd "$(dirname "$0")"

if ! command -v pipx >/dev/null 2>&1 && ! python3 -m pipx --version >/dev/null 2>&1; then
    echo "Slipstream installs with pipx, which is not on this computer yet."
    echo "  Mac:            brew install pipx"
    echo "  Ubuntu/Debian:  sudo apt install pipx"
    echo "  Anything else:  python3 -m pip install --user pipx"
    echo "Then run this again."
    exit 1
fi
if command -v pipx >/dev/null 2>&1; then PIPX="pipx"; else PIPX="python3 -m pipx"; fi

$PIPX install --force .
$PIPX ensurepath >/dev/null 2>&1 || true

BIN="$($PIPX environment --value PIPX_BIN_DIR 2>/dev/null || echo "$HOME/.local/bin")"
"$BIN/slipstream" --warmup || echo "(Warm-up skipped; the first launch will just be slower.)"

echo
echo "Done. Open a new terminal window and type:  slipstream"
