#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
out=../build
mkdir -p "$out"
# Electron on Linux needs a PNG; build-icon.ps1 only writes the Windows .ico.
if command -v rsvg-convert >/dev/null; then
  rsvg-convert -w 256 -h 256 ../../web/favicon.svg -o "$out/Wizza.png"
fi
if [[ ! -x node_modules/electron/dist/electron ]]; then
  npm ci --no-audit --no-fund
  node -p "require('electron')"
fi
launcher() {
  cat >"$out/$1" <<EOF
#!/usr/bin/env bash
cd "\$(dirname "\$(readlink -f "\${BASH_SOURCE[0]}")")/../electron" || exit 1
unset ELECTRON_RUN_AS_NODE
exec node_modules/electron/dist/electron . $2"\$@"
EOF
  chmod +x "$out/$1"
}
launcher wizza-desktop ''
launcher wizza-dev-preview '--dev '
echo "Built $(cd "$out" && pwd)/wizza-desktop"
