#!/usr/bin/env bash
# Headless Vivaldi with the unpacked extension and a fake microphone that plays $1 once, opened at $2.
# Fresh profile each run; the PID goes to $E2E_DIR/browser.pid. Usage: browser.sh <wav> <url>
set -euo pipefail
ext="$(cd "$(dirname "$0")/../../extension" && pwd)"
dir="${E2E_DIR:-${TMPDIR:-/tmp}/qv-e2e}"
mkdir -p "$dir"
# A fresh profile per run (a closing browser may still be writing the previous one).
rm -rf "$dir"/profile-* 2>/dev/null || true
profile="$dir/profile-$$"
/opt/vivaldi/vivaldi-bin --headless=new --remote-debugging-port="${PORT:-9351}" --user-data-dir="$profile" \
  --disable-extensions-except="$ext" --load-extension="$ext" \
  --use-fake-device-for-media-stream --use-fake-ui-for-media-stream --use-file-for-fake-audio-capture="$1%noloop" \
  --autoplay-policy=no-user-gesture-required --no-first-run --window-size=1280,900 "$2" > "$dir/browser.log" 2>&1 &
echo $! > "$dir/browser.pid"
