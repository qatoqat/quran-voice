#!/usr/bin/env bash
# Installs the native listener for quran-eg's Listen button: the qv binary, a model and the reference
# text in ~/.local/share/quran-voice (quran-eg starts `qv listen` from there and follows it over
# ws://127.0.0.1:8765). RUN=runs/<name> picks the model (default: runs/personal if present, else v5).
# The reference is QF-derived: it stays on this machine.
set -euo pipefail
cd "$(dirname "$0")/.."
RUN=${RUN:-$([ -f runs/personal/model.bpk ] && echo runs/personal || echo runs/v5)}
DEST=${DEST:-${XDG_DATA_HOME:-$HOME/.local/share}/quran-voice}
cargo build --release -p qv -j "${JOBS:-4}" 2>&1 | tail -1
mkdir -p "$DEST/model"
install -s -m 755 target/release/qv "$DEST/qv.new" && mv "$DEST/qv.new" "$DEST/qv"
cp "$RUN/model.bpk" "$RUN/config.json" "$RUN/norm.json" "$DEST/model/"
cp data/ref.json "$DEST/ref.json"
echo "installed $RUN in $DEST"
