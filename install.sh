#!/usr/bin/env bash
# Installs the quran-voice listener for quran-eg's voice pointer (Linux):
#
#   curl -fsSL https://raw.githubusercontent.com/qatoqat/quran-voice/master/install.sh | bash
#
# It puts the listener (qv), the G-B model and the reference text in ~/.local/share/quran-voice,
# where quran-eg looks for them. The prebuilt qv (x86_64, glibc 2.39+) comes from the latest
# release; where it does not run, or with QV_BUILD=1, qv is built from source (needs Rust and the
# ALSA headers: libasound2-dev, alsa-lib-devel or alsa-lib). The reference text is built on this
# machine from the public quran.com API; it is not redistributed. A model already installed in
# model/ is kept: G-B goes in models/g-b, and quran-eg's settings can switch to it.
set -euo pipefail

REPO=${QV_REPO:-qatoqat/quran-voice}
DEST=${DEST:-${XDG_DATA_HOME:-$HOME/.local/share}/quran-voice}
MODEL=g-b
URL=https://github.com/$REPO/releases/latest/download

say() { printf '\033[1m%s\033[0m\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || die "$1 is needed ($2)"; }
fetch() { curl -fL --retry 3 --progress-bar -o "$TMP/$1" "$URL/$1" || die "could not download $1 from $URL"; }
check() { (cd "$TMP" && grep " $1\$" SHA256SUMS | sha256sum -c --quiet -) || die "$1 does not match its checksum"; }

need curl "install curl"
need sha256sum "install coreutils"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$DEST/models"
fetch SHA256SUMS

# The listener: prebuilt, or built from source.
if [ -z "${QV_BUILD:-}" ] && [ "$(uname -sm)" = "Linux x86_64" ]; then
  say "Downloading the listener"
  fetch qv-linux-x86_64.tar.gz
  check qv-linux-x86_64.tar.gz
  tar -xzf "$TMP/qv-linux-x86_64.tar.gz" -C "$TMP"
  if ! err=$("$TMP/qv" --help 2>&1 >/dev/null); then
    say "The prebuilt listener does not run here: $(printf '%s' "$err" | head -n 1)"
    rm -f "$TMP/qv"
  fi
fi
if [ ! -x "$TMP/qv" ]; then
  need cargo "install Rust: https://rustup.rs"
  need git "install git"
  SRC=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" 2>/dev/null && pwd || true)
  if [ ! -f "$SRC/crates/qv/Cargo.toml" ]; then
    SRC=${XDG_CACHE_HOME:-$HOME/.cache}/quran-voice-src
    if [ -d "$SRC/.git" ]; then git -C "$SRC" pull -q --ff-only; else git clone -q --depth 1 "https://github.com/$REPO" "$SRC"; fi
  fi
  say "Building the listener from source (a few minutes)"
  (cd "$SRC" && cargo build --release -p qv) || die "the build failed; the ALSA headers may be missing (libasound2-dev, alsa-lib-devel or alsa-lib)"
  cp "$SRC/target/release/qv" "$TMP/qv"
fi
install -m 755 "$TMP/qv" "$DEST/qv.new"
mv "$DEST/qv.new" "$DEST/qv"

# The model.
say "Downloading the model ($MODEL)"
fetch "model-$MODEL.tar.gz"
check "model-$MODEL.tar.gz"
rm -rf "${DEST:?}/models/$MODEL"
tar -xzf "$TMP/model-$MODEL.tar.gz" -C "$DEST/models"
if [ ! -f "$DEST/model/model.bpk" ]; then
  mkdir -p "$DEST/model"
  cp "$DEST/models/$MODEL/"* "$DEST/model/"
fi

# The reference text, built here once.
if [ ! -s "$DEST/ref.json" ]; then
  say "Building the reference text from api.quran.com (once, a minute or two)"
  (cd "$DEST" && ./qv ref --from-api --out ref.json.new) || die "could not build the reference text; is api.quran.com reachable?"
  mv "$DEST/ref.json.new" "$DEST/ref.json"
fi

say "Installed in $DEST"
echo "Open quran-eg (desktop) and press Listen; Settings lists the models."
