#!/usr/bin/env bash
# Copy Bonk Scan's recorded scans (raw .bonkcap, fused .bonk, .semantic labels,
# full-resolution .photos) off a paired
# iPhone/iPad over USB or Wi-Fi, then measure them. Scans stay on this Mac
# (default ~/bonk-scans); never commit them.
#
#   ./scripts/pull-scans.sh [device-udid-or-name] [dest]
set -euo pipefail
cd "$(dirname "$0")/.."
DEV="${1:-}"
DEST="${2:-$HOME/bonk-scans}"
if [ -z "$DEV" ]; then
  # A physical iPhone/iPad, connected ones first (devicectl's table layout
  # changes between Xcode versions; the JSON does not).
  J=$(mktemp)
  xcrun devicectl list devices --json-output "$J" >/dev/null 2>&1 || true
  DEV=$(python3 -I -c '
import json, sys
try:
    devs = json.load(open(sys.argv[1]))["result"]["devices"]
except Exception:
    devs = []
phys = [d for d in devs
        if d.get("hardwareProperties", {}).get("reality") == "physical"
        and d.get("hardwareProperties", {}).get("platform") in ("iOS", "iPadOS")]
# A connected one first (a paired iPad that is off is listed too).
phys.sort(key=lambda d: d.get("connectionProperties", {}).get("tunnelState") != "connected")
if phys:
    h = phys[0].get("hardwareProperties", {})
    print(h.get("udid") or phys[0].get("identifier", ""))
' "$J")
  rm -f "$J"
fi
[ -n "$DEV" ] || { echo "no paired device found (xcrun devicectl list devices)" >&2; exit 1; }
mkdir -p "$DEST"
LIST=$(mktemp)
xcrun devicectl device info files --device "$DEV" --domain-type appDataContainer \
  --domain-identifier science.bonk.scan --subdirectory Documents/Captures > "$LIST" 2>&1 \
  || { echo "could not list the scans on $DEV:" >&2; cat "$LIST" >&2; rm -f "$LIST"; exit 1; }
FILES=$(grep -oE '[^ ]+\.(bonkcap|bonk|semantic|photos)' "$LIST" | sort -u || true)
rm -f "$LIST"
[ -n "$FILES" ] || { echo "no scans in Bonk Scan's Documents/Captures yet"; exit 0; }
for f in $FILES; do
  [ -f "$DEST/$f" ] && continue
  echo "pulling $f"
  xcrun devicectl device copy from --device "$DEV" --domain-type appDataContainer \
    --domain-identifier science.bonk.scan --source "Documents/Captures/$f" --destination "$DEST/$f" >/dev/null
done
[ -x target/release/bonk ] || cargo build --release -p bonk-cli
shopt -s nullglob
for cap in "$DEST"/*.bonkcap; do
  out="${cap%.bonkcap}.refused.bonk"
  [ -f "$out" ] || ./target/release/bonk fuse "$cap" -o "$out" || true
done
python3 scripts/analyze-scan.py "$DEST"/*.bonk
