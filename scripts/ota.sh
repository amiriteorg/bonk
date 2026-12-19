#!/usr/bin/env bash
# Build Bonk Scan as an ad-hoc iOS app and publish it for over-the-air (Wi-Fi)
# install at https://bonk.science/install — open that page in Safari on a
# device registered to team XKA8CGC2AB and tap Install. No cable, no TestFlight.
#
#   ./scripts/ota.sh            build + publish
#   ./scripts/ota.sh --no-deploy  build into web/install only
set -euo pipefail
cd "$(dirname "$0")/.."

BASE_URL="${BONK_OTA_URL:-https://bonk.science/install}"
TEAM=XKA8CGC2AB
BUNDLE_ID=science.bonk.scan
OUT=web/install
BUILD_DIR=apps/ios/build/ota
DEPLOY=1
[ "${1:-}" = "--no-deploy" ] && DEPLOY=0

export PATH="$HOME/.cargo/bin:$PATH"
need() { command -v "$1" >/dev/null || { echo "missing: $1" >&2; exit 1; }; }
need xcodebuild; need xcodegen; need sips

./scripts/build-web.sh
(cd apps/ios && xcodegen --quiet)

BUILD_NUMBER=$(git rev-list --count HEAD)
VERSION=$(sed -n 's/.*MARKETING_VERSION: "\(.*\)"/\1/p' apps/ios/project.yml)
COMMIT=$(git rev-parse --short HEAD)$(git diff --quiet || echo "+dirty")
rm -rf "$BUILD_DIR" && mkdir -p "$BUILD_DIR" "$OUT"

echo "== archiving Bonk Scan $VERSION ($BUILD_NUMBER, $COMMIT)"
xcodebuild -quiet -project apps/ios/BonkScan.xcodeproj -scheme BonkScan -configuration Release \
  -destination 'generic/platform=iOS' -archivePath "$BUILD_DIR/BonkScan.xcarchive" \
  -allowProvisioningUpdates CURRENT_PROJECT_VERSION="$BUILD_NUMBER" archive

cat > "$BUILD_DIR/ExportOptions.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>method</key><string>release-testing</string>
  <key>teamID</key><string>$TEAM</string>
  <key>signingStyle</key><string>automatic</string>
  <key>thinning</key><string>&lt;none&gt;</string>
  <key>manifest</key><dict>
    <key>appURL</key><string>$BASE_URL/BonkScan.ipa</string>
    <key>displayImageURL</key><string>$BASE_URL/icon-57.png</string>
    <key>fullSizeImageURL</key><string>$BASE_URL/icon-512.png</string>
  </dict>
</dict></plist>
PLIST

echo "== exporting ad-hoc IPA"
xcodebuild -quiet -exportArchive -archivePath "$BUILD_DIR/BonkScan.xcarchive" \
  -exportOptionsPlist "$BUILD_DIR/ExportOptions.plist" -exportPath "$BUILD_DIR/export" -allowProvisioningUpdates

cp "$BUILD_DIR/export/BonkScan.ipa" "$OUT/BonkScan.ipa"
cp "$BUILD_DIR/export/manifest.plist" "$OUT/manifest.plist"
ICON=apps/ios/BonkScan/Assets.xcassets/AppIcon.appiconset/icon.png
sips -z 57 57 "$ICON" --out "$OUT/icon-57.png" >/dev/null
sips -z 512 512 "$ICON" --out "$OUT/icon-512.png" >/dev/null

# What the install page shows: version, build, size, checksum, and which
# devices the ad-hoc profile covers (count only).
APP=$(find "$BUILD_DIR/BonkScan.xcarchive/Products/Applications" -maxdepth 1 -name '*.app' | head -1)
DEVICES=$(security cms -D -i "$APP/embedded.mobileprovision" 2>/dev/null | plutil -extract ProvisionedDevices raw -o - - 2>/dev/null || echo "?")
cat > "$OUT/build.json" <<JSON
{"version":"$VERSION","build":"$BUILD_NUMBER","commit":"$COMMIT","bundle":"$BUNDLE_ID",
 "built":"$(date -u +%Y-%m-%dT%H:%MZ)","bytes":$(stat -f %z "$OUT/BonkScan.ipa"),
 "sha256":"$(shasum -a 256 "$OUT/BonkScan.ipa" | cut -d' ' -f1)","devices":"$DEVICES"}
JSON
echo "== $(cat "$OUT/build.json")"

if [ "$DEPLOY" = 1 ]; then
  WRANGLER_HIDE_BANNER=true npx -y wrangler@4 deploy
  echo "== open $BASE_URL in Safari on your iPhone and tap Install"
fi
