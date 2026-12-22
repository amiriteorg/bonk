#!/bin/sh
# Runs the iOS tests in a booted simulator, including one that pairs with a real host.
#   ./test.sh <simulator-udid>
# Uses `simctl spawn` rather than `xcodebuild test`, which hangs on Macs with Developer Mode off.
set -eu
cd "$(dirname "$0")"
sim=${1:?usage: test.sh <booted-simulator-udid>}
derived=${DERIVED:-$PWD/build}
port=${PORT:-8799}
data=$(mktemp -d)
trap 'kill ${host:-} 2>/dev/null || true; rm -rf "$data"' EXIT

xcodegen -q
xcodebuild -quiet -project BonkTeleop.xcodeproj -scheme BonkTeleop -destination "id=$sim" \
  -derivedDataPath "$derived" build-for-testing

(cd ../../python && uv sync -q)
../../python/.venv/bin/bonk-teleop sim --port "$port" --dataset "$data/set" --phone-camera --no-browser >"$data/log" 2>&1 &
host=$!
for _ in $(seq 60); do nc -z localhost "$port" 2>/dev/null && break; sleep 0.5; done
uri=$(../../python/.venv/bin/python -c "from bonk_teleop.link import PhoneLink; print(PhoneLink(port=$port, host_ip='${HOST_IP:-127.0.0.1}').uri)")

SIMCTL_CHILD_BONK_TELEOP_URI=$uri xcrun simctl spawn "$sim" \
  "$(xcode-select -p)/Platforms/iPhoneSimulator.platform/Developer/Library/Xcode/Agents/xctest" \
  "$derived/Build/Products/Debug-iphonesimulator/BonkTeleopTests.xctest"
