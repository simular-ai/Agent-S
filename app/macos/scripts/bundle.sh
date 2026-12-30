#!/bin/sh
# Builds Agent S Dev.app in ./build with the virtualization entitlement and bundled DeepSeek
# Harness runtime. release.sh selects the separate production bundle.
# Signed with the local "Agent S Development" certificate when it exists (scripts/make-signing-cert.sh),
# so the Keychain's "Always Allow" lasts across builds; otherwise ad hoc (macOS asks again after
# every build). For distribution, sign with a Developer ID and notarize instead (see README).
set -e
cd "$(dirname "$0")/.."
CONFIG=${1:-release}
if [ "$#" -gt 0 ]; then shift; fi

APP_INFO=Resources/Info.plist
APP_ICON=Resources/AppIcon.icns
APP_VARIANT=${AGENT_S_VARIANT:-dev}
case "$APP_VARIANT" in
  dev)
    APP="build/Agent S Dev.app"
    APP_ICON=Resources/DevAppIcon.icns
    APP_INFO=build/Info-Dev.plist
    mkdir -p build
    python3 -I - Resources/Info.plist "$APP_INFO" <<'PYTHON'
import plistlib
import sys
from pathlib import Path

source, destination = map(Path, sys.argv[1:])
info = plistlib.loads(source.read_bytes())
bundle_id = info["CFBundleIdentifier"]
info.update(CFBundleIdentifier=bundle_id + ".dev", CFBundleName="Agent S Dev",
            CFBundleDisplayName="Agent S Dev")
for exported_type in info.get("UTExportedTypeDeclarations", []):
    identifier = exported_type["UTTypeIdentifier"]
    if identifier.startswith(bundle_id + "."):
        exported_type["UTTypeIdentifier"] = info["CFBundleIdentifier"] + identifier[len(bundle_id):]
destination.write_bytes(plistlib.dumps(info, sort_keys=False))
PYTHON
    ;;
  release)
    APP="build/Agent S.app"
    ;;
  *)
    echo "AGENT_S_VARIANT must be dev or release." >&2
    exit 1
    ;;
esac

if [ "$APP_VARIANT" = release ] && [ -n "${SPARKLE_PUBLIC_ED_KEY:-}" ]; then
  mkdir -p build
  APP_INFO=build/Info-Sparkle.plist
  python3 -I - Resources/Info.plist "$APP_INFO" "$SPARKLE_PUBLIC_ED_KEY" \
    "${SPARKLE_FEED_URL:-https://agent-s.ai/appcast.xml}" <<'PYTHON'
import base64
import plistlib
import sys
from urllib.parse import urlsplit

source, destination, public_key, feed_url = sys.argv[1:]
try:
    key_bytes = base64.b64decode(public_key, validate=True)
except ValueError:
    key_bytes = b""
if len(key_bytes) != 32 or base64.b64encode(key_bytes).decode("ascii") != public_key:
    sys.exit("SPARKLE_PUBLIC_ED_KEY must be a base64-encoded 32-byte Ed25519 public key.")

try:
    feed = urlsplit(feed_url)
    valid_feed = (
        feed.scheme == "https" and feed.hostname and feed.port != 0
        and feed.username is None and feed.password is None and not feed.fragment
        and not any(character.isspace() or ord(character) < 32 for character in feed_url)
        and "\\" not in feed_url
    )
except ValueError:
    valid_feed = False
if not valid_feed:
    sys.exit("SPARKLE_FEED_URL must be an HTTPS URL without credentials or a fragment.")

with open(source, "rb") as file:
    info = plistlib.load(file)
info.update(
    SUFeedURL=feed_url,
    SUPublicEDKey=public_key,
    SUEnableAutomaticChecks=True,
    SUAutomaticallyUpdate=False,
    SUAllowsAutomaticUpdates=False,
    SUVerifyUpdateBeforeExtraction=True,
    SURequireSignedFeed=True,
)
with open(destination, "wb") as file:
    plistlib.dump(info, file, sort_keys=False)
PYTHON
fi

# Keep the linked SDK version so macOS uses the native appearance of the selected SDK.
# SwiftPM's Swift Build engine can otherwise record the minimum OS as the SDK.
SDK_VERSION=$(xcrun --sdk macosx --show-sdk-version)
MINIMUM_OS=$(plutil -extract LSMinimumSystemVersion raw -o - Resources/Info.plist)
set -- "$@" -Xlinker -platform_version -Xlinker macos -Xlinker "$MINIMUM_OS" -Xlinker "$SDK_VERSION"
swift build -c "$CONFIG" "$@"
BIN_DIR=$(swift build -c "$CONFIG" "$@" --show-bin-path)
SPARKLE_FRAMEWORK="$APP/Contents/Frameworks/Sparkle.framework"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources" "$APP/Contents/Frameworks"
cp "$BIN_DIR/AgentS" "$APP/Contents/MacOS/AgentS"
ditto "$BIN_DIR/AgentS_AgentS.bundle" "$APP/Contents/Resources/AgentS_AgentS.bundle"
cp "$APP_INFO" "$APP/Contents/Info.plist"
cp "$APP_ICON" "$APP/Contents/Resources/AppIcon.icns"
cp Resources/ThirdPartyNotices.txt Resources/Sparkle-LICENSE "$APP/Contents/Resources/"
# Versioned frameworks use symlinks to expose their executable and resources.
ditto "$BIN_DIR/Sparkle.framework" "$SPARKLE_FRAMEWORK"
cp ../../LICENSE "$APP/Contents/Resources/LICENSE"
./scripts/vendor-deepseek.sh
RUNTIME=build/deepseek-runtime
mkdir -p "$APP/Contents/Helpers" "$APP/Contents/Resources/DeepSeek"
./scripts/build-sandbox-network.sh "$MINIMUM_OS" "$APP"
cp "$RUNTIME/bin/node" "$APP/Contents/Helpers/node"
cp -R "$RUNTIME/node_modules" "$RUNTIME/package.json" "$RUNTIME/NODE-LICENSE" "$APP/Contents/Resources/DeepSeek/"
MAC_RUNTIME="$APP/Contents/Resources/MacRuntime"
cp -R "$RUNTIME/MacRuntime" "$MAC_RUNTIME"
cp MacRuntime/mac-ui.mts "$MAC_RUNTIME/"
IDENTITY=${SIGN_IDENTITY:-}
if [ -z "$IDENTITY" ] && security find-certificate -c "Agent S Development" >/dev/null 2>&1; then
  IDENTITY="Agent S Development"
fi
set --
if [ "${SIGN_TIMESTAMP:-}" = 1 ]; then set -- --timestamp; fi
# Sign Sparkle's helper executables and bundles first, then the framework that seals them.
SPARKLE_CONTENTS="$SPARKLE_FRAMEWORK/Versions/Current"
codesign --force --sign "${IDENTITY:--}" --options runtime "$@" "$SPARKLE_CONTENTS/XPCServices/Installer.xpc"
codesign --force --sign "${IDENTITY:--}" --options runtime "$@" --preserve-metadata=entitlements \
  "$SPARKLE_CONTENTS/XPCServices/Downloader.xpc"
codesign --force --sign "${IDENTITY:--}" --options runtime "$@" "$SPARKLE_CONTENTS/Autoupdate"
codesign --force --sign "${IDENTITY:--}" --options runtime "$@" "$SPARKLE_CONTENTS/Updater.app"
codesign --force --sign "${IDENTITY:--}" --options runtime "$@" "$SPARKLE_FRAMEWORK"

# The native modules Node loads must share the app's Team ID.
codesign --force --sign "${IDENTITY:--}" --options runtime "$@" \
  "$MAC_RUNTIME/node_modules/@simular-ai/simulang-js-darwin-arm64/simulang-js.darwin-arm64.node"
while IFS= read -r file; do
  codesign --force --sign "${IDENTITY:--}" --options runtime "$@" "$APP/Contents/Resources/DeepSeek/node_modules/$file"
done < "$RUNTIME/mach-o.txt"
codesign --force --sign "${IDENTITY:--}" --options runtime "$@" "$APP/Contents/Helpers/AgentSSandboxNetwork"
NODE_ENTITLEMENTS=Resources/Node.entitlements
APP_ENTITLEMENTS=Resources/AgentS.entitlements
codesign --force --sign "${IDENTITY:--}" --options runtime "$@" --entitlements "$NODE_ENTITLEMENTS" "$APP/Contents/Helpers/node"
if codesign --display --verbose=2 "$APP/Contents/Helpers/node" 2>&1 | grep -q '^TeamIdentifier=not set'; then
  # Local signatures lack a Team ID. Allow Agent S to load Sparkle and Node to load its modules.
  NODE_ENTITLEMENTS=build/node-local.entitlements
  APP_ENTITLEMENTS=build/agent-s-local.entitlements
  LOCAL_LIBRARIES_KEY='com\.apple\.security\.cs\.disable-library-validation'
  plutil -insert "$LOCAL_LIBRARIES_KEY" -bool YES -o "$NODE_ENTITLEMENTS" Resources/Node.entitlements
  plutil -insert "$LOCAL_LIBRARIES_KEY" -bool YES -o "$APP_ENTITLEMENTS" Resources/AgentS.entitlements
  codesign --force --sign "${IDENTITY:--}" --options runtime "$@" --entitlements "$NODE_ENTITLEMENTS" "$APP/Contents/Helpers/node"
fi
codesign --force --sign "${IDENTITY:--}" --options runtime "$@" \
  --entitlements "$APP_ENTITLEMENTS" "$APP"
codesign --verify --deep --strict --verbose=1 "$APP"
"$APP/Contents/Helpers/node" "$MAC_RUNTIME/mac-ui.mts" check-runtime
"$APP/Contents/Helpers/node" scripts/test-mac-runtime.mjs "$MAC_RUNTIME"
echo "Built $APP"
