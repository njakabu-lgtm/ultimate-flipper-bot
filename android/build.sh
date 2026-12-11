#!/usr/bin/env bash
# Build and sign the Ultimate Flipper Android client entirely from Termux.
#
#   ANDROID_JAR=~/android-sdk/android.jar ./build.sh
#
# Requires: aapt2, d8, apksigner, javac, keytool, zip (Termux packages),
# and an android.jar from an Android platform.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
BUILD="$ROOT/.build"
OUT="${1:-$ROOT/UltimateFlipper.apk}"
ANDROID_JAR="${ANDROID_JAR:-$HOME/android-sdk/android.jar}"
KEYPROPS="${FLIPPER_KEYPROPS:-$HOME/.flipper-android/keystore.properties}"

# keystore defaults (overridden by env or the properties file)
KEYSTORE="${FLIPPER_KEYSTORE:-$HOME/.flipper-android/release.keystore}"
KS_PASS="${FLIPPER_KS_PASS:-}"
KEY_PASS="${FLIPPER_KEY_PASS:-}"
KEY_ALIAS="${FLIPPER_KEY_ALIAS:-flipper}"
if [ -f "$KEYPROPS" ]; then
  # shellcheck disable=SC1090
  . "$KEYPROPS"
  KEYSTORE="${FLIPPER_KEYSTORE:-${store:-$KEYSTORE}}"
  KS_PASS="${FLIPPER_KS_PASS:-${storepass:-$KS_PASS}}"
  KEY_PASS="${FLIPPER_KEY_PASS:-${keypass:-$KEY_PASS}}"
  KEY_ALIAS="${FLIPPER_KEY_ALIAS:-${alias:-$KEY_ALIAS}}"
fi

for tool in aapt2 javac d8 apksigner zip keytool; do
  command -v "$tool" >/dev/null 2>&1 || { echo "missing tool: $tool" >&2; exit 1; }
done
[ -f "$ANDROID_JAR" ] || { echo "missing android.jar: $ANDROID_JAR" >&2; exit 1; }
[ -f "$KEYSTORE" ] || { echo "missing keystore: $KEYSTORE (run ./make-keystore.sh)" >&2; exit 1; }

echo "== clean"
rm -rf "$BUILD"
mkdir -p "$BUILD/gen" "$BUILD/classes" "$BUILD/dex"

echo "== resources"
aapt2 compile --dir "$ROOT/res" -o "$BUILD/res.zip"

echo "== link"
aapt2 link \
  -o "$BUILD/base.apk" \
  -I "$ANDROID_JAR" \
  --manifest "$ROOT/AndroidManifest.xml" \
  --min-sdk-version 24 \
  --target-sdk-version 35 \
  --version-code 22 \
  --version-name "4.0" \
  --java "$BUILD/gen" \
  -R "$BUILD/res.zip" \
  --auto-add-overlay

echo "== defaults"
# Optional local-only prefill.  android/local.properties is gitignored and is
# never part of the public source tree.
DEFAULTS="$ROOT/local.properties"
def_owner=""
def_repo=""
def_pat=""
if [ -f "$DEFAULTS" ]; then
  while IFS='=' read -r key value; do
    case "$key" in
      owner) def_owner="$value" ;;
      repo) def_repo="$value" ;;
      pat) def_pat="$value" ;;
    esac
  done < "$DEFAULTS"
fi
# Locked build: the PAT is baked in at build time so the app connects with
# zero setup.  local.properties is gitignored and the APK is never committed.
escape_java() {
  printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g'
}
mkdir -p "$BUILD/gen/com/kanha/ultimateflipper"
cat > "$BUILD/gen/com/kanha/ultimateflipper/BuildDefaults.java" <<EOF
package com.kanha.ultimateflipper;

final class BuildDefaults {
    static final String OWNER = "$(escape_java "$def_owner")";
    static final String REPO = "$(escape_java "$def_repo")";
    static final String PAT = "$(escape_java "$def_pat")";
}
EOF

echo "== java"
find "$ROOT/src" "$BUILD/gen" -name '*.java' > "$BUILD/sources.txt"
javac \
  -encoding UTF-8 \
  -source 17 -target 17 \
  -classpath "$ANDROID_JAR" \
  -d "$BUILD/classes" \
  @"$BUILD/sources.txt"

echo "== dex"
CLASSES="$(find "$BUILD/classes" -name '*.class' -print)"
# shellcheck disable=SC2086
d8 --lib "$ANDROID_JAR" --min-api 24 --output "$BUILD/dex" $CLASSES

echo "== package"
cp "$BUILD/base.apk" "$BUILD/unsigned.apk"
( cd "$BUILD/dex" && zip -q "$BUILD/unsigned.apk" classes.dex )

INPUT="$BUILD/unsigned.apk"
if command -v zipalign >/dev/null 2>&1; then
  echo "== align"
  zipalign -f 4 "$BUILD/unsigned.apk" "$BUILD/aligned.apk"
  INPUT="$BUILD/aligned.apk"
fi

echo "== sign"
apksigner sign \
  --ks "$KEYSTORE" \
  --ks-key-alias "$KEY_ALIAS" \
  --ks-pass "pass:$KS_PASS" \
  --key-pass "pass:$KEY_PASS" \
  --out "$OUT" \
  "$INPUT"

apksigner verify --print-certs "$OUT"
ls -lh "$OUT"
echo "APK ready: $OUT"
