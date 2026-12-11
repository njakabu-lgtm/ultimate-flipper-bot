#!/usr/bin/env bash
# One-time signing key for the Ultimate Flipper Android client.
# Keep ~/.flipper-android/ safe: updates must be signed with the same key.
set -euo pipefail

DIR="${FLIPPER_KEY_DIR:-$HOME/.flipper-android}"
KS="$DIR/release.keystore"
PROPS="$DIR/keystore.properties"
ALIAS="flipper"

mkdir -p "$DIR"
chmod 700 "$DIR"

if [ -f "$KS" ]; then
  echo "keystore already exists: $KS"
  exit 0
fi

PASS="$(head -c 32 /dev/urandom | base64 | tr -dc 'A-Za-z0-9' | head -c 28)"

keytool -genkeypair \
  -v \
  -keystore "$KS" \
  -alias "$ALIAS" \
  -keyalg RSA \
  -keysize 2048 \
  -validity 10950 \
  -storepass "$PASS" \
  -keypass "$PASS" \
  -dname "CN=Ultimate Flipper, OU=Kanha, O=Ultimate Flipper, L=Nairobi, C=KE"

cat > "$PROPS" <<EOF
store=$KS
storepass=$PASS
keypass=$PASS
alias=$ALIAS
EOF

chmod 600 "$KS" "$PROPS"
echo "keystore created: $KS"
echo "properties:       $PROPS"
