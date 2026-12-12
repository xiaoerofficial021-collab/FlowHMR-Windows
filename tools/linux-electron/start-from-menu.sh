#!/usr/bin/env bash
# Launcher used by the KDE application menu (.desktop file).
# Does NOT rely on npm/node being in PATH (the menu has a minimal environment).
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

# WorkBuddy/other Electron hosts inject ELECTRON_RUN_AS_NODE, which makes the
# electron binary run as plain Node. Clear it so the GUI starts correctly.
unset ELECTRON_RUN_AS_NODE
unset NODE_OPTIONS

# Add the Node install that owns npm to PATH, in case anything in the start
# chain needs it. Both the WorkBuddy-managed node and nvm node are covered.
for n in "$HOME/.nvm/versions/node"/*/bin "$HOME/.workbuddy/binaries/node/versions"/*/bin; do
  [ -d "$n" ] && PATH="$n:$PATH"
done
export PATH

# Build first (same as `npm start`), then launch Electron directly by absolute
# path so we don't depend on `npm` being resolvable.
./node_modules/.bin/tsc -p tsconfig.json
exec ./node_modules/electron/dist/electron . --no-sandbox
