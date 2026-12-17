#!/usr/bin/env bash
# Build 3D Print Assist and install it cleanly as a first-class macOS app in /Applications.
# Leaves /Applications/3D Print Assist.app untouched until the build & Blender bundling succeed.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST_APP="$REPO_ROOT/backend/dist/3D Print Assist.app"
INSTALL_APP="/Applications/3D Print Assist.app"
STAGING_APP="/Applications/.3D Print Assist.app.staging"
LSREGISTER="/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"

SKIP_BUILD=0
FORCE=0
NO_LAUNCH=0
for arg in "$@"; do
  case "$arg" in
    --skip-build) SKIP_BUILD=1 ;;
    --force) FORCE=1 ;;
    --no-launch) NO_LAUNCH=1 ;;
    *) echo "Unknown option: $arg (supported: --skip-build, --force, --no-launch)" >&2; exit 2 ;;
  esac
done

# 1. Refuse to interrupt an active ML job or AI turn unless --force is passed.
if [[ "$FORCE" -eq 0 ]] && curl -sf http://127.0.0.1:8010/api/health >/dev/null 2>&1; then
  python3 - <<'PY'
import json, sys, urllib.request
try:
    with urllib.request.urlopen("http://127.0.0.1:8010/api/character/job", timeout=2) as r:
        job = json.loads(r.read().decode())
    if job.get("job", {}).get("active"):
        print("Refusing to stop app: an active ML character job is running (pass --force to override).", file=sys.stderr)
        sys.exit(1)
    with urllib.request.urlopen("http://127.0.0.1:8010/api/ai/status", timeout=2) as r:
        st = json.loads(r.read().decode())
    if st.get("chat", {}).get("running"):
        print("Refusing to stop app: an AI chat turn is currently running (pass --force to override).", file=sys.stderr)
        sys.exit(1)
except SystemExit:
    raise
except Exception:
    pass
PY
fi

# 2. Build frontend + PyInstaller bundle in backend/dist/ (stopping running app only if it is running from backend/dist/).
if [[ "$SKIP_BUILD" -eq 0 ]]; then
  if pgrep -fl "3DPrintAssist" | grep -q "$REPO_ROOT/backend/dist"; then
    echo "Stopping running 3DPrintAssist from backend/dist/ before PyInstaller rebuild..."
    pkill -x 3DPrintAssist 2>/dev/null || true
    for _ in $(seq 1 12); do pgrep -x 3DPrintAssist >/dev/null || break; sleep 0.5; done
    if pgrep -x 3DPrintAssist >/dev/null; then
      echo "3DPrintAssist is still running; stop it first and retry." >&2
      exit 1
    fi
  fi

  echo "Building frontend..."
  (cd "$REPO_ROOT/frontend" && npm run build)

  echo "Building macOS app bundle with PyInstaller..."
  (cd "$REPO_ROOT/backend" && uv run pyinstaller 3d-print-assist.spec --noconfirm)
fi

if [[ ! -d "$DIST_APP" ]]; then
  echo "Built app not found at: $DIST_APP" >&2
  exit 1
fi

# 3. Stop any running instance cleanly before replacing /Applications/3D Print Assist.app.
if pgrep -x 3DPrintAssist >/dev/null 2>&1; then
  echo "Stopping running 3DPrintAssist..."
  pkill -x 3DPrintAssist 2>/dev/null || true
  for _ in $(seq 1 12); do pgrep -x 3DPrintAssist >/dev/null || break; sleep 0.5; done
  if pgrep -x 3DPrintAssist >/dev/null; then
    echo "3DPrintAssist did not exit cleanly." >&2
    exit 1
  fi
fi

# 4. Copy to staging path in /Applications using ditto (preserves symlinks & nested Blender signature), then swap.
echo "Installing to $INSTALL_APP..."
rm -rf "$STAGING_APP"
ditto "$DIST_APP" "$STAGING_APP"
xattr -dr com.apple.quarantine "$STAGING_APP" 2>/dev/null || true

# Re-seal outer bundle ad-hoc signature without --deep so nested Blender.app keeps its Apple Developer signature.
codesign --force --sign - "$STAGING_APP"
codesign --verify --strict "$STAGING_APP"
if [[ -d "$STAGING_APP/Contents/Resources/blender/Blender.app" ]]; then
  codesign --verify "$STAGING_APP/Contents/Resources/blender/Blender.app"
fi

rm -rf "$INSTALL_APP"
mv "$STAGING_APP" "$INSTALL_APP"
touch "$INSTALL_APP"

# 5. Point LaunchServices exclusively to /Applications/3D Print Assist.app.
if [[ -x "$LSREGISTER" ]]; then
  "$LSREGISTER" -u "$DIST_APP" 2>/dev/null || true
  "$LSREGISTER" -f "$INSTALL_APP"
fi

echo "Installed and verified: $INSTALL_APP"

# 6. Relaunch from /Applications unless --no-launch was passed.
if [[ "$NO_LAUNCH" -eq 0 ]]; then
  open "$INSTALL_APP"
  for _ in $(seq 1 200); do
    if curl -sf http://127.0.0.1:8010/api/health >/dev/null 2>&1; then
      echo "3D Print Assist is running from $INSTALL_APP"
      break
    fi
    sleep 0.5
  done
fi
