#!/usr/bin/env bash
set -euo pipefail

# Install Tarski Stage 1 (`tarskid` + `tarski`) onto an Apple Silicon Mac.
# Usage:
#   ./install-mac.sh [--prefix ~/.local/bin] [--data-dir "$HOME/Library/Application Support/Tarski"] [--launchd]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PREFIX="${HOME}/.local/bin"
DATA_DIR="${HOME}/Library/Application Support/Tarski"
INSTALL_LAUNCHD=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prefix) PREFIX="$2"; shift 2 ;;
    --data-dir) DATA_DIR="$2"; shift 2 ;;
    --launchd) INSTALL_LAUNCHD=1; shift ;;
    -h|--help)
      echo "Usage: $0 [--prefix DIR] [--data-dir DIR] [--launchd]"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

BIN_SRC="${SCRIPT_DIR}/bin"
if [[ ! -x "${BIN_SRC}/tarskid" || ! -x "${BIN_SRC}/tarski" ]]; then
  echo "Error: expected executables in ${BIN_SRC}/{tarskid,tarski}" >&2
  exit 1
fi

mkdir -p "${PREFIX}" "${DATA_DIR}"
install -m 0755 "${BIN_SRC}/tarskid" "${PREFIX}/tarskid"
install -m 0755 "${BIN_SRC}/tarski" "${PREFIX}/tarski"

# Strip macOS quarantine xattr if unpacked from AirDrop/browser download and re-sign ad-hoc.
if [[ "$(uname -s)" == "Darwin" ]]; then
  xattr -d com.apple.quarantine "${PREFIX}/tarskid" "${PREFIX}/tarski" 2>/dev/null || true
  codesign --force --sign - "${PREFIX}/tarskid" "${PREFIX}/tarski" 2>/dev/null || true
fi

echo "Installed Tarski binaries to: ${PREFIX}"
echo "Default data directory:       ${DATA_DIR}"

if [[ ":${PATH}:" != *":${PREFIX}:"* ]]; then
  echo ""
  echo "Add to your shell profile (~/.zshrc):"
  echo "  export PATH=\"${PREFIX}:\$PATH\""
fi

echo "  export TARSKI_SOCKET=\"${DATA_DIR}/tarskid.sock\""

if [[ "${INSTALL_LAUNCHD}" -eq 1 ]]; then
  PLIST="${HOME}/Library/LaunchAgents/io.tarski.tarskid.plist"
  mkdir -p "$(dirname "${PLIST}")"
  cat > "${PLIST}" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>io.tarski.tarskid</string>
  <key>ProgramArguments</key>
  <array>
    <string>${PREFIX}/tarskid</string>
    <string>run</string>
    <string>--data-dir</string>
    <string>${DATA_DIR}</string>
  </array>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <true/>
  <key>StandardOutPath</key>
  <string>${DATA_DIR}/tarskid.log</string>
  <key>StandardErrorPath</key>
  <string>${DATA_DIR}/tarskid.log</string>
</dict>
</plist>
EOF
  echo ""
  echo "Wrote LaunchAgent plist: ${PLIST}"
  echo "First initialize or join a cluster:"
  echo "  tarskid init --data-dir \"${DATA_DIR}\" --name \"$(scutil --get LocalHostName 2>/dev/null || hostname -s)\" --listen 0.0.0.0:7420 --role workstation"
  echo "Then load the agent:"
  echo "  launchctl bootstrap gui/\$(id -u) \"${PLIST}\""
fi
