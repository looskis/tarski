#!/usr/bin/env bash
set -euo pipefail

# Build a self-contained Apple Silicon macOS Stage 1 test bundle under `tarskid/dist/`.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ARCH="$(uname -m)"
BUNDLE_NAME="tarski-macos-${ARCH}"
DIST_DIR="${WORKSPACE_DIR}/dist"
STAGE_DIR="${DIST_DIR}/${BUNDLE_NAME}"

echo "Building release binaries (tarskid + tarski)..."
cargo build --release --manifest-path "${WORKSPACE_DIR}/Cargo.toml" --bins

rm -rf "${STAGE_DIR}"
mkdir -p "${STAGE_DIR}/bin"

cp "${WORKSPACE_DIR}/target/release/tarskid" "${STAGE_DIR}/bin/tarskid"
cp "${WORKSPACE_DIR}/target/release/tarski" "${STAGE_DIR}/bin/tarski"
strip -x "${STAGE_DIR}/bin/tarskid" "${STAGE_DIR}/bin/tarski" 2>/dev/null || true

if [[ "$(uname -s)" == "Darwin" ]]; then
  codesign --force --sign - "${STAGE_DIR}/bin/tarskid" "${STAGE_DIR}/bin/tarski"
fi

install -m 0755 "${SCRIPT_DIR}/install-mac.sh" "${STAGE_DIR}/install-mac.sh"
install -m 0755 "${SCRIPT_DIR}/smoke-test-mac.sh" "${STAGE_DIR}/smoke-test-mac.sh"

cat > "${STAGE_DIR}/README-MAC.txt" <<'EOF'
Tarski OS Stage 1 — Apple Silicon Mac Test Bundle
=================================================

1. Run turnkey local 2-node verification (zero install required):
     ./smoke-test-mac.sh

2. Install `tarskid` and `tarski` into ~/.local/bin:
     ./install-mac.sh
   (Pass `--launchd` to also generate ~/Library/LaunchAgents/io.tarski.tarskid.plist.)

3. Real Two-Mac (or Mac <-> Tarski M6 Linux) Cluster over USB4 / LAN:

   On Mac 1 (or Tarski Linux Node 1):
     DATA="$HOME/Library/Application Support/Tarski"
     tarskid init --data-dir "$DATA" --name mac-1 --listen <MAC1_IP>:7420 --role workstation
     tarskid run --data-dir "$DATA"

   In another terminal on Mac 1:
     export TARSKI_SOCKET="$HOME/Library/Application Support/Tarski/tarskid.sock"
     tarski status
     tarski cluster token --role voter    # (or --role learner for a laptop)

   On Mac 2:
     DATA="$HOME/Library/Application Support/Tarski"
     tarskid join --data-dir "$DATA" --name mac-2 --listen <MAC2_IP>:7420 --token "<TOKEN>" --role worker
     tarskid run --data-dir "$DATA"

   Test CAS GGUF transfer + APFS CoW Workspace sync:
     tarski cas import /path/to/model.gguf --slug gemma4
     tarski cas pull gemma4               # run on Mac 2 (streams over mTLS TCP :7421)
     tarski tenant create personal
     tarski ws create --tenant personal --name repo --from-dir /path/to/project
     tarski ws sync <ws_id> --to mac-2
EOF

TARBALL="${DIST_DIR}/${BUNDLE_NAME}.tar.gz"
rm -f "${TARBALL}"
tar -C "${DIST_DIR}" -czf "${TARBALL}" "${BUNDLE_NAME}"
(cd "${DIST_DIR}" && shasum -a 256 "${BUNDLE_NAME}.tar.gz" > SHA256SUMS.txt)

echo ""
echo "Packaged Mac bundle successfully:"
ls -lh "${STAGE_DIR}/bin/tarskid" "${STAGE_DIR}/bin/tarski" "${TARBALL}"
cat "${DIST_DIR}/SHA256SUMS.txt"
