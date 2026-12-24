#!/usr/bin/env bash
set -euo pipefail

# Package a ready-to-load `tarski-os-m6-linux-arm64.tar.gz` OS bundle containing:
#   - `bin/tarskid` + `bin/tarski` (static aarch64-unknown-linux-musl or aarch64-unknown-linux-gnu release binaries)
#   - `os/` (tarski-role-detect, tarski-usb4-hotplug, systemd units & slice, udev, sysctl, tmpfiles)
#   - `tarski-os-install.sh`, `build-m6-rootfs.sh`, `smoke-test-linux.sh`
#
# Run on an aarch64 Linux host (or pass `--bin-dir <dir>` with pre-built aarch64 Linux binaries).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BIN_DIR="${REPO_ROOT}/tarskid/target/release"
DIST_DIR="${REPO_ROOT}/tarskid/dist"
BUNDLE_NAME="tarski-os-m6-linux-arm64"
STAGE_DIR="${DIST_DIR}/${BUNDLE_NAME}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bin-dir) BIN_DIR="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ ! -x "${BIN_DIR}/tarskid" || ! -x "${BIN_DIR}/tarski" ]]; then
  if [[ "$(uname -s)" == "Linux" && "$(uname -m)" == "aarch64" ]]; then
    echo "Building native aarch64 Linux release binaries..."
    cargo build --release --manifest-path "${REPO_ROOT}/tarskid/Cargo.toml" --bins
  else
    echo "Error: Linux aarch64 binaries missing in ${BIN_DIR}; build on Linux ARM64 first." >&2
    exit 1
  fi
fi

rm -rf "${STAGE_DIR}"
mkdir -p "${STAGE_DIR}/bin" "${STAGE_DIR}/os"

cp "${BIN_DIR}/tarskid" "${STAGE_DIR}/bin/tarskid"
cp "${BIN_DIR}/tarski" "${STAGE_DIR}/bin/tarski"
if command -v strip >/dev/null 2>&1 && file "${STAGE_DIR}/bin/tarskid" | grep -q "ELF"; then
  strip "${STAGE_DIR}/bin/tarskid" "${STAGE_DIR}/bin/tarski" 2>/dev/null || true
fi

cp -R "${REPO_ROOT}/os/bin" \
      "${REPO_ROOT}/os/systemd" \
      "${REPO_ROOT}/os/udev" \
      "${REPO_ROOT}/os/sysctl" \
      "${REPO_ROOT}/os/tmpfiles" \
      "${STAGE_DIR}/os/"

install -m 0755 "${SCRIPT_DIR}/tarski-os-install.sh" "${STAGE_DIR}/tarski-os-install.sh"
install -m 0755 "${SCRIPT_DIR}/build-m6-rootfs.sh" "${STAGE_DIR}/build-m6-rootfs.sh"
install -m 0755 "${SCRIPT_DIR}/smoke-test-linux.sh" "${STAGE_DIR}/smoke-test-linux.sh"

TARBALL="${DIST_DIR}/${BUNDLE_NAME}.tar.gz"
rm -f "${TARBALL}"
tar -C "${DIST_DIR}" -czf "${TARBALL}" "${BUNDLE_NAME}"
(cd "${DIST_DIR}" && shasum -a 256 "${BUNDLE_NAME}.tar.gz" > "${BUNDLE_NAME}.sha256" 2>/dev/null || sha256sum "${BUNDLE_NAME}.tar.gz" > "${BUNDLE_NAME}.sha256")

echo ""
echo "Packaged M6 Linux ARM64 OS bundle:"
ls -lh "${STAGE_DIR}/bin/tarskid" "${STAGE_DIR}/bin/tarski" "${TARBALL}"
cat "${DIST_DIR}/${BUNDLE_NAME}.sha256"
