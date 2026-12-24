#!/usr/bin/env bash
set -euo pipefail

# Build a standalone, Omarchy-free `tarski-core` Arch Linux ARM (aarch64) rootfs tarball
# (< 500 MiB idle RAM in Worker role) ready to unpack onto an enrolled Apple M6 Mac mini's
# Btrfs root partition alongside its matched Linux 7.3+ kernel, DTB, and firmware.
#
# Run on an aarch64 Linux host (or inside a Linux ARM64 VM with `pacstrap` / `pacman`).
#
# Usage:
#   sudo ./build-m6-rootfs.sh --out build/tarski-core-aarch64-rootfs.tar.zst \
#                             [--bin-dir tarskid/target/release] \
#                             [--with-ui none|hyprland]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
OUT_ARCHIVE="${REPO_ROOT}/build/tarski-core-aarch64-rootfs.tar.zst"
BIN_DIR="${REPO_ROOT}/tarskid/target/release"
WITH_UI="none"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT_ARCHIVE="$2"; shift 2 ;;
    --bin-dir) BIN_DIR="$2"; shift 2 ;;
    --with-ui) WITH_UI="$2"; shift 2 ;;
    -h|--help) sed -n '3,14p' "$0"; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ "$(uname -s)" != "Linux" || "$(id -u)" -ne 0 ]]; then
  echo "Error: build-m6-rootfs.sh must run as root on Linux (e.g. Arch ARM or Lima Linux VM)." >&2
  exit 1
fi
if ! command -v pacstrap >/dev/null 2>&1; then
  echo "Error: 'pacstrap' (arch-install-scripts) is required to build the Arch ARM rootfs." >&2
  exit 1
fi
if [[ ! -x "${BIN_DIR}/tarskid" || ! -x "${BIN_DIR}/tarski" ]]; then
  echo "Error: build aarch64 Linux binaries first into ${BIN_DIR}/{tarskid,tarski}." >&2
  exit 1
fi

WORK="$(mktemp -d /tmp/tarski-rootfs.XXXXXX)"
trap 'rm -rf "${WORK}"' EXIT

# Ultra-lean tarski-core package list (zero desktop bloat -> <500 MiB idle RAM on Worker nodes).
CORE_PKGS=(
  base
  systemd
  btrfs-progs
  openssh
  iproute2
  nftables
  rdma-core
  ethtool
  jq
  curl
  sudo
  vulkan-icd-loader
)

if [[ "${WITH_UI}" == "hyprland" ]]; then
  CORE_PKGS+=(hyprland foot seatd xdg-desktop-portal-hyprland)
fi

echo "=== Bootstrapping minimal tarski-core aarch64 rootfs (ui=${WITH_UI}) ==="
pacstrap -K -c "${WORK}" "${CORE_PKGS[@]}"

echo "tarski-m6" > "${WORK}/etc/hostname"
mkdir -p "${WORK}/etc/systemd/network"
cat > "${WORK}/etc/systemd/network/20-wired.network" <<'EOF'
[Match]
Name=en* eth*

[Network]
DHCP=yes
EOF

mkdir -p "${WORK}/etc/systemd/system/multi-user.target.wants"
ln -sf /usr/lib/systemd/system/systemd-networkd.service "${WORK}/etc/systemd/system/multi-user.target.wants/systemd-networkd.service"
ln -sf /usr/lib/systemd/system/systemd-resolved.service "${WORK}/etc/systemd/system/multi-user.target.wants/systemd-resolved.service"
ln -sf /usr/lib/systemd/system/sshd.service "${WORK}/etc/systemd/system/multi-user.target.wants/sshd.service"

# Install Tarski Core OS overlay (`tarskid`, `tarski`, role detector, USB4 udev, systemd slice/units).
"${SCRIPT_DIR}/tarski-os-install.sh" \
  --root "${WORK}" \
  --role auto \
  --ui "${WITH_UI}"

mkdir -p "$(dirname "${OUT_ARCHIVE}")"
echo "=== Packing ${OUT_ARCHIVE} ==="
tar --xattrs --acls -C "${WORK}" -cf - . | zstd -T0 -9 -o "${OUT_ARCHIVE}"
ls -lh "${OUT_ARCHIVE}"
echo "Done! Unpack onto your enrolled M6 Mac mini's Btrfs rootfs alongside its matched 7.3+ kernel/DTB."
