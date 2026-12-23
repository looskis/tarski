#!/usr/bin/env bash
set -euo pipefail

# Install Tarski Core OS system layer + `tarskid` & `tarski` onto an Apple M6 Linux Mac mini
# (live system or mounted target rootfs via `--root /mnt/tarski`).
#
# Usage:
#   sudo ./tarski-os-install.sh [--role auto|worker|workstation] [--ui none|<systemd-unit>]
#                               [--usb4-ip 10.42.0.1/30] [--usb4-peer-os linux|macos]
#                               [--init --name m6-mini-1 --listen 10.42.0.1:7420]
#                               [--join "<TOKEN>" --name m6-mini-2 --listen 10.42.0.2:7420]
#                               [--root /mnt/target]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -d "${SCRIPT_DIR}/../systemd" ]]; then
  OS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
else
  OS_DIR="${SCRIPT_DIR}/os"
fi

BIN_DIR="${SCRIPT_DIR}/bin"
if [[ ! -x "${BIN_DIR}/tarskid" && -x "${OS_DIR}/../tarskid/target/release/tarskid" ]]; then
  BIN_DIR="$(cd "${OS_DIR}/../tarskid/target/release" && pwd)"
fi

ROOT=""
ROLE="auto"
UI_UNIT="none"
USB4_IP=""
USB4_PEER_OS="linux"
MODE="install-only"
AUTO_INIT="yes"
NODE_NAME="$(hostname -s 2>/dev/null || echo tarski-m6)"
LISTEN_ADDR="0.0.0.0:7420"
LISTEN_EXPLICIT="no"
JOIN_TOKEN=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --root) ROOT="$2"; shift 2 ;;
    --bin-dir) BIN_DIR="$2"; shift 2 ;;
    --role) ROLE="$2"; shift 2 ;;
    --ui) UI_UNIT="$2"; shift 2 ;;
    --usb4-ip) USB4_IP="$2"; shift 2 ;;
    --usb4-peer-os) USB4_PEER_OS="$2"; shift 2 ;;
    --no-auto-init) AUTO_INIT="no"; shift ;;
    --init) MODE="init"; shift ;;
    --join) MODE="join"; JOIN_TOKEN="$2"; shift 2 ;;
    --name) NODE_NAME="$2"; shift 2 ;;
    --listen) LISTEN_ADDR="$2"; LISTEN_EXPLICIT="yes"; shift 2 ;;
    -h|--help)
      sed -n '3,14p' "$0"
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "${ROOT}" && "$(id -u)" -ne 0 ]]; then
  echo "Error: run as root (sudo $0 ...)" >&2
  exit 1
fi

if [[ ! -x "${BIN_DIR}/tarskid" || ! -x "${BIN_DIR}/tarski" ]]; then
  echo "Error: Linux binaries not found in ${BIN_DIR}/{tarskid,tarski}." >&2
  echo "Build them first on an aarch64 Linux host with:" >&2
  echo "  cargo build --release --manifest-path tarskid/Cargo.toml --bins" >&2
  exit 1
fi

echo "=== Installing Tarski Core OS System Layer (root='${ROOT:-/}') ==="

install -d "${ROOT}/usr/local/bin" \
           "${ROOT}/etc/tarski" \
           "${ROOT}/etc/systemd/system" \
           "${ROOT}/etc/udev/rules.d" \
           "${ROOT}/etc/sysctl.d" \
           "${ROOT}/etc/tmpfiles.d" \
           "${ROOT}/etc/profile.d" \
           "${ROOT}/var/lib/tarski"

install -m 0755 "${BIN_DIR}/tarskid" "${ROOT}/usr/local/bin/tarskid"
install -m 0755 "${BIN_DIR}/tarski" "${ROOT}/usr/local/bin/tarski"
install -m 0755 "${OS_DIR}/bin/tarski-role-detect" "${ROOT}/usr/local/bin/tarski-role-detect"
install -m 0755 "${OS_DIR}/bin/tarski-usb4-hotplug" "${ROOT}/usr/local/bin/tarski-usb4-hotplug"
install -m 0755 "${OS_DIR}/bin/tarski-firstboot" "${ROOT}/usr/local/bin/tarski-firstboot"

install -m 0644 "${OS_DIR}/systemd/tarski.slice" "${ROOT}/etc/systemd/system/tarski.slice"
install -m 0644 "${OS_DIR}/systemd/tarski-role-detect.service" "${ROOT}/etc/systemd/system/tarski-role-detect.service"
install -m 0644 "${OS_DIR}/systemd/tarskid.service" "${ROOT}/etc/systemd/system/tarskid.service"
install -m 0644 "${OS_DIR}/udev/99-tarski-usb4.rules" "${ROOT}/etc/udev/rules.d/99-tarski-usb4.rules"
install -m 0644 "${OS_DIR}/sysctl/90-tarski-usb4.conf" "${ROOT}/etc/sysctl.d/90-tarski-usb4.conf"
install -m 0644 "${OS_DIR}/tmpfiles/tarski.conf" "${ROOT}/etc/tmpfiles.d/tarski.conf"

printf '%s\n' "${ROLE}" > "${ROOT}/etc/tarski/role"
printf '%s\n' "${UI_UNIT}" > "${ROOT}/etc/tarski/ui-unit"
printf '%s\n' "${USB4_PEER_OS}" > "${ROOT}/etc/tarski/usb4-peer-os"
printf '%s\n' "${AUTO_INIT}" > "${ROOT}/etc/tarski/auto-init"
if [[ "${LISTEN_EXPLICIT}" == "yes" ]]; then
  printf '%s\n' "${LISTEN_ADDR}" > "${ROOT}/etc/tarski/listen-addr"
fi
if [[ -n "${USB4_IP}" ]]; then
  printf '%s\n' "${USB4_IP}" > "${ROOT}/etc/tarski/usb4-thunderbolt0.ip"
fi

cat > "${ROOT}/etc/profile.d/tarski.sh" <<'EOF'
export TARSKI_SOCKET="/var/lib/tarski/tarskid.sock"
EOF
chmod 0644 "${ROOT}/etc/profile.d/tarski.sh"

# Create a dedicated Btrfs subvolume for `/var/lib/tarski/workspaces` whenever `/` is Btrfs.
WS_PATH="${ROOT}/var/lib/tarski/workspaces"
if [[ ! -d "${WS_PATH}" ]]; then
  if command -v btrfs >/dev/null 2>&1 && [[ "$(stat -f -c %T "${ROOT}/var/lib/tarski" 2>/dev/null || true)" == "btrfs" ]]; then
    btrfs subvolume create "${WS_PATH}"
    echo "Created native Btrfs subvolume: ${WS_PATH}"
  else
    mkdir -p "${WS_PATH}"
  fi
fi

# When installing into an offline rootfs (`--root`), enable systemd units via symlinks and exit.
if [[ -n "${ROOT}" ]]; then
  mkdir -p "${ROOT}/etc/systemd/system/multi-user.target.wants"
  ln -sf /etc/systemd/system/tarski-role-detect.service "${ROOT}/etc/systemd/system/multi-user.target.wants/tarski-role-detect.service"
  ln -sf /etc/systemd/system/tarskid.service "${ROOT}/etc/systemd/system/multi-user.target.wants/tarskid.service"
  echo "Offline rootfs installation complete at ${ROOT}."
  exit 0
fi

# Live M6 Linux mini activation:
sysctl --system >/dev/null 2>&1 || true
udevadm control --reload-rules 2>/dev/null || true
systemctl daemon-reload
systemctl enable tarski-role-detect.service tarskid.service

# Apply USB4 tuning immediately if thunderbolt0 is already attached.
if [[ -d /sys/class/net/thunderbolt0 ]]; then
  /usr/local/bin/tarski-usb4-hotplug thunderbolt0 || true
fi

if [[ "${MODE}" == "init" ]]; then
  if [[ ! -f /var/lib/tarski/node.json ]]; then
    INIT_ROLE="worker"
    [[ "${ROLE}" == "workstation" ]] && INIT_ROLE="workstation"
    /usr/local/bin/tarskid init \
      --data-dir /var/lib/tarski \
      --name "${NODE_NAME}" \
      --listen "${LISTEN_ADDR}" \
      --role "${INIT_ROLE}"
  fi
elif [[ "${MODE}" == "join" ]]; then
  if [[ ! -f /var/lib/tarski/node.json ]]; then
    JOIN_ROLE="worker"
    [[ "${ROLE}" == "workstation" ]] && JOIN_ROLE="workstation"
    /usr/local/bin/tarskid join \
      --data-dir /var/lib/tarski \
      --name "${NODE_NAME}" \
      --listen "${LISTEN_ADDR}" \
      --token "${JOIN_TOKEN}" \
      --role "${JOIN_ROLE}"
  fi
fi

systemctl start tarski-role-detect.service

if [[ -f /var/lib/tarski/node.json ]]; then
  systemctl restart tarskid.service
  for _ in $(seq 1 40); do
    [[ -S /var/lib/tarski/tarskid.sock ]] && break
    sleep 0.15
  done
  echo ""
  echo "=== Tarski OS Live Status ==="
  TARSKI_SOCKET=/var/lib/tarski/tarskid.sock /usr/local/bin/tarski status || true
else
  echo ""
  echo "Tarski Core OS installed. Next, initialize or join a cluster:"
  echo "  sudo tarskid init --data-dir /var/lib/tarski --name ${NODE_NAME} --listen <IP>:7420 --role worker"
  echo "  sudo systemctl start tarskid.service"
fi
