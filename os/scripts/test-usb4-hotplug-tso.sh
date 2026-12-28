#!/usr/bin/env bash
set -euo pipefail

# Hermetic regression tests for os/bin/tarski-usb4-hotplug opt-in TSO toggle.
# Runs purely against a temporary directory and mocked network binaries (no host changes).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
HOTPLUG="${REPO_ROOT}/os/bin/tarski-usb4-hotplug"

TMP_ROOT="$(mktemp -d)"
trap 'rm -rf "${TMP_ROOT}"' EXIT

MOCK_BIN="${TMP_ROOT}/bin"
MOCK_BIN_NO_ETHTOOL="${TMP_ROOT}/bin-no-ethtool"
CALL_LOG="${TMP_ROOT}/calls.log"
ETC_DIR="${TMP_ROOT}/etc"
SYS_CLASS_NET="${TMP_ROOT}/sys/class/net"
PROC_INTERRUPTS="${TMP_ROOT}/proc/interrupts"
PROC_IRQ_DIR="${TMP_ROOT}/proc/irq"

mkdir -p "${MOCK_BIN}" "${MOCK_BIN_NO_ETHTOOL}" "${ETC_DIR}" "${SYS_CLASS_NET}" \
  "${TMP_ROOT}/proc" "${PROC_IRQ_DIR}"

make_stub() {
  local dir="$1"
  local name="$2"
  cat > "${dir}/${name}" <<EOF
#!/usr/bin/env bash
printf '%s %s\n' "${name}" "\$*" >> "${CALL_LOG}"
exit 0
EOF
  chmod +x "${dir}/${name}"
}

for cmd in ip sysctl ethtool rdma modprobe; do
  make_stub "${MOCK_BIN}" "${cmd}"
done
for cmd in ip sysctl rdma modprobe; do
  make_stub "${MOCK_BIN_NO_ETHTOOL}" "${cmd}"
done

# Create fake sysfs USB4 peer device hierarchy for thunderbolt0 -> peer "node-2".
mkdir -p "${TMP_ROOT}/sys/devices/domain0/0-1/0-1.0"
printf 'node-2\n' > "${TMP_ROOT}/sys/devices/domain0/0-1/device_name"
mkdir -p "${SYS_CLASS_NET}/thunderbolt0"
ln -s "${TMP_ROOT}/sys/devices/domain0/0-1/0-1.0" "${SYS_CLASS_NET}/thunderbolt0/device"

# Also expose the same peer re-enumerated as thunderbolt1.
mkdir -p "${SYS_CLASS_NET}/thunderbolt1"
ln -s "${TMP_ROOT}/sys/devices/domain0/0-1/0-1.0" "${SYS_CLASS_NET}/thunderbolt1/device"

# Seed static IP + daisy-chain route config to verify normal provisioning remains intact.
printf '10.42.0.1/30\n' > "${ETC_DIR}/usb4-peer-node-2.ip"
cat > "${ETC_DIR}/usb4-routes.conf" <<'EOF'
# Static multi-hop routes
10.42.1.0/30 10.42.0.2
EOF

reset_state() {
  : > "${CALL_LOG}"
  rm -f "${ETC_DIR}"/usb4-*.tso "${ETC_DIR}/usb4-tso"
}

run_hotplug() {
  local iface="$1"
  local use_bin="${2:-${MOCK_BIN}}"
  local env_tso="${3:-}"
  TARSKI_ETC_DIR="${ETC_DIR}" \
  TARSKI_SYS_CLASS_NET="${SYS_CLASS_NET}" \
  TARSKI_PROC_INTERRUPTS="${PROC_INTERRUPTS}" \
  TARSKI_PROC_IRQ_DIR="${PROC_IRQ_DIR}" \
  TARSKI_USB4_TSO="${env_tso}" \
  PATH="${use_bin}:${PATH}" \
    bash "${HOTPLUG}" "${iface}"
}

assert_grep() {
  local pattern="$1"
  local msg="$2"
  if ! grep -Fqx "${pattern}" "${CALL_LOG}"; then
    echo "FAIL: ${msg}" >&2
    echo "  expected exact line: ${pattern}" >&2
    echo "  actual calls:" >&2
    sed 's/^/    /' "${CALL_LOG}" >&2
    exit 1
  fi
}

assert_no_ethtool() {
  local msg="$1"
  if grep -Fq "ethtool " "${CALL_LOG}"; then
    echo "FAIL: ${msg}" >&2
    echo "  unexpected ethtool call in:" >&2
    sed 's/^/    /' "${CALL_LOG}" >&2
    exit 1
  fi
}

# 1. Default behavior: strictly opt-in (ethtool is never called), IP & routes still applied.
reset_state
run_hotplug thunderbolt0
assert_no_ethtool "default run without TSO config must not invoke ethtool"
assert_grep "ip link set dev thunderbolt0 mtu 9000" "default run must configure MTU 9000"
assert_grep "ip addr replace 10.42.0.1/30 dev thunderbolt0" "default run must apply peer IP"
assert_grep "ip route replace 10.42.1.0/30 via 10.42.0.2" "default run must apply routes"

# 2. Peer-keyed opt-in off (with comments/whitespace) works and survives port re-enumeration.
reset_state
cat > "${ETC_DIR}/usb4-peer-node-2.tso" <<'EOF'
# Multi-hop USB4 CAS forwarding workaround
OFF # inline comment
EOF
run_hotplug thunderbolt0
assert_grep "ethtool -K thunderbolt0 tso off" "peer-keyed .tso off must disable TSO on thunderbolt0"

: > "${CALL_LOG}"
run_hotplug thunderbolt1
assert_grep "ethtool -K thunderbolt1 tso off" "peer-keyed .tso must follow peer across thunderbolt1 re-enumeration"

# 3. Reversible rollback: setting peer-keyed .tso to 'on' re-enables TSO cleanly.
reset_state
printf 'on\n' > "${ETC_DIR}/usb4-peer-node-2.tso"
run_hotplug thunderbolt0
assert_grep "ethtool -K thunderbolt0 tso on" "setting .tso to on must re-enable TSO"

# 4. Interface-keyed fallback when peer-keyed file is absent.
reset_state
printf 'off\n' > "${ETC_DIR}/usb4-thunderbolt0.tso"
run_hotplug thunderbolt0
assert_grep "ethtool -K thunderbolt0 tso off" "interface-keyed .tso must apply when peer file absent"

# 5. Global fallback when neither peer-keyed nor interface-keyed file exists.
reset_state
printf 'off\n' > "${ETC_DIR}/usb4-tso"
run_hotplug thunderbolt0
assert_grep "ethtool -K thunderbolt0 tso off" "global usb4-tso must apply as fallback"

# 6. Precedence: env TARSKI_USB4_TSO > peer-keyed > interface-keyed > global.
reset_state
printf 'off\n' > "${ETC_DIR}/usb4-tso"
printf 'on\n' > "${ETC_DIR}/usb4-thunderbolt0.tso"
run_hotplug thunderbolt0
assert_grep "ethtool -K thunderbolt0 tso on" "interface-keyed must override global"

: > "${CALL_LOG}"
printf 'off\n' > "${ETC_DIR}/usb4-peer-node-2.tso"
run_hotplug thunderbolt0
assert_grep "ethtool -K thunderbolt0 tso off" "peer-keyed must override interface-keyed and global"

: > "${CALL_LOG}"
run_hotplug thunderbolt0 "${MOCK_BIN}" "on"
assert_grep "ethtool -K thunderbolt0 tso on" "TARSKI_USB4_TSO env must override config files"

# 7. Invalid value warns on stderr, exits 0, and does not invoke ethtool.
reset_state
printf 'bogus\n' > "${ETC_DIR}/usb4-peer-node-2.tso"
stderr_out="$(run_hotplug thunderbolt0 2>&1 >/dev/null)"
assert_no_ethtool "invalid TSO value must not invoke ethtool"
if [[ "${stderr_out}" != *"ignoring invalid TSO mode 'bogus'"* ]]; then
  echo "FAIL: expected warning on invalid TSO mode, got: ${stderr_out}" >&2
  exit 1
fi

# 8. Comment-only / empty file is a safe no-op.
reset_state
printf '# commented out\n\n' > "${ETC_DIR}/usb4-tso"
run_hotplug thunderbolt0
assert_no_ethtool "comment-only TSO file must not invoke ethtool"

# 9. Missing ethtool binary warns gracefully and still completes IP & route setup.
reset_state
printf 'off\n' > "${ETC_DIR}/usb4-peer-node-2.tso"
# Symlink only the non-ethtool standard utilities into MOCK_BIN_NO_ETHTOOL so this test
# stays hermetic even on Linux systems where /usr/bin/ethtool is installed.
for util in bash tr awk readlink dirname grep; do
  util_path="$(command -v "${util}")"
  ln -sf "${util_path}" "${MOCK_BIN_NO_ETHTOOL}/${util}"
done
stderr_missing="$(
  TARSKI_ETC_DIR="${ETC_DIR}" \
  TARSKI_SYS_CLASS_NET="${SYS_CLASS_NET}" \
  TARSKI_PROC_INTERRUPTS="${PROC_INTERRUPTS}" \
  TARSKI_PROC_IRQ_DIR="${PROC_IRQ_DIR}" \
  PATH="${MOCK_BIN_NO_ETHTOOL}" \
    bash "${HOTPLUG}" thunderbolt0 2>&1 >/dev/null
)"
if [[ "${stderr_missing}" != *"ethtool not found; skipping tso=off on thunderbolt0"* ]]; then
  echo "FAIL: expected missing ethtool warning, got: ${stderr_missing}" >&2
  exit 1
fi
assert_grep "ip route replace 10.42.1.0/30 via 10.42.0.2" "missing ethtool must not break route provisioning"

echo "PASS: all 9 tarski-usb4-hotplug TSO tests passed."
