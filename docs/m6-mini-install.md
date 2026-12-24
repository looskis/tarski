# Loading Tarski OS onto an Apple M6 Mac mini

This guide covers deploying **Tarski Core OS** (`tarski-core` + `tarskid` Stage 1 & Stage 2: role-adaptive Worker/Workstation boot, plug-and-play 40 Gbps USB4 `rxe0` RoCEv2, zero-duplicate BLAKE3 CAS, Btrfs CoW workspaces, Linux Landlock+cgroups v2 sandboxed execution, multi-tenant elastic inference + OpenAI `/v1` gateway, and storm backpressure) onto one or more Apple M6 (`Mac18,5`) Mac minis.

> **UI & Omarchy stance:** `tarski-core` has **zero requirement on Omarchy or any desktop environment**. Headless Worker nodes boot with no compositor (`< 500 MiB` idle RAM, `gpu_mem_limit_pct=85` = `~12.4 GiB` Vulkan VRAM). Display-attached Workstation nodes optionally start whatever UI unit you configure in `/etc/tarski/ui-unit` (e.g. a minimal Hyprland session or a mounted Omarchy desktop).

---

## Option A — Deploy Directly onto Your Enrolled M6 Linux Mini (Fastest, Preserves Kernel/DTB/Boot)

Your M6 Mac mini already boots matched Linux `7.3.0-1-77-ARCH` (or `7.3.0-tarski-phase2-r1+`) with Btrfs, `tarski-fan-watchdog`, Dual-ANE, and Mesa `27.0`. Drop the pre-built `tarski-os-m6-linux-arm64.tar.gz` bundle (statically linked `aarch64-unknown-linux-musl` ELFs with zero glibc dependency) right onto it:

```sh
# From your dev Mac:
scp tarskid/dist/tarski-os-m6-linux-arm64.tar.gz m6-mini-1:~/

# On M6 Mac mini #1 (Cluster Leader):
tar -xzf tarski-os-m6-linux-arm64.tar.gz
cd tarski-os-m6-linux-arm64

# 1. Run self-contained 2-node Linux smoke test first (tests Landlock, CAS, CoW sync, restart):
./smoke-test-linux.sh

# 2. Install Tarski OS system layer & initialize Cluster Leader on USB4 IP 10.42.0.1:
sudo ./tarski-os-install.sh \
  --role auto \
  --usb4-ip 10.42.0.1/30 \
  --usb4-peer-os linux \
  --init --name m6-mini-1 --listen 10.42.0.1:7420
```

What `tarski-os-install.sh` sets up automatically:
- Installs `/usr/local/bin/{tarskid,tarski,tarski-role-detect,tarski-usb4-hotplug,tarski-firstboot}`.
- Creates a native **Btrfs subvolume** at `/var/lib/tarski/workspaces`.
- Installs `/etc/systemd/system/{tarski.slice,tarski-role-detect.service,tarskid.service}`, `/etc/udev/rules.d/99-tarski-usb4.rules`, `/etc/sysctl.d/90-tarski-usb4.conf`, and `/etc/tmpfiles.d/tarski.conf`.
- Enables zero-touch bare-metal first boot via `tarski-firstboot` (`ExecCondition=`): auto-joins if `/etc/tarski/join-token` is pre-seeded, or auto-initializes a ready single-node cluster on Boot #1 (disable with `--no-auto-init` or `/etc/tarski/auto-init=no`).
- Preserves existing `tarski-fan-watchdog.service`, `tarski-ane.service`, and kernel rollback entries untouched.

### Join M6 Mac mini #2 (Headless Worker over 40 Gbps USB4)

On **Mini #1**, mint a single-use pinned join token:
```sh
export TARSKI_SOCKET=/var/lib/tarski/tarskid.sock
tarski cluster token --role voter
```

Plug in the passive 40 Gbps USB4 cable between Mini #1 and Mini #2 (`udev` auto-configures `MTU 9000`, `rxe0` RoCEv2, and E-core NHI IRQ pinning!), then on **Mini #2**:
```sh
tar -xzf tarski-os-m6-linux-arm64.tar.gz
cd tarski-os-m6-linux-arm64
sudo ./tarski-os-install.sh \
  --role worker \
  --usb4-ip 10.42.0.2/30 \
  --usb4-peer-os linux \
  --join "<PASTE_TOKEN>" --name m6-mini-2 --listen 10.42.0.2:7420
```

*(Joining a macOS peer instead? Set `--usb4-peer-os macos` so USB4 keeps `MTU 1500` for macOS `bridge0`, and use `tarski-macos-arm64.tar.gz` per [mac-quickstart.md](mac-quickstart.md).)*

---

## Option B — Build a Clean Standalone `tarski-core` Arch ARM Btrfs Rootfs

To flash a brand-new, minimal, Omarchy-free Btrfs rootfs onto an M6 mini partition (alongside your machine-enrolled kernel/DTB/bootloader):

```sh
sudo ./os/scripts/build-m6-rootfs.sh \
  --out build/tarski-core-aarch64-rootfs.tar.zst \
  --bin-dir tarskid/target/release \
  --with-ui none
```

Unpack the `.tar.zst` onto the target Btrfs `@` subvolume, copy your enrolled `/boot` + `/lib/modules` + `/lib/firmware`, and cold boot.

---

## Live Verification on the Mini

```sh
export TARSKI_SOCKET=/var/lib/tarski/tarskid.sock

# 1. Check active boot role, VRAM heap, idle RAM, live PSI/thermals, and USB4/rxe0 link:
cat /run/tarski/active-role
cat /sys/devices/platform/soc/580000000.gpu/gpu_mem_limit_pct
free -m
tarski status
tarski sched

# 2. Import a GGUF model via zero-copy Btrfs FICLONE and stream to Mini #2 over 40 Gbps USB4:
tarski cas import /models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf --slug gemma4-26b.gguf
# On Mini #2:
tarski cas pull gemma4-26b.gguf

# 3. Launch a multi-tenant Dual-GPU Vulkan SwarmBatch inference pool (147.74 tok/s @ conc=24 topology):
tarski infer start \
  --pool-id swarm-gemma4 \
  --tier swarm-batch \
  --model gemma4-26b.gguf \
  --arch gemma4 \
  --backend vulkan-layer \
  --slots 16 --ctx 4096 \
  --rpc 10.42.0.1:50052,10.42.0.2:50053

# 4. Query through CLI or standard OpenAI-compatible HTTP API (http://127.0.0.1:8080/v1/chat/completions):
tarski tenant create personal
tarski infer ask --tenant personal --tier swarm-batch "Summarize Tarski OS in 2 sentences."
curl -s http://127.0.0.1:8080/v1/models

# 5. Burst a Landlock + cgroups v2 sandboxed build across nodes onto headless Worker Mini #2:
tarski ws create --tenant personal --name app --from-dir ~/my-repo
tarski exec run --tenant personal --ws <WS_ID> -- /bin/sh -c "ls -la && uname -a"
```

---

## Optional: Switching Roles or Mounting a UI Later

- Force headless Worker mode (`< 500 MiB` RAM, `85%` VRAM):
  `echo worker | sudo tee /etc/tarski/role && sudo systemctl restart tarski-role-detect`
- Auto-detect display attachment:
  `echo auto | sudo tee /etc/tarski/role`
- Mount an optional UI (e.g. Hyprland or Omarchy) when a display is attached:
  `echo looski-lab-desktop.service | sudo tee /etc/tarski/ui-unit`
