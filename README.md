# Tarski OS

**Tarski OS** is an ultra-lean, agent-native operating system and multi-OS fabric built for **distributed intelligence and distributed compute** across Apple Silicon and heterogeneous peers.

Instead of treating each machine as an isolated desktop calling remote cloud APIs—or bolting heavyweight datacenter orchestration (Kubernetes + Ceph) onto edge hardware—Tarski turns a group of personal or rack-mounted machines linked by **40 Gbps USB4 (`rxe0` RoCEv2), LAN, or WireGuard** into a single, physics-aware compute and intelligence swarm. Humans work interactively on any display-attached machine—issuing jobs by voice or text, inspecting live diffs, terminals, and permissions—while parallel agent swarms burst light, batched, and multi-node heavy inference alongside sandboxed builds and tests across the entire cluster without OOMs, thermal collapse, or noisy-neighbor stalls.

---

## The Paradigm: Distributed Intelligence + Distributed Compute

Modern agent workloads are fundamentally different from traditional desktop apps or single-request chat:

1. **Intelligence is bursty, concurrent, and tiered.** A single user + agent swarm simultaneously needs sub-second local models (voice/VAD, routing, embeddings), high-throughput continuous-batching inference for dozens of parallel agents, and pooled multi-node memory for frontier-scale reasoning models (`26B–70B+`). Tarski maps these tiers directly onto measured silicon physics—capitalizing on **Dual-GPU Linux Vulkan continuous batching** (`147.74 tok/s` aggregate at `conc=24` on `Gemma 4 26B-A4B`, `2.59×` faster than Metal4) and **40 Gbps USB4 `rxe0` RoCEv2 RDMA** across pooled unified memory (`23.3+ GiB` Dual-GPU VRAM across two 16 GiB M6 minis).
2. **Compute and storage must move at link speed without datacenter RAM overhead.** On 16 GiB unified-memory nodes, heavy cluster middleware steals gigabytes needed for weights and KV caches. Tarski consolidates all four distributed planes into **one native Rust daemon (`tarskid`, `~11–13 MiB` idle RSS)**—combining zero-duplicate BLAKE3 content-addressed storage, OS-native Copy-on-Write workspaces (`Btrfs` subvolumes on Linux, `APFS clonefile` on macOS) with FastCDC incremental delta sync, embedded OpenRaft + SQLite WAL metadata, and hardware-aware storm scheduling.
3. **Human-usable, not headless-only—via a role-adaptive single OS image.** One lean `tarski-core` Linux image (`< 500 MiB` idle RAM, zero mandatory desktop or Omarchy dependency) installs on every machine:
   - **Workstation role (display attached):** Boots with `65%` GPU heap and optionally starts a pluggable Wayland desktop (Hyprland, or an optional mounted Omarchy desktop via `/etc/tarski/ui-unit`) while keeping interactive voice/UI latency protected.
   - **Worker role (no display attached):** Skips the compositor completely, dedicating `85%` of unified memory (`~12.4 GiB` Vulkan VRAM per 16 GiB M6 mini) and full thermal headroom to swarm inference and remote sandboxed tool execution.
4. **Multi-tenant, multi-OS compute storms under hard physics guardrails.** Every human and agent belongs to a cryptographic **Tenant** (mTLS 1.3 QUIC + attenuated capability tokens + instant revocation epochs) spanning Tarski Linux minis and macOS/Linux peers on the same mesh. Real-time telemetry (unified RAM/PSI, GPU heap, SoC/VRM thermals, USB4/RDMA link health) drives a **100-point coupled unified DRAM-bandwidth budget** and 4-state thermal/memory hysteresis (`GREEN`/`YELLOW`/`ORANGE`/`RED`) that freezes low-priority batch cgroups before active inference or interactive desktops hit swap or thermal throttling.

---

## 4-Plane Architecture (`tarskid`)

All four planes run inside a single statically linkable Rust binary (`tarskid/`, 12 crates) paired with the role-adaptive Linux system layer (`os/`). See **[RFC-0001: Tarski OS Architecture](docs/rfc-0001-tarski-os-architecture.md)** for full wire protocols, threat model, and invariants.

| Plane | Crates / Components | What It Provides |
| --- | --- | --- |
| **1. Auto-Forming Multi-OS Fabric & Identity** | `tarski-auth`, `tarski-net`, `tarski-proto`, `os/bin/tarski-usb4-hotplug`, `os/udev/99-tarski-usb4.rules` | Offline Ed25519 Cluster Root CA (pre-NTP clock-safe), mTLS 1.3 QUIC mesh, pinned single-use join tokens, attenuated capability tokens & revocation epochs, zero-touch `tarski-firstboot`, and plug-and-play USB4 `/30` + E-core NHI IRQ pinning + peer-aware MTU (`9000` + `rxe0` RoCEv2 Linux↔Linux, `1500` for macOS `bridge0`). |
| **2. Lean Distributed Storage & CoW Workspaces** | `tarski-cas`, `tarski-ws`, `tarski-meta` | Zero-duplicate BLAKE3 CAS (`APFS clonefile` / Linux `FICLONE` + mTLS TCP bulk streaming so `N` tenants share 1 copy of model weights), OS-native CoW workspaces (`Btrfs` subvolumes / `APFS`) with FastCDC incremental delta sync, 3-way LCA merge, and rollback, backed by embedded OpenRaft `0.10` + SQLite WAL (`< 13 MiB` RSS) for topology, tenant quotas, and durable voice/text job ledgers. |
| **3. Storm-Proof Distributed Compute** | `tarski-telemetry`, `tarski-sched`, `tarski-infer`, `tarski-exec` | Live unified RAM/PSI/VRAM/thermal telemetry, 100-pt coupled DRAM-BW scheduler with 4-state hysteresis + cgroups v2 batch freezing + `cpufreq` coordination (`3.924 GHz` cap); multi-tenant elastic inference (`Instant` / `SwarmBatch` / `HeavyReason`, DRR fair-share queueing, mandatory cross-tenant KV slot erasure, verified `Gemma4`/`Inkling2` profiles, built-in OpenAI `/v1` gateway); sandboxed execution (Linux Landlock LSM + cgroups v2 + netns + `nftables` egress, macOS Seatbelt, pluggable `CloudHypervisorBackend` microVMs). |
| **4. Role-Adaptive OS & Control Plane** | `tarski` CLI, `os/bin/tarski-role-detect`, `os/systemd/`, `os/scripts/` | Display-triggered Worker vs Workstation boot, graceful `SIGTERM` Raft/WAL drain, standalone Omarchy-free Arch Linux ARM Btrfs rootfs builder (`build-m6-rootfs.sh`), live & offline rootfs installer (`tarski-os-install.sh`), and unified CLI/HTTP control plane over persistent voice & text jobs. |

---

## Try It Now

### 1. Run the `tarskid` Rust Workspace & Live 2-Node Cluster (macOS or Linux)

Requires Rust (`cargo`), Git, and a C11 compiler (`cc`). Zero Python dependency.

```sh
git clone https://github.com/looskis/tarski.git
cd tarski

# Lint and run all 31 unit + multi-node mTLS/OpenRaft/CAS/CoW/sandbox/inference tests:
cargo clippy --manifest-path tarskid/Cargo.toml --workspace --all-targets -- -D warnings
cargo test --manifest-path tarskid/Cargo.toml --workspace
```

On **Apple Silicon macOS**, package and run the live 7-step end-to-end 2-node smoke test (mTLS enrollment, live Apple Silicon telemetry, 64 MiB zero-dup CAS pull, APFS FastCDC delta sync + 3-way LCA merge, Seatbelt sandbox burst + escape block, revocation, and cold restart survival):

```sh
./tarskid/scripts/package-mac.sh
./tarskid/dist/tarski-macos-arm64/smoke-test-mac.sh
```

See **[Apple Silicon Mac Quickstart](docs/mac-quickstart.md)** for installing `tarskid` as a LaunchAgent and peering Macs with Linux minis.

### 2. Deploy onto an Apple M6 Linux Mac mini (`aarch64`)

Package a self-contained `tarski-os-m6-linux-arm64.tar.gz` bundle (static `aarch64-unknown-linux-musl` or native `aarch64` ELFs + systemd/udev/sysctl/Btrfs installer) and deploy directly onto an enrolled M6 Linux mini or build a standalone Omarchy-free Btrfs rootfs:

```sh
# Package on aarch64 Linux (or pass --bin-dir <dir> with pre-built static ARM64 binaries):
./os/scripts/package-m6-linux.sh

# On M6 Mac mini #1: verify Landlock + Btrfs + CAS + restart, then install & initialize Leader:
tar -xzf tarski-os-m6-linux-arm64.tar.gz && cd tarski-os-m6-linux-arm64
./smoke-test-linux.sh
sudo ./tarski-os-install.sh \
  --role auto --usb4-ip 10.42.0.1/30 --usb4-peer-os linux \
  --init --name m6-mini-1 --listen 10.42.0.1:7420
```

See **[M6 Mac mini Installation Guide](docs/m6-mini-install.md)** for 2-node 40 Gbps USB4 `rxe0` RoCEv2 cluster enrollment, Dual-GPU Vulkan `SwarmBatch` pool startup, and building a clean standalone Btrfs rootfs via `os/scripts/build-m6-rootfs.sh`.

### 3. Optional: Pluggable Omarchy Desktop Tooling

`tarski-core` has **zero requirement on Omarchy or any desktop environment**. If you want to prepare Tarski’s pinned Omarchy source checkout as an optional Workstation desktop UI:

```sh
tarski upstream omarchy status
tarski upstream omarchy prepare build/omarchy-pinned --first-run-only
bash build/omarchy-pinned/test/shell.d/first-run-test.sh
```

### 4. Multi-Node Distributed CI Runner (100% Native Rust)

Run parallel DAG CI pipelines across healthy cluster nodes using physics-aware placement, O(1) Btrfs/APFS CoW workspace forks, FastCDC delta sync over 40 Gbps USB4, and Landlock+cgroupv2 / KVM microVM sandboxes:

```sh
tarski ci run --pipeline ci/portable-tier-a.json --from-dir . --show-output

# On Linux KVM hosts (Cloud Hypervisor + virtiofsd + /dev/kvm):
tarski ci run --pipeline ci/hybrid-tier-ab.json --from-dir . --show-output
```

See **[`ci/README.md`](ci/README.md)** and **[`CONTRIBUTING.md`](CONTRIBUTING.md)** for the two-tier CI model (public GitHub runners + bare-metal M6 rack CI) and local `make check` workflow.

---

## Project Status & Verified Results

| Area | Current Verified Result |
| --- | --- |
| **`tarskid` & OS Layer (Stage 1 + Stage 2)** | **100% Rust repository** (zero Python), **41/41** workspace & integration tests and `clippy -D warnings` pass on both macOS `arm64` and static `aarch64-unknown-linux-musl`. Verified live on promoted system-wide M6 Linux minis (`MTU 9000` + `rxe_thunderbolt0` RoCEv2, `Btrfs` subvolumes, `linux:landlock+cgroupv2+netns`, **Tier B `/dev/kvm` Cloud Hypervisor microVMs in `73–133 ms`**, native Rust `tarski ci run` across both nodes in `350–566 ms`, `~13 MiB` daemon RSS) and Apple Silicon macOS (`APFS clonefile` + Seatbelt). |
| **Native M6 Linux Boot** | Both Apple M6 Mac minis (`Mac18,5` / `T8152` / `G18G`, 16 GiB unified RAM) boot Linux (`7.3.0-tarski-phase2-r1+` / matched `7.3.0-1-77-ARCH`) autonomously from internal SSD across unattended cold reboots (`36 s` to GPU-composed Hyprland desktop), with Ethernet, SSH, `thunderbolt0`, dual ANE, `tarski-fan-watchdog`, `execmem-confine`, and Btrfs `[0,0,0,0,0]` verified. |
| **CPU, Memory & Thermals** | All twelve tri-tier cores (`2P + 4M + 6E`) run with `apple,t8152-pmc` + `apple,t8152-clpc` (`DCS=7/SOC=4`) and active `tarski-fan-watchdog` (`92 °C` guard). Sustained Phase 2 `3.924 / 2.940 GHz` qualification passed 300 s soak (`Qwen2.5-3B` `52.10 tok/s`, `Qwen2.5-7B` **`28.03 → 28.02 tok/s`** across 29 rounds, `<80 °C`). |
| **GPU Compute (G18G Vulkan / Borealis)** | Native Mesa `27.0` Borealis sustains **`124.61 GB/s`** peak Vulkan DRAM bandwidth (`vk_bw`, `bad=0`), unlocks `fp16 dot2` / `bf16` / `NV_coopmat2` + Flash Attention (`-fa 1`), scales runtime VRAM via `gpu_mem_limit_pct=80..85` (**`11.6–12.4 GiB`/node = `23.3+ GiB` Dual-GPU VRAM**), and reaches **`343.52 tok/s` pp512 / `28.34 tok/s` tg128** solo on `Qwen2.5-7B` (`96.6%` of macOS Metal4). |
| **Dual Neural Engine (`ane0` + `ane1`)** | Both M6 Neural Engine cores execute Linux-owned firmware unprivileged (`UID 1000`), achieving `285.7 µs` median kernel latency (**12.1×** speedup), **4,429 steady-state calls/s** standalone, and **4,264 calls/s** simultaneously alongside distributed LLM inference across cold reboots. |
| **40 Gbps USB4 `rxe0` RoCEv2 & Distributed Inference** | Direct 40 Gbps USB4 (`35.8 Gbps` RX, `69 µs` RTT, `>707.6 GB` with `0` errors) + `rxe0` RoCEv2 (`MTU 4096` over `MTU 9000`) runs Dual-GPU `Vulkan0 \|\| Vulkan0` **`Gemma 4 26B-A4B`** at **`147.74 tok/s` (`conc=24`, `2.59×` faster than Metal4)** and `482.13 tok/s` pp512 (`<64 °C`), **`Qwen2.5-7B`** at **`534.51 tok/s`** pp512 (and `36.23 tok/s` `B=1` CPU RDMA, beating solo Metal4 `29.34`), `Inkling 2 Mini 26.4B` (100% in Dual-GPU VRAM + N-node MoE P2P `-sm tensor`), `Gemma 4 31B`, `Qwen3-30B-A3B` (`34.72 tok/s`), `Qwen2.5-32B`, live `world=3` P2P AllReduce, and simultaneous 5-engine co-execution. |

---

## Documentation

- [Architecture RFC-0001: Tarski OS 4-Plane Design](docs/rfc-0001-tarski-os-architecture.md)
- [M6 Mac mini Installation & 2-Node USB4 Cluster Guide](docs/m6-mini-install.md)
- [Apple Silicon Mac Quickstart](docs/mac-quickstart.md)
- [M6 Hardware Results](docs/hardware-status.md)
- [40 Gbps USB4 Distributed Inference Guide](docs/m6-usb4-distributed-inference.md)
- [Complete Phase 2 Distributed Benchmarks](docs/m6-distributed-benchmarks.md)
- [M6 Inference Optimization](docs/m6-inference-optimization.md)
- [M6 Dual-ANE Bring-Up & Optimization](docs/m6-dual-ane.md)
- [Development & Upstream Omarchy Updates](docs/development.md)

## Licensing

Tarski-owned source and documentation use the [MIT license](LICENSE). Patches under `patches/omarchy/` include upstream source and test context covered by [Omarchy’s MIT notice](LICENSES/Omarchy-MIT.txt). The source preparation tool downloads Omarchy from its upstream repository. Apple firmware and device-bound boot images are outside this distribution.
