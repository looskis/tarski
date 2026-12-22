# RFC-0001: Tarski OS Architecture — Role-Adaptive Multi-Tenant Swarm OS & `tarskid` 4-Plane Fabric

- **Status:** Accepted (Decisions Locked — Ready for Stage 1 Scaffolding)
- **Baseline:** `looskis/tarski` (`4d8e8bb`)
- **Scope:** OS role model, `tarskid` daemon & crate boundaries, wire protocols, distributed CAS/CoW storage, storm-proof multi-tenant compute, auto-forming multi-OS fabric, security model, and 3-stage build plan.

Companion hardware and benchmark baselines in this repository:
- Complete Phase 2 benchmark archive: [`docs/m6-distributed-benchmarks.md`](m6-distributed-benchmarks.md)
- 40 Gbps USB4 distributed inference & driver analysis: [`docs/m6-usb4-distributed-inference.md`](m6-usb4-distributed-inference.md)
- Dual-ANE (`ane0` + `ane1`) bring-up & optimization: [`docs/m6-dual-ane.md`](m6-dual-ane.md)
- Single-node CPU/GPU/thermal optimization: [`docs/m6-inference-optimization.md`](m6-inference-optimization.md)
- Hardware qualification matrix: [`docs/hardware-status.md`](hardware-status.md)
- Existing cluster planner & Linux USB4 tuner: [`tools/tarski-cluster.py`](../tools/tarski-cluster.py)
- Current `llama.cpp` distributed patch (`fc23578`): [`patches/llama-cpp-tarski-distributed.patch`](../patches/llama-cpp-tarski-distributed.patch)

---

## 1. Executive Summary & Design Thesis

Tarski OS started by proving what Apple M6 (`Mac18,5` / `T8152` / `G18G`, 16 GiB unified RAM) hardware can actually sustain under Linux: unattended cold boot, `124.61 GB/s` Vulkan DRAM bandwidth, unprivileged Dual-ANE execution (`4,429 calls/s`), 40 Gbps USB4 (`35.8 Gbps` RX, `69–70 µs` RTT, `>707.6 GB` with `0` errors), `rxe0` RoCEv2 RDMA (`MTU 4096`), `23.3+ GiB` Dual-GPU Linux Vulkan VRAM (`gpu_mem_limit_pct=80..85`), and **`147.74 tok/s` (`conc=24`)** continuous-batching throughput on `Gemma 4 26B-A4B` (`2.59×` faster than Linux+macOS Metal4 `57.03`).

The next step is turning those lab results into an **ultra-lean, agent-centric operating system** that forms a **multi-tenant, multi-OS swarm of OS + agents** capable of running light interactive inference, high-concurrency agent swarms, heavy pooled reasoning, and bursty tool execution simultaneously — while remaining directly usable by humans on display-attached machines.

### Core Architectural Choices

1. **Role-adaptive single OS image (human-usable without paying desktop tax on workers):**
   - Minimal core (`< 500 MiB` idle RAM): Linux + systemd + Btrfs + `tarskid` + hardware watchdogs (`tarski-fan-watchdog`, `tarski-ane`) + inference/RDMA stack.
   - **Workstation role (display attached):** Launches a stripped-down Wayland/Hyprland session (decoupled from full Omarchy bloat) plus a thin **Swarm Cockpit** (jobs, permissions, live diffs/terminals/browser takeover, telemetry, unified voice/text control).
   - **Worker role (no display attached):** Skips the compositor and desktop services completely, giving ~100% of usable unified RAM/VRAM (`~11.6–12.4 GiB`/node on a 16 GiB M6) to the swarm.
2. **Single lean native daemon (`tarskid`, Rust):**
   - Compiles cleanly for Tarski Linux (`aarch64` / `x86_64`) and portable peers (`macOS aarch64`, generic Linux, x86 CUDA/Vulkan GPU servers).
   - Consolidates 4 logical planes in one `< 60 MiB` RSS daemon, delegating only privileged hardware tuning and isolated job execution to minimal helper binaries.
3. **3-plane lean distributed storage (no Ceph/Gluster RAM overhead):**
   - **CAS Object Mesh** (BLAKE3-256 chunks, zero-duplicate GGUF storage via `fallocate` + `FICLONE`/`clonefile`, streamed at multi-GB/s over 40 Gbps USB4/LAN).
   - **OS-Native CoW Workspaces** (`Btrfs` subvolumes on Tarski Linux, `APFS clonefile` on macOS) syncing only changed chunks across nodes for instant branching, cross-node build bursting, and rollback.
   - **Embedded Replicated Metadata Plane** (OpenRaft + SQLite WAL inside `tarskid`, `< 50 MiB` RAM) for durable cluster truth, keeping high-frequency telemetry and ephemeral chunk maps out of Raft.
4. **Storm-proof dual-plane distributed compute:**
   - **Elastic Multi-Tenant Inference (`tarski-inferd`):** Deduplicated resident model weights, tenant-isolated KV cache slots, weighted fair-share queueing, and capability-tier routing (`Instant` / `SwarmBatch` / `HeavyReason`).
   - **Sandboxed Execution (`tarski-execd`):** Linux namespaces + Landlock + seccomp + cgroups v2 + per-tenant `nftables` egress (Tier A) and KVM / Apple `Virtualization.framework` microVMs (Tier B).
   - **Physics-Aware Storm Backpressure (`tarski-sched`):** Real-time unified RAM/PSI, DRAM-BW, VRAM, and thermal hysteresis (`GREEN`/`YELLOW`/`ORANGE`/`RED`) that freezes/drains low-priority batch jobs *before* interactive desktops or active inference hit swap or `tarski-fan-watchdog`'s `92 °C` emergency abort.

### Explicit Non-Goals (RFC-0001)

- **No POSIX distributed shared filesystem:** Tarski will not implement CephFS/Lustre/NFSv4 distributed byte-range locking. Cross-node work uses explicit CoW workspace snapshots, delta sync, and 3-way merges.
- **No permanent fork of `llama.cpp` or Mesa/Aurora:** All changes in [`patches/llama-cpp-tarski-distributed.patch`](../patches/llama-cpp-tarski-distributed.patch) and M6 kernel/ANE patches follow an explicit upstreaming plan (§6.4).
- **No WAN-scale Raft consensus:** Clusters target `1..32` nodes over USB4/LAN (with optional WireGuard peers for remote clients or x86 GPU bursting as non-voting learners).
- **No mandatory desktop distro dependency:** Tarski removes Omarchy as a *requirement* for `tarski-core` while preserving existing repository tooling; desktop UIs (including mounting Omarchy or a minimal Wayland shell) remain optional, pluggable layers and are intentionally deprioritized until Stages 1–2 are solid.

---

## 2. System Model & Measured Hardware Physics Baseline

Every scheduling, storage, and transport boundary in this RFC is derived from measured M6 (`16 GiB`) silicon behavior documented in [`docs/m6-distributed-benchmarks.md`](m6-distributed-benchmarks.md) and [`docs/m6-usb4-distributed-inference.md`](m6-usb4-distributed-inference.md).

### 2.1 Coupled Unified-Memory & DRAM-Bandwidth Reality

On Apple M6, CPU (`2P + 4M + 6E`, SME2), G18G GPU (`Vulkan0` / `Metal4`), and Dual-ANE (`ane0` + `ane1`) share **one ~125 GB/s unified DRAM fabric** and **one 16 GiB physical RAM pool**:

| Resource / Constraint | Measured Baseline (`Mac18,5`, 16 GiB) | Architectural Implication |
| --- | --- | --- |
| Unified DRAM bandwidth | `124.61 GB/s` (`vk_bw`), `~107–120 GB/s` CPU-SME2 | Co-execution steals from the same bus: 5-engine co-run dropped 2-node LLM `conc=4` from `46.08` → `32.25` (+Dual-ANE) → `15.41 tok/s` (+`111.1 GB/s` Vulkan). Scheduler must budget **DRAM BW as a coupled node resource**. |
| Dynamic GPU VRAM heap | `/sys/devices/platform/soc/580000000.gpu/gpu_mem_limit_pct` (`50%` = `7.26 GiB` → `80–85%` = `11.6–12.4 GiB`/node) | Adjustable live with zero reboot. Worker nodes default to `80–85%` (`23.3+ GiB` Dual-GPU VRAM across 2 nodes); Workstation nodes hold `60–70%` and scale dynamically. |
| Core OS memory ceiling | Target `< 500 MiB` idle on Worker role | Every `512 MiB` wasted by the OS or storage daemon is lost KV cache capacity or forces a 26B model out of 2-node VRAM. Eliminates Ceph/Kubernetes control planes. |
| Sustained thermal envelope | `3.924 GHz` P+M / `2.940 GHz` E holds `< 80 °C` across 300 s soak; `tarski-fan-watchdog` aborts at `92 °C` (`1.44 GHz` clamp) | Scheduler must cap sustained P+M frequency at `3.924 GHz` during cluster loads and apply backpressure at `83–87 °C` — well before `92 °C`. |
| CPU governor & IRQ physics | `performance` vs `schedutil`: **`+25%`** P2P decode (`27.63` vs `20.44`); E-core NHI IRQ pinning (`5,6`) without `taskset` on `ggml-rpc-server`: **`+22.5%`** decode & `3×` tighter variance | `tarskid` must pin hardware `nhi-{tx,rx}ring*` IRQs to E-cores, **never** `taskset`-pin `ggml-rpc-server`, and toggle `performance` governor only while active distributed decode is running. |
| 40 Gbps USB4 & RDMA | Linux↔Linux `MTU 9000` → `rxe0` RoCEv2 (`MTU 4096`, `69 µs` min RTT, `3.11×` pp / `+76.7%` tg vs TCP); Linux↔macOS `MTU 1500` (`35.8 Gbps` RX / `27.7 Gbps` TX, `70 µs` RTT) | Link bring-up must negotiate peer OS before setting MTU/RDMA (`MTU 9000` + `rxe0` for Linux↔Linux, `MTU 1500` for macOS, never register `siw0` and `rxe0` simultaneously). |

### 2.2 Empirically Verified Pure-Linux Inference Engine Rules

On matched `7.3.0-1-77-ARCH` + `Mesa 27.0.0-devel` (`NV_coopmat2`, `bf16`, `fp16: dot2`, `-fa 1`):
- **Swarm continuous batching (`conc ≥ 4..24`) & heavy prefill:** Dual-GPU `Vulkan0 + Vulkan0` (`-sm layer` over `rxe0` RDMA, `gpu_mem_limit_pct=80`) — reaches **`482.13 tok/s`** pp512 and **`147.74 tok/s`** aggregate at `conc=24` on `Gemma 4 26B-A4B` (`6.94 tok/s`/user, `< 64 °C`, **`2.59×`** faster than Linux+macOS Metal4 `57.03`), amortizing Borealis's `~80 µs` per-op floor across concurrent streams.
- **Lowest-latency single-stream decode (`B=1`):** Pure Linux `CPU || CPU` P2P `-sm tensor` over `rxe0` RDMA (`36.23 tok/s` `Qwen2.5-7B`, `23.68 tok/s` `Gemma 4 26B-A4B`, `11.16 tok/s` `Inkling 2 Mini`).
- **Local interactive / light (`3B–7B`):** Solo Linux `Vulkan0` (`343.52` pp512 / `28.34` tg128 on `Qwen2.5-7B`, `96.6%` of Metal4) or `CPU-SME2` (`52.23` tg64 on `Qwen2.5-3B`), plus Dual-ANE (`/dev/accel/accel{0,1}`, `285.7 µs` / `4,429 calls/s`) for always-on auxiliary models (VAD, embeddings, classifiers) as H18G compiler operator coverage expands.

---

## 3. High-Level System Architecture & Process Boundaries

```text
+======================================================================================+
|                           TARSKI CLUSTER (2..N Heterogeneous Nodes)                  |
+======================================================================================+
|                                                                                      |
|  [Node 1: Tarski OS — Workstation Role]      [Node 2: Tarski OS — Worker Role]       |
|  Display attached -> Wayland/Hyprland        No display -> Zero compositor (<500MiB) |
|  + Swarm Cockpit (Voice / Text / HUD)        100% RAM/VRAM (~12.4 GiB) to swarm      |
|                                                                                      |
|  +-------------------------------------+     +------------------------------------+  |
|  |         tarskid (Rust, <60MiB)      |     |        tarskid (Rust, <60MiB)      |  |
|  | +----------------+ +--------------+ |     | +----------------+ +-------------+ |  |
|  | | 4. Auth & Jobs | | 3. Net/Fabric|<======>| | 3. Net/Fabric  | | 4. Auth/Jobs| |  |
|  | +----------------+ +--------------+ |     | +----------------+ +-------------+ |  |
|  | | 1. CAS + CoW   | | 2. Sched /   | |     | | 1. CAS + CoW   | | 2. Sched /  | |  |
|  | |    + OpenRaft  | |  Infer/Exec  | |     | |    + OpenRaft  | |  Infer/Exec | |  |
|  | +----------------+ +--------------+ |     | +----------------+ +-------------+ |  |
|  +--------+-------------------+--------+     +--------+-------------------+-------+  |
|           |                   |                       |                   |          |
|    Btrfs Subvols        Subprocess Workers     Btrfs Subvols        Subprocess Workers|
|    + NVMe CAS           - llama-server         + NVMe CAS           - ggml-rpc-server|
|    (1x GGUF copy)       - ggml-rpc-server      (1x GGUF copy)       - tarski-exec    |
|                         - tarski-exec (TierA/B)                     - KVM microVMs   |
+======================================================================================+
         ^                                                  ^
         | 40 Gbps USB4 (rxe0 RoCEv2 MTU 4096 / kTLS TCP)   | LAN / WireGuard (mTLS)
         v                                                  v
  [Peer: macOS M-series (tarskid)]                 [Peer: x86 Linux GPU Server (tarskid)]
  APFS clonefile + Metal4/MLX + Seatbelt/VZ        Btrfs/Reflink + CUDA/Vulkan + KVM
```

### 3.1 Single Daemon with Narrow Privilege Separation

All four planes run inside a **single `tarskid` binary** to keep idle RSS `< 60 MiB`, eliminate cross-daemon IPC serialization on hot scheduling paths, and ship one portable artifact across Tarski Linux, generic Linux, and macOS.

To preserve least privilege without multiplying long-lived daemons, `tarskid` uses two narrow, short-lived helper boundaries on Linux:
1. **`tarskid` main process (`tarski` service user):** Runs QUIC/mTLS networking, OpenRaft/SQLite metadata, CAS server/client, scheduler, inference supervisor, and local API socket (`/run/tarski/tarskid.sock`). Holds **no** unrestricted `root` privileges for untrusted tenant payload parsing.
2. **`tarski-sys-helper` (tiny privileged helper or narrowly scoped `CAP_NET_ADMIN` + sysfs writer via Unix socket):** Strictly validates and applies allowlisted host hardware operations only: USB4 `/30` IP/MTU/route updates, `rdma_rxe` link attach, `/proc/irq/*/smp_affinity_list` for `nhi-*` IRQs, `cpufreq` governor/ceiling writes, `gpu_mem_limit_pct`, and per-tenant `nftables` sandbox rules.
3. **`tarski-exec-init` (per-job child launcher):** Forked per sandboxed tool invocation to establish namespaces, bind-mount CoW workspace, install Landlock + seccomp-bpf filters, enter the job's cgroup v2 slice, drop all capabilities, and `execve` the tenant command (or launch a KVM microVM).

### 3.2 Cargo Workspace Layout (Stage 1 Ready)

```text
tarskid/                         # Rust Cargo workspace (introduced in Stage 1)
├── Cargo.toml
├── crates/
│   ├── tarski-proto/            # Canonical IDs, Protobuf schemas, wire framing, capability token types
│   ├── tarski-auth/             # Ed25519 Cluster CA, mTLS 1.3 cert lifecycle, attenuated capability verifier
│   ├── tarski-meta/             # Embedded OpenRaft + SQLite WAL durable state machine (<50 MiB RSS)
│   ├── tarski-net/              # USB4 udev/Netlink auto-config, /30 + daisy routes, rxe0, QUIC/kTLS mux
│   ├── tarski-telemetry/        # PSI, unified RAM, gpu_mem_limit_pct, macsmc_hwmon, USB4/RDMA counters
│   ├── tarski-cas/              # BLAKE3 chunk store, FastCDC, zero-dup GGUF blob pool, P2P bulk sync
│   ├── tarski-ws/               # WorkspaceBackend trait: Btrfs (Linux), APFS clonefile (macOS), Reflink
│   ├── tarski-infer/            # [Stage 2] Capability-tier router, KV slot isolator, llama.cpp/MLX/ANE supervisor
│   ├── tarski-exec/             # [Stage 2] Tier A (ns+Landlock+seccomp+cgroup+nft) & Tier B (KVM/VZ) runner
│   └── tarski-sched/            # [Stage 2] Physics-aware admission & 4-state storm backpressure controller
├── bin/
│   ├── tarskid/                 # Main daemon binary
│   ├── tarski/                  # Thin CLI client (cluster, cas, ws, job, status, infer, exec)
│   ├── tarski-sys-helper/       # Minimal allowlisted Linux net/sysfs/nftables helper
│   └── tarski-exec-init/        # Minimal sandbox/microVM init wrapper
└── tests/                       # Multi-node loopback / two-node integration harnesses
```

---

## 4. Wire Protocols & 3-Channel Transport Architecture

A single transport cannot simultaneously provide zero head-of-line blocking for cluster control, 35+ Gbps bulk GGUF streaming, and `69 µs` AllReduce latency. `tarskid` explicitly separates traffic across **three authenticated channels**:

| Channel | Protocol & Port / ALPN | Traffic Carried | Performance & Trust Model |
| --- | --- | --- | --- |
| **1. Control & Metadata** | **QUIC (TLS 1.3 mTLS)**, UDP `:7420`, ALPN `tarski-ctrl/1`, Protobuf length-prefixed frames | Raft RPCs, telemetry heartbeats/deltas, job DAG mutations, capability revocation epochs, workspace manifest & missing-chunk negotiation | Multiplexed independent streams (heartbeats never stall behind bulk transfers); seamless connection migration across USB4 ↔ LAN ↔ WireGuard. |
| **2. CAS Bulk Data** | **TCP + TLS 1.3 (Linux `kTLS` + `sendfile`/`splice`)**, TCP `:7421`, ALPN `tarski-cas/1` *(falls back to QUIC stream over NAT/WAN)* | 4 MiB GGUF blob chunks, FastCDC workspace chunk streams, microVM rootfs images | Saturates 40 Gbps USB4 (`27–35.8 Gbps` kernel TCP path vs userspace UDP crypto bottleneck on ARM64); per-chunk BLAKE3 verified end-to-end. |
| **3. Inference Collective** | **Managed `ggml-rpc` sockets** (`rxe0` RoCEv2 MTU 4096 on Linux↔Linux USB4; tuned TCP MTU 1500 on Linux↔macOS/LAN), TCP/RDMA `:50052..50099` | Tensor-parallel P2P AllReduce (`-sm tensor`) and layer-parallel activations (`-sm layer`) | Zero-TLS overhead on **direct physical USB4 links** or **WireGuard-encapsulated LAN links**; dynamically allowlisted per active job in host `nftables`/PF to prevent unauthorized access; never exposed to tenant job sandboxes. |

### 4.1 Local Control & Agent API

- Local clients (`tarski` CLI, Swarm Cockpit, local agents, voice pipeline) talk to `tarskid` over a Unix domain socket (`/run/tarski/tarskid.sock` on Linux, `~/Library/Application Support/Tarski/tarskid.sock` on macOS) speaking gRPC/HTTP2 (plus an OpenAI-compatible HTTP endpoint on loopback/Unix socket for drop-in agent frameworks).
- Every request carries either a human mTLS/peer-cred identity (`SO_PEERCRED` mapped to a tenant user) or an **attenuated Capability Token** (§8.1).

### 4.2 Core Wire Identifiers & Canonical Schemas (`tarski-proto`)

- `NodeId`: 32-byte Ed25519 public key (displayed as `node_<base32_prefix>`).
- `TenantId`: 16-byte UUIDv7 (human-aliased, e.g. `personal`, `team-ml`).
- `JobId` / `WorkspaceId` / `SnapId`: 16-byte UUIDv7.
- `Digest`: 32-byte **BLAKE3-256** hash (`b3:<hex>`).

Core RPC service groups over `tarski-ctrl/1`:
1. `FabricService`: `LinkHello` (link-local USB4 bootstrap), `EnrollNode`, `PeerStateGossip`, `RouteSync`.
2. `MetaService`: `RaftAppendEntries`, `RaftVote`, `RaftInstallSnapshot`, `ReadState`.
3. `CasService`: `StatDigests` (batch existence check / bloom filter sync), `AnnounceBlobs`, `RequestPull` (returns bulk stream token for `tarski-cas/1`).
4. `WorkspaceService`: `Create`, `Fork`, `Snapshot`, `Diff`, `SyncDelta`, `Merge`.
5. `JobService`: `CreateJob`, `AmendJob`, `StreamEvents`, `RequestApproval`, `ResolveApproval`, `RevokeEpoch`.
6. `ComputeService` (Stage 2): `ReserveInference`, `InferStream`, `SubmitExec`, `ExecAttach` (PTY/browser stream), `PreemptJob`.

---

## 5. Plane 1 — Distributed Storage Architecture

Heavy distributed filesystems (Ceph OSDs/MONs) consume several GiB of RAM per node — unacceptable on a 16 GiB unified-memory M6 mini. Tarski uses **three minimal, composable planes**.

### 5.1 Content-Addressed Object Mesh (CAS)

#### On-Disk Layout (`/var/lib/tarski/` on Linux; `~/Library/Application Support/Tarski/` on macOS)

```text
/var/lib/tarski/
├── identity/                    # 0700: node Ed25519 key, mTLS cert, Cluster CA bundle
├── meta/
│   ├── meta.db                  # SQLite WAL (cache_size=-8000 -> 8 MiB max)
│   └── raft/                    # OpenRaft segmented log + compacted snapshots
├── cas/
│   ├── blobs/<aa>/<b3_manifest>.blob   # Contiguous large immutable blobs (GGUFs, rootfs)
│   ├── chunks/<aa>/<bb>/<b3_chunk>     # FastCDC workspace chunks (or packfiles for <64 KiB)
│   └── manifests/<aa>/<b3_manifest>.cbor
├── models/
│   └── <model_slug>.gguf        # Reflinked (FICLONE / clonefile) view -> cas/blobs/ (0 extra blocks)
└── workspaces/                  # Dedicated Btrfs subvolume mount on Linux; APFS dir on macOS
    └── tenants/<tenant_id>/<ws_id>/
        ├── live/                # Mutable Btrfs subvolume / APFS directory
        └── snaps/<snap_id>/     # Read-only Btrfs snapshot / read-only APFS clone
```

#### Zero-Duplication GGUF Storage & P2P Streaming

`llama.cpp` requires a contiguous `mmap`-able file path, while naive chunk stores duplicate 16 GiB models into both chunks and a materialized file (32 GiB wasted). Tarski avoids this completely:

1. **Chunked Manifest Over Contiguous Blob:** Every GGUF or VM rootfs image is indexed into fixed **4 MiB** BLAKE3-256 chunks recorded in a signed/verified `BlobManifest`, while stored on disk as a **single contiguous file** (`cas/blobs/<manifest_b3>.blob`).
2. **Zero-Copy Materialization:** Tenant/model views under `models/` are created via `FICLONE` (Btrfs) or `clonefile(2)` (APFS) — **1× NVMe footprint** even when 10 tenants share `Gemma 4 26B-A4B` (`15.77 GiB`).
3. **Parallel Resumable Pull at Line Rate:** When Node B lacks a GGUF, it preallocates (`fallocate`) a staging blob file, queries peers via `CasService::StatDigests`, and pulls missing 4 MiB ranges over `tarski-cas/1` (`kTLS` + `sendfile`). Each 4 MiB chunk is BLAKE3-verified in memory before `pwrite` to its exact offset; on completion, the blob is `fsync`ed and atomically renamed into `cas/blobs/`. At `3.5–4.4 GB/s` over 40 Gbps USB4, a `15.77 GiB` model transfers in `~4–5 s` (vs `~25 s` cold RPC repack).
4. **NVMe Cache Eviction:** Unpinned blobs follow size-aware LRU eviction gated by a configurable NVMe high-watermark (default `80%` disk usage), never evicting blobs referenced by an active resident inference pool or active workspace snapshot.

### 5.2 OS-Native Copy-on-Write Workspaces (`tarski-ws`)

Every agent task operates inside an isolated CoW workspace exposing one uniform cross-OS API:

| Operation | Tarski Linux (`BtrfsBackend`) | macOS Peer (`ApfsBackend`) | Generic Linux (`FallbackBackend`) |
| --- | --- | --- | --- |
| `create` / `fork` | `BTRFS_IOC_SUBVOL_CREATE` / `SNAP_CREATE_V2` (`< 5 ms`, O(1) metadata) | `clonefile(2)` on directory (`< 10 ms`, O(1) CoW) | `FICLONE` reflink copy or OverlayFS upperdir over read-only base |
| `snapshot` | Read-only Btrfs snapshot (`BTRFS_SUBVOL_RDONLY`) + Merkle manifest | Read-only APFS `clonefile` (`chmod -R a-w`) + Merkle manifest | Immutable reflink snapshot + Merkle manifest |
| `diff(snap_a, snap_b)` | Fast changed-path scan via Btrfs `transid` generation (`SEARCH_V2`) + BLAKE3 on modified files | `fsevents` / `(mtime, size, inode)` walk + BLAKE3 | `(mtime, size, inode)` walk + BLAKE3 |
| `sync(ws, peer_node)` | Chunk only changed files via FastCDC (`64 KiB–1 MiB`, avg `256 KiB`), negotiate missing chunks over `tarski-ctrl/1`, stream delta over `tarski-cas/1`, hydrate on peer from shared `parent_snap` | Identical wire protocol; hydrates via APFS `clonefile` of `parent_snap` + delta write | Identical wire protocol |
| `merge(src, dst)` | 3-way merge against common ancestor snapshot (`LCA`): clean non-overlapping edits auto-apply into a new snapshot; conflicting paths return structured `MergeConflict` (never silently clobber) | Identical | Identical |
| `rollback` | Atomic pointer flip to prior `snap_id` + `SNAP_DESTROY_V2` of failed fork | Atomic pointer flip + `rm -rf` of failed fork | Atomic pointer flip + delete upperdir |

**Cross-Node Build Burst Example:** An agent on Workstation Node 1 modifies 14 Rust source files inside a 2 GiB repository and bursts `cargo test` onto headless Worker Node 2:
1. `snapshot(ws_1)` takes `< 5 ms`; Btrfs `transid` identifies only the 14 modified files.
2. FastCDC hashes only those files (`~200 KiB` of new chunks), sends the delta manifest to Node 2, and streams missing chunks over USB4 in `< 5 ms`.
3. Node 2 clones its cached `parent_snap` Btrfs subvolume (`< 5 ms`), writes the 14 files, executes `cargo test` inside `tarski-execd`, snapshots test logs/artifacts, and syncs only changed outputs back.

### 5.3 Tiny Replicated Metadata Plane (`tarski-meta`)

- **Engine:** Embedded **OpenRaft** replicating a deterministic SQLite WAL state machine inside `tarskid`.
- **Memory Budget (`< 50 MiB` RSS hard ceiling):**
  - `PRAGMA cache_size = -8000` (8 MiB page cache cap), `PRAGMA journal_mode = WAL`, `PRAGMA synchronous = NORMAL` (durability guaranteed by Raft log `fsync` + quorum).
  - Raft log compacted to a compressed SQLite snapshot every `2,000` entries or `16 MiB`.
- **Quorum Topology (Voter vs Learner):**
  - Single-node deployments boot as a 1-node Raft voter with zero external setup.
  - Multi-node clusters promote up to `3` (or `5` for `≥ 7`-node clusters) always-on wired/USB4 nodes (preferring Tarski Linux native nodes) to **Voters**.
  - Transient laptops, sleeping workstations, and WAN peers join as **Learners**: they receive low-latency replicated reads locally without ever risking quorum loss when unplugged or suspended.
- **Strict Separation of Durable vs Soft State (Prevents Raft Bloat & SSD Wear):**
  - **Stored in Raft:** Cluster membership & CA cert serials, `tenants` & quotas, `capability_revocations` (revocation epochs), `jobs` & append-only job event logs, `workspaces` & canonical `snap_id → manifest_b3` pointers, pinned model catalog.
  - **Kept OUT of Raft (QUIC Gossip / Soft State):** Sub-second telemetry (PSI, temps, VRAM, fan RPM, RTT), ephemeral per-node CAS chunk inventory (synced via compact BLAKE3 bloom filters on peer connect + incremental `AnnounceBlobs`), live inference slot assignments.

---

## 6. Plane 2 — Distributed Compute Architecture

### 6.1 Multi-Tenant Elastic Inference Plane (`tarski-inferd`)

Agents never specify raw `--rpc` IPs, `-sm` flags, or `-ub` overrides. They request a **capability tier**:

| Capability Tier | Target Latency / Use Case | Default Execution Topology (Tarski M6 Cluster) |
| --- | --- | --- |
| `Tier::Instant` | Interactive chat, voice VAD/ASR, embeddings, fast tool routing (`< 100 ms` TTFT) | Local solo `3B–8B` (`Vulkan0 NV_coopmat2` `343.5 pp / 28.3 tg` or `CPU-SME2` `52.2 tg` on 3B) + Dual-ANE (`/dev/accel/accel{0,1}`, `285.7 µs`) for always-on auxiliary models. Reserved headroom on Workstation nodes. |
| `Tier::SwarmBatch` | High-concurrency parallel agent swarms (`conc = 4..24`), bulk summarization, parallel code search | **Dual-GPU Linux `Vulkan0 + Vulkan0` `-sm layer` over `rxe0` RDMA** (`gpu_mem_limit_pct=80`, `147.74 tok/s` at `conc=24` on `Gemma 4 26B-A4B`, `< 64 °C`), plus any LAN macOS Metal4 or x86 CUDA peers. |
| `Tier::HeavyReason` | Deep single-stream reasoning (`B=1`), `26B–70B+` dense/MoE models exceeding single-node RAM | Pure Linux `B=1` low-latency decode: **`CPU || CPU` P2P `-sm tensor` over `rxe0` RDMA** (`23.68–36.23 tok/s`); `N`-node daisy-chain symmetric `1/N` P2P `-sm tensor` (omitting `-ts`) for `30B–70B+` or `Inkling 2` MoE TP. |

#### Built-In Model Profile Registry (Supersedes `tools/tarski-cluster.py`)

`tarski-inferd` carries verified hardware-specific profiles so scheduling never triggers empirically documented regressions:
- `gemma4`: `-fa on`, symmetric `1/N` (no `-ts` — preserves power-of-2 tile alignment, avoiding `-35%` decode loss), `TARSKI_RPC_PACK=1`, `TARSKI_RPC_UMA_CPU_ADD=1` (Vulkan TP), `0.8 GiB` mirrored overhead budget; auto-selects Dual-GPU Vulkan `-sm layer` for `SwarmBatch` and `CPU || CPU` `-sm tensor` for `B=1` Linux decode.
- `inkling2`: `-fa off` (prevents `5×` relative-bias prefill regression), `-b 256 -ub 64` (prevents `-ub 256` L2/RAM spill), `TARSKI_RPC_PACK=1`, `1.1 GiB` mirrored overhead budget.
- Process invariants enforced automatically: **one `ggml-rpc-server` process per rank** (avoids single-threaded `comm_init` serialization), bound to the node's **real mesh/USB4 IP** (never `127.0.0.1`), and **never `taskset`-pinned** (only USB4 NHI IRQs are pinned to E-cores).

#### Multi-Tenant Residency, KV Cache Isolation & Fair-Share Queueing

1. **Deduplicated Weight Residency:** A resident model pool (`(model_b3, topology)`) is shared across all authorized tenants — 10 tenants running agents on `Gemma 4 26B-A4B` consume **1× model weight RAM/VRAM**, not 10×.
2. **Strict Tenant KV Slot Isolation:**
   - Each continuous-batching slot in `llama-server` holds a lease bound to `(tenant_id, session_id)`.
   - Prefix KV cache reuse is **strictly intra-tenant**.
   - Before reassigning any KV slot to a different `tenant_id`, `tarski-inferd` explicitly erases the slot (`/slots/{id}?action=erase`) and waits for acknowledgement, preventing cross-tenant prompt/context bleed.
3. **Weighted Deficit Round-Robin (DRR) Queue:**
   - Priority classes: `P0 Interactive (human voice/text)` > `P1 Foreground Agent` > `P2 Swarm Batch` > `P3 Background`.
   - Within a priority class, tenants are scheduled via token-weighted DRR against their configured quota so a 24-agent swarm from Tenant A cannot starve Tenant B's interactive session.
4. **Heterogeneous Backend Adapters:** Uniform internal `InferBackend` adapter wrapping `llama.cpp` (`llama-server` + `ggml-rpc-server` on Linux/macOS/CUDA), optional `mlx_lm.server` on macOS Apple Silicon peers, and future H18G Dual-ANE subgraph runners on `/dev/accel/accel{0,1}`.

### 6.2 Sandboxed Execution Plane (`tarski-execd`)

Heavy tool execution (builds, test suites, browsers, linters, arbitrary scripts) is scheduled onto nodes with spare RAM, DRAM-BW, and thermal headroom — preferring headless Workers away from interactive Workstations and active inference ranks.

#### Defense-in-Depth Isolation Matrix

| Platform | Tier A — Standard Sandbox (`< 20 ms` cold start, same-tenant / vetted tools) | Tier B — Hardened MicroVM (`~150–400 ms` start, untrusted code / cross-tenant workloads) |
| --- | --- | --- |
| **Tarski Linux (Native)** | Unprivileged user/mount/PID/IPC/UTS/net namespaces + CoW Btrfs workspace bind-mount + read-only CAS toolchain mounts + **Landlock LSM** (FS + TCP rules) + **seccomp-bpf** default-deny filter + **cgroups v2** (`memory.high`, `memory.max`, `cpu.weight`, `pids.max`, `io.weight`) + per-job `veth` with **per-tenant `nftables` egress policy** | **KVM MicroVM** via a pluggable `MicroVmBackend` trait — initially **`cloud-hypervisor`** (aarch64/x86_64) booting minimal hardened kernel + read-only CAS erofs/squashfs rootfs + `virtio-fs` / `virtio-blk` CoW workspace + isolated TAP/nftables egress, leaving the door open to a custom Rust KVM VMM later when tighter boot/memory control is warranted. Zero shared host kernel surface. |
| **macOS Peers** | **Seatbelt** sandbox profile + APFS `clonefile` workspace + egress HTTP/SOCKS proxy *(explicitly tagged as softer isolation than Linux Landlock/cgroups/netns)* | Apple **`Virtualization.framework` Linux MicroVM** booting the same CAS Linux rootfs + virtio-fs workspace + isolated virtual NIC. |

**Mandatory Network Isolation Invariant (All Tiers):** Every sandboxed execution job starts **default-deny egress** and is unconditionally blocked at `nftables`/PF from reaching cluster USB4 subnets (`10.42.0.0/16`), `tarskid` control/CAS ports (`:7420`, `:7421`), and `ggml-rpc` ports (`:50052..50099`). Outbound internet/LAN destinations are permitted *only* if granted by the job's Capability Token (enforced via tenant-scoped DNS-aware egress proxy or resolved IP allowlist).

### 6.3 Physics-Aware Storm Backpressure (`tarski-sched`)

To survive a concurrent multi-tenant "compute storm" on 16 GiB unified-memory nodes without OOM kills, swap thrashing, or `92 °C` thermal cliffing, every node runs a local 250 ms feedback loop feeding cluster placement.

#### Node Telemetry Vector (`tarski-telemetry`)

- **Linux:** `/proc/pressure/memory` (`some`/`full` `avg10`), `/proc/meminfo` (`MemAvailable`), `/sys/devices/platform/soc/580000000.gpu/gpu_mem_limit_pct` & DRM memory stats, `macsmc_hwmon` / thermal zones (CPU, GPU, VRM, NVMe °C, `fan1_input`/`fan1_target`), `/sys/class/net/thunderbolt*` carrier/speed/errors/drops, `rxe0` link state.
- **macOS:** `vm_statistics64` available/compressor pressure, Metal recommended working set size, `NSProcessInfoThermalState`, interface stats.

#### 4-State Hysteresis Controller

| State | Entry Triggers (any) | Automated Local & Cluster Actions |
| --- | --- | --- |
| **`GREEN`** | `psi_mem_some < 5%`, `avail > 2.0 GiB`, `max_temp < 78 °C` | Full admission. Set `cpufreq` governor to `performance` (with sustained `3.924 GHz` P+M ceiling) *only* while distributed inference is active; relax to `schedutil` when idle. Maintain role-appropriate `gpu_mem_limit_pct` (`80–85` Worker, `60–70` Workstation). |
| **`YELLOW`** | `psi_mem_some 5–20%`, `avail 1.0–2.0 GiB`, or `max_temp 78–83 °C` | Stop admitting new `P2/P3` exec jobs locally (steer to cooler/freer peers). Clamp local batch cgroup `cpu.weight` and lower `memory.high` to trigger early page reclaim. |
| **`ORANGE`** | `psi_mem_full > 2%`, `avail < 1.0 GiB`, or `max_temp 83–87 °C` | **Freeze (`cgroup.freeze = 1`)** or snapshot-checkpoint & migrate `P3` (then `P2`) exec sandboxes. Shed queued `P2/P3` inference requests to peer nodes. Evict idle resident models after grace window. **Protects Workstation UX & `P0/P1` inference before swap or `92 °C` watchdog abort.** |
| **`RED`** | `max_temp ≥ 88 °C`, `avail < 512 MiB`, `tarski-fan-watchdog` clamp detected, or RDMA link flap | Drain all non-`P0` local jobs immediately, drop to `schedutil`, mark node `unschedulable` in gossip. Hysteresis exit requires `max_temp < 74 °C` and `avail > 2.0 GiB` continuously for `15 s`. |

*Safety Invariant:* `tarski-fan-watchdog` remains an independent root-only hardware safety daemon (`92 °C` emergency abort); `tarskid` never disables or overrides it and instead treats any watchdog intervention as an immediate `RED` signal.

#### Coupled Unified DRAM-Bandwidth Budgeting

Because 5-engine co-execution demonstrated that `111 GB/s` GPU memory streaming cuts concurrent CPU/distributed decode by `67%`, `tarski-sched` assigns each node a `100`-point `dram_bw_budget`:
- `SwarmBatch` GPU rank: `75 pts` | `HeavyReason` TP rank: `70 pts` | Local `Instant` 7B inference: `40 pts` | Dual-ANE aux pipeline: `15 pts` | Heavy compile/link/test sandbox: `30 pts`.
- Placement prefers nodes where `used_dram_bw + job_cost ≤ 100`, preventing batch tool runs from silently collapsing active inference decode on the same M6 DRAM bus.

### 6.4 Upstreaming Strategy (Avoid Permanent Forks)

To eliminate long-term rebase burden, [`patches/llama-cpp-tarski-distributed.patch`](../patches/llama-cpp-tarski-distributed.patch) (475 LOC) is decomposed into four small, independent upstream PRs to `ggml-org/llama.cpp` during Stage 2:
1. **PR-1 (`src/llama-arch.cpp`, `src/llama-model-loader.cpp`):** Inkling 2 tensor op typing (`GGML_OP_PAD` / `GGML_OP_MUL`) + loader `GGML_OP_PAD` test.
2. **PR-2 (`src/llama-arch.cpp`, `src/llama-model.cpp`, `src/llama-context.cpp`):** Inkling 2 MoE `-sm tensor` FFN sharding & `-fa off` allowance.
3. **PR-3 (`ggml/src/ggml-rpc/ggml-rpc.cpp`):** Vulkan async P2P AllReduce `state.ar_ctx` tensor-lifetime bugfix + `UMA_CPU_ADD` + full-duplex `≤ 64 KiB` exchange.
4. **PR-4 (`ggml/src/ggml-rpc/ggml-rpc.cpp`, `transport.cpp`):** `TARSKI_RPC_PACK` small-header coalescing, Linux `TCP_QUICKACK` + `SO_BUSY_POLL`, and `world >= 3` P2P AllReduce.

Similarly, M6 kernel additions (`apple,t8152-clpc` in `apple_clpc_gpu_get()`, `ane_h18` `FOP_UNSIGNED_OFFSET` + dual-engine DT/DART support) track upstream `aurora-silicon/linux` and `omarchy-ane` rather than maintaining a private kernel fork indefinitely.

---

## 7. Plane 3 — Auto-Forming Multi-OS Fabric (`tarski-net`)

Plugging a passive 40 Gbps USB4 cable between two Tarski M6 minis — or starting `tarskid` on a macOS laptop or x86 GPU server on the LAN — must form a secure, tuned cluster automatically, retiring manual invocations of [`tools/tarski-cluster.py`](../tools/tarski-cluster.py).

### 7.1 Zero-Trust Cluster Enrollment

1. **Cluster Bootstrap:** `tarski cluster init` generates an Ed25519 Cluster Root CA, creates a short-lived mTLS leaf cert for Node 1 (`24 h` TTL, auto-renewed by Raft CA leader), and initializes the 1-node Raft store.
2. **Peer Join:** `tarski cluster token` mints a short-lived single-use enrollment token (`tarski_join_<cluster_fp>_<secret>`). Running `tarski join <token>` on Node 2 (over LAN, WireGuard, or newly plugged USB4 link-local) authenticates the CSR against the Cluster CA and issues Node 2's mTLS certificate.
3. **Physical USB4 Zero-Trust Rule:** Plugging an unrecognized machine into a USB4 port permits *only* link-local `LinkHello` discovery inside a firewalled state. Until mTLS validates a peer certificate signed by the Cluster CA, no `/30` cluster routes, RDMA links, CAS streams, or `ggml-rpc` ports are opened.

### 7.2 Plug-and-Play USB4 Bring-Up & Peer-Aware Tuning (Linux)

```text
  USB4 Cable Plugged -> udev / Netlink (thunderboltX UP)
                             │
                             ▼
             IPv6 Link-Local Signed LinkHello
        { node_id, cluster_id, os_kind, rdma_caps }
                             │
             ┌───────────────┴───────────────┐
             ▼                               ▼
     Cluster CA mTLS OK?              Unknown Peer -> Hold in
             │ YES                    Pending-Approval (Cockpit/CLI)
             ▼
    Deterministic /30 Subnet Allocation (10.42.<hop>.{1,2}/30)
    (lower NodeId = .1, higher NodeId = .2; recorded in Raft)
             │
             ├── Both Linux + rdma_rxe ──► MTU 9000 + rdma link add rxeX (MTU 4096)
             │                             (assert siw NOT bound to same netdev)
             └── Either Peer macOS     ──► MTU 1500 (bridge0 compatibility)
                             │
                             ▼
    Apply verified Linux tuning via tarski-sys-helper:
      • Pin nhi-{tx,rx}ring* IRQs (parsed from /proc/interrupts) to E-cores
      • busy_poll=50, busy_read=50, tcp_low_latency=1, r/wmem_max=16777216
      • If N >= 3: ip_forward=1 + propagate bidirectional next-hop routes
```

### 7.3 Multi-Transport Preference & Seamless Failover

Every peer maintains an ordered transport table:
1. `USB4-RDMA` (`rxe0` RoCEv2, `69 µs` RTT, `30+ Gbps`)
2. `USB4-TCP` (`70–129 µs` RTT, `27–35.8 Gbps`)
3. `LAN` (10GbE / 1GbE local network)
4. `WireGuard` (WAN / remote laptop / cloud x86 GPU burst peer)

- Control plane (`tarski-ctrl/1`) and CAS (`tarski-cas/1`) automatically prefer the highest-ranked healthy transport and migrate seamlessly if a USB4 cable is disconnected while LAN remains up.
- Inference collectives (`tarski-inferd`) bind explicitly to the selected high-speed fabric and cleanly fail over or drain on link loss (§10.1).

### 7.4 Heterogeneous Peer Capability Advertisement (`NodeProfile`)

Each node publishes its live capabilities on join:
- `os`: `tarski-linux | linux | macos`
- `arch`: `aarch64 | x86_64`
- `engines`: `[CpuSme2, VulkanG18G, DualAne, Metal4, Cuda, VulkanGeneric]`
- `usable_ram_gib`, `vram_gib`, `cow_fs` (`Btrfs | Apfs | Reflink | Copy`), `sandbox_tiers` (`[TierA, TierB]`), `role` (`workstation | worker`), `display_attached`.

---

## 8. Plane 4 — Multi-Tenant Identity, Durable Jobs & Human Control Plane

### 8.1 Cryptographic Multi-Tenant Identity & Capability Tokens

- **Tenant Boundary:** Every human user, agent session, workspace, CAS quota, egress policy, and KV slot lease belongs to a `TenantId`.
- **Attenuated Capability Tokens:** When a human starts a job (or an orchestrator agent delegates a sub-task to a worker agent), `tarskid` mints a compact Ed25519-signed capability token whose permissions can only be **narrowed**, never widened:

```json
{
  "tid": "tenant_01j...",
  "jid": "job_01j...",
  "sub": "agent_coder_04",
  "ws": [{ "id": "ws_01j...", "mode": "rw" }],
  "infer": { "tiers": ["instant", "swarm_batch"], "max_tokens": 250000 },
  "exec": {
    "min_sandbox": "tier_a",
    "egress_allow": ["github.com:443", "crates.io:443"],
    "max_wall_s": 600
  },
  "human_gates": ["git_push", "workspace_merge_main", "egress_new_domain"],
  "rev_epoch": 14,
  "exp": 1798000000
}
```

- **Instant Mid-Flight Revocation:** Revoking a job or agent increments `rev_epoch` in Raft and broadcasts a high-priority QUIC control frame (`< 100 ms` cluster-wide). Receiving nodes immediately freeze/kill matching `tarski-execd` cgroups/VMs and reject in-flight/new `tarski-inferd` calls carrying the invalidated token.

### 8.2 Unified Durable Job DAG (Voice + Text + CLI + Cockpit)

Directly implementing Tarski's founding product workflow ([`docs/development.md`](development.md)): *submit a job by voice, amend it by text, survive a daemon/node restart, inspect permissions and diffs, and receive one coherent result.*

- Every job is stored in `tarski-meta` as an **append-only event log**:
  `JobCreated` → `AmendmentAppended(channel=voice|text|cli|cockpit)` → `StepDispatched(node_id)` → `WorkspaceSnapshotted(snap_id)` → `ApprovalRequested(action, diff_ref)` → `ApprovalResolved(allow|deny)` → `ArtifactPublished(b3_digest)` → `JobFinished(status)`.
- Because voice transcripts, text follow-ups, CLI commands, and Swarm Cockpit actions all append to and subscribe to the **same `JobId` event stream**, switching devices or restarting `tarskid` never loses context or splits a job in two.

---

## 9. Role-Adaptive Single OS Image & Omarchy Decoupling

One Tarski OS image installs on every Apple M6 node; hardware state decides whether a desktop starts.

| Aspect | **Worker Role** (No Display Attached) | **Workstation Role** (Display Attached) |
| --- | --- | --- |
| Detection | `tarski-role-detect.service` sees all `/sys/class/drm/card*-*/status != connected` (or `/etc/tarski/role=worker`) | Any DRM connector `connected` (or `/etc/tarski/role=workstation`) |
| Idle RAM target | **`< 500 MiB`** (no Wayland, no Hyprland, no desktop daemons/audio) | `~900–1,200 MiB` (stripped Hyprland + thin Swarm Cockpit + audio/voice) |
| Default `gpu_mem_limit_pct` | **`80–85%`** (`11.6–12.4 GiB` Vulkan VRAM on 16 GiB M6) | `60–70%` (`~8.7–10.2 GiB`, dynamically raised when idle/locked) |
| Always-on services | `tarskid`, `tarski-fan-watchdog`, `tarski-ane`, `tarski-perf`, SSH | Above + stripped Wayland/Hyprland session + **Swarm Cockpit** + local voice VAD/ASR |
| Hot-plug display behavior | Plugging a monitor triggers an on-demand Workstation transition after safely draining excess Vulkan VRAM down to Workstation budget | Unplugging / locking display can optionally cede desktop VRAM back to the swarm (`tarski role cede`) |

### Swarm Cockpit (Stage 3, Thin Native/Web HUD)

Scoped strictly to tenant-authorized jobs across the entire cluster:
- **Job Stream:** Unified voice/text timeline, live status across all nodes, one-keystroke follow-up/cancel.
- **Permission Gates:** Mid-flight approval/revocation cards for `human_gates` actions (`git_push`, new egress domain, workspace merge) with inline CoW diff preview.
- **Interactive Takeover:** One-click attach to any sandboxed agent's PTY terminal or headless browser stream (even when executing on Node 2..N).
- **Physics Telemetry Strip:** Live per-node RAM/PSI, VRAM heap, SoC/VRM temp, fan RPM, USB4/RDMA link rate, and active inference tier load.

### Omarchy Decoupling & Pluggable UI Path

Today [`upstream/omarchy.json`](../upstream/omarchy.json), [`tools/omarchy.py`](../tools/omarchy.py), and `patches/omarchy/` remain intact and preserved. Going forward (deferred to Stage 3 so Stages 1–2 focus on core systems, not UI), Tarski splits cleanly into:
- **`tarski-core` (standalone mandatory base):** Minimal Arch ARM / Linux `7.3+` + Btrfs + systemd + `tarski-fan-watchdog` + `tarski-ane` + `tarskid` + Mesa/Vulkan/`llama.cpp`/RDMA. **No requirement on Omarchy or any desktop environment** — headless Workers boot directly into `< 500 MiB` idle RAM.
- **Pluggable UI / Workstation layer (optional, user-mounted):** Users who attach a display and want an interactive desktop can optionally mount a UI layer onto `tarski-core` — whether a minimal Wayland/Hyprland + Swarm Cockpit session or a full Omarchy desktop — without coupling cluster/daemon functionality to that UI choice.

---

## 10. Failure Modes, Security Threat Model & Operational Invariants

### 10.1 Failure Mode Matrix

| Failure Scenario | Detection | System Response |
| --- | --- | --- |
| **USB4 cable unplugged mid-inference** | Netlink carrier-down (`< 50 ms`) + RDMA/socket error | Control plane migrates to LAN/WG if present. `tarski-inferd` terminates orphaned `ggml-rpc-server` ranks (reclaiming `~11 GiB` VRAM immediately), marks the affected distributed pool degraded, and retries queued requests on healthy peers or local `Tier::Instant`. |
| **Thermal runaway / `92 °C` watchdog race** | `tarski-telemetry` `ORANGE` (`83–87 °C`) or frequency clamp observation | `tarski-sched` freezes/drains batch cgroups at `83 °C` before `tarski-fan-watchdog` trips. If the watchdog fires anyway, node transitions immediately to `RED` and sheds all non-`P0` work. |
| **Raft network partition (split-brain)** | OpenRaft heartbeat timeout | Majority partition continues mutating durable state. Minority partition becomes read-only for metadata writes; running local jobs continue until short capability TTL expires; conflicting workspace merges are blocked until quorum heals. |
| **Worker crash mid-tool-execution** | QUIC keepalive timeout (`3 s`) | Immutable `parent_snap` on origin node is untouched; failed fork on crashed node is garbage-collected on reboot; job step is marked retryable in `tarski-meta`. |
| **Tenant disk / fork / memory bomb** | cgroup v2 `memory.max` + `pids.max` + per-tenant Btrfs qgroup / CAS quota | Fault is strictly contained inside the offending job's cgroup/VM; host kernel, interactive desktop, and co-resident tenants remain unaffected. |

### 10.2 Security Threat Model Summary

| Threat | Primary Controls |
| --- | --- |
| Unauthorized machine plugged into USB4 | Link-local discovery isolated until Cluster CA mTLS validates peer cert; no automatic IP routing or `ggml-rpc` exposure before approval. |
| Cross-tenant LLM context/prompt leakage | Intra-tenant-only KV prefix cache + explicit KV slot erasure before cross-tenant slot reassignment. |
| Sandbox escape / lateral movement onto USB4 RDMA fabric | Default-deny per-job `nftables` blocking `10.42.0.0/16` and all `tarskid`/`ggml-rpc` ports; Landlock + seccomp + cgroups v2 (Tier A); mandatory KVM / Apple `Virtualization.framework` microVM (Tier B) for untrusted multi-tenant code. |
| Model weight or workspace tampering in transit / at rest | End-to-end BLAKE3-256 verification on every CAS chunk & manifest; read-only model/toolchain mounts; `execmem-confine` preserved on Tarski Linux. |
| Runaway or compromised agent | Attenuated Capability Tokens with token/wall-time/egress caps, explicit `human_gates`, and `< 100 ms` cluster-wide `rev_epoch` revocation. |

---

## 11. 3-Stage Build Roadmap & Stage 1 Acceptance Gates

### Stage 1 — `tarskid` Core: Mesh, Telemetry, CAS & CoW Workspaces (2-Node Linux+Linux & Linux+macOS)

| Milestone | Scope & Key Deliverables | Measurable Exit Gate |
| --- | --- | --- |
| **M1.1 Workspace, Identity & Metadata** | Scaffold `tarskid/` Cargo workspace (`tarski-proto`, `tarski-auth`, `tarski-meta`, `tarskid`, `tarski`). Implement `tarski cluster init` / `join`, Ed25519 Cluster CA, mTLS 1.3 QUIC control plane, and embedded OpenRaft + SQLite WAL (Voter/Learner split). | 2-node mTLS cluster forms over LAN/loopback; `tarskid` idle RSS `< 50 MiB`; survives daemon restart with zero metadata loss; unit + integration tests pass on Linux and macOS. |
| **M1.2 Auto-Forming USB4 Fabric & Telemetry** | Implement `tarski-net` (`udev`/Netlink `thunderbolt*` watcher, deterministic `/30`, peer-aware `MTU 9000`+`rxe0` vs `MTU 1500` for macOS, `tarski-sys-helper` E-core NHI IRQ pinning, sysctls, `N≥3` route sync) and `tarski-telemetry` (PSI, unified RAM, `gpu_mem_limit_pct`, `macsmc_hwmon`, USB4/RDMA stats). | Plugging USB4 cable between two enrolled M6 Linux nodes auto-configures `10.42.0.{1,2}/30`, `MTU 9000`, `rxe0` `LINK_UP`, and NHI IRQs with zero manual commands; `tarski status` shows live `< 1 s` physics telemetry for both Linux and macOS peers. |
| **M1.3 Zero-Duplicate CAS Object Mesh** | Implement `tarski-cas` (4 MiB chunked blob manifests, `fallocate` + chunk-verified streaming over `tarski-cas/1` kTLS/TCP, `FICLONE`/`clonefile` materialization, LRU eviction). | Stream `15.77 GiB` `Gemma 4 26B-A4B` GGUF over 40 Gbps USB4 at **`≥ 2.5 GB/s` (`≥ 20 Gbps`)**, BLAKE3-verified, **1× NVMe footprint** across multiple tenant references, `0` USB4 RX errors. |
| **M1.4 Cross-OS CoW Workspaces (`Btrfs` + `APFS`)** | Implement `tarski-ws` (`create`, `fork`, `snapshot`, `diff`, `sync`, `merge`, `rollback`) on Linux Btrfs and macOS APFS `clonefile` using FastCDC delta sync over CAS. | Local snapshot `< 20 ms`; `10 MiB` edit in a `2 GiB` repo syncs Linux↔Linux and Linux↔macOS over USB4 in `< 500 ms`; 3-way conflict surfaced cleanly; rollback leaves Btrfs error counters `[0,0,0,0,0]`. |
| **M1.5 Durable Job Ledger & CLI** | Implement `JobService` append-only event log in `tarski-meta` + `tarski job create/amend/inspect/cancel` + `rev_epoch` broadcast. | Submit a job via CLI, append two amendments, restart `tarskid` on both nodes, and verify exact durable event replay and `< 100 ms` revocation propagation. |

### Stage 2 — Multi-Tenant Compute, Storm Backpressure & Upstream PRs

- Implement `tarski-infer` (`Instant` / `SwarmBatch` / `HeavyReason` routing, model profile registry, shared resident weights, tenant-isolated KV slot erasure, DRR fair-share queue, `llama.cpp` + macOS MLX/Metal4 adapters).
- Implement `tarski-exec` (Linux Tier A namespaces/Landlock/seccomp/cgroups v2/`nftables` + Tier B `cloud-hypervisor` KVM microVMs; macOS Tier A Seatbelt + Tier B `Virtualization.framework` microVMs).
- Implement `tarski-sched` (4-state `GREEN`/`YELLOW`/`ORANGE`/`RED` PSI/thermal/VRAM/DRAM-BW hysteresis controller + dynamic governor & `gpu_mem_limit_pct` coordination).
- Submit the 4 decomposed upstream PRs retiring [`patches/llama-cpp-tarski-distributed.patch`](../patches/llama-cpp-tarski-distributed.patch).
- **Stage 2 Exit Gate (2-Tenant Compute Storm):** Tenant A runs `conc=16` `Gemma 4 26B-A4B` swarm inference + parallel `cargo build` bursts while Tenant B runs interactive `Tier::Instant` prompts across 2 M6 minis for 10 minutes — **0 host OOMs, 0 `92 °C` watchdog trips, 0 cross-tenant KV/network leaks, Tenant B interactive TTFT preserved**.

### Stage 3 — Lean Role-Adaptive Tarski OS Image & Swarm Cockpit

- Decouple `tarski-core` (`< 500 MiB` idle RAM) from full Omarchy; implement `tarski-role-detect.service` (headless Worker vs display-attached Workstation) + hot-plug VRAM rebalancing.
- Build thin Swarm Cockpit (job stream, permission approval/revocation cards, interactive PTY/browser takeover, live cluster physics strip).
- Integrate local voice VAD/ASR (`Tier::Instant` / Dual-ANE) feeding the exact same durable `JobId` stream as text/CLI.

---

## 12. Accepted Architecture Decisions

Locked in prior to Stage 1 scaffolding:

1. **Daemon Implementation Language (`Rust`):** Confirmed Rust (`tokio` + `quinn` + `rustls` + `openraft` + `rusqlite` + `blake3`) for `< 50 MiB` idle RSS and direct Linux ioctl/Netlink/Landlock/Btrfs ergonomics.
2. **Embedded Metadata Consensus (`OpenRaft + SQLite WAL`):** Confirmed pure-Rust embedded OpenRaft + SQLite WAL inside `tarskid` (zero external metadata daemon).
3. **Linux Tier B MicroVM VMM (`cloud-hypervisor` initially, pluggable for custom VMM later):** Use `cloud-hypervisor` behind a clean `MicroVmBackend` trait in Stage 2 (`aarch64` KVM + native `virtio-fs`), explicitly keeping the option open to build a purpose-built Rust KVM VMM in-house later if tighter boot latency, memory overhead, or Apple Silicon KVM control is needed.
4. **Workspace Merge Semantics (merge as needed):** Support 3-way LCA merge (auto-applying clean non-overlapping edits and surfacing explicit conflicts rather than silently clobbering) alongside snapshot promotion/replacement as workflows require.
5. **Repo Layout & UI / Omarchy Scope (`tarskid/` workspace, preserve existing work):** Place the Rust Cargo workspace under `tarskid/` alongside existing `tools/`, `patches/`, `docs/`, and `upstream/` without wiping existing work. Replace Omarchy as a *requirement* of `tarski-core`, keep UI optional/pluggable (so users can mount Omarchy or another UI later if desired), and defer UI work until Stages 1–2 core planes are working.
