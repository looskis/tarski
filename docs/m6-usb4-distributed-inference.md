# Distributed Inference on Apple M6 Mac minis over 40 Gbps USB4 (2 to N Daisy-Chained Nodes)

This guide documents hardware-level characterization, driver bottleneck analysis, `llama.cpp` / `ggml-rpc` optimizations, and a generalizable **2-to-N daisy-chained** recipe for saturating Apple M6 (`Mac18,5` / `T8152` / `G18G`) Mac minis over direct **40 Gbps USB4/Thunderbolt 4** links.

Target model classes:
- **Gemma 4** (e.g., `gemma-4-26B-A4B-it` MoE `15.77 GiB`, `gemma-4-31B-it` Dense `17.05 GiB`)
- **Inkling 2** (e.g., `Inkling-2-Mini` 26.4B recurrent-loop MoE `16.27 GiB`)

Companion artifacts in this repository:
- Complete Phase 2 benchmark archive & achievements log: [`docs/m6-distributed-benchmarks.md`](m6-distributed-benchmarks.md)
- Patch set (upstream `llama.cpp` base `fc23578`): [`patches/llama-cpp-tarski-distributed.patch`](../patches/llama-cpp-tarski-distributed.patch)
- Cluster planner, memory checker & Linux USB4 tuner: native Rust CLI `tarski fabric` ([`tarskid/crates/tarski-net/src/usb4.rs`](../tarskid/crates/tarski-net/src/usb4.rs))

---

## 1. Silicon Theoretical Limits & Unified-Memory Physics

Each 16 GiB Apple M6 Mac mini provides three compute engines sharing **one unified DRAM fabric (~125 GB/s)**:

| Engine (per M6 mini) | Observed Peak | Best Role in Distributed Inference |
| --- | --- | --- |
| **CPU (6 P+M + 6 E, SME2/NEON)** | `~110–120 GB/s` DRAM read; SME2 +50.7% prefill vs NEON; unrepacked NEON +22.7% decode vs `CPU_KLEIDIAI` | Coordinator / Linux RPC Tensor-Parallel rank (`-t 9`, `performance` governor) |
| **G18G GPU (Metal4 / Linux Borealis Vulkan)** | `124.55 GB/s` DRAM bandwidth (`bad=0`); Metal4 `876.5 tok/s` pp512 (`7B`) | Primary prefill + TP decode rank (Metal4 today; Linux Vulkan once K1 barrier fix lands) |
| **Dual-ANE (`/dev/accel/accel{0,1}`)** | `331.5 µs` / call, `3,524–4,429 calls/s` (`exact_all=True`) | Concurrent auxiliary pipelines (embeddings, vision encoders, rerankers, speculative verifiers) |

**Key scaling law:**
- Within a single M6 mini, running heavy GPU memory traffic (`111 GB/s`) simultaneously with CPU decode steals from the **same 125 GB/s DRAM bus**.
- Across `N` daisy-chained minis connected via 40 Gbps USB4, **symmetric `1/N` P2P Tensor Parallelism (`-sm tensor`) multiplies aggregate DRAM bandwidth linearly (`N × 125 GB/s`)** and expands usable memory (`N × ~12 GiB`) so models larger than a single 16 GiB mini run at multi-node memory bandwidth:
  - 2 nodes: `250 GB/s` theoretical DRAM ceiling, `~24 GiB` usable inference RAM
  - 4 nodes: `500 GB/s` theoretical DRAM ceiling, `~48 GiB` usable inference RAM
  - `N` nodes: `N × 125 GB/s` theoretical DRAM ceiling, `~12N GiB` usable inference RAM

---

## 2. 40 Gbps USB4 Transport & Linux Tuning

Measured directly between two Apple M6 Mac minis over a passive 40 Gbps USB4/TB4 cable (Linux `thunderbolt0` ↔ macOS `bridge0`, MTU 1500):

- **Sustained TCP throughput:** `35.8 Gbps` RX / `27.7 Gbps` TX
- **Minimum RTT:** `0.070 ms` (`70 µs`)
- **Reliability:** `>707 GB` cumulative transfer (`128.2 GB` RX + `579.4 GB` TX) with **0 RX errors and 0 RX drops**

### Empirically Verified Linux Tuning Rules

1. **Lock `performance` cpufreq governor on all policies (critical: +25% decode):**
   During token-by-token P2P AllReduce decode, each rank alternates brief compute bursts (`~300 µs`) with brief USB4 sync waits (`~150 µs`). Linux's default `schedutil` sees `<100%` duty cycle and downclocks P-cores (`3.924 → 3.21–3.46 GHz`) and E-cores (`2.940 → 1.15–1.98 GHz`), costing **25% decode speed** (`27.63 → 20.44 tok/s` on `Gemma 4 26B-A4B`).
   ```bash
   for p in /sys/devices/system/cpu/cpufreq/policy*; do
     echo performance > "$p/scaling_governor"
   done
   ```
2. **Pin hardware USB4 NHI IRQs to E-cores, NOT `ggml-rpc-server` (+22.5% decode, 3× lower variance):**
   Pinning `nhi-txring*` and `nhi-rxring*` IRQs off P-core `0` onto E-cores `5,6` removes IRQ jitter from compute cores. However, restricting `ggml-rpc-server` itself with `taskset -c 0-4,7-11` forces its 9 compute threads and busy-polling RPC/network thread to contend on fewer cores (`22.38 ± 0.91 tok/s`). Pinning **only the hardware IRQs** while letting the Linux scheduler place `ggml-rpc-server` across all 12 cores achieved **`27.42 ± 0.29 tok/s`** (`+22.5%`, 3× tighter variance).
3. **Low-latency socket & sysctl stack:**
   - `net.core.busy_poll=50`, `net.core.busy_read=50`, `net.ipv4.tcp_low_latency=1`
   - `net.core.rmem_max=16777216`, `net.core.wmem_max=16777216`
   - Per-socket `TCP_NODELAY` + `TCP_QUICKACK` + `SO_BUSY_POLL=50` (applied in `transport.cpp`)
   - `TARSKI_RPC_PACK=1` to coalesce small (`≤ 512 B`) RPC framing headers into a single write/flush
   - **Linux↔Linux 40 Gbps USB4 (`thunderbolt0` ↔ `thunderbolt0`, `10.42.0.1/30` ↔ `10.42.0.2/30`):**

| MTU | Min RTT | TCP TX (`iperf3 -P 4`) | TCP RX (`iperf3 -R -P 4`) | Notes |
| --- | ---: | ---: | ---: | --- |
| `65520` | `0.144 ms` | `25.9 Gbps` | `5.82 Gbps` | `thunderbolt_net` ring drops under jumbo TX burst |
| **`9000`** | **`0.069 ms` (`69 µs`)** | `30.7 Gbps` | `19.6 Gbps` | **Best RDMA setting: unlocks `rxe0` RoCEv2 `MTU 4096`!** |
| **`1500`** | `0.129 ms` | **`32.6 Gbps`** | **`27.2 Gbps`** | Best raw TCP throughput (and required for macOS `bridge0`) |

   - **Linux↔Linux RDMA (`rxe0` RoCEv2 + `siw0` SoftiWARP) & `llama.cpp` Auto-Negotiation:**
     - Building `llama.cpp` with `-DGGML_RPC_RDMA=ON` links `libibverbs` + `librdmacm` and auto-negotiates **`rxe0` RoCEv2 (`mtu=4096`, `inline=256`)** directly over `thunderbolt0` (avoid registering both `siw0` and `rxe0` simultaneously so peer-to-peer sockets negotiate the same setup path).
     - On `Qwen2.5-7B` Linux↔Linux `CPU || CPU` P2P `-sm tensor`, **`rxe0` RoCEv2 (`mtu=4096`) beat Pure TCP (`MTU 9000`) by `3.11×` on prefill (`112.86` vs `36.29 tok/s`) and `+76.7%` on decode (`36.23` vs `20.50 tok/s`)**.
     - **Sustained Linux P-core cap (`3.924 GHz`):** Capping `policy0/scaling_max_freq` at `3924000` (instead of `4788000` peak boost) keeps sustained dual-node runs at `50–70 °C` without tripping `tarski-fan-watchdog`'s `90 °C` thermal clamp (`1.44 GHz`).
   - **Linux↔Linux links:** set `mtu 9000` and attach `rdma_rxe` via `sudo tarski fabric tune-local --iface thunderbolt0 --peer-os linux --apply`. Keep `mtu 1500` when peering with macOS `bridge0`.

---

## 3. Driver Deep Dive: Linux G18G Borealis `Vulkan0` 34× Barrier Bottleneck

Microbenchmarking Mesa Borealis (`libvulkan_asahi.so`) on Tarski Linux `7.3.0` (`aurora.ko` Stage 10 K1) isolated the exact cause of slow `B=1` GPU decode on Linux G18G Vulkan despite full `124.55 GB/s` DRAM bandwidth:

| Vulkan Compute Submit Pattern (M6 G18G Borealis) | Latency per Dispatch | Relative |
| --- | ---: | ---: |
| 1 dispatch / 1 queue submit | `329.1 µs` | `31×` |
| 100 dispatches, **no barrier** / 1 queue submit | **`10.61 µs`** | **`1.0×`** |
| 100 dispatches **with `vkCmdPipelineBarrier`** / 1 queue submit | **`362.11 µs`** | **`34.1×` slower** |

**Root cause:** `aurora.ko` Stage 10 K1 (`g18_admit_compute: 1 admits single-dispatch compute commands`) forces Mesa Borealis to flush a fresh `~330 µs` DRM compute submission at every `vkCmdPipelineBarrier`. Userspace env overrides (`HK_PACK_CDM_SUBMIT=1`, `HK_SUBMIT_POLL_US=200`, `HK_PERFTEST=weakbarrier`) cannot bypass K1's single-dispatch admission.

**Driver roadmap (estimated 8–10× Linux G18G `B=1` decode unlock):**
1. **Kernel (`aurora.ko`):** admit multi-dispatch CDM command buffers containing in-encoder compute barriers without splitting into separate DRM kicks.
2. **Mesa Borealis (`libvulkan_asahi.so`):** emit in-encoder AGX3 CDM barriers rather than flushing the command buffer on `vkCmdPipelineBarrier`, and fix the AGX3 binary packer's `exp2` rejection in `flash_attn_f32_f16_aligned` (currently requires `-fa 0` whenever `Vulkan0` is active).

**Update — Verified 8.8× Linux G18G Vulkan Breakthrough & Runtime `23.3 GiB` Dual-GPU VRAM Unlock (`7.3.0-1-77-ARCH` + `Mesa 27.0.0-devel`, Dec 18, 2026):**
Deploying the paired Dec 18, 2026 `aurora.ko` kernel (`7.3.0-1-77-ARCH`) + `mesa-aurora` / `vulkan-aurora` `27.0.0-devel` (`git-bf3dbbe67b`, `libvulkan_aurora.so`, Vulkan `1.4.370`) on **both** Apple M6 minis unlocked **`fp16: dot2 | bf16: 1 | matrix cores: NV_coopmat2`** and **Flash Attention (`-fa 1`)** across both Linux nodes:

| Linux G18G `Vulkan0` Driver Stack (`Qwen2.5-7B-Q4_K_M`) | Capabilities | `-fa 1` | `pp512` (tok/s) | `tg128` (tok/s) | vs Old Linux Vulkan |
| --- | --- | :---: | ---: | ---: | --- |
| `7.3.0-tarski-phase2-r1+` + `Mesa 26.3.0-devel` (Nov 26) | `fp16: 1`, `bf16: 0`, `matrix cores: none` | Crash (`exp2`) | `250.53 ± 0.65` | `3.22 ± 0.10` | baseline |
| `7.3.0-1-73-ARCH` + `Mesa 27.0.0-devel` (Dec 17, Node 2 over RDMA) | `fp16: dot2`, `bf16: 1`, `NV_coopmat2` | Pass | `338.54 ± 0.48` | `26.72 ± 0.03` | `+35%` pp / `8.3×` tg (`91%` of Metal4) |
| **`7.3.0-1-77-ARCH` + `Mesa 27.0.0-devel` (Dec 18, Solo Node 1)** | **`fp16: dot2`, `bf16: 1`, `NV_coopmat2`** | **Pass** | **`343.52 ± 0.14`** | **`28.34 ± 0.03`** | **`+37%` pp / `8.8×` tg (`96.6%` of macOS Metal4 `29.34`!)** |

*Runtime VRAM Heap Unlock:* Writing `echo 80 > /sys/devices/platform/soc/580000000.gpu/gpu_mem_limit_pct` (or `85`) raises the per-node Vulkan heap live with zero reboot from `7.26 GiB` (default `50%`) → **`11.6–12.4 GiB` per node (`23.3+ GiB` combined Dual-GPU VRAM)**, allowing `Gemma 4 26B-A4B` (`15.77 GiB`) and `Inkling 2 Mini 26.4B` (`16.27 GiB`) to load **100% in Dual-GPU Linux Vulkan VRAM**. Testing `Mesa 27.0.0` `libvulkan_aurora.so` alone on the older Nov 26 `aurora.ko` returned `vk::Queue::submit: ErrorDeviceLost`, confirming that the unlock requires the paired Dec 17/18 `aurora.ko` + `Mesa 27.0` stack.

---

## 4. `llama.cpp` / `ggml-rpc` Optimizations (`patches/llama-cpp-tarski-distributed.patch`)

Applying [`patches/llama-cpp-tarski-distributed.patch`](../patches/llama-cpp-tarski-distributed.patch) to `llama.cpp` (`fc23578`) adds four distributed-inference breakthroughs:

1. **Hybrid Low-Latency P2P AllReduce (`comm_allreduce_pairwise`):**
   - **Full-duplex simultaneous exchange** for decode partials (`≤ 64 KiB`), halving wire RTT on 40 Gbps USB4.
   - **Zero-dispatch CPU accumulate (`0.3 µs`)** on host-backed buffers instead of launching a 9-thread `GGML_OP_ADD` graph (`~30 µs`).
   - **Async GPU reduce (`GGML_OP_ADD`) & Vulkan async tensor-lifetime fix:** On Metal4 buffers, async `GGML_OP_ADD` avoids a synchronous `ggml_backend_tensor_set(t_dst)` Metal blit stall (`-24%` regression). On **Vulkan**, upstream `ggml_vk_build_graph` retains pointers to tensors in `unsynced_nodes` until the next `ggml_backend_synchronize`, so freeing a local `ggml_context` or reusing `request_ctx()` inside `comm_allreduce_pairwise` triggered a `SIGSEGV` in `ggml_vk_build_graph`; keeping a persistent `state.ar_ctx` + cloned `t_dst` metadata alive until the next sync fixes Dual-GPU Vulkan `-sm tensor` with zero extra GPU syncs. Setting `TARSKI_RPC_UMA_CPU_ADD=1` additionally uses `0.5 µs` CPU `f32` accumulate + `eHostVisible` UMA `memcpy` for small decode partials (`≤ 64 KiB`), lifting Dual-GPU Vulkan `Qwen2.5-7B` `-sm tensor` decode by **`+22.8%`** (`14.38 → 17.66 tok/s`, verified coherent).
   - **Generalized `world >= 2` N-node AllReduce** (`comm_init` unlocks `world >= 3` via rank-0 gather-reduce-broadcast over P2P comm sockets without requiring NCCL/MPI).
   - **Important:** Each rank in `-sm tensor` must run in its own `ggml-rpc-server` process; placing multiple devices inside one single-threaded `ggml-rpc-server` serializes `comm_init` and falls back to slow host-mediated reduction.
2. **Small-Packet RPC Coalescing (`TARSKI_RPC_PACK=1`) & Socket Low-Latency Flags:**
   Coalesces RPC headers + small payloads (`≤ 512 B`) into one `send_data` + `flush`, and enables `TCP_QUICKACK` + `SO_BUSY_POLL=50` on Linux sockets.
3. **Inkling 2 KleidiAI/RPC Tensor Typing Fixes:**
   Fixes three upstream tensor op classifications in `src/llama-arch.cpp` (`LLM_TENSOR_ATTN_REL_BIAS` → `GGML_OP_PAD`, `LLM_TENSOR_*_RES_QUERY` → `GGML_OP_MUL`, `LLM_TENSOR_LOOP_MSG_QUERY` → `GGML_OP_MUL`) and adds `GGML_OP_PAD` support in `src/llama-model-loader.cpp`, eliminating `SIGSEGV` crashes under heterogeneous CPU/RPC placement.
4. **First-Ever Inkling 2 MoE P2P Tensor Parallelism (`-sm tensor`):**
   Unlocks `LLM_ARCH_INKLING2` and `LLM_ARCH_INKLING2_LOOP` for `-sm tensor` across `N` nodes: shards the 15+ GiB MoE FFN weights (`ffn_gate_up_exps` axis 1, `ffn_down_exps` axis 0 — ~94% of model weights) with only **1 AllReduce per MoE pass**, mirrors attention/shortconv/loop state, and permits `-fa off`.

**Additional engine findings:**
- **Always omit `-ts` for symmetric `1/N` `-sm tensor` splits:** Passing asymmetric ratios (e.g., `45/55`) breaks power-of-2 SIMD/Metal head & FFN tile alignment (`27.63 → 17.84 tok/s` on `Gemma 4 26B-A4B`).
- **`CPU_KLEIDIAI` (SME2) vs unrepacked NEON (`RPC0`) at `3.924 GHz` (`Qwen2.5-7B`):** SME2 leads prefill by **+50.7%** (`89.28` vs `59.24 tok/s`), while unrepacked NEON leads decode by **+22.7%** (`25.90` vs `21.11 tok/s`) due to smaller unpadded Q4_K memory reads.

---

## 5. Verified Benchmark Results (Two 16 GiB Apple M6 Minis, 40 Gbps USB4)

All tests run with Node 1 on Tarski Linux (`7.3.0`, `performance` governor `3.924 / 2.940 GHz`, `tarski-fan-watchdog` active, USB4 NHI IRQs on E-cores `5,6`) and Node 2 on macOS (`MTL0` Metal4 GPU).

### Target Model Classes (`Gemma 4` & `Inkling 2`)

| Model | Size | Topology / Mode | `pp512` (tok/s) | `tg128` (tok/s) | Multi-Stream / Notes |
| --- | ---: | --- | ---: | ---: | --- |
| **`Gemma 4 26B-A4B-it`** (MoE) | `15.77 GiB` | `-sm layer` (`ngl=18`) | `255.09` | `25.86` | `conc=4`: `37.26` (`10.02`/u); `conc=8`: `39.82` (`5.25`/u) |
| **`Gemma 4 26B-A4B-it`** (MoE) | `15.77 GiB` | **Peak Hybrid P2P `-sm tensor`** | `159.57 ± 0.20` | **`27.63 ± 1.23`** | **Record!** `+9.2%` vs stock P2P (`25.31`); **`conc=4`: `46.39`** (`13.21`/u); **`conc=8`: `57.03 tok/s`** (`8.03`/u, `+43.2%` agg / `+53.0%` per-user @ `73.6 °C`) |
| **`Gemma 4 31B-it`** (Dense) | `17.05 GiB` | `-sm layer` (`ngl=30`) | `36.99` | `5.36` | Exceeds single-node 16 GiB RAM |
| **`Inkling 2 Mini 26.4B`** (Loop MoE) | `16.27 GiB` | `core-rpc` (2-node specialized) | **`109.86 ± 1.68`** | **`19.24`** | `d=2048`: `16.92`; **5m22s soak PASS** (`18.98 ± 0.15` tg, `50.6 °C` steady, `0` errors) |
| **`Inkling 2 Mini 26.4B`** (Loop MoE) | `16.27 GiB` | **NEW P2P `-sm tensor` (N-node!)** | `51.50` (`pp2048`: `46.18`) | **`17.38–17.60`** | Coherent (`17×23=391`, `Paris`); `conc=1` e2e `12.48` (`18.04`/u, beats `core-rpc` `10.62`); `conc=4` `11.93` e2e (`8.05`/u) |

### Scaling & Control Models + Live `world=3` N-Node Proof

| Model | Size | Topology / Mode | `pp512` (tok/s) | `tg128` (tok/s) | Key Takeaway |
| --- | ---: | --- | ---: | ---: | --- |
| **`Qwen2.5-7B`** (Dense) | `4.36 GiB` | Solo Node 1 CPU (SME2) | `89.28` | `20.44` | Single-node Linux baseline |
| **`Qwen2.5-7B`** (Dense) | `4.36 GiB` | Solo Node 2 GPU (`MTL0`) | `876.50` | `29.34` | Single-node Metal4 GPU baseline |
| **`Qwen2.5-7B`** (Dense) | `4.36 GiB` | **Peak Hybrid P2P `-sm tensor` (`world=2`)** | `115.02 ± 0.06` | **`36.12 ± 0.65`** | **`+76.7%` vs solo SME2, `+23.1%` faster than solo Metal4 GPU (`~157.5 GB/s` = 63% of 2-node DRAM ceiling!)** |
| **`Qwen2.5-7B`** (Dense) | `4.36 GiB` | **Live `world=3` P2P `-sm tensor`** (`RPC0/RPC1/RPC2`) | `105.21 ± 1.05` | `5.80 ± 0.07` | Active 3-rank P2P communicator (`+56%` vs `3.72` fallback), coherent (`17×23=391`, `Paris`); ranks 1 & 2 shared Node 2's single DRAM bus |
| **`Qwen2.5-7B`** (Dense) | `4.36 GiB` | Dual-GPU `Vulkan0/RPC0` | `361.15` | — | 100% exact greedy parity vs solo SME2 |
| **`Qwen2.5-14B`** (Dense) | `8.37 GiB` | 2-node split / remote `MTL0` | `135.59` / `435.52` | `11.74` / `15.20` | 100% exact 64-token greedy parity vs solo SME2 |
| **`Qwen3-30B-A3B`** (MoE) | `17.28 GiB` | 2-node split (`ngl=20` / `ngl=30`) | `161.95` / **`228.08`** | **`34.72`** / `26.91` | Exceeds single-node 16 GiB RAM (`ngl=20` peak decode, `ngl=30` peak prefill; full 4-split & depth sweep in [`m6-distributed-benchmarks.md`](m6-distributed-benchmarks.md)) |
| **`Qwen2.5-32B`** (Dense) | `18.48 GiB` | 2-node split | `40.39` | `5.24 ± 0.00` | Exceeds single-node 16 GiB RAM, coherent (`17×23=391`) |

### Pure Linux ↔ Linux 40 Gbps USB4 + `rxe0` RoCEv2 RDMA Results (`MTU 9000` → `rxe0 MTU 4096`)

Both Apple M6 Mac minis running matched Dec 18 **`7.3.0-1-77-ARCH` + `Mesa 27.0.0-devel`** (`NV_coopmat2`, `bf16`, `fp16: dot2`, `-fa 1`, `gpu_mem_limit_pct=80..85` = **`23.3+ GiB` combined Dual-GPU VRAM**, `3.924 / 2.940 GHz` `performance`, `tarski-fan-watchdog` active, Btrfs `[0,0,0,0,0]` on both nodes):

| Model | Size | Linux↔Linux Topology & Transport | `pp512` (tok/s) | `tg128` (tok/s) | Highlights |
| --- | ---: | --- | ---: | ---: | --- |
| **`Qwen2.5-7B`** (Dense) | `4.36 GiB` | `CPU \|\| CPU` P2P `-sm tensor` (**Pure TCP**, `MTU 9000`) | `36.29 ± 0.07` | `20.50 ± 0.02` | Baseline without RDMA |
| **`Qwen2.5-7B`** (Dense) | `4.36 GiB` | **`CPU \|\| CPU` P2P `-sm tensor` (`rxe0` RDMA)** | `112.86 ± 4.48` | **`36.23 ± 0.93`** | **All-time `B=1` decode record!** (`3.11×` pp / `+76.7%` tg vs TCP; beats Linux+macOS Metal4 `36.12`) |
| **`Qwen2.5-7B`** (Dense) | `4.36 GiB` | Solo Node 1 `Mesa 27.0` `Vulkan0` (`NV_coopmat2`, `-fa 1`) | `343.52 ± 0.14` | `28.34 ± 0.03` | **`8.8×` faster Linux Vulkan (`96.6%` of Metal4 `29.34`!)** |
| **`Qwen2.5-7B`** (Dense) | `4.36 GiB` | **Dual-GPU `Vulkan0 \|\| Vulkan0` P2P `-sm tensor` (`rxe0`)** | **`534.51 ± 1.04`** | `17.66 ± 0.57` | **`1.56×` superlinear Dual-GPU prefill** (`4.74×` vs `CPU\|\|CPU`); `+22.8%` tg via `UMA_CPU_ADD=1`; coherent (`391`, `Paris`) |
| **`Qwen2.5-7B`** (Dense) | `4.36 GiB` | **Dual-GPU `Vulkan0 + Vulkan0` `-sm layer` (`rxe0`)** | `336.71 ± 0.58` | `27.36 ± 0.01` | Near-zero inter-node layer-split overhead (`96.5%` of solo GPU) |
| **`Gemma 4 26B-A4B-it`** (MoE) | `15.77 GiB` | **`CPU \|\| CPU` P2P `-sm tensor` (`rxe0` RDMA)** | `137.26 ± 0.26` | **`23.68 ± 0.71`** | **Best pure-Linux `B=1` decode**; `conc=4`: `46.31` (`13.88`/u), `conc=8`: `44.45` @ `69.9 °C` |
| **`Gemma 4 26B-A4B-it`** (MoE) | `15.77 GiB` | **Dual-GPU `Vulkan0 + Vulkan0` `-sm layer` (`rxe0`, 100% VRAM!)** | **`482.13 ± 9.61`** | `10.32 ± 0.02` | **ALL-TIME PREFILL (`1.89×` vs Metal4 `255.09`, `3.51×` vs `CPU\|\|CPU`) & SERVING RECORD: `conc=4`: `33.54`, `conc=8`: `56.35`, `conc=16`: `92.23`, `conc=24`: `147.74 tok/s` (`6.94`/u, coherent, `63.5 °C`)!** |
| **`Gemma 4 26B-A4B-it`** (MoE) | `15.77 GiB` | **Dual-GPU `Vulkan0 \|\| Vulkan0` P2P `-sm tensor` (`rxe0`, 100% VRAM!)** | **`387.50 ± 9.62`** | `5.96 ± 0.01` | `2.43×` faster `-sm tensor` prefill than Linux+macOS Metal4 (`159.57`) |
| **`Inkling 2 Mini 26.4B`** (Loop MoE) | `16.27 GiB` | **`CPU \|\| CPU` P2P `-sm tensor` (`rxe0` RDMA)** | `18.67` *(N2 throttled)* | **`11.16 ± 0.24`** | Best pure-Linux `B=1` decode; coherent, scales to `N` Linux nodes |
| **`Inkling 2 Mini 26.4B`** (Loop MoE) | `16.27 GiB` | `Node 1 SME2 + Node 2 Vulkan0` (`split9`, `rxe0`) | **`69.62 ± 0.33`** | `4.31 ± 0.00` | Prefill **+18.4% faster** than macOS Metal4 `split9` (`58.81`) |
| **`Inkling 2 Mini 26.4B`** (Loop MoE) | `16.27 GiB` | **Dual-GPU `Vulkan0 \|\| Vulkan0` P2P `-sm tensor` (`rxe0`, 100% VRAM!)** | **`53.49 ± 2.37`** | `3.25 ± 0.01` | First-ever 100% Dual-GPU Linux Vulkan MoE TP (beats Linux+macOS Metal4 `-sm tensor` `51.50`) |

**Pure-Linux Engine Selection Rule (`7.3.0-1-77-ARCH` + `Mesa 27.0`):**
- **Heavy prompt prefill & multi-user serving (`conc ≥ 8`):** Run **Dual-GPU `Vulkan0 + Vulkan0` (`-sm layer`, `gpu_mem_limit_pct=80`)** — hits **`482–535 tok/s` prefill** and scales nearly linearly with batch size up to **`147.74 tok/s`** (`conc=24` on `Gemma 4 26B-A4B`, **`2.59×` faster** than our previous Linux+macOS Metal4 record `57.03`!), amortizing Borealis's `~80 µs` per-op floor across 24 parallel streams.
- **Lowest-latency single-user decode (`B=1`):** Run **`CPU || CPU` P2P `-sm tensor` over `rxe0` RDMA** (`36.23 tok/s` `Qwen2.5-7B`, `23.68 tok/s` `Gemma 4 26B-A4B`, `11.16 tok/s` `Inkling 2 Mini`).

### 5-Engine All-Silicon Co-Execution (`Gemma 4 26B-A4B -sm tensor conc=4`)

Simultaneously activating Node 1 CPU SME2 + Node 2 Metal4 GPU + Node 1 Dual-ANE (`/dev/accel/accel{0,1}`) + Node 1 G18G Vulkan (`vk_bw`) over 40 Gbps USB4:

| Active Silicon Engines | LLM Throughput | Dual-ANE Throughput | G18G Vulkan BW | Peak Temp (`TVDP`) |
| --- | ---: | ---: | ---: | ---: |
| LLM only (Node 1 CPU + Node 2 `MTL0`) | `46.08 tok/s` | — | — | `70.6 °C` |
| LLM + **Dual-ANE** (4 engines) | `32.25 tok/s` | **`4,264 calls/s`** (96% solo peak) | — | `65.3 °C` |
| **ALL 5 ENGINES** (LLM + Dual-ANE + G18G Vulkan) | `15.41 tok/s` | **`3,777 calls/s`** | **`111.1 GB/s`** (`bad=0`) | `69.3 °C` |

---

## 6. Generalizable Recipe: 2 Nodes to `N` Daisy-Chained Nodes

### Step 1: Build Patched `llama.cpp` on Each Node

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout fc23578
git apply /path/to/tarski/patches/llama-cpp-tarski-distributed.patch

# Linux node (CPU + Vulkan + RPC + RDMA):
cmake -B build -G Ninja -DGGML_RPC=ON -DGGML_RPC_RDMA=ON -DGGML_VULKAN=ON -DGGML_CPU_KLEIDIAI=ON
cmake --build build --target llama-bench llama-cli llama-server ggml-rpc-server -j

# macOS worker node (Metal4 + RPC):
cmake -B build -G Ninja -DGGML_RPC=ON -DGGML_METAL=ON
cmake --build build --target ggml-rpc-server -j
```

### Step 2: Generate Your 2-Node or `N`-Node Daisy-Chain Plan

`tarski fabric offline-plan` allocates `/30` point-to-point USB4 subnets (`10.42.<hop>.0/30`), computes bidirectional static routes for hops `N ≥ 3`, validates symmetric `1/N` per-node RAM budgets, and outputs exact worker & coordinator commands:

```bash
# 2-node Gemma 4 26B-A4B plan:
tarski fabric offline-plan \
  --nodes 2 --model-class gemma4 --model-gib 15.77 \
  --model-path /models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf

# 2-node Inkling 2 Mini 26.4B plan:
tarski fabric offline-plan \
  --nodes 2 --model-class inkling2 --model-gib 16.27 \
  --model-path /models/Inkling-2-Mini-Q4_K_M.gguf

# 4-node daisy-chained 70B-class cluster plan:
tarski fabric offline-plan \
  --nodes 4 --model-class gemma4 --model-gib 40.0 \
  --model-path /models/gemma-4-large-Q4_K_M.gguf
```

### Step 3: Tune Linux Nodes (USB4 NHI IRQs, `performance` Governor, Sysctls)

```bash
# Dry-run to inspect actions:
tarski fabric tune-local --iface thunderbolt0 --irq-cpus 5,6 --peer-os linux

# Apply live on Linux nodes (add --forward for N >= 3 daisy chains; --peer-os linux enables MTU 9000 + rxe0 RoCEv2):
sudo tarski fabric tune-local --iface thunderbolt0 --irq-cpus 5,6 --peer-os linux --gpu-mem-limit-pct 80 --apply
```

### Step 4: Start One `ggml-rpc-server` Process per Node (Bound to Its Real USB4 IP!)

> **Important:** Never bind a rank to `127.0.0.1` — peers connect directly to each worker's advertised IP during `comm_init` P2P handshake. On macOS Metal4 workers, wait `~2 s` after launch for Metal shader compilation before starting the coordinator.

```bash
# Node 1 (Linux CPU, real USB4 IP):
TARSKI_RPC_PACK=1 /usr/local/bin/ggml-rpc-server -H 10.42.0.1 -p 50052 -d CPU -t 9

# Node 2 (macOS Metal4 GPU or Linux CPU, real USB4 IP):
TARSKI_RPC_PACK=1 /usr/local/bin/ggml-rpc-server -H 10.42.0.2 -p 50053 -d MTL0 -t 6
```

### Step 5: Launch Coordinator (`llama-bench` or Multi-Stream `llama-server`)

```bash
# Gemma 4 26B-A4B multi-stream serving (up to 57+ tok/s aggregate at conc=8):
TARSKI_RPC_PACK=1 /usr/local/bin/llama-server \
  -m /models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf \
  --rpc 10.42.0.1:50052,10.42.0.2:50053 \
  -dev RPC0,RPC1 -ngl 99 -sm tensor -fa on -c 4096 -np 8 -t 9

# Inkling 2 Mini 26.4B daisy-chain scalable P2P serving:
TARSKI_RPC_PACK=1 /usr/local/bin/llama-server \
  -m /models/Inkling-2-Mini-Q4_K_M.gguf \
  --rpc 10.42.0.1:50052,10.42.0.2:50053 \
  -dev RPC0,RPC1 -ngl 99 -sm tensor -fa off -b 256 -ub 64 -c 4096 -np 4 -t 9
```

### Scaling Topology (`N` Daisy-Chained Nodes)

```text
[Node 1] --10.42.0.0/30-- [Node 2] --10.42.1.0/30-- [Node 3] -- ... -- [Node N]
  125 GB/s                  125 GB/s                  125 GB/s           125 GB/s
  (12 GiB)                  (12 GiB)                  (12 GiB)           (12 GiB)
```

For `N ≥ 3`:
1. Enable `net.ipv4.ip_forward=1` on all intermediate nodes (`tune-linux --forward`).
2. Install the static routes generated by `tarski fabric offline-plan --nodes N`.
3. Launch one `ggml-rpc-server` per node bound to its USB4 IP and list all `N` endpoints in `--rpc` and `-dev RPC0,...,RPC{N-1}` (omitting `-ts` for exact symmetric `1/N` splits).
4. If concurrent multi-hop TCP/CAS bulk transfers at `MTU 9000` cause rising `IpFragFails` on forwarding hops (`cwnd 1–3`, high retransmissions), use the opt-in reversible TSO-off knob in [`os/bin/tarski-usb4-hotplug`](../os/bin/tarski-usb4-hotplug) (`/etc/tarski/usb4-peer-<peer>.tso` = `off`; see [`docs/unified-compute-rollout.md`](unified-compute-rollout.md#6-usb4-multi-hop-daisy-chain-forwarding--opt-in-tso-toggle) for diagnostics and rollback).
