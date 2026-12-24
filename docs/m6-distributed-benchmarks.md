# Apple M6 (`Mac18,5` / `T8152`) Complete Phase 2 Benchmarks & Engineering Achievements

This document is the complete, sanitized benchmark archive and engineering milestone record for Tarski OS Phase 2 on Apple M6 (`Mac18,5` / `J873g` / `T8152` / `G18G`) Mac minis (16 GiB unified memory per node).

Companion guides and tooling:
- Architecture, tuning, driver roadmap & 2-to-`N` daisy-chain recipe: [`docs/m6-usb4-distributed-inference.md`](m6-usb4-distributed-inference.md)
- Dual-ANE (`ane0` + `ane1`) bring-up & 12.1× hot-path optimization: [`docs/m6-dual-ane.md`](m6-dual-ane.md)
- Hardware qualification matrix: [`docs/hardware-status.md`](hardware-status.md)
- Standalone `llama.cpp` (`fc23578`) patch: [`patches/llama-cpp-tarski-distributed.patch`](../patches/llama-cpp-tarski-distributed.patch)
- Cluster planner & Linux USB4 tuner: native Rust CLI `tarski fabric` ([`tarskid/crates/tarski-net/src/usb4.rs`](../tarskid/crates/tarski-net/src/usb4.rs))

---

## 1. Engineering Achievements Summary

### Hardware, Boot & Kernel Bring-Up (Node 1 — Tarski Linux `7.3.0-tarski-phase2-r1+`)
1. **EL2 SMP Boot Failure Root-Caused & Resolved (12/12 CPUs online):**
   - Live EL2 `AuraProxy` diagnostics proved why `--raw` boot bundles failed secondary CPU bring-up: `ACC_CTXR_D` excluded the boot payload by 1 byte when `kcrz = 0`.
   - Enrolling a compressed Mach-O Stage 1 boot object (`kcbz = 0`, `kcrz = 153141248`, `kcev = 65536`) booted all **12/12 CPUs** (`6 P+M + 6 E`) cleanly with `execmem-confine` reporting `1212 executable mapping(s), 0 violation(s): PASS`.
2. **Sustained OPP Tuning & 300-Second Thermal Qualification:**
   - Persisted `3.924 GHz` P+M cluster ceiling and `2.940 GHz` E-cluster ceiling with automatic SMC fan control + `tarski-fan-watchdog`.
   - Passed a continuous 300.1-second (29-round) mixed GPU + CPU soak with `guard_tripped: false`, `all_vk_bw_bad_zero: true`, peak temperature `79.8 °C` (`< 85 °C` gate), and Btrfs root error counters `[0, 0, 0, 0, 0]`.
3. **Cold-Boot Persistent G18G Vulkan (`aurora.ko` Stage 10 + Mesa Borealis):**
   - Automated the G18G Stage 10 `g18_app_fastpath=1` load sequence across unattended cold reboots (`36 s` cold boot to native Hyprland desktop), sustaining **`124.61 GB/s`** peak G18G Vulkan DRAM bandwidth (`bad=0`).
4. **Dual-ANE (`ane0` + `ane1`) DRM Accel Fix on `7.3.0-tarski-phase2-r1+`:**
   - Root-caused `drm_open_helper` rejecting `/dev/accel/accel{0,1}` with `-EINVAL` to missing `FOP_UNSIGNED_OFFSET` (`0x20`) in `ane_h18_accel_fops.fop_flags`.
   - Restored unprivileged (`UID 1000`) concurrent dual-engine H18G `256×256` FP16 execution (`exact_all=True`, `0` mismatches, `331.5 µs`, `3,524–4,429 calls/s`) alongside active distributed LLM inference.
5. **Direct 40 Gbps USB4 / Thunderbolt 4 Interconnect & RDMA Stack:**
   - Bound all 3 rear ACIO routers (`30 nodes / 66 properties / 2,215 tuning rows / 0 issues`), brought up live `20.0 Gb/s × 2 = 40 Gbps` CL0 link (`thunderbolt0`), and verified both `rdma_rxe` (`rxe0/1 ACTIVE LINK_UP`) and `siw` (`siw0/1 ACTIVE LINK_UP`).
   - Sustained **`35.8 Gbps` RX** (89.5% of raw 40 Gbps line rate) / **`27.7 Gbps` TX**, tuned minimum RTT from `0.179 ms` down to **`0.070 ms` (`70 µs`)**, and moved **`>707.6 GB` cumulatively** (`128.2 GB` RX + `579.4 GB` TX) with **`0` RX errors and `0` RX drops**.

### Driver, OS & Engine Breakthroughs
6. **Exact Root Cause of 34.1× Linux G18G Borealis `Vulkan0` Decode Barrier Bottleneck:**
   - Microbenchmarked `10.61 µs/dispatch` (100 dispatches, no barrier) vs **`362.11 µs/dispatch`** (100 dispatches with `vkCmdPipelineBarrier`), tracing the `~330 µs` per-barrier DRM kick to `aurora.ko` Stage 10 K1 single-dispatch compute admission (`g18_admit_compute`). Also documented Borealis AGX3's `exp2` rejection in `flash_attn_f32_f16_aligned` (requiring `-fa 0` when `Vulkan0` is active).
7. **Three Upstream `llama.cpp` Inkling 2 KleidiAI/RPC Tensor-Typing Fixes:**
   - Fixed `LLM_TENSOR_ATTN_REL_BIAS` (`→ GGML_OP_PAD`), `LLM_TENSOR_{OUTPUT,ATTN,FFN}_RES_QUERY` (`→ GGML_OP_MUL`), and `LLM_TENSOR_LOOP_MSG_QUERY` (`→ GGML_OP_MUL`) plus `GGML_OP_PAD` support in `llama-model-loader.cpp`, eliminating heterogeneous CPU/RPC `SIGSEGV` crashes and unlocking all Inkling 2 placement layouts (`core-rpc`, `aligned`, `split9`).
8. **First-Ever `Inkling 2` MoE P2P Tensor Parallelism (`-sm tensor`):**
   - Sharded Inkling 2's 15+ GiB MoE FFN (`ffn_gate_up_exps` axis 1, `ffn_down_exps` axis 0 — ~94% of weights) across `N` daisy-chained nodes with only **1 AllReduce per MoE pass**, mirroring attention/shortconv/loop controllers and supporting `-fa off`.
9. **Hybrid Low-Latency P2P AllReduce & `world >= 2` N-Node Scaling (`ggml-rpc`):**
   - Full-duplex simultaneous TX+RX (`≤ 64 KiB`), `0.3 µs` zero-dispatch host CPU `f32` accumulation, async GPU `GGML_OP_ADD` (eliminating a `-24%` Metal4 synchronous `tensor_set` stall), generalized `world >= 2` P2P AllReduce (verified live at `world=3`), `TARSKI_RPC_PACK=1` small-packet coalescing, and `TCP_QUICKACK` + `SO_BUSY_POLL=50`.
10. **Linux Scheduler, IRQ & Governor Physics Quantified via Controlled A/B Tests:**
    - `performance` vs `schedutil` governor: **`+25%`** decode (`27.63` vs `20.44 tok/s`).
    - Pinning USB4 NHI IRQs to E-cores `5,6` **without** `taskset`-pinning `ggml-rpc-server`: **`+22.5%`** decode and **3× tighter variance** (`27.42 ± 0.29` vs `22.38 ± 0.91 tok/s`).
    - Symmetric `1/N` splits (omitting `-ts`) vs asymmetric `45/55`: **`+55%`** decode (`27.63` vs `17.84 tok/s`).
    - `CPU_KLEIDIAI` (SME2) vs unrepacked NEON (`RPC0`): SME2 **`+50.7%`** prefill (`89.28` vs `59.24`), NEON **`+22.7%`** decode (`25.90` vs `21.11`).

---

## 2. Single-Node Phase 2 Baseline & 300-Second Qualification Soak

Measured on Node 1 (`Mac18,5`, 16 GiB M6, Tarski Linux `7.3.0-tarski-phase2-r1+`, `3.924 GHz` P+M / `2.940 GHz` E, `tarski-fan-watchdog` active).

### 2.1 300-Second Continuous Mixed Workload Soak (`29` Rounds, `300.1 s`)

| Workload / Sensor | Sustained Start → End | Peak / Stat | Gate / Status |
| --- | --- | --- | --- |
| G18G Vulkan DRAM BW (`vk_bw`) | `124.03 → 124.29 GB/s` | **`124.61 GB/s`** (`all_vk_bw_bad_zero: true`) | `≥ 118 GB/s` **PASS** |
| `Qwen2.5-3B Q4_K_M` CPU-SME2 decode (`-t 6`) | `52.10 ± 0.21 tok/s` | `56.10–59.24 tok/s` burst | `≥ 51 tok/s` **PASS** |
| `Qwen2.5-7B Q4_K_M` CPU-SME2 decode (`-t 8`) | **`28.03 → 28.02 tok/s`** | `+22.1%` vs Phase 1 (`22.89 tok/s`) | Zero drift **PASS** |
| `Qwen2.5-3B Q4_K_M` Linux `Vulkan0` prefill (`pp512`, `-fa 0`) | `445.15 → 440.78 tok/s` | **`447.95 tok/s`** (`+17.8%` vs Phase 1 `371.82`) | **PASS** |
| `Qwen2.5-7B Q4_K_M` Linux `Vulkan0` prefill (`pp512`, `-fa 0`) | `250.01 ± 0.31 tok/s` | `250.53 ± 0.65 tok/s` | **PASS** |
| Thermal & Integrity | Peak all sensors: `79.8 °C` (`GPU 53.22 °C`), max fan `4614 RPM` | `guard_tripped: false`, Btrfs `[0,0,0,0,0]` | `< 85 °C` **PASS** |

### 2.2 Dual-ANE (`ane0` + `ane1`) Live Silicon Proof on `7.3.0-tarski-phase2-r1+`

Workload: unprivileged (`UID 1000`) H18G `256×256` FP16 matvec, 400 concurrent calls per engine across `/dev/accel/accel0` + `/dev/accel/accel1` (exact digest `0xd3a0124512a70025`, `0` mismatches).

| Configuration | Combined Throughput | `min` Latency | `med` Latency | Notes |
| --- | ---: | ---: | ---: | --- |
| `pmc_floor=0` (`FOP_UNSIGNED_OFFSET` fix) | `3,262.9 calls/s` | `306.7 µs` | `460.0 µs` | `0` mismatches |
| **`pmc_floor=-1` (`pmc_hold_ms=100`)** | **`3,524.3 calls/s`** | **`302.2 µs`** | **`409.4–411.1 µs`** | Measured concurrently during active 16.3 GiB model streaming |
| Peak standalone Dual-ANE (see [`m6-dual-ane.md`](m6-dual-ane.md)) | **`4,429 calls/s`** | `257.7 µs` | **`285.7 µs`** | `12.1×` end-to-end speedup (`quiet_calls=1` + PMC DCS=7/SOC=3) |

### 2.3 Linux G18G Borealis `Vulkan0` Microbenchmark & Env-Var Ablation

| Test (M6 G18G Borealis, `aurora.ko` Stage 10 K1) | Measured Result | Finding |
| --- | ---: | --- |
| 1 compute dispatch / 1 queue submit | `329.1 µs / dispatch` | `31.0×` baseline |
| **100 compute dispatches, NO barrier / 1 submit** | **`10.61 µs / dispatch`** | **`1.0×` (true GPU dispatch cost)** |
| **100 compute dispatches WITH `vkCmdPipelineBarrier` / 1 submit** | **`362.11 µs / dispatch`** | **`34.1×` slower (K1 single-dispatch DRM split)** |
| `Qwen2.5-3B` `Vulkan0` (`pp128` / `tg32`, default vs `HK_PERFTEST=weakbarrier`) | `185.10 → 179.35 pp128` / `3.27 → 3.36 tg32` | Userspace overrides cannot bypass K1 kernel split |
| `Qwen2.5-7B` `Vulkan0` solo (`pp512` / `tg128`, `-fa 0`) | `250.53 ± 0.65` / `3.22 ± 0.10 tok/s` | Batched prefill amortizes barrier; `B=1` decode barrier-bound |

### 2.4 Single-Node CPU Backend A/B (`Qwen2.5-7B Q4_K_M`, `3.924 GHz`, `-t 9`)

| Backend | `pp512` (tok/s) | `tg64` (tok/s) | Takeaway |
| --- | ---: | ---: | --- |
| Local `CPU_KLEIDIAI` (SME2 repacked) | **`89.28`** | `21.11` | **+50.7%** faster prefill |
| Loopback `RPC0` CPU (unrepacked NEON) | `59.24 ± 0.06` | **`25.90 ± 0.55`** | **+22.7%** faster decode (smaller unpadded Q4_K weight reads) |

---

## 3. 40 Gbps USB4 Interconnect Characterization

Direct passive 40 Gbps USB4/TB4 cable (`20.0 Gb/s × 2` CL0, Linux `thunderbolt0` ↔ macOS `bridge0`, MTU 1500):

| Metric | Baseline | Tuned (`NHI IRQ` + `busy_poll=50` + `TCP_QUICKACK`) | Notes |
| --- | ---: | ---: | --- |
| `iperf3` RX (`Node 2 → Node 1`, `-R -P 4 -t 10`) | **`35.8 Gbps`** (`4.48 GB/s`) | **`35.8 Gbps`** | **89.5%** of raw 40 Gbps line rate (`41.7 GB` in 10 s) |
| `iperf3` TX (`Node 1 → Node 2`, `-P 4 -t 10`) | **`27.7 Gbps`** (`3.46 GB/s`) | **`27.7 Gbps`** | `32.3 GB` in 10 s |
| `iperf3` Bidirectional (`-P 4 --bidir -t 10`) | `12.7 Gbps` RX + concurrent TX | — | `110.5 GB` total moved in 30 s, `0` errors |
| ICMP / Socket Min RTT | `0.179 ms` (`0.289 ms` avg) | **`0.070 ms` (`70 µs`)** | **2.56× lower RTT** |
| Session Cumulative Transfer | `>707.6 GB` (`128.2 GB` RX + `579.4 GB` TX) | — | **`0` RX errors, `0` RX drops** |

---

## 4. Target Class 1 — Gemma 4 Benchmarks (Two 16 GiB M6 Minis, 40 Gbps USB4)

### 4.1 `Gemma 4 26B-A4B-it` (`15.77 GiB` UD-Q4_K_M, 25.23B MoE / 4B active, 30 layers)

#### Single-Stream (`llama-bench`, `-fa 1 -t 9`) & Optimization Progression

| Topology / Mode | `pp512` (tok/s) | `pp2048` (tok/s) | `tg128` (tok/s) | Key Finding |
| --- | ---: | ---: | ---: | --- |
| `-sm layer` (`ngl=15`, 50/50) | `200.79` | **`214.17`** | `25.41` | Balanced pipeline baseline |
| `-sm layer` (`ngl=18`, 40/60) | **`255.09`** | — | `25.86` | Best `-sm layer` prefill |
| P2P `-sm tensor` (stock `ggml-rpc`, 50/50) | — | — | `25.31` | Initial true P2P AllReduce baseline |
| P2P `-sm tensor` (`-ts 45/55` asymmetric) | `175.71` | — | `17.84 ± 0.12` | Negative result: breaks power-of-2 tile alignment |
| P2P `-sm tensor` (Full-Duplex + `0.3 µs` CPU add) | `166.23` | `149.60` | `27.10 ± 0.70` | **+7.1%** over stock P2P; beats `-sm layer` on decode |
| P2P `-sm tensor` (with Metal4 sync `tensor_set` bug) | — | — | `20.59` | Negative result (`-24%`); fixed by async `GGML_OP_ADD` |
| P2P `-sm tensor` (`schedutil` governor regression) | — | — | `20.44 ± 0.49` | Negative result (`-25%` from P/E downclocking) |
| P2P `-sm tensor` (with `taskset -c 0-4,7-11` on worker) | — | — | `22.38 ± 0.91` | Negative result: compute/I/O thread contention |
| P2P `-sm tensor` (NHI IRQs on E-cores `5,6`, worker unpinned) | — | — | `27.42 ± 0.29` | **+22.5%** vs `taskset`, **3× tighter variance** |
| **Peak Hybrid P2P `-sm tensor` (Full Suite Record)** | `159.57 ± 0.20` | `149.60` | **`27.63 ± 1.23`** | **+9.2%** vs stock P2P; omits `-ts`, `performance` governor |

#### Multi-Stream Continuous Batching (`llama-server`, `-c 4096 -np 8 -fa on -t 9`, `128` tok/req)

| Concurrency | `-sm layer` (`ngl=18`) Agg (`per-user`, wall, `SMC`) | **P2P `-sm tensor`** Agg (`per-user`, wall, `SMC`) | P2P `-sm tensor` Gain |
| ---: | --- | --- | --- |
| `conc = 1` | `18.18 tok/s` (`19.04`/u, `7.04 s`, `52.7 °C`) | **`21.96 tok/s`** (`23.76`/u, `5.83 s`, `68.4 °C`) | **`+20.8%` agg / `+24.8%` per-user** |
| `conc = 4` | `37.26 tok/s` (`10.02`/u, `13.74 s`, `52.8 °C`) | **`46.39 tok/s`** (`13.21`/u, `11.04 s`, `71.8 °C`) | **`+24.5%` agg / `+31.8%` per-user** |
| `conc = 8` | `39.82 tok/s` (`5.25`/u, `25.71 s`, `54.7 °C`) | **`57.03 tok/s`** (`8.03`/u, `17.96 s`, `73.6 °C`) | **`+43.2%` agg / `+53.0%` per-user** |

### 4.2 `Gemma 4 31B-it` Dense (`17.05 GiB` Q4_K_M, 30.70B Dense — Exceeds Single 16 GiB Mini!)

| Mode (`-fa 1 -t 9`) | `pp512` (tok/s) | `tg128` (tok/s) | Notes |
| --- | ---: | ---: | --- |
| **`-sm layer` (`ngl=30`, 50/50)** | **`36.99 ± 0.04`** | **`5.36 ± 0.01`** | Full `3.924 GHz`, exceeds single-node 16 GiB RAM |
| P2P `-sm tensor` (`Node 1 \|\| Node 2`) | `23.79` | `4.24` | Clamped mid-run by `tarski-fan-watchdog` (`92.17 °C` → `1.44 GHz`) |

---

## 5. Target Class 2 — Inkling 2 Mini 26.4B Benchmarks (`16.27 GiB` Q4_K_M, Recurrent-Loop MoE)

*Exceeds a single 16 GiB Mac mini's usable RAM; all runs verified coherent (`17 × 23 = 391`, `Paris`).*

### 5.1 1 Gbps LAN vs 40 Gbps USB4 (`core-rpc`, `pack=1`, `-fa 0 -b 256 -ub 64`)

| Metric | 1 Gbps LAN | **40 Gbps USB4** | Delta |
| --- | ---: | ---: | ---: |
| Cold model load (NVMe + repack + 7.65 GiB stream) | `~80 s` | **`25.95 s`** | **~3× faster** |
| Full benchmark wall time (load + 8×3 runs) | `378 s` (`6m18s`) | **`296 s`** (`4m56s`) | `-82 s` |
| `pp512` (`-t 8`) | `95.63` (`95.77` pk) | **`100.49`** (`101.97` pk) | `+5.1%` |
| `pp2048` (`-t 8`) | `88.36` | **`94.79`** (`95.99` pk) | `+7.3%` |
| `tg64` (`-t 8`) | `17.85` (`18.71` pk) | **`18.54`** (`18.88` pk) | `+3.9%` |
| `tg128` (`-t 8`) | `17.76` (`18.54` pk) | **`18.77`** (`18.86` pk) | `+5.7%` |
| `pp512` (`-t 9`) | `99.11` (`99.58` pk) | **`105.44`** (**`109.86`** soak) | **`+6.4%` (`+10.8%` soak)** |
| `pp2048` (`-t 9`) | `90.38` (`90.75` pk) | **`97.46`** (**`98.11` pk**) | **`+7.8%`** |
| `tg64` (`-t 9`) | `17.46` (`18.33` pk) | **`18.64`** (`18.84` pk) | **`+6.8%`** |
| `tg128` (`-t 9`) | `17.75` (`18.29` pk) | **`18.92`** (**`19.24` pk**) | **`+6.6%`** |

### 5.2 Placement Layouts & New N-Node P2P MoE Tensor Parallelism (40 Gbps USB4, `-fa 0 -b 256 -ub 64 -t 9`)

| Mode / Layout | Daisy-Chain `N`-Node? | Crossings / Pass | `pp512` | `pp2048` | `tg64` | `tg128` | Notes |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`core-rpc`** (`36 MTL0 / 12 SME2`) | 2-node only | 2 / token | **`105.44`** (`109.86` soak) | **`98.11`** | **`18.64`** | **`18.92`** (`19.24` pk) | Fastest 2-node layout |
| **NEW P2P `-sm tensor` (MoE TP)** | **Yes (`N` nodes)** | **1 AllReduce / MoE pass** | `51.50 ± 0.06` | `46.18 ± 0.09` | `16.46 ± 0.58` | **`17.38–17.60`** | Coherent (`391`, `Paris`); scales to `N` nodes |
| `aligned` (`24 MTL0 / 24 SME2`) | 2-node only | 6 / token | `68.22 ± 0.34` | — | `12.19 ± 0.66` | `12.48 ± 0.37` | Unlocked by `LOOP_MSG_QUERY` fix |
| `split9` (`27 MTL0 / 21 SME2`) | 2-node only | 7 / token | `58.81 ± 7.55` | — | `10.93 ± 0.17` | `11.13 ± 0.19` | Unlocked by `LOOP_MSG_QUERY` fix |

### 5.3 Context-Depth Scaling (`core-rpc`, 40 Gbps USB4, `-t 9`, `pack=1`)

| Context Depth (`-d`) | `tg128` Mean (tok/s) | Peak (tok/s) | Drop vs `d=0` |
| --- | ---: | ---: | ---: |
| `d = 0` | `18.25` | `18.84` | baseline |
| `d = 512` | `18.42` | `18.71` | `0%` (within noise) |
| `d = 2048` | `16.92` | `17.11` | `-7.3%` |

### 5.4 Multi-Stream Server Comparison (`llama-server`, `-c 2048 -np 4 -fa off -b 256 -ub 64 -t 9`, `128` tok/req)

*(End-to-end `agg` = total generated tokens / total wall time including prompt processing; `per-user` = mean `predicted_per_second` reported by `llama-server`.)*

| Mode | `conc = 1` E2E Agg (`per-user`, wall, `SMC`) | `conc = 4` E2E Agg (`per-user`, wall, `SMC`) |
| --- | --- | --- |
| `core-rpc` | `10.62 tok/s` (`19.21`/u, `12.06 s`, `51.5 °C`) | `12.22 tok/s` (`8.23`/u, `41.88 s`, `51.8 °C`) |
| **P2P `-sm tensor`** | **`12.48 tok/s`** (`18.04`/u, `10.26 s`, `69.7 °C`) | `11.93 tok/s` (`8.05`/u, `42.93 s`, `73.8 °C`) |

### 5.5 5-Minute 22-Second Sustained Two-Node Thermal & Integrity Soak (`322 s`)

- **Workload:** Continuous `core-rpc`, `25× pp512 + 25× tg128` (`12,800` prompt + `3,200` generated tokens, `0` reload gaps).
- **Throughput:** **`109.86 ± 1.68 tok/s`** (`pp512`), **`18.98 ± 0.15 tok/s`** (`tg128`, `0.8%` variance — zero thermal throttling).
- **Thermals (Node 1):** Peak `61.5 °C` (prefill) → **`50.6 °C`** steady-state decode (`23.5 °C` below `85 °C` gate); NVMe max `39.9 °C`; fan `1803 → 3053 → 1450 RPM`.
- **Integrity:** `10.54 GB` over `thunderbolt0` with `0` RX/TX errors and `0` drops; Btrfs root `[0, 0, 0, 0, 0]`.

### 5.6 Inkling 2 Ablations & Negative Results (Documented So Others Don't Repeat Them)

| Configuration Tested | `pp512` | `pp2048` | `tg64` / `tg128` | Takeaway |
| --- | ---: | ---: | ---: | --- |
| `core-rpc` CPU + remote CPU (`pack=0`, `-t 6`, 1 Gbps LAN) | `24.85` | — | `13.65` (`tg64`) | Baseline without GPU offload (`44.5 °C`) |
| `core-rpc` `MTL0` `pack=0` vs **`pack=1`** (`-t 8`, 1 Gbps LAN) | `88.53 → 95.63` | `88.12 → 88.36` | `17.64 → 17.76` (`18.54` pk) | `TARSKI_RPC_PACK=1` yields `+8.0%` pp512 |
| `core-rpc` **`-fa 1`** (`-b 512 -ub 256`, `pack=1`, `-t 8`) | `19.93` | — | — | **5× prefill regression** on Inkling 2 relative bias — always use `-fa off` |
| `core-rpc` **`-ub 256`** (`-fa off -b 512`, `pack=1`, `-t 9/8`) | `68.94` | `61.27` | `10.29` (`9.06` @ `d=512`) | Spills L2/RAM vs `-ub 64` — always use `-b 256 -ub 64` |
| `split9` Dual-GPU `Vulkan0 + MTL0` (`--no-host 1`) | — | — | OOM | 163 splits/ubatch Vulkan↔CPU ping-pong hits `1 MiB` `ErrorOutOfDeviceMemory` |

---

## 6. Control, Scaling & >16 GiB Model Benchmarks (Qwen2.5 & Qwen3 Classes)

### 6.1 `Qwen2.5-7B-Instruct` (`4.36 GiB` Q4_K_M, 28 layers) — Including Live `world=3` N-Node Proof

| Setup (`-t 9`, `r=3`) | `pp512` (tok/s) | `tg128` (tok/s) | Notes |
| --- | ---: | ---: | --- |
| Solo Node 1 Linux CPU SME2 (`-ngl 0 -fa 0`) | `89.23 ± 0.07` | `20.44 ± 0.05` | Single-node Linux baseline |
| Solo Node 1 Linux G18G `Vulkan0` (`-fa 0`) | `250.53 ± 0.65` | `3.22 ± 0.10` | `2.8×` pp512; barrier-bound `B=1` decode |
| Two-Node Dual-GPU `Vulkan0 + MTL0` (`50/50`, `-fa 0`) | **`361.15 ± 1.98`** | `5.18 ± 0.09` *(tg64)* | `4.05×` pp512; **100% exact greedy parity** vs solo SME2 |
| Two-Node `-sm layer` `SME2 + MTL0` (`50/50`, `ngl=14`, `-fa 1`) | `159.55 ± 0.31` | `20.92 ± 0.32` | Sequential pipeline |
| Two-Node Remote `MTL0` (`ngl=99`, `-fa 0`) | `837.02 ± 0.37` | `29.05 ± 0.05` | Apples-to-apples `-fa 0` |
| Two-Node Remote `MTL0` (`ngl=99`, `-fa 1`) | **`876.50 ± 3.41`** | `29.34 ± 0.14` | Single-node Metal4 GPU ceiling |
| P2P `-sm tensor` (`world=2`, initial true P2P) | — | `33.85 ± 0.65` | First superlinear decode proof (`+15.4%` vs solo `MTL0`) |
| P2P `-sm tensor` (`world=2`, Full-Duplex + `0.3 µs` CPU add) | — | `34.52 ± 0.94` | `+17.7%` vs solo `MTL0` |
| **Peak Hybrid P2P `-sm tensor` (`world=2`, IRQ + `performance`)** | `115.02 ± 0.06` | **`36.12 ± 0.65`** | **`+76.7%` vs solo SME2, `+23.1%` vs solo Metal4 (`~157.5 GB/s` = 63% of 250 GB/s 2-node DRAM limit!)** |
| **Live `world=3` P2P `-sm tensor` (`RPC0/RPC1/RPC2`)** | `105.21 ± 1.05` | `5.80 ± 0.07` | Active 3-rank P2P communicator (`+56%` vs `3.72` host-mediated fallback), coherent (`391`, `Paris`); ranks 1 & 2 shared Node 2's single DRAM bus |

### 6.2 `Qwen2.5-14B-Instruct` (`8.37 GiB` Q4_K_M, 48 layers)

| Setup (`-t 9`, `r=3`) | `pp512` (tok/s) | `tg128` (tok/s) | vs Solo Node 1 |
| --- | ---: | ---: | --- |
| Solo Node 1 Linux CPU SME2 (`-ngl 0 -fa 0`) | `43.09 ± 0.03` | `9.68 ± 0.01` | baseline |
| Two-Node `SME2 + MTL0` (`50/50`, `ngl=24`, `-fa 1`) | `79.72 ± 2.36` | `11.63 ± 0.03` | `1.85×` pp / `+20.1%` tg (**100% exact 64-tok greedy parity**) |
| Two-Node `SME2 + MTL0` (`25/75`, `ngl=36`, `-fa 1`) | `135.59 ± 0.59` | `11.74 ± 0.06` | `3.15×` pp / `+21.3%` tg |
| Two-Node Dual-GPU (`Vulkan0 + MTL0`, `50/50`, `-fa 0`) | `178.73 ± 0.23` | `2.89 ± 0.07` *(tg32)* | `4.15×` pp |
| Two-Node Full Remote `MTL0` (`ngl=99`, `-fa 1`) | **`435.52 ± 1.18`** | **`15.20 ± 0.03`** | **`10.1×` pp / `+57.0%` tg** |

### 6.3 `Qwen3-30B-A3B` MoE (`17.28 GiB` Q4_K_M, 30.53B params, 48 layers — Exceeds 16 GiB RAM!)

| Split (`-t 9`, `pack=1`, `-fa 1`, `r=3`) | `pp512` (tok/s) | `pp2048` (tok/s) | `tg128` (tok/s) | Notes |
| --- | ---: | ---: | ---: | --- |
| **`ngl=20`** (`58% SME2 / 42% MTL0`) | `161.95 ± 9.03` | — | **`34.72 ± 0.63`** | **Peak decode** |
| **`ngl=24`** (`50% SME2 / 50% MTL0`) | `187.68 ± 0.59` | `175.13 ± 0.15` | `31.49 ± 3.05` | Balanced sweet spot |
| `ngl=28` (`42% SME2 / 58% MTL0`) | `202.81 ± 16.62` | `204.18 ± 0.92` | `27.00 ± 0.83` | — |
| **`ngl=30`** (`38% SME2 / 62% MTL0`) | **`228.08 ± 1.48`** | **`224.00 ± 0.87`** | `26.91 ± 0.79` | **Peak prefill**; live coherent `17×23=391` at `27.5 tok/s` |

Context-depth scaling (`ngl=30`, `r=2`): `d=0`: **`27.11 tok/s`** → `d=512`: **`23.90 tok/s`** → `d=2048`: **`17.91 tok/s`**. (`57.56 GB` transferred over `thunderbolt0` across suite with `0` RX errors / `0` drops.)

### 6.4 `Qwen2.5-32B-Instruct` Dense (`18.48 GiB` Q4_K_M, 32.76B params, 64 layers — Exceeds 16 GiB RAM!)

| Split (`-t 9`, `pack=1`, `-fa 1`) | `pp512` (tok/s) | `tg64` (tok/s) | `tg128` (tok/s) | Notes |
| --- | ---: | ---: | ---: | --- |
| `ngl=34` (`30 SME2 / 34 MTL0`, `r=3`) | `38.04 ± 0.13` | `5.24 ± 0.01` | **`5.24 ± 0.00`** | Coherent live generation (`17×23=391`) at `5.2 tok/s` |
| **`ngl=36`** (`28 SME2 / 36 MTL0`, `r=2`) | **`40.39 ± 0.01`** | — | **`5.24 ± 0.01`** | `32.41 GB` transferred with `0` errors |

---

## 7. 5-Engine All-Silicon Simultaneous Co-Execution (`Gemma 4 26B-A4B -sm tensor`, `conc=4`)

All five compute engines across both M6 minis exercised simultaneously (`Node 1 CPU SME2` + `Node 2 Metal4 GPU` + `Node 1 Dual-ANE /dev/accel/accel{0,1}` + `Node 1 G18G Vulkan vk_bw` + `40 Gbps USB4 P2P AllReduce`):

| Active Silicon Engines | LLM Aggregate (`per-user`) | Dual-ANE (`ane0+ane1`) | G18G Vulkan (`vk_bw`) | Node 1 Peak Temp |
| --- | ---: | ---: | ---: | ---: |
| LLM only (`Node 1 CPU \|\| Node 2 MTL0`) | **`46.08 tok/s`** (`12.94`/u) | idle | idle | `70.6 °C` |
| LLM + **Dual-ANE** (`4 engines`) | **`32.25 tok/s`** (`8.87`/u, `70%` retained) | **`4,264 calls/s`** (`96%` peak, `68.5k` calls) | idle | **`65.3 °C`** |
| **ALL 5 ENGINES** (`LLM + Dual-ANE + G18G Vulkan`) | **`15.41 tok/s`** (`4.11`/u) | **`3,777 calls/s`** (`85%` peak, `126.3k` calls) | **`111.1 GB/s`** (`175` runs, `bad=0`) | **`69.3 °C`** |

*Zero crashes, zero Vulkan errors (`bad=0`), zero ANE mismatches (`exact_all=True`), and `< 71 °C` across all runs.*

---

## 8. Dual-GPU Pure Linux ↔ Linux (`7.3.0-1-77-ARCH` + `Mesa 27.0.0-devel`, `rxe0` RoCEv2 RDMA)

Both Apple M6 Mac minis running matched Dec 18, 2026 **`7.3.0-1-77-ARCH` + `Mesa 27.0.0-devel` (`git-bf3dbbe67b`, `NV_coopmat2`, `bf16`, `fp16: dot2`, `-fa 1`)** over 40 Gbps USB4 (`MTU 9000` → `rxe0` RoCEv2 `MTU 4096`), with live runtime VRAM scaling `/sys/devices/platform/soc/580000000.gpu/gpu_mem_limit_pct=80..85` (**`11.6–12.4 GiB` Vulkan VRAM per node = `23.3+ GiB` combined**) and our `ggml-rpc` Vulkan async P2P AllReduce tensor-lifetime (`state.ar_ctx`) + `TARSKI_RPC_UMA_CPU_ADD=1` fixes:

### 8.1 Single-Stream & Dual-GPU `Vulkan0 || Vulkan0` Benchmarks

| Model | Size | Topology / Mode | `pp512` (tok/s) | `tg128` (tok/s) | Highlights |
| --- | ---: | --- | ---: | ---: | --- |
| **`Qwen2.5-7B`** (Dense) | `4.36 GiB` | Solo Node 1 Linux `Vulkan0` (`-fa 1`) | `343.52 ± 0.14` | **`28.34 ± 0.03`** | **`8.8×` faster** than Nov 26 Linux Vulkan (`3.22`), **`96.6%` of macOS Metal4 (`29.34`)** |
| **`Qwen2.5-7B`** (Dense) | `4.36 GiB` | **Dual-GPU `Vulkan0 \|\| Vulkan0` P2P `-sm tensor` (`rxe0`)** | **`534.51 ± 1.04`** | `17.66 ± 0.57` | **`1.56×` superlinear Dual-GPU prefill**; `+22.8%` tg via `TARSKI_RPC_UMA_CPU_ADD=1` (vs `14.38`); verified coherent (`391`, `Paris`) |
| **`Qwen2.5-7B`** (Dense) | `4.36 GiB` | Dual-GPU `Vulkan0 + Vulkan0` `-sm layer` (`rxe0`) | `336.71 ± 0.58` | `27.36 ± 0.01` | `96.5%` of solo GPU across 2 nodes |
| **`Gemma 4 26B-A4B-it`** (MoE) | `15.77 GiB` | **Dual-GPU `Vulkan0 + Vulkan0` `-sm layer` (`rxe0`, 100% VRAM)** | **`482.13 ± 9.61`** | `10.32 ± 0.02` | **All-time prefill record (`1.89×` vs Linux+macOS Metal4 `255.09`, `3.51×` vs Pure Linux `CPU \|\| CPU` `137.26`)** |
| **`Gemma 4 26B-A4B-it`** (MoE) | `15.77 GiB` | Dual-GPU `Vulkan0 \|\| Vulkan0` P2P `-sm tensor` (`rxe0`, 100% VRAM) | **`387.50 ± 9.62`** | `5.96 ± 0.01` | `2.43×` faster `-sm tensor` prefill than Linux+macOS Metal4 (`159.57`) |
| **`Inkling 2 Mini 26.4B`** (Loop MoE) | `16.27 GiB` | Dual-GPU `Vulkan0 \|\| Vulkan0` P2P `-sm tensor` (`rxe0`, 100% VRAM) | **`53.49 ± 2.37`** | `3.25 ± 0.01` | First-ever 100% Dual-GPU Linux Vulkan MoE TP (beats Linux+macOS Metal4 `-sm tensor` `51.50`) |

### 8.2 All-Time Continuous-Batching Serving Record (`Gemma 4 26B-A4B-it`, Dual-GPU `Vulkan0 + Vulkan0`, `-sm layer`, `-fa on`, `128` tok/req)

| Concurrency | Total Tokens | Wall Time | Aggregate Throughput | Per-User Decode | vs Previous Records |
| ---: | ---: | ---: | ---: | ---: | --- |
| `conc = 1` | `128` | `13.47 s` | `9.50 tok/s` | `9.93 tok/s` | Verified coherent (`chat/completions`) |
| `conc = 4` | `512` | `15.27 s` | `33.54 tok/s` | `9.09 tok/s` | Amortizes Borealis `~80 µs` MoE op floor |
| `conc = 8` | `1,024` | `18.17 s` | **`56.35 tok/s`** | `7.44 tok/s` | `+26.8%` vs Pure Linux `CPU \|\| CPU` (`44.45`) |
| `conc = 16` | `2,048` | `22.20 s` | **`92.23 tok/s`** | `6.38 tok/s` | **`+61.7%` vs Linux+macOS Metal4 record (`57.03`)** |
| **`conc = 24`** | **`3,072`** | **`20.79 s`** | **`147.74 tok/s`** | **`6.94 tok/s`** | **All-time two-node M6 record (`2.59×` vs Metal4 `57.03`, `3.32×` vs Linux `CPU \|\| CPU` `44.45`)!** |

*All runs verified coherent with zero errors, `< 64 °C` peak (`SMC TVDP`), and Btrfs device error counters `[0, 0, 0, 0, 0]` on both nodes.*
