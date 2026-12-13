# Apple M6 (`T8152`) Single-Node CPU, GPU & Memory Inference Optimization on Linux

In December 2026, Tarski OS completed single-node CPU, GPU, unified memory bandwidth, thermal, and Vulkan userspace optimization on a base Apple M6 Mac mini (`Mac18,5` / `J873g` / `T8152`, 16 GiB unified RAM, 12-core tri-tier `2P + 4M + 6E` CPU with full `SME2`/`SME2.1`, 12-core `G18G B1` GPU, dual ANE) running Linux `7.3.0-tarski-infer-r1` alongside a native GPU-composed Hyprland desktop and live dual-ANE runtime.

All numbers below were measured directly on live silicon with strict single-variable checkpointing (`Baseline A0 -> A1 -> Bench B -> Bench C0 -> Bench C1 -> Bench D`) and verified across a 5-minute sustained multi-engine load and an unattended cold reboot.

---

## Root Causes Addressed

1. **Unified DRAM bandwidth pinned at `DCS=0` (`~20.7 GB/s`):**
   - The earlier bring-up DTB omitted `apple,t8152-pmc` (`power-management@302800000`) and `apple,t8152-clpc` (`performance-controller@1`). Without PMC/CLPC voting, the DRAM controller (DCS) and fabric (SOC) stayed locked at state `0`, capping both Vulkan GPU copy bandwidth (`20.67 GB/s`) and CPU-SME2 token generation (`10.01 tok/s` on 3B Q4_K_M) regardless of CPU clock speed.
   - **Fix:** Enabled `apple,t8152-pmc` and `apple,t8152-clpc` in the device tree (`DCS=0..7`, `SOC=0..4`) with zero phandle shifts, plus upstream `g18/demand.c` wiring and `ane_h18` configured with `pmc_floor=0` so kernel `apple-clpc` owns voter agent-1 cleanly.

2. **CPU clocks locked at `powersave` minimum + passive `65°C` trips + static `1,000 RPM` SMC auto fan:**
   - Default bring-up left `policy0` (`2P + 4M`, CPUs `0,7-11`) pinned at `1.440 GHz` and `policy1` (`6E`, CPUs `1-6`) pinned at `0.972 GHz`, while SMC automatic mode leaves the M6 fan at `1,000 RPM` even past `90°C`.
   - **Fix:** Deployed a root-only thermal fan watchdog (`tarski-fan-watchdog.service`) driving `macsmc_hwmon` `fan1_target` smoothly across `1,000 -> 5,200 RPM` with a hardware-verified emergency rollback guard (`92°C` VRM/package abort ceiling; never touching `fan_control=1`), raised the 125 kernel thermal zone passive trips from `65°C/2°C` to `95°C/5°C`, and activated `schedutil` full OPP scaling (`4.788 GHz` P/M, `2.940 GHz` E) post-desktop via `tarski-perf.service`.

3. **Synchronous serial logging and per-dispatch G18 compute pool thrashing:**
   - `ignore_loglevel=Y` + `g18_kick_log=1` serialized `dev_info` output onto `ttyDC0` on every GPU dispatch.
   - `g18/initdata/application_compute.rs` used exact compute-plan equality, causing 1,100+ shared compute pool reallocations and UAT alias rebuilds per short decode run as shaders alternated workgroup/block counts.
   - **Fix:** Silenced console `ignore_loglevel=N` post-boot, set `g18_kick_log=0`, and added a runtime-toggleable `g18_app_fastpath=1` path in `application_compute.rs` + `compute_plan.rs` (monotonic non-shrinking shared compute pool, same-VM cached UAT aliases, and zeroed-in-place `driver_preempt` reuse). Same-boot A/B (`fastpath=0` vs `fastpath=1`) cut compute pool reallocations from `1,104` down to `1` and reduced host submit prep to `3–8 µs`.

4. **KleidiAI SME2 build on GCC 16 (non-streaming SVE `SIGILL`) and Borealis Mesa upgrade:**
   - Apple M6 implements `SME2`/`SME2.1` (Streaming SVE inside `smstart`/`smstop`) without non-streaming SVE; GCC 16 emitted a non-streaming SVE instruction inside KleidiAI's C wrapper when compiled with `-march=armv8.2-a+sve+sve2`. Compiling KleidiAI's C wrappers with `-march=armv8.6-a+dotprod+i8mm+fp16+bf16` while gating inline SME assembly with `.arch armv8.2-a+sve+sve2+sme+sme2` unlocked full clean SME2 acceleration in `llama.cpp`.
   - Upgrading `mesa-aurora` + `vulkan-aurora` from Nov 15 (`d4ad4a4dce6-1`) to Nov 30 (`26.3.0_devel.202611260351.36623c0a4a5-3`) removed `precomp helper` stderr spam and pushed raw Vulkan DRAM bandwidth from `81.67 GB/s` to **`119.20 GB/s`** and Vulkan prefill from `243.13 tok/s` to **`371.82 tok/s`**.

---

## Controlled A/B Progression (`Qwen2.5-3B-Instruct Q4_K_M`, 1.95 GiB)

| Metric | A0 (`1.44/0.972 GHz`, `ignore_loglevel=Y`) | A1 (`1.44/0.972 GHz`, `ignore_loglevel=N`) | B (`4.788/2.940 GHz`, `DCS=0`) | C0 (`infer-r1`, `fastpath=0`, Nov 15 Mesa) | C1 (`infer-r1`, `fastpath=1`, Nov 15 Mesa) | **D (`infer-r1`, Nov 30 Mesa + tuned flags)** | Total Gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw Vulkan DRAM BW (`vk_bw`, 256 MiB, `bad=0`) | — | `20.68 GB/s` | `20.67 GB/s` | — | `81.67 GB/s` | **`119.20 GB/s`** | **5.77×** |
| CPU-SME2 Prefill (`pp512`, best thread count) | `71.26 t/s` (`t=8`) | `71.26 t/s` | `173.31 t/s` (`t=12`) | — | `226.33 t/s` (`t=8`) | **`235.57 t/s`** (`t=9, -fa 1`) | **3.31×** |
| CPU-SME2 Decode (`tg64`, best thread count) | `9.72 t/s` (`t=8`) | `9.72 t/s` | `10.01 t/s` (`t=8`) | — | `49.54 t/s` (`t=8`) | **`52.23 t/s`** (`t=8, -fa 1, q8_0 KV`) | **5.37×** |
| Vulkan GPU Prefill (`pp128`, `-ngl 99 -fa 0`) | `22.74 t/s` | `34.46 t/s` | `47.45 t/s` | `64.60 t/s` | `92.27 t/s` | **`133.76 t/s`** (`150.90` w/ `-fa 1`) | **5.88×** |
| Vulkan GPU Prefill (`pp512`, `-ngl 99 -fa 0`) | — | `86.03 t/s` | `103.21 t/s` | `192.57 t/s` | `243.13 t/s` | **`359.15 t/s`** (`371.82` on `pp2048`) | **4.17×** |
| Vulkan GPU Decode (`tg32`, `-ngl 99 -fa 0`) | `0.32 t/s` (`tg16`) | `0.53 t/s` | `0.75 t/s` | `1.30 t/s` (`tg16`) | `2.38 t/s` | **`2.55 t/s`** | **7.97×** |

### Larger Model Qualification (`Qwen2.5-7B-Instruct Q4_K_M`, 4.36 GiB)

| Backend / Flags | `pp128` | `pp512` | `pp1024` | `tg64` / `tg16` | Coherent Output Check |
| --- | ---: | ---: | ---: | ---: | --- |
| CPU-SME2 (`-dev none -ngl 0 -t 8 -fa 1`) | **`107.97 t/s`** | **`107.61 t/s`** | — | `21.91 t/s` (`tg64`) | PASS (`"The capital of France is Paris."`) |
| CPU-SME2 (`-dev none -ngl 0 -t 9 -fa 1`) | `104.04 t/s` | `101.28 t/s` | — | **`22.89 t/s`** (`tg64`, ~107 GB/s eff. BW) | PASS |
| Vulkan GPU (`-ngl 99 -fa 0 -ub 2048`, fits in 7.5 GiB heap) | — | **`176.43 t/s`** (1.64× CPU) | **`170.32 t/s`** | `2.50 t/s` (`tg16`) | PASS (`"The capital of France is Paris."`) |

---

## Remaining Known Gaps (Clearly Identified)

1. **Vulkan single-token decode (`~2.55 tok/s`):** Kernel `G18_JOB_PHASES` confirms host submit prep is `3–8 µs`, while current Borealis (`libvulkan_asahi.so`, Nov 30) still submits ~740 individual synchronous CDM compute jobs per token (~530 µs firmware round-trip each) because `HK_PACK_CDM_SUBMIT` is not yet enabled on G18G. For single-stream local inference today, **CPU-SME2 (`-t 8 -fa 1`)** is the optimal decode path (`52.2 tok/s` on 3B, `22.9 tok/s` on 7B), while **Vulkan GPU (`-ngl 99 -ub 2048`)** excels at large prompt prefill (`371.8 tok/s` on 3B, `176.4 tok/s` on 7B).
2. **Vulkan Flash Attention (`-fa 1`):** `pp128` runs at `150.90 tok/s`, then `flash_attn_f32_f16_aligned` hits an AGX3 binary packer error (`exp2 [d32:reg130]`) in Nov 30 Mesa; `-fa 0` runs cleanly and coherently on Vulkan while `-fa 1` runs cleanly on CPU-SME2.
3. **`apple_clpc_gpu_get()` T8152 compatible list:** Upstream `drivers/soc/apple/clpc.c` does not yet include `"apple,t8152-clpc"` in `apple_clpc_gpu_get()`'s allowlist (`-EINVAL`), so GPU-only workloads rely on CPU cluster busyness to raise `DCS=7/SOC=4` (which already reached `119.20 GB/s`); adding `"apple,t8152-clpc"` to that allowlist will enable direct idle-CPU GPU demand voting in the next kernel revision.

---

## 5-Minute Sustained Multi-Engine Thermal & Cold-Reboot Qualification

- **5-minute sustained load (`327.0 s`, 11 continuous rounds)** interleaving `Qwen2.5-7B` CPU-SME2 (`pp512 + tg128`), `256 MiB` Vulkan DRAM bandwidth (`vk_bw`), `Qwen2.5-3B` Vulkan GPU prefill (`pp512`), and concurrent dual-ANE (`ane0` + `ane1`) `256×256` FP16 matvec:
  - **Zero thermal throttling:** Round 1 `7B CPU-SME2 tg128 = 23.77 t/s`, Round 10 = `24.04 t/s`, Round 11 = `23.16 t/s`; `3B Vulkan pp512` held `345–360 t/s`.
  - **Thermal envelope:** `peak_cpu = 67.83°C`, `peak_gpu = 51.47°C`, `peak_vrm = 76.95°C`, `max_fan = 4,906 RPM`, `guard_tripped = false`.
  - **Integrity:** `11/11` dual-ANE bit-exact (`mismatches=0`, `max_abs_err=0`, `pad_nz=0`), `11/11` `vk_bw bad=0`, zero GPU hangs/recoveries, `0/0/0/0/0` Btrfs device error counters.
- **Unattended cold reboot:** Clean halt + cold boot automatically started all 5 services (`tarski-gpu-init`, `looski-lab-desktop` on Nov 30 Mesa at `1920×1080`, `tarski-ane` with `/dev/ane0` + `/dev/ane1`, `tarski-fan-watchdog`, and `tarski-perf` at `schedutil 4.788/2.940 GHz`), passing all post-reboot CPU-SME2 (`52.24 tok/s`), Vulkan prefill (`332.60 tok/s`), `vk_bw` (`bad=0`), dual-ANE bit-exact, and `0/0/0/0/0` Btrfs checks.
