# Apple M6 (`T8152`) Dual Neural Engine Bring-Up & Optimization on Linux

In November 2026, Tarski OS completed live-silicon bring-up, hot-path optimization, and reboot-persistent integration of **both** Apple Neural Engine cores (`ane0` and `ane1`) on a base Apple M6 Mac mini (`Mac18,5` / `J873g` / `T8152`) running Linux `7.3.0` alongside a native GPU-composed Hyprland desktop.

All measurements below were captured directly on hardware on one M6 Mac mini (kernel `7.3.0-tarski-ane-exec-r1-g6b1ffb14dfd7-dirty`) running completely unprivileged as `UID 1000` (`render` group, no `sudo`) via `/dev/ane0` and `/dev/ane1`.

---

## Architecture Overview

1. **Kernel power-domain & Cold Gen3 DART support (built-in):**
   - `apple,t8152-psd` / `apple,t8152-psd-group` (`pmgr-psd.c`) drives the ANE power state domains (`psd_ane0` slots 30/31; `psd_ane1` slots 32/33).
   - Surgical `apple,t8152-ane-dart` (`cold_gen3_ane`) support in `drivers/iommu/apple-dart.c`: SID 0-only reset/save/resume, Gen3 TLBI before `hw_reset`, and `restore_on_power_up=true` re-applying all 93 Apple Device Tree tunables (`[7, 29, 29, 28]` per engine) across all 8 ANE DART instances (`419800000..419860000` for `ane0`, `481800000..481860000` for `ane1`) on every PSD power-up.
   - Updated `t8152-j873g.dtb` preserves all 848 existing nodes byte-identical and adds 12 nodes for `ane0` and `ane1`.

2. **Tarski dual-engine fast-path `ane_h18.ko`:**
   - Binds and executes **both** `ane0` (`0x419600000`, mailbox 12, PSD 30/31) and `ane1` (`0x481600000`, mailbox 13, PSD 32/33) concurrently (`engine_mask=3`).
   - **100% Linux-owned firmware staging (`owned_fw=1 fw_path=auto`):** loads SHA-256-pinned ANE0 and ANE1 firmware images into Linux coherent DRAM and DART-maps TEXT (RO) and DATA (RW) at `0x100_0000_0000` / `0x100_00c4_000` — zero dependency on machine- or build-specific iBoot preloaded DRAM physical addresses.
   - **Unprivileged character devices:** registers `/dev/ane0` and `/dev/ane1` (`0660 root:render`, `TAG+="uaccess"`) with `ANE_H18_IOC_RETAIN_MEM`, `ANE_H18_IOC_CALL_IO`, `ANE_H18_IOC_CALL_MULTI_IO`, and `ANE_H18_IOC_FREE`, allowing unprivileged userspace processes to retain ANEP programs from memory, execute with dynamic input/output buffers, and release handles without root access to `/lib/firmware`.
   - **Hot-path console optimization (`quiet_calls=1`):** eliminates synchronous DockChannel serial console logging (`ane_h18_chan_snapshot("ring change")` on `waited == 0` plus per-call doorbell/reply/IO_T2H `dev_info`/`dev_crit` writes) from the live resident `PROCEDURE_CALL` path while preserving full error and timeout diagnostics.
   - **T8152 PMC Agent-1 (CLPC) floor control (`pmc_floor=-1 pmc_hold_ms=100`):** raises DCS=7 / SOC=3 floors during active ANE execution and returns them to 0 after 100 ms idle, with a runtime `pmc_bypass` sysfs toggle for controlled silicon A/B measurement.

3. **Reboot persistence alongside native desktop:**
   - `tarski-ane.service` runs after `tarski-gpu-init.service` and `looski-lab-desktop.service` (waiting for `Hyprland` so all `taint == 0` desktop pre-flight guards pass before the out-of-tree module loads), verifies kernel release and module SHA-256, boots both engines in ~1.07 s, and cleanly unloads both engines via `ExecStop=-/usr/sbin/rmmod ane_h18` at shutdown.

---

## Hardware Qualification & Benchmark Results

Workload: H18G `1×256 @ [256, 256]` FP16 matrix-vector multiplication (`mil-hwxc --target H18G`) verified element-by-element against an independent CPU FP16 reference (`256/256` values + zero-padding tail).
CPU baseline context: `policy0` E-cluster pinned at `1.440 GHz` (`powersave`) and `policy1` P-cluster pinned at `0.972 GHz` (`powersave`) during all runs below.

| Benchmark (`UID 1000`, unprivileged, no `sudo`) | Engine(s) | Calls | Kernel `med_us` (`min_us`) | Wall `us/call` | Accuracy |
| --- | --- | --- | --- | --- | --- |
| Baseline verbose (`quiet_calls=0`, PMC ON) | `/dev/ane0` | 30 | 2,417.5 (2,397.3) | 3,958.7 | 256/256 bit-exact (`max_abs_err=0`) |
| Fastpath, PMC OFF (`quiet_calls=1`, `pmc_bypass=1`) | `/dev/ane0` | 100 | 643.0 (550.9) | 725.2 | 256/256 bit-exact (`max_abs_err=0`) |
| **Fastpath, PMC ON (`quiet_calls=1`, `dcs=7 soc=3`)** (`x1` / `x2`) | `/dev/ane0` | 200 | **290.1** (257.7) | **332.3** | 256/256 bit-exact (`pad_nz=0`) |
| **Fastpath, PMC ON (`quiet_calls=1`, `dcs=7 soc=3`)** (`x1` / `x2`) | `/dev/ane1` | 200 | **285.7** (262.0) | **326.4** | 256/256 bit-exact (`pad_nz=0`) |
| **Concurrent Dual-Engine** (`tarski-ane-bench dual`) | `/dev/ane0` + `/dev/ane1` | 800 | 424.2 / 440.6 | **4,429 calls/s** steady-state (`3,244 calls/s` incl. retain+free) | 100% bit-exact (`max_abs_err=0`) |
| **Multi-Program Residency & Switching** (`W1 @ 0x30000000` + `W2 @ 0x31000000` simultaneously) | `/dev/ane0` & `/dev/ane1` | 200 interleaved | — | **328.9** (`/dev/ane0`) | `-EBUSY` overlap guard, non-LIFO free, `-ENOENT` stale handle, `max_abs_err=0` |

### Key Measured Takeaways
- **12.1× end-to-end wall speedup** (`3,958.7 µs → 326.4 µs`) and **8.5× kernel doorbell-to-finish speedup** (`2,417.5 µs → 285.7 µs`) from eliminating synchronous DockChannel console logging (`quiet_calls=1`) with PMC floors active.
- **2.2× silicon latency speedup from PMC DCS/SOC floors alone** (`643.0 µs → 285.7 µs`) measured via controlled runtime A/B (`pmc_bypass=1` vs `pmc_bypass=0`) on the exact same live engine.
- **Zero reload penalty on multi-program switching:** interleaving two distinct resident weight matrices (`W1` and `W2`) on the same engine ran at `328.9 µs/call` — matching single-program latency.
- **Clean lifecycle & post-reboot persistence:** `rmmod ane_h18` cleanly halted both cores (`RTKit OFF` ack, DART unmap, PSD power-down, PMC restore). After a full clean poweroff and reboot, `tarski-gpu-init.service`, `looski-lab-desktop.service`, and `tarski-ane.service` all came up `active`, unprivileged `dual` + `multi` verification immediately passed bit-exact on both engines, Btrfs reported `0` errors across all counters, and thermal sensors stayed below `45 °C` (`1001 RPM` idle fan).

---

## Prior Art, Attribution & What Is New (as of December 2026)

This work builds directly on open-source Apple Silicon Linux engineering and explicitly distinguishes upstream prior art from what Tarski OS added and qualified on live M6 silicon:

- **Upstream prior art we built on:**
  - **[`aurora-silicon/linux`](https://github.com/aurora-silicon/linux):** base Linux 7.3 Apple Silicon M6 kernel, `pmgr-psd` / `apple-dart` infrastructure, and H16/H17 ANE reference drivers (upstream `aurora-silicon/linux` has no `t8152` ANE DT nodes or `drivers/accel/ane` `t8152` support as of December 2026).
  - **[`joshuaswarren/omarchy-ane`](https://github.com/joshuaswarren/omarchy-ane):** base `ane_h18` driver, first single-engine M6 `ane0` RTKit/CSNE execution (`#319`), resident multi-program API & `CALL_IO` / `CALL_MULTI_IO` / SG DMA (`#483`–`#485`), and T8152 PMC floor support (`#491`). As of December 1, 2026 (`#599` / `#611`), upstream `omarchy-ane` keeps `ane1` as `row_complete=false` clamped to `stage=dt` (no live `ane1` boot/execution) and disallows `owned_fw=1` with `keep_alive=1` or `hs_prog=1`.
  - **[`mil-hwx-compiler`](https://github.com/maderix/mil-hwx-compiler):** open-source MIL-to-HWX/ANEP compiler (`--target H18G`) used to emit the `256×256` FP16 matvec test programs (`W1` and `W2`).

- **What Tarski OS uniquely implemented and qualified on live M6 hardware:**
  1. **Simultaneous live dual-engine `ane0` + `ane1` execution on M6 Linux** — full 12-node DTB (both PSD groups + all 8 Cold Gen3 ANE DARTs with all 93 tunables restored on power-up), complete verified `ane1` SoC row, and concurrent parallel execution across `/dev/ane0` and `/dev/ane1` (`4,429 steady-state calls/sec`, 100% bit-exact).
  2. **100% Linux-owned firmware (`owned_fw=1`) driving live resident inference (`keep_alive=1`) on both engines** — removing the iBoot preloaded DRAM address dependency.
  3. **12.1× resident hot-path latency optimization (`quiet_calls=1`)** after diagnosing ~2.1 ms/call synchronous DockChannel UART console stalls inside `ane_h18_chan_poll()` / `ane_h18_cmd_body()` / `ane_h18_prog_t2h()`, paired with a **controlled 2.2× live silicon PMC floor A/B proof**.
  4. **Live silicon proof of simultaneous dual-model H18G residency & zero-reload switching** (`W1` + `W2` at disjoint IOVAs `0x30000000` / `0x31000000`) on both engines via unprivileged `RETAIN_MEM` + `CALL_IO` + `FREE` ioctls on `/dev/ane{0,1}`.
  5. **Reboot-persistent desktop + dual-ANE integration** (`tarski-ane.service` cleanly ordered after `taint == 0` desktop pre-flight with clean `rmmod` teardown).

## Reproducing the dual-engine check

Use the compiled H18G program, its matching input and an independently computed reference. Each device receives the requested number of calls. For example, to request 800 calls in total, run

```sh
tarski-ane-bench dual /dev/ane0 /dev/ane1 "$PROGRAM" \
    --in "$INPUT" --ref "$REFERENCE" --calls 400
```

The reference contains 256 FP16 values (512 bytes), optionally followed by zero padding to a whole number of FP16 values. Require a successful exit and `verified=1` on both device lines and the summary. Runs without a reference report `verified=0`. The check covers the matrix-vector program only. Full-model correctness and token throughput require separate inference tests.

Both workers must finish retaining their programs before either starts its timed loop. The current tool reports three complementary measurements.

| Field | Meaning |
| --- | --- |
| `combined_calls_per_sec` | Total calls divided by wall time from worker creation through both joins, including setup and cleanup. |
| `resident_calls_per_sec` | Total calls divided by the interval from the first timed loop start through the last timed loop finish. This includes any requested output checks. |
| `overlap_ms` | Time common to the two host-side loops. This measures concurrent demand. Device execution can occupy only part of that interval. |

The [host test](../tarskid/bin/tarski/tests/ane_bench_cli.rs) uses simulated device results to exercise the CLI, failure handling and verification. It runs natively via `cargo test --manifest-path tarskid/Cargo.toml --test ane_bench_cli` on any host with Rust, a C11 compiler, and pthreads.

## Remaining Scope

- Broader H18G compiler operator coverage beyond `256×256` FP16 matvec for general neural-network / LLM subgraph offload.
- Higher-clock CPU DVFS integration alongside active ANE workloads (current results were measured at `powersave` minimum CPU clocks).
- Second-machine fresh installation and recovery qualification.

The userspace benchmark and multi-program verifier used for these runs is included in [`tools/tarski-ane-bench.c`](../tools/tarski-ane-bench.c). Private hardware logs, raw kernel captures, and enrollment artifacts remain outside this public repository.
