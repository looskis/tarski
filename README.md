# Tarski OS

Tarski OS is an experimental Linux system for Apple Silicon built on Omarchy. The aim is to give an always-on Mac mini a job by voice, follow up by text, and let an agent keep working after you leave. The owner should be able to inspect the job, its permissions, and its results from a shell or desktop.

Today this repository provides the Omarchy version pin, a tool for preparing a patched checkout, and tests for the changes Tarski carries. The M6 hardware work runs on a development machine. Voice and text job control are planned, and there is no downloadable Tarski installer yet.

## Try it on your development machine

You need Git with sparse-checkout support, Python 3.7 or newer, Bash 4 or newer, and network access to GitHub. The test runs on Linux or macOS without administrator rights or access to a Mac mini. On macOS, check `bash --version` and select a newer Bash if necessary.

```sh
git clone https://github.com/looskis/tarski.git
cd tarski
python3 tools/omarchy.py status
python3 tools/omarchy.py prepare build/omarchy-pinned --first-run-only
bash build/omarchy-pinned/test/shell.d/first-run-test.sh
```

The first command after cloning reports the pinned and latest stable Omarchy releases. Preparation creates a new checkout and stages Tarski’s patches in its Git index. The test should exit successfully, including the case where an administrator explicitly masked a service. Inspect the changes with `git -C build/omarchy-pinned diff --cached`. Each preparation needs a new destination directory.

## Project status

| Area | Current result |
| --- | --- |
| Native boot | One M6 Mac mini boots Tarski Linux (`7.3.0-tarski-phase2-r1+`) autonomously from its internal SSD across unattended cold reboots (`36 s` to GPU-composed Hyprland desktop), with Btrfs `[0,0,0,0,0]` and `execmem-confine` verified. |
| CPU | All twelve cores (`6 P+M @ 3.924 GHz`, `6 E @ 2.940 GHz`) passed a 300 s continuous soak (`Qwen2.5-3B` `52.1 tok/s`, `Qwen2.5-7B` `28.0 tok/s`, `<80 °C`, `tarski-fan-watchdog` active). |
| GPU | Native Mesa Borealis Vulkan sustains **`124.6 GB/s`** DRAM bandwidth (`bad=0`) and up to `447.9 tok/s` `pp512` (`Qwen2.5-3B`), with cold-boot persistent Hyprland and the `34.1×` K1 compute barrier bottleneck root-caused. |
| Neural Engine | Both M6 Neural Engine cores (`ane0` and `ane1`) execute Linux-owned firmware unprivileged, achieving `285.7 µs` median kernel latency (**12.1×** speedup), **4,429 steady-state calls/s** standalone and **4,264 calls/s** simultaneously alongside distributed LLM inference. See [M6 Dual-ANE Bring-Up & Optimization](docs/m6-dual-ane.md). |
| 40 Gbps USB4 & Distributed Inference | Two 16 GiB M6 minis connected over 40 Gbps USB4 (`35.8 Gbps` RX, `70 µs` RTT, `>707 GB` with `0` errors) run >16 GiB models (`Gemma 4 26B-A4B` `27.63 tok/s` single / **`57.03 tok/s`** `conc=8`, `Inkling 2 Mini 26.4B` `19.24 tok/s` + first-ever N-node MoE P2P `-sm tensor`, `Qwen3-30B-A3B` `34.72 tok/s`, `Qwen2.5-32B`), beat solo Metal4 on `Qwen2.5-7B` (`36.12` vs `29.34 tok/s`), verify live `world=3` P2P AllReduce, and run all 5 silicon engines simultaneously. See [Distributed Inference Guide](docs/m6-usb4-distributed-inference.md) and [Complete Phase 2 Benchmarks](docs/m6-distributed-benchmarks.md). |
| Agents and voice | The intended interface is voice and text over the same persistent job. The public release currently contains the OS integration and cluster tools. |

See [M6 hardware results](docs/hardware-status.md) and [Complete Phase 2 Benchmarks](docs/m6-distributed-benchmarks.md) for all measured results. See [Development and updates](docs/development.md) to try a new Omarchy release, contribute a patch, or work on a Tarski feature.

## Licensing

Tarski-owned source and documentation use the [MIT license](LICENSE). Patches under `patches/omarchy/` include upstream source and test context covered by [Omarchy’s MIT notice](LICENSES/Omarchy-MIT.txt). The source preparation tool downloads Omarchy from its upstream repository. Apple firmware and device-bound boot images are outside this distribution.
