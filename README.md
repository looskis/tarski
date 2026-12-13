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
| Native boot | One M6 Mac mini boots Linux (`7.3.0-tarski-infer-r1`) autonomously from its internal SSD across unattended cold reboots, bringing up Ethernet, SSH, desktop, dual ANE, thermal watchdog, and CPU scaling automatically. |
| CPU & memory | All twelve tri-tier cores (`2P + 4M + 6E`) run with `schedutil` (`4.788 GHz` P/M, `2.940 GHz` E), `apple,t8152-pmc` + `apple,t8152-clpc` (`DCS=7/SOC=4`), and an active `fan1_target` thermal watchdog. KleidiAI `SME2` `llama.cpp` inference reaches **`52.23 tok/s`** decode / **`235.57 tok/s`** prefill on `Qwen2.5-3B Q4_K_M` and **`22.89 tok/s`** decode on `Qwen2.5-7B Q4_K_M` with zero throttling across a 5-minute sustained run. See [M6 Inference Optimization](docs/m6-inference-optimization.md). |
| GPU | Native Mesa Borealis runs a persistent `1920×1080` GPU-composed Hyprland desktop across cold reboots, reaches **`119.20 GB/s`** raw Vulkan DRAM bandwidth (`vk_bw`, `bad=0`), and achieves **`371.82 tok/s`** (`3B`) / **`176.43 tok/s`** (`7B`) Vulkan prompt prefill in `llama.cpp` with kernel `g18_app_fastpath=1`. See [M6 Inference Optimization](docs/m6-inference-optimization.md). |
| Neural Engine | Both M6 Neural Engine cores (`ane0` and `ane1`) execute Linux-owned firmware unprivileged via `/dev/ane0` and `/dev/ane1`, achieving `285.7 µs` median kernel latency (**12.1×** hot-path + PMC speedup), **4,429 steady-state calls/s** concurrent dual-engine throughput, simultaneous multi-program switching, and automatic reboot persistence alongside the desktop. See [M6 Dual-ANE Bring-Up & Optimization](docs/m6-dual-ane.md). |
| Agents and voice | The intended interface is voice and text over the same persistent job. The public release currently contains the OS integration tools. |

See [M6 hardware results](docs/hardware-status.md) for what was measured. See [Development and updates](docs/development.md) to try a new Omarchy release, contribute a patch, or work on a Tarski feature.

## Licensing

Tarski-owned source and documentation use the [MIT license](LICENSE). Patches under `patches/omarchy/` include upstream source and test context covered by [Omarchy’s MIT notice](LICENSES/Omarchy-MIT.txt). The source preparation tool downloads Omarchy from its upstream repository. Apple firmware and device-bound boot images are outside this distribution.
