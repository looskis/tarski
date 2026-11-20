# M6 hardware results

The following results were observed on one Mac mini M6 (Mac18,5) in November 2026. They describe specific lab runs. Reproducing the hardware boot requires a matched kernel, device tree, bootloader, firmware and an appropriately enrolled machine. The public `tools/omarchy.py` command prepares desktop source code only.

| Subsystem | What was tested | Qualification still needed |
| --- | --- | --- |
| Boot, storage and networking | Linux started autonomously from the internal SSD. The system reached a persistent desktop with Ethernet and SSH available. Filesystem error counters were checked during the CPU and GPU runs. | Repeated cold boots, installation on a second mini and a rehearsed full-system restore. |
| CPU | All twelve CPUs came online. Known-answer hashes passed on each core individually and on all twelve concurrently. CPU 0 also exchanged data with each secondary core. | Long-duration workloads, frequency scaling and power management. |
| Display and graphics | Two offscreen 64×64 images matched their expected values at all 8,192 pixels. A later Hyprland session used the Apple M6 GPU and responded visibly to keyboard and mouse input at 1280×720. | Reliable display wake, persistent GPU desktop startup and broader mode testing. Scanout still involves a CPU copy. |
| GPU compute | A native GLES compute shader produced 4,096 correct integer additions. Results were read back and checked, including that input buffers were intact. | Real inference workloads, throughput and broader compute API coverage. |
| Neural Engine and media engines | No qualified workload is reported here. | Driver and workload validation. |

The public record gives workload sizes and outcomes so readers can judge the scope of each result. Raw workstation logs, desktop captures, enrollment records and recovery archives are maintained privately. Qualification on this machine does not establish support for other Apple Silicon models.
