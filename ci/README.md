# Tarski Bare-Metal & Distributed CI Pipelines

Tarski OS uses a two-tier CI model:

1. **Tier 1 — Portable Public CI ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)):** Runs on GitHub-hosted Linux (`ubuntu-latest`, `ubuntu-24.04-arm`) and macOS (`macos-latest`) runners for every PR. Validates `rustfmt`, `clippy -D warnings`, all workspace + integration tests, shell script syntax, JSON manifests, zero tracked Python files, and static `aarch64-unknown-linux-musl` builds.
2. **Tier 2 — Bare-Metal M6 Rack CI ([`.github/workflows/bare-metal-ci.yml`](../.github/workflows/bare-metal-ci.yml)):** Runs natively across physical Apple M6 Linux nodes over 40 Gbps USB4 (`rxe0` RoCEv2) using `tarski ci run` (Btrfs CoW workspace forks, FastCDC delta sync, `linux:landlock+cgroupv2+netns`, and Tier B `/dev/kvm` Cloud Hypervisor microVMs). Triggered on manual dispatch or when a maintainer adds the `run-hardware-ci` label to a PR.

## Pipelines

| Manifest | Sandbox Tiers | Purpose |
| --- | --- | --- |
| [`ci/portable-tier-a.json`](portable-tier-a.json) | Tier A (`landlock+cgroupv2+netns` / Seatbelt) | Portable 2-wave CI checking offline fabric planning, C11 `tarski-ane-bench` compilation (`-Werror`), OS shell lint, and sandbox escape containment. |
| [`ci/hybrid-tier-ab.json`](hybrid-tier-ab.json) | Tier A + Tier B (`linux:kvm:cloud-hypervisor`) | Exercises hardware-accelerated `/dev/kvm` Cloud Hypervisor microVMs alongside Tier A Landlock+cgroupv2 jobs across multiple USB4-linked M6 minis. |

## Running Locally on Any Tarski Cluster

```sh
# Tier A portable distributed CI
tarski ci run --pipeline ci/portable-tier-a.json --from-dir . --show-output

# Hybrid Tier A + Tier B KVM microVM distributed CI (Linux KVM hosts)
tarski ci run --pipeline ci/hybrid-tier-ab.json --from-dir . --show-output
```
