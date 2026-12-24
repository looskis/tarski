# Contributing to Tarski OS

Thank you for your interest in Tarski OS! You do **not** need Apple M6 hardware to develop or test changes — the full Rust workspace (`tarskid/`) compiles and runs end-to-end multi-node mTLS, OpenRaft, BLAKE3 CAS, CoW workspace, scheduler, inference, and sandbox tests on standard macOS and Linux machines.

## Repository Layout

| Path | Purpose |
| --- | --- |
| `tarskid/` | Native Rust 2024 workspace (13 crates + `tarskid` daemon & `tarski` CLI) |
| `os/` | Role-adaptive Linux system layer (systemd, udev, sysctl, USB4 hotplug, Btrfs rootfs installer) |
| `ci/` | Distributed CI pipeline manifests executed by `tarski ci run` |
| `docs/` | Architecture RFC ([RFC-0001](docs/rfc-0001-tarski-os-architecture.md)), install guides, and hardware benchmarks |
| `tools/` | Standalone hardware benchmark utilities (`tarski-ane-bench.c`) |
| `patches/` & `upstream/` | Upstream `llama.cpp` distributed patch and optional pinned Omarchy patches |

## Language & Engineering Principles

- **100% native Rust for Tarski tooling and services** — Python files are rejected by CI (`git ls-files '*.py'` must remain empty). Shell scripts are limited to minimal OS/packaging glue (`os/`, `tarskid/scripts/`).
- **Zero-bloat Worker target:** Keep `tarskid` idle RSS `< 60 MiB` (currently `~13 MiB`) and headless Worker OS RAM `< 500 MiB`.
- **No private lab data in commits:** Never commit private LAN/Tailscale IPs, hostnames, SSH keys, credentials, or device-bound Apple firmware/boot assets. Local lab artifacts belong under git-ignored `build/`.

## Running Checks Locally

```sh
# Format, clippy (-D warnings), all workspace tests, shell syntax, and hygiene checks:
make check

# Or run Cargo directly:
cargo fmt --manifest-path tarskid/Cargo.toml --all -- --check
cargo clippy --manifest-path tarskid/Cargo.toml --workspace --all-targets -- -D warnings
cargo test --manifest-path tarskid/Cargo.toml --workspace
```

## Pull Requests & CI

1. Branch off `main` with a focused change and clear commit messages.
2. Every PR automatically runs Tier 1 CI (`.github/workflows/ci.yml`) on Linux (`x86_64` + static `aarch64-musl`) and macOS (`arm64`).
3. Hardware-specific changes can additionally be validated on bare-metal M6 nodes via Tier 2 CI (`.github/workflows/bare-metal-ci.yml`) once a maintainer applies the `run-hardware-ci` label.
4. For major architectural changes, open an RFC under `docs/` following the structure of [RFC-0001](docs/rfc-0001-tarski-os-architecture.md).
