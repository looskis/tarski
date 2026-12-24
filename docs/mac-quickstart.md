# Tarski OS Stage 1 — Apple Silicon Mac Quickstart & Test Guide

This guide covers loading and testing `tarskid` + `tarski` (Stage 1: mTLS 1.3 QUIC mesh, embedded OpenRaft + SQLite WAL metadata, live physics telemetry, zero-duplicate BLAKE3 CAS bulk streaming, and APFS `clonefile` / Linux Btrfs CoW workspaces) on macOS Apple Silicon — standalone, Mac↔Mac over Thunderbolt/USB4 or LAN, or Mac↔Tarski Linux M6 mini.

## 1. Build & Package the Self-Contained Mac Bundle

```sh
./tarskid/scripts/package-mac.sh
```

This builds stripped, ad-hoc signed `aarch64-apple-darwin` release binaries into:
- `tarskid/dist/tarski-macos-arm64/`
- `tarskid/dist/tarski-macos-arm64.tar.gz` (ready to AirDrop, `scp`, or copy onto any Apple Silicon Mac)

## 2. One-Command Turnkey Self-Test on Any Mac

Copy `tarski-macos-arm64.tar.gz` onto a Mac, unpack it, and run:

```sh
tar -xzf tarski-macos-arm64.tar.gz
cd tarski-macos-arm64
./smoke-test-mac.sh
```

The smoke test spins up two real `tarskid` processes and verifies:
1. Ed25519 Cluster CA bootstrap, pinned mTLS 1.3 enrollment, and automatic Raft Voter promotion.
2. Live Apple Silicon physics telemetry (`vm_stat` available RAM, Metal VRAM budget, thermal pressure, load, interface counters, daemon RSS) gossiped across nodes + deterministic USB4 `/30` fabric planning.
3. Zero-duplicate BLAKE3 CAS import (64 MiB synthetic GGUF via APFS `clonefile`) + mTLS TCP `tarski-cas/1` bulk streaming throughput + 0-byte deduplication on repeat pull.
4. APFS CoW workspace snapshot, initial sync, incremental FastCDC delta sync (skipping unchanged 8 MiB binary chunks on a 1-line code edit), instant CoW fork, 3-way LCA merge with explicit conflict reporting, and atomic rollback.
5. Durable multi-channel (voice + text) job ledger and mid-flight revocation epoch surviving a full 2-node cold restart.

*(Set `TARSKI_SMOKE_BLOB_MIB=512` to benchmark a larger CAS transfer.)*

## 3. Install Permanently on a Mac

```sh
./install-mac.sh                # installs to ~/.local/bin
# Optional: generate ~/Library/LaunchAgents/io.tarski.tarskid.plist
./install-mac.sh --launchd
```

## 4. Real Two-Mac (or Mac ↔ Tarski Linux M6) Cluster Test

### Over Thunderbolt / USB4 Bridge (`bridge0`) or LAN

Find each machine's Thunderbolt Bridge (`bridge0`, typically `169.254.x.y` or a static `/30` like `10.42.0.1` ↔ `10.42.0.2`) or LAN IP (`en0`).

**Node 1 (Mac 1 or Tarski Linux M6):**
```sh
DATA="$HOME/Library/Application Support/Tarski"
tarskid init --data-dir "$DATA" --name mac-1 --listen 10.42.0.1:7420 --role workstation
tarskid run --data-dir "$DATA"
```

In a second terminal on Node 1:
```sh
export TARSKI_SOCKET="$HOME/Library/Application Support/Tarski/tarskid.sock"
tarski status
# Use --role voter for always-on Mac minis, or --role learner for laptops that sleep/unplug:
tarski cluster token --role voter
```

**Node 2 (Mac 2):**
```sh
DATA="$HOME/Library/Application Support/Tarski"
tarskid join --data-dir "$DATA" --name mac-2 --listen 10.42.0.2:7420 --token "<PASTE_TOKEN>" --role worker
tarskid run --data-dir "$DATA"
```

### Exercise Live Multi-Machine CAS & CoW Workspaces

```sh
# 1. Inspect live cross-node physics telemetry & USB4 plan:
tarski status
tarski fabric plan

# 2. Import a real GGUF model on Node 1 (zero-copy APFS clonefile) and pull on Node 2 over :7421:
tarski cas import /path/to/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf --slug gemma4-26b.gguf
# On Node 2:
tarski cas pull gemma4-26b.gguf

# 3. Create an APFS CoW workspace from a local repo and FastCDC delta-sync to Node 2:
tarski tenant create personal
tarski ws create --tenant personal --name my-repo --from-dir ~/projects/my-repo
tarski ws sync <ws_id> --to mac-2

# 4. Edit a file inside `$(tarski ws path <ws_id>)` and re-sync — only changed FastCDC chunks move:
tarski ws sync <ws_id> --to mac-2
```
