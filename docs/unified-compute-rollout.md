# Unified Compute Cluster Rollout & Reversible Migration Plan

This runbook describes how to transition a fleet of standalone loopback `tarskid` nodes into a single mTLS unified-compute cluster in two reversible phases (**2-node pilot → 4-node fleet**) without wiping prior node identities or data directories.

> [!IMPORTANT]
> Do not run any live migration commands until preflight checks confirm actual membership, socket ownership, and backup paths on every target node.

---

## 1. Why Standalone Nodes Require Explicit Migration

`tarskid join` (`join_cluster`) intentionally refuses to run against an already-initialized `data_dir` (`DaemonError::AlreadyInitialized`) so a live node's Cluster CA, Raft log, or local CAS can never be overwritten accidentally.

If target nodes were previously initialized independently (for example, each running a standalone single-node cluster bound to `127.0.0.1:7420`), they hold **distinct Cluster CAs and Raft cluster IDs** and cannot join each other in place without archiving their standalone state first.

---

## 2. Phase 0 — Read-Only Preflight Audit (No State Changes)

Before modifying any host, collect and confirm:

1. **Active service & bind address:** Verify `tarskid` systemd unit state, listening control address (`127.0.0.1` vs routable LAN/USB4 interface), and `tarski-cas/1` port reachability between peers.
2. **Actual cluster membership:** Using privileged access to the daemon Unix socket (`/var/lib/tarski/tarskid.sock`, mode `0600`), run `tarski status --json` on each node and record:
   - `cluster_id` (confirm whether nodes are standalone or already share a cluster)
   - `node_id`, `voters`, `learners`, `last_applied_index`
   - `data_dir` filesystem type (Btrfs vs ext4/APFS) and available scratch space
3. **Socket & lock file permissions:** Confirm the operator/runner group policy for `/var/lib/tarski/tarskid.sock` and the shared host exclusion lock path (`/run/tarski/host_exec.lock`, `0660` with shared supervisor group if an external guest runner shares the host).
4. **Peer link baseline:** Measure peer-to-peer transfer throughput over the intended control/CAS interface (LAN or USB4 `/30`) so scheduling cost parameters reflect real hardware links.

---

## 3. Quorum Topology Decision (3 Voters + 1 Learner vs 4 Voters)

| Topology | Quorum Size | Fault Tolerance | Recommendation |
| --- | --- | --- | --- |
| **3 Voters + 1 Learner** | 2 of 3 | Survives any 1 voter offline (or the learner offline) | **Recommended for 4-node fleet** — avoids even-voter split votes while keeping node 4 fully replicated and schedulable for compute |
| **4 Voters** | 3 of 4 | Survives 1 voter offline (higher write latency, no extra fault tolerance over 3 voters) | Only if operator explicitly requires all 4 nodes to vote |

*Note:* Raft Learners participate fully in telemetry gossip, CAS bulk pulls, CoW workspaces, artifact handoff, and sandboxed/microVM execution — learner status only keeps Raft voting quorum odd-sized.

---

## 4. Phase 1 — Reversible 2-Node Pilot (`node-1` + `node-2`)

### 4.1 Archive Prior Standalone State (Zero Data Loss)

On each pilot node:

```sh
sudo systemctl stop tarskid
sudo mv /var/lib/tarski /var/lib/tarski.pre-unified.$(date -u +%Y%m%dT%H%M%SZ)
sudo mkdir -p /var/lib/tarski
```

### 4.2 Bootstrap Trust Domain on `node-1`

Bind to a routable peer interface (not `127.0.0.1`) so peers can establish mTLS `tarski-ctrl/1` and `tarski-cas/1`:

```sh
sudo tarskid init \
  --data-dir /var/lib/tarski \
  --name node-1 \
  --listen <node-1-routable-ip>:7420 \
  --role worker
sudo systemctl start tarskid
```

Mint a single-use pinned join token on `node-1`:

```sh
sudo tarski cluster token --role voter --ttl-secs 600
```

### 4.3 Enroll `node-2`

```sh
sudo tarskid join \
  --data-dir /var/lib/tarski \
  --name node-2 \
  --listen <node-2-routable-ip>:7420 \
  --token "<single-use-token>" \
  --role worker
sudo systemctl start tarskid
```

### 4.4 Pilot Acceptance Gate (Must Pass Before Expanding to 4 Nodes)

1. `tarski status` on both nodes shows 1 shared `cluster_id`, `voters = 2`, live heartbeats from both nodes, and non-empty `boot_id` + monotonic `report_seq`.
2. `tarski sched` shows both nodes `Ready`, `schedulable=true`, real `host_cpus`, `scratch`, and fresh `age`.
3. **Single-use replay check:** Attempting to reuse the consumed join token fails cleanly.
4. **Hard eligibility check:** Submitting an oversized memory request or pinning an unavailable sandbox tier fails with `placement rejected` instead of falling back locally.
5. **Continuous DAG + artifact handoff:** Submit a 3-task synthetic DAG (`A -> C` with required named output containing an executable + symlink, plus slow independent `B`). Verify:
   - `C` starts immediately after `A` commits while `B` is still running.
   - `C` pulls verified chunks over `tarski-cas/1` and preserves POSIX modes + symlinks.
   - A task declaring a missing `required: true` output fails commit (`InvalidOutput`).
6. **Reboot & recovery check:** Reboot `node-2`, verify `node-1` transitions `node-2` to `Stale` after 6 seconds, detects the new `boot_id` on return, and resumes scheduling cleanly.
7. **Shared host lock check:** Verify an exclusive guest reservation acquires `/run/tarski/host_exec.lock` and blocks concurrent exclusive reservations from a second process.

---

## 5. Phase 2 — Expand to 4-Node Fleet (`node-3` Voter + `node-4` Learner)

Repeat §4.1 and §4.3 for `node-3` (`--role voter`) and `node-4` (`--role learner`, or `voter` per §3 decision).

Verify:
- `tarski status` shows 3 voters + 1 learner (4 total nodes), all `Ready`.
- Run a multi-task DAG across all 4 nodes with durable `--checkpoint` enabled; verify interruption and `--recover` preserves committed tasks and finishes only remaining work.
- Confirm daemon idle RSS remains `< 50 MiB` on headless workers.

---

## 6. USB4 Multi-Hop Daisy-Chain Forwarding & Opt-In TSO Toggle

When running concurrent bulk `tarski-cas/1` fan-out transfers across a multi-hop USB4 daisy chain (`MTU 9000`, `TCP MSS 8948`), Linux TCP segmentation offload (`tso`) on the sending `thunderbolt*` interface can trigger rising IPv4 fragmentation failures (`IpFragFails`) on intermediate forwarding nodes. When this happens, active multi-hop flows collapse to `cwnd 1–3` with `12–15%` retransmissions and stall around `~2 MB/s` per flow. Disabling TSO (`ethtool -K <iface> tso off`) on the sender's `thunderbolt*` link stops `IpFragFails` growth immediately and restores multi-hop concurrent fan-out completion to a few seconds.

Because direct single-hop links do not exhibit this failure, `os/bin/tarski-usb4-hotplug` leaves kernel TSO settings **untouched by default** and exposes an **opt-in, reversible** override.

### 6.1 Scoped Diagnostic Check (Read-Only)

Run before and during a multi-hop CAS transfer:

```sh
# On intermediate forwarding hops (check whether IpFragFails rises during transfer):
nstat -az IpFragFails

# On the sending node (inspect MSS, cwnd, and retransmissions on USB4 flows):
ss -ti dst 10.42.0.0/16

# On the sending node (inspect current TSO offload state):
ethtool -k thunderbolt0 | grep tcp-segmentation-offload
```

### 6.2 Opt-In Provisioning & One-Shot Test

To test live without persisting across hotplug or reboot:

```sh
sudo ethtool -K thunderbolt0 tso off
```

To persist the setting via `os/bin/tarski-usb4-hotplug`, configure one of the following opt-in sources (evaluated in precedence order; accepted values are `off` or `on`, comments starting with `#` are ignored):

1. Environment override: `TARSKI_USB4_TSO=off|on`
2. Peer-keyed file (**recommended** — survives `thunderbolt0`/`thunderbolt1` re-enumeration): `/etc/tarski/usb4-peer-<peer>.tso`
3. Interface-keyed file: `/etc/tarski/usb4-<iface>.tso`
4. Global USB4 opt-in file: `/etc/tarski/usb4-tso`

Example (peer-keyed opt-in on a sender node):

```sh
echo "off" | sudo tee /etc/tarski/usb4-peer-<peer>.tso >/dev/null
sudo /usr/local/bin/tarski-usb4-hotplug thunderbolt0
ethtool -k thunderbolt0 | grep tcp-segmentation-offload
```

Verify the hotplug parser and precedence locally without modifying any host interface:

```sh
bash os/scripts/test-usb4-hotplug-tso.sh
```

### 6.3 Instant TSO Rollback

Restore kernel TSO immediately and remove the opt-in file:

```sh
sudo ethtool -K thunderbolt0 tso on
sudo rm -f /etc/tarski/usb4-peer-<peer>.tso /etc/tarski/usb4-thunderbolt0.tso /etc/tarski/usb4-tso
ethtool -k thunderbolt0 | grep tcp-segmentation-offload
```

Alternatively, write `on` into the active `.tso` file, run `sudo /usr/local/bin/tarski-usb4-hotplug thunderbolt0`, and then remove the file to return to default kernel-managed TSO.

---

## 7. Instant Rollback Procedure (Cluster State)

Because prior state directories were preserved untouched under `/var/lib/tarski.pre-unified.<timestamp>`:

```sh
sudo systemctl stop tarskid
sudo mv /var/lib/tarski /var/lib/tarski.unified-pilot.bak
sudo mv /var/lib/tarski.pre-unified.<timestamp> /var/lib/tarski
sudo systemctl start tarskid
```

Every node returns immediately to its exact prior identity, Cluster CA, SQLite Raft log, and local CAS/workspaces with zero data loss.

---

## 8. Operator Decisions Required Before Live Rollout

1. **Pilot node pair & network interface:** Which two nodes form Phase 1, and whether `tarskid` binds to the LAN interface or USB4 `/30` fabric interface.
2. **Quorum choice for node 4:** Confirm recommended `3 voters + 1 learner` vs `4 voters`.
3. **Privileged socket & lock group:** Confirm the Unix group and mode for `/var/lib/tarski/tarskid.sock` and the shared `HostLockGuard` path agreed with the external guest supervisor team.
4. **External guest supervisor cutover:** Confirm when the external supervisor implements `GuestSupervisorBackend` (`v1`) and shares the host exclusion lock before routing production CI workloads through Tarski.
