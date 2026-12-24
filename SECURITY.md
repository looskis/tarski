# Security Policy

## Scope

Tarski OS includes security-critical components across its 4-plane daemon and OS layer:
- Offline Ed25519 Cluster Root CA, mTLS 1.3 QUIC mesh, pinned join tokens, and capability revocation (`tarski-auth`, `tarski-net`)
- Content-addressed BLAKE3 verification and workspace snapshot integrity (`tarski-cas`, `tarski-ws`)
- Cross-tenant KV cache slot erasure (`tarski-infer`)
- Tier A (`Landlock` / `cgroups v2` / `netns` / `Seatbelt`) and Tier B (`cloud-hypervisor` KVM + `virtio-fs`) sandboxing (`tarski-exec`)
- Privileged OS boot, udev USB4 hotplug, and first-boot scripts (`os/`)

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, report suspected vulnerabilities privately via GitHub Security Advisories (**Security → Advisories → Report a vulnerability** on `looskis/tarski`) with:
- Affected component/crate and commit SHA
- Minimal reproduction steps or proof-of-concept
- Potential impact (e.g., sandbox escape, cross-tenant data exposure, mTLS/auth bypass)

We will acknowledge reports promptly and coordinate a fix before public disclosure.
