# Development and updates

## Choose the right change

Tarski owns its distribution defaults, the source revision it tests, and the planned agent experience. The product goal is for a voice request and a text follow-up to address the same durable job. A first end-to-end test would submit a job by voice, amend it by text, restart the service, and verify that the owner receives one result. That work can start on a Linux development system while Apple hardware qualification continues separately.

For changes that benefit Omarchy users on any hardware, contribute to the owning upstream repository. One example is [Omarchy PR #19545](https://github.com/omacom/omarchy/pull/19545). It preserves explicitly masked user services during first-run setup, reports unexpected failures, and extends the existing Omarchy regression test.

## Try an upstream release

The [source pin](../upstream/omarchy.json) records the stable tag, exact commit, and ordered patch list. To try the latest release without changing the pin, use a fresh directory:

```sh
cargo run --manifest-path tarskid/Cargo.toml --bin tarski -- upstream omarchy status
cargo run --manifest-path tarskid/Cargo.toml --bin tarski -- upstream omarchy prepare build/omarchy-latest --latest --first-run-only
bash build/omarchy-latest/test/shell.d/first-run-test.sh
git -C build/omarchy-latest diff --cached
```

Use `--tag vX.Y.Z` to test a specific stable release. Omit `--first-run-only` for a full source tree when developing outside the first-run directories. If the test reports an unknown shell command such as `mapfile`, check that the test is running under Bash 4 or newer.

## Promote a source change

1. Compare upstream commits and migrations with the pinned release. If a patch conflicts, determine whether the new release already implements its behavior.
2. Adapt the active patch or remove it when upstream ships an equivalent fix. Keep a regression test for the behavior.
3. Update the tag and commit together, prepare the pinned tree again, and run the test. In a pull request, describe the behavior affected and the exact evidence you checked.
4. For an installable build, resolve the matching signed ARM packages and test a fresh install, an upgrade, and recovery with the intended hardware stack. Record the package versions and image digest. A source check alone cannot qualify a system image.

The [compatibility workflow](../.github/workflows/omarchy-source.yml) tests pin or patch changes on pull requests. Every Monday at 14:17 UTC, and on manual dispatch, it tries the latest stable Omarchy release. The workflow has read-only repository access and does not deploy anything to a device.
