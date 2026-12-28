MANIFEST := tarskid/Cargo.toml

.PHONY: fmt fmt-check clippy test check build ci-local package-mac package-linux clean

fmt:
	cargo fmt --manifest-path $(MANIFEST) --all

fmt-check:
	cargo fmt --manifest-path $(MANIFEST) --all -- --check

clippy:
	cargo clippy --manifest-path $(MANIFEST) --workspace --all-targets -- -D warnings

test:
	cargo test --manifest-path $(MANIFEST) --workspace

check: fmt-check clippy test
	@test -z "$$(git ls-files '*.py')" || (echo "Error: Python files are not allowed" >&2; exit 1)
	@for f in os/bin/* os/scripts/*.sh tarskid/scripts/*.sh; do bash -n "$$f"; done
	@bash os/scripts/test-usb4-hotplug-tso.sh
	@echo "All Tarski checks passed."

build:
	cargo build --manifest-path $(MANIFEST) --release --bins

ci-local:
	tarski ci run --pipeline ci/portable-tier-a.json --from-dir . --show-output

package-mac:
	./tarskid/scripts/package-mac.sh

package-linux:
	./os/scripts/package-m6-linux.sh

clean:
	cargo clean --manifest-path $(MANIFEST)
