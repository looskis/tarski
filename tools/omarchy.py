"""Check for stable Omarchy releases and prepare a patched source checkout."""

import argparse
import json
import re
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "https://github.com/omacom/omarchy"
LATEST = "https://api.github.com/repos/omacom/omarchy/releases/latest"


def latest_release():
    with urllib.request.urlopen(LATEST, timeout=20) as response:
        return json.load(response)


def prepare(destination, tag, pin, first_run_only):
    if not re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", tag):
        raise ValueError(f"Expected a stable version tag such as v4.5.0, got {tag!r}")
    if destination.exists() or destination.is_symlink():
        raise ValueError(f"Choose a new directory. {destination} already exists.")

    # Work on the same filesystem so a failed fetch or patch never publishes a partial tree.
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        source = Path(scratch) / "source"
        clone_options = ["--filter=blob:none", "--sparse"] if first_run_only else []
        subprocess.run(
            ["git", "clone", "--depth=1", "--single-branch", "--no-checkout",
             *clone_options, "--branch", tag, REPOSITORY + ".git", str(source)], check=True,
        )

        def git(*args, **kwargs):
            return subprocess.run(["git", "-C", str(source), *args], check=True, **kwargs)

        commit = git("rev-parse", "--verify", f"refs/tags/{tag}^{{commit}}",
                     capture_output=True, text=True).stdout.strip()
        if tag == pin["tag"] and commit != pin["commit"]:
            raise ValueError(f"{tag} resolved to {commit}, expected {pin['commit']}")
        if first_run_only:
            git("sparse-checkout", "set", "bin", "install/user/first-run", "test/shell.d")
        git("checkout", "--quiet", "--detach", commit)
        for patch in pin["patches"]:
            print(f"Applying {patch}", flush=True)
            git("apply", "--index", str(ROOT / patch))
        git("diff", "--cached", "--check")

        # Reserve the name exclusively, including when two checks finish together.
        destination.mkdir()
        source.replace(destination)
    print(f"Prepared {tag} at {commit} in {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status", help="compare the Tarski pin with GitHub's latest release")
    checkout = commands.add_parser("prepare", help="apply Tarski's patch series in a new directory")
    checkout.add_argument("destination", type=Path)
    checkout.add_argument("--first-run-only", action="store_true",
                          help="fetch just the directories used by the current first-run patches and test")
    version = checkout.add_mutually_exclusive_group()
    version.add_argument("--tag", help="try another stable release without changing the pin")
    version.add_argument("--latest", action="store_true", help="try the latest published release")
    args = parser.parse_args()
    pin = json.loads((ROOT / "upstream/omarchy.json").read_text())
    if args.command == "prepare":
        tag = latest_release()["tag_name"] if args.latest else args.tag or pin["tag"]
        prepare(args.destination.absolute(), tag, pin, args.first_run_only)
        return

    release = latest_release()
    print(f"Tarski source pin: {pin['tag']} ({pin['commit']})")
    print(f"Latest Omarchy release: {release['tag_name']}  {release['html_url']}")
    if release["tag_name"] != pin["tag"]:
        print(f"Review changes: {REPOSITORY}/compare/{pin['commit']}...{release['tag_name']}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
