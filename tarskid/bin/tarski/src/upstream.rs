use std::path::{Path, PathBuf};
use std::process::Command;

use serde::Deserialize;

const OMARCHY_REPO: &str = "https://github.com/omacom/omarchy";
const OMARCHY_LATEST_API: &str = "https://api.github.com/repos/omacom/omarchy/releases/latest";

#[derive(Debug, Deserialize)]
struct OmarchyPin {
    tag: String,
    commit: String,
    patches: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct GithubRelease {
    tag_name: String,
    html_url: String,
}

fn find_repo_root(explicit: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(root) = explicit {
        return Ok(root.to_path_buf());
    }
    let mut cur = std::env::current_dir().map_err(|e| e.to_string())?;
    loop {
        if cur.join("upstream/omarchy.json").is_file() {
            return Ok(cur);
        }
        if !cur.pop() {
            return Err("could not locate upstream/omarchy.json (pass --repo-root)".into());
        }
    }
}

fn is_valid_semver_tag(tag: &str) -> bool {
    let Some(rest) = tag.strip_prefix('v') else {
        return false;
    };
    let parts: Vec<&str> = rest.split('.').collect();
    parts.len() == 3
        && parts
            .iter()
            .all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()))
}

fn fetch_latest_release() -> Result<GithubRelease, String> {
    let out = Command::new("curl")
        .args([
            "-fsSL",
            "--max-time",
            "20",
            "-H",
            "Accept: application/vnd.github+json",
            "-H",
            "User-Agent: tarski-cli",
            OMARCHY_LATEST_API,
        ])
        .output()
        .map_err(|e| format!("failed to invoke curl: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "failed to fetch latest Omarchy release: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    serde_json::from_slice(&out.stdout).map_err(|e| format!("invalid GitHub release JSON: {e}"))
}

fn run_git(dir: Option<&Path>, args: &[&str]) -> Result<String, String> {
    let mut cmd = Command::new("git");
    if let Some(d) = dir {
        cmd.arg("-C").arg(d);
    }
    let out = cmd
        .args(args)
        .output()
        .map_err(|e| format!("failed to run git {}: {e}", args.join(" ")))?;
    if !out.status.success() {
        return Err(format!(
            "git {} failed: {}",
            args.join(" "),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

pub fn omarchy_status(repo_root: Option<&Path>) -> Result<(), String> {
    let root = find_repo_root(repo_root)?;
    let raw = std::fs::read_to_string(root.join("upstream/omarchy.json"))
        .map_err(|e| format!("failed to read upstream/omarchy.json: {e}"))?;
    let pin: OmarchyPin =
        serde_json::from_str(&raw).map_err(|e| format!("invalid omarchy.json: {e}"))?;
    let release = fetch_latest_release()?;
    println!("Tarski source pin: {} ({})", pin.tag, pin.commit);
    println!(
        "Latest Omarchy release: {}  {}",
        release.tag_name, release.html_url
    );
    if release.tag_name != pin.tag {
        println!(
            "Review changes: {OMARCHY_REPO}/compare/{}...{}",
            pin.commit, release.tag_name
        );
    }
    Ok(())
}

pub fn omarchy_prepare(
    repo_root: Option<&Path>,
    destination: &Path,
    tag_override: Option<&str>,
    use_latest: bool,
    first_run_only: bool,
) -> Result<(), String> {
    let root = find_repo_root(repo_root)?;
    let raw = std::fs::read_to_string(root.join("upstream/omarchy.json"))
        .map_err(|e| format!("failed to read upstream/omarchy.json: {e}"))?;
    let pin: OmarchyPin =
        serde_json::from_str(&raw).map_err(|e| format!("invalid omarchy.json: {e}"))?;

    let tag = if use_latest {
        fetch_latest_release()?.tag_name
    } else if let Some(t) = tag_override {
        t.to_string()
    } else {
        pin.tag.clone()
    };

    if !is_valid_semver_tag(&tag) {
        return Err(format!(
            "expected a stable version tag such as v4.5.0, got '{tag}'"
        ));
    }
    let abs_dest = if destination.is_absolute() {
        destination.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| e.to_string())?
            .join(destination)
    };
    if abs_dest.exists() || abs_dest.symlink_metadata().is_ok() {
        return Err(format!(
            "choose a new directory; {} already exists",
            abs_dest.display()
        ));
    }

    let parent = abs_dest
        .parent()
        .ok_or_else(|| "destination has no parent directory".to_string())?;
    std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;

    let scratch = tempfile::tempdir_in(parent).map_err(|e| e.to_string())?;
    let source = scratch.path().join("source");
    let source_str = source.to_string_lossy().to_string();
    let repo_url = format!("{OMARCHY_REPO}.git");

    let mut clone_args = vec!["clone", "--depth=1", "--single-branch", "--no-checkout"];
    if first_run_only {
        clone_args.extend(["--filter=blob:none", "--sparse"]);
    }
    clone_args.extend(["--branch", &tag, &repo_url, &source_str]);
    run_git(None, &clone_args)?;

    let refspec = format!("refs/tags/{tag}^{{commit}}");
    let commit = run_git(Some(&source), &["rev-parse", "--verify", &refspec])?
        .trim()
        .to_string();
    if tag == pin.tag && commit != pin.commit {
        return Err(format!(
            "{tag} resolved to {commit}, expected {}",
            pin.commit
        ));
    }

    if first_run_only {
        run_git(
            Some(&source),
            &[
                "sparse-checkout",
                "set",
                "bin",
                "install/user/first-run",
                "test/shell.d",
            ],
        )?;
    }
    run_git(Some(&source), &["checkout", "--quiet", "--detach", &commit])?;

    for patch in &pin.patches {
        println!("Applying {patch}");
        let patch_path = root.join(patch);
        let patch_str = patch_path.to_string_lossy().to_string();
        run_git(Some(&source), &["apply", "--index", &patch_str])?;
    }
    run_git(Some(&source), &["diff", "--cached", "--check"])?;

    std::fs::rename(&source, &abs_dest).map_err(|e| e.to_string())?;
    println!("Prepared {tag} at {commit} in {}", abs_dest.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_semver_tags() {
        assert!(is_valid_semver_tag("v4.5.0"));
        assert!(is_valid_semver_tag("v0.12.34"));
        assert!(!is_valid_semver_tag("4.5.0"));
        assert!(!is_valid_semver_tag("v4.5.0-rc1"));
        assert!(!is_valid_semver_tag("main"));
    }
}
