//! Native Rust host test for `tools/tarski-ane-bench.c` using simulated resident API headers.
//! Replaces `tools/tests/test_ane_bench.py` so the entire test suite runs via `cargo test`.

use std::path::PathBuf;
use std::process::Command;

const UAPI: &str = r#"
#define ANE_H18_RES_ABI_VERSION 1
#define ANE_H18_IOC_RETAIN_MEM 1
#define ANE_H18_IOC_FREE 2
struct ane_h18_res_retain_mem {
    uint64_t version, data_ptr, data_len, bufs, text, text_const, kern, kern_slot, handle;
};
struct ane_h18_res_free_req { uint64_t version, handle; };
"#;

const RESIDENT: &str = r#"
struct ane_h18_resident_result { uint64_t latency_ns, digest; };
struct ane_h18_resident_io {
    const void *input;
    void *output;
    uint32_t input_id, input_bytes, output_id, output_bytes;
};

static _Thread_local int device, active, second, calls;
static int fail(const char *name) {
    const char *value = getenv("ANE_TEST_FAILURE");
    return value && !strcmp(name, value);
}
static int fake_create(pthread_t *t, const pthread_attr_t *a, void *(*fn)(void *), void *arg) {
    static int starts;
    if (fail("thread") && starts++ == 1)
        return EAGAIN;
    return pthread_create(t, a, fn, arg);
}
#define pthread_create fake_create
static int ane_h18_resident_open(const char *name) {
    device = !strcmp(name, "right");
    if (!device && strcmp(name, "left"))
        return -ENODEV;
    return open(device && !fail("alias") ? "/dev/zero" : "/dev/null", O_RDONLY);
}
static int fake_ioctl(int fd, int cmd, void *arg) {
    (void)fd;
    if (cmd == ANE_H18_IOC_RETAIN_MEM) {
        struct ane_h18_res_retain_mem *r = arg;
        if (device && fail("retain")) { errno = EIO; return -1; }
        if (r->bufs == 0x31000000) {
            second = 1;
            r->handle = 987;
        } else {
            if (active) { errno = EBUSY; return -1; }
            active = 1;
            r->handle = 654;
        }
        return 0;
    }
    uint64_t h = ((struct ane_h18_res_free_req *)arg)->handle;
    if (h == 654 && active) active = 0;
    else if (h == 987 && second) second = 0;
    else { errno = EINVAL; return -1; }
    if (device && fail("free")) { errno = EIO; return -1; }
    return 0;
}
#define ioctl fake_ioctl
static int ane_h18_resident_call(int fd, uint64_t h, struct ane_h18_resident_result *r) {
    (void)fd;
    if (h != 654 && h != 987) return -EINVAL;
    if (!(h == 654 ? active : second)) return -ENOENT;
    if (device && fail("call")) return -EIO;
    calls++;
    r->latency_ns = (uint64_t)calls * 1000;
    r->digest = h;
    return 0;
}
static int ane_h18_resident_call_io(int fd, uint64_t h,
        const struct ane_h18_resident_io *io, struct ane_h18_resident_result *r) {
    int rc = ane_h18_resident_call(fd, h, r);
    if (rc || (fail("stale") && calls == 2)) return rc;
    if (io->input_bytes < 512 || io->output_bytes < 512) return -EINVAL;
    uint8_t *dst = io->output;
    memset(dst, 0, io->output_bytes);
    memcpy(dst, io->input, 512);
    if (fail("mismatch") && calls == 1) dst[510] ^= 1;
    if (fail("padding")) dst[io->output_bytes-1] = 1;
    return 0;
}
"#;

#[test]
fn ane_bench_cli_matches_simulated_resident_behavior() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .and_then(|p| p.parent())
        .expect("repo root");
    let src = repo_root.join("tools/tarski-ane-bench.c");
    assert!(src.is_file(), "missing {}", src.display());

    let temp = tempfile::tempdir().expect("tempdir");
    let d = temp.path();
    std::fs::write(d.join("ane_h18_res_uapi.h"), UAPI).unwrap();
    std::fs::write(d.join("ane_h18_resident.h"), RESIDENT).unwrap();

    let binary = d.join("bench");
    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let cc_parts: Vec<&str> = cc.split_whitespace().collect();
    let compile = Command::new(cc_parts[0])
        .args(&cc_parts[1..])
        .args([
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pthread",
            "-I",
        ])
        .arg(d)
        .arg(&src)
        .arg("-lm")
        .arg("-o")
        .arg(&binary)
        .output()
        .expect("spawn C compiler");
    assert!(
        compile.status.success(),
        "C compile failed: {}",
        String::from_utf8_lossy(&compile.stderr)
    );

    let mut vector = Vec::with_capacity(512);
    for _ in 0..2 {
        for b in 0u8..=255 {
            vector.push(b);
        }
    }
    let mut padded = vector.clone();
    padded.extend(std::iter::repeat_n(0u8, 15_872));
    let short = &vector[..vector.len() - 2];
    let mut odd = vector.clone();
    odd.push(0);
    let mut bad_tail = vector.clone();
    bad_tail.extend_from_slice(&[0, 1]);

    for (name, data) in [
        ("p", b"fake".as_slice()),
        ("x", vector.as_slice()),
        ("padded", padded.as_slice()),
        ("empty", b"".as_slice()),
        ("short", short),
        ("odd", odd.as_slice()),
        ("bad_tail", bad_tail.as_slice()),
    ] {
        std::fs::write(d.join(name), data).unwrap();
    }

    let run = |args: &str, code: i32, failure: &str| -> String {
        let out = Command::new(&binary)
            .args(args.split_whitespace())
            .current_dir(d)
            .env("ANE_TEST_FAILURE", failure)
            .output()
            .expect("run bench");
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert_eq!(
            out.status.code(),
            Some(code),
            "args={args:?} failure={failure:?} stdout={stdout:?} stderr={stderr:?}"
        );
        if code != 0 {
            assert!(!stdout.contains("combined_calls_per_sec="));
        }
        stdout
    };

    let one = "single left p";
    let both = "dual left right p";
    let verify = " --in x --ref x --calls 20";
    let multi = "multi left p p x x x x x padded";

    let result = run(&format!("{both}{verify}"), 0, "");
    assert!(result.contains("total_calls=40 ") && result.contains("resident_calls_per_sec="));
    assert_eq!(result.matches("p95_us=19.0 ").count(), 2);
    assert_eq!(result.matches("verified=1").count(), 3);
    assert!(run(&format!("{one} --calls 1"), 0, "").contains("verified=0"));
    assert!(run(&format!("{one}{verify} --out-bytes 512"), 0, "").contains("verified=1"));
    assert!(run(&format!("{one} --in x --ref padded"), 0, "").contains("verified=1"));
    assert!(run(&format!("{multi} 3"), 0, "").contains("total_switched_calls=12 "));

    for mode in [
        "thread", "retain", "call", "free", "padding", "stale", "mismatch", "alias",
    ] {
        let out = run(&format!("{both}{verify}"), 1, mode);
        if mode == "stale" {
            assert!(out.contains("mismatches=256 "));
        }
    }
    assert!(run(&format!("{one}{verify}"), 1, "mismatch").contains("mismatches=1 "));
    assert!(run(&format!("{one}{verify}"), 1, "padding").contains("pad_nz=20 "));

    for path in ["missing", "empty", "short", "odd", "bad_tail"] {
        run(&format!("{both} --in x --ref {path}"), 1, "");
    }
    for path in ["missing", "empty"] {
        run(&format!("dual left right {path}"), 1, "");
    }
    run("dual left unavailable p", 1, "");
    run(&multi.replace("padded", "short"), 1, "");
    run(&format!("{multi} 0"), 2, "");
    run("dual left left p", 2, "");
    run("typo left p", 2, "");
    run(&format!("{one} --ref x"), 2, "");
    run(&format!("{one}{verify} --out-bytes 511"), 2, "");
    for n in ["0", "-1", "4294967296", "1x"] {
        run(&format!("{one} --calls {n}"), 2, "");
    }
    for flag in ["--bufs", "--text", "--text-const", "--kern"] {
        for n in ["-1", "18446744073709551616", "0x1g"] {
            run(&format!("{one} {flag} {n}"), 2, "");
        }
    }
    run(&format!("{one} --text 0x30008000"), 0, "");
}
