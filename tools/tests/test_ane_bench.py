"""Exercise the benchmark CLI against an in-process fake resident API.

No ANE headers, kernel modules, device access or input models are needed.
"""
import os
from pathlib import Path
import shlex
import subprocess
import tempfile


UAPI = r"""
#define ANE_H18_RES_ABI_VERSION 1
#define ANE_H18_IOC_RETAIN_MEM 1
#define ANE_H18_IOC_FREE 2
struct ane_h18_res_retain_mem {
    uint64_t version, data_ptr, data_len, bufs, text, text_const, kern, kern_slot, handle;
};
struct ane_h18_res_free_req { uint64_t version, handle; };
"""

RESIDENT = r"""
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
"""


def test_cli():
    src = Path(__file__).resolve().parents[1] / "tarski-ane-bench.c"
    with tempfile.TemporaryDirectory() as temp:
        d = Path(temp)
        (d / "ane_h18_res_uapi.h").write_text(UAPI)
        (d / "ane_h18_resident.h").write_text(RESIDENT)
        binary = d / "bench"
        subprocess.run([*shlex.split(os.environ.get("CC", "cc")), "-std=c11", "-O2",
                        "-Wall", "-Wextra", "-Werror", "-pthread", "-I", str(d),
                        str(src), "-lm", "-o", str(binary)], check=True)
        vector = bytes(range(256)) * 2
        for name, data in {"p": b"fake", "x": vector, "padded": vector + bytes(15872),
                           "empty": b"", "short": vector[:-2], "odd": vector + b"\x00",
                           "bad_tail": vector + b"\x00\x01"}.items():
            (d / name).write_bytes(data)

        def run(args, code=0, failure=""):
            p = subprocess.run([str(binary), *args.split()], cwd=d, timeout=4, text=True,
                               capture_output=True, env=dict(os.environ, ANE_TEST_FAILURE=failure))
            assert p.returncode == code, (args, failure, p.returncode, p.stdout, p.stderr)
            if code:
                assert "combined_calls_per_sec=" not in p.stdout
            return p.stdout

        one = "single left p"
        both = "dual left right p"
        verify = " --in x --ref x --calls 20"
        multi = "multi left p p x x x x x padded"
        result = run(both + verify)
        assert "total_calls=40 " in result and "resident_calls_per_sec=" in result
        assert result.count("p95_us=19.0 ") == 2 and result.count("verified=1") == 3
        assert "verified=0" in run(one + " --calls 1")
        assert "verified=1" in run(one + verify + " --out-bytes 512")
        assert "verified=1" in run(one + " --in x --ref padded")
        assert "total_switched_calls=12 " in run(multi + " 3")
        for mode in ("thread", "retain", "call", "free", "padding", "stale", "mismatch", "alias"):
            result = run(both + verify, 1, mode)
            if mode == "stale":
                assert "mismatches=256 " in result
        assert "mismatches=1 " in run(one + verify, 1, "mismatch")
        assert "pad_nz=20 " in run(one + verify, 1, "padding")
        for path in ("missing", "empty", "short", "odd", "bad_tail"):
            run(both + " --in x --ref " + path, 1)
        for path in ("missing", "empty"):
            run("dual left right " + path, 1)
        run("dual left unavailable p", 1)
        run(multi.replace("padded", "short"), 1)
        run(multi + " 0", 2)
        run("dual left left p", 2)
        run("typo left p", 2)
        run(one + " --ref x", 2)
        run(one + verify + " --out-bytes 511", 2)
        for n in ("0", "-1", "4294967296", "1x"):
            run(one + " --calls " + n, 2)
        for flag in ("--bufs", "--text", "--text-const", "--kern"):
            for n in ("-1", "18446744073709551616", "0x1g"):
                run(one + " " + flag + " " + n, 2)
        run(one + " --text 0x30008000")
        print("ANE benchmark CLI tests passed using simulated device results")


if __name__ == "__main__":
    test_cli()
