// SPDX-License-Identifier: MIT
/*
 * tarski-ane-bench: native userspace ANE runner, verifier, multi-program
 * residency tester, and dual-engine benchmark for Tarski OS on Apple Silicon M6 (T8152 / H18G).
 *
 * Works unprivileged (UID 1000, render group) against /dev/ane0 & /dev/ane1
 * using ANE_H18_IOC_RETAIN_MEM, ANE_H18_IOC_CALL_IO, and ANE_H18_IOC_FREE.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "ane_h18_res_uapi.h"
#include "ane_h18_resident.h"

struct run_cfg {
	const char *dev;
	const char *anep_path;
	const char *in_path;
	const char *ref_path;
	uint64_t bufs, text, text_const, kern;
	uint32_t kern_slot;
	uint32_t in_id, out_id, out_bytes;
	uint32_t calls;
	int use_call_io;
};

struct run_res {
	int rc;
	uint32_t calls;
	uint64_t min_ns, med_ns, p95_ns, max_ns, wall_ns;
	uint64_t last_digest;
	uint32_t mismatches;
	uint32_t pad_nz;
	double max_abs_err;
};

static uint8_t *read_file_all(const char *path, size_t *out_len)
{
	FILE *f = fopen(path, "rb");
	struct stat st;
	uint8_t *buf;

	if (!f)
		return NULL;
	if (fstat(fileno(f), &st) != 0 || st.st_size <= 0) {
		fclose(f);
		return NULL;
	}
	buf = malloc((size_t)st.st_size);
	if (!buf) {
		fclose(f);
		return NULL;
	}
	if (fread(buf, 1, (size_t)st.st_size, f) != (size_t)st.st_size) {
		free(buf);
		fclose(f);
		return NULL;
	}
	fclose(f);
	*out_len = (size_t)st.st_size;
	return buf;
}

static int cmp_u64(const void *a, const void *b)
{
	uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
	return (x > y) - (x < y);
}

static float fp16_to_f32(uint16_t h)
{
	uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
	uint32_t e = (h >> 10) & 0x1fu;
	uint32_t m = h & 0x03ffu;
	uint32_t bits;
	float f;

	if (e == 0) {
		if (m == 0) {
			bits = s;
		} else {
			float v = ldexpf((float)m, -24);
			return s ? -v : v;
		}
	} else if (e == 31) {
		bits = s | 0x7f800000u | (m << 13);
	} else {
		bits = s | ((e + 112u) << 23) | (m << 13);
	}
	memcpy(&f, &bits, sizeof(f));
	return f;
}

static uint64_t now_ns(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void check_fp16_buf(const uint8_t *out_buf, size_t out_bytes,
			   const uint8_t *ref_buf, size_t ref_len,
			   uint32_t *mismatches, uint32_t *pad_nz, double *max_abs_err)
{
	size_t cmp_len = out_bytes < ref_len ? out_bytes : ref_len;
	for (size_t off = 0; off + 2 <= 512 && off + 2 <= cmp_len; off += 2) {
		uint16_t got_h, ref_h;
		memcpy(&got_h, out_buf + off, 2);
		memcpy(&ref_h, ref_buf + off, 2);
		if (got_h != ref_h)
			(*mismatches)++;
		double err = fabs((double)fp16_to_f32(got_h) - (double)fp16_to_f32(ref_h));
		if (err > *max_abs_err)
			*max_abs_err = err;
	}
	for (size_t off = 512; off < out_bytes; off++) {
		if (out_buf[off] != 0)
			(*pad_nz)++;
	}
}

static int retain_mem(int fd, const uint8_t *anep, size_t anep_len,
		      uint64_t bufs, uint64_t text, uint64_t text_const,
		      uint64_t kern, uint32_t kern_slot, uint64_t *handle_out)
{
	struct ane_h18_res_retain_mem rreq;
	memset(&rreq, 0, sizeof(rreq));
	rreq.version = ANE_H18_RES_ABI_VERSION;
	rreq.data_ptr = (uintptr_t)anep;
	rreq.data_len = anep_len;
	rreq.bufs = bufs;
	rreq.text = text;
	rreq.text_const = text_const;
	rreq.kern = kern;
	rreq.kern_slot = kern_slot;
	if (ioctl(fd, ANE_H18_IOC_RETAIN_MEM, &rreq) < 0)
		return -errno;
	*handle_out = rreq.handle;
	return 0;
}

static int free_handle(int fd, uint64_t handle)
{
	struct ane_h18_res_free_req freq;
	memset(&freq, 0, sizeof(freq));
	freq.version = ANE_H18_RES_ABI_VERSION;
	freq.handle = handle;
	if (ioctl(fd, ANE_H18_IOC_FREE, &freq) < 0)
		return -errno;
	return 0;
}

static int run_single(const struct run_cfg *cfg, struct run_res *out)
{
	size_t anep_len = 0, in_len = 0, ref_len = 0;
	uint8_t *anep = NULL, *in_buf = NULL, *ref_buf = NULL, *out_buf = NULL;
	uint64_t *lats = NULL;
	uint64_t handle = 0;
	int fd = -1, ret = 0;
	uint64_t t0, t1;

	memset(out, 0, sizeof(*out));
	anep = read_file_all(cfg->anep_path, &anep_len);
	if (!anep) {
		fprintf(stderr, "cannot read anep %s: %s\n", cfg->anep_path, strerror(errno));
		return -errno;
	}
	if (cfg->use_call_io) {
		in_buf = read_file_all(cfg->in_path, &in_len);
		if (!in_buf) {
			fprintf(stderr, "cannot read input %s: %s\n", cfg->in_path, strerror(errno));
			ret = -errno;
			goto out_free;
		}
		out_buf = calloc(1, cfg->out_bytes);
		if (!out_buf) {
			ret = -ENOMEM;
			goto out_free;
		}
	}
	if (cfg->ref_path) {
		ref_buf = read_file_all(cfg->ref_path, &ref_len);
		if (!ref_buf) {
			fprintf(stderr, "cannot read ref %s: %s\n", cfg->ref_path, strerror(errno));
			ret = -errno;
			goto out_free;
		}
	}
	lats = calloc(cfg->calls, sizeof(uint64_t));
	if (!lats) {
		ret = -ENOMEM;
		goto out_free;
	}

	fd = ane_h18_resident_open(cfg->dev);
	if (fd < 0) {
		fprintf(stderr, "open(%s) failed: %s\n", cfg->dev, strerror(-fd));
		ret = fd;
		goto out_free;
	}

	ret = retain_mem(fd, anep, anep_len, cfg->bufs, cfg->text, cfg->text_const,
			 cfg->kern, cfg->kern_slot, &handle);
	if (ret < 0) {
		fprintf(stderr, "%s: RETAIN_MEM failed: %s\n", cfg->dev, strerror(-ret));
		goto out_close;
	}

	t0 = now_ns();
	for (uint32_t i = 0; i < cfg->calls; i++) {
		struct ane_h18_resident_result res;

		if (cfg->use_call_io) {
			struct ane_h18_resident_io io = {
				.input = in_buf,
				.output = out_buf,
				.input_id = cfg->in_id,
				.input_bytes = (uint32_t)in_len,
				.output_id = cfg->out_id,
				.output_bytes = cfg->out_bytes,
			};
			ret = ane_h18_resident_call_io(fd, handle, &io, &res);
		} else {
			ret = ane_h18_resident_call(fd, handle, &res);
		}
		if (ret < 0) {
			fprintf(stderr, "%s: call %u/%u failed: %s\n", cfg->dev, i + 1, cfg->calls, strerror(-ret));
			goto out_free_handle;
		}
		lats[i] = res.latency_ns;
		out->last_digest = res.digest;

		if (cfg->use_call_io && ref_buf)
			check_fp16_buf(out_buf, cfg->out_bytes, ref_buf, ref_len,
				       &out->mismatches, &out->pad_nz, &out->max_abs_err);
	}
	t1 = now_ns();

	qsort(lats, cfg->calls, sizeof(uint64_t), cmp_u64);
	out->calls = cfg->calls;
	out->min_ns = lats[0];
	out->med_ns = lats[cfg->calls / 2];
	out->p95_ns = lats[(cfg->calls * 95) / 100];
	out->max_ns = lats[cfg->calls - 1];
	out->wall_ns = t1 - t0;

out_free_handle:
	{
		int fret = free_handle(fd, handle);
		if (fret < 0 && !ret)
			ret = fret;
	}
out_close:
	close(fd);
out_free:
	free(lats);
	free(ref_buf);
	free(out_buf);
	free(in_buf);
	free(anep);
	out->rc = ret;
	return ret;
}

static int run_multi(const char *dev, const char *anepA_p, const char *anepB_p,
		     const char *in1_p, const char *refA1_p, const char *refB1_p,
		     const char *in2_p, const char *refA2_p, const char *refB2_p,
		     uint32_t rounds)
{
	size_t lenA = 0, lenB = 0, lenIn1 = 0, lenIn2 = 0, lA1 = 0, lB1 = 0, lA2 = 0, lB2 = 0;
	uint8_t *anepA = read_file_all(anepA_p, &lenA);
	uint8_t *anepB = read_file_all(anepB_p, &lenB);
	uint8_t *in1 = read_file_all(in1_p, &lenIn1);
	uint8_t *in2 = read_file_all(in2_p, &lenIn2);
	uint8_t *refA1 = read_file_all(refA1_p, &lA1);
	uint8_t *refB1 = read_file_all(refB1_p, &lB1);
	uint8_t *refA2 = read_file_all(refA2_p, &lA2);
	uint8_t *refB2 = read_file_all(refB2_p, &lB2);
	uint8_t *out_buf = calloc(1, 0x4000);
	int fd = -1, ret = 0;
	uint64_t hA = 0, hB = 0, hDup = 0;
	uint32_t mis = 0, pad = 0;
	double max_err = 0.0;

	if (!anepA || !anepB || !in1 || !in2 || !refA1 || !refB1 || !refA2 || !refB2 || !out_buf) {
		fprintf(stderr, "multi: failed to load input files\n");
		return 1;
	}
	fd = ane_h18_resident_open(dev);
	if (fd < 0) {
		fprintf(stderr, "multi: open(%s) failed: %s\n", dev, strerror(-fd));
		return 1;
	}
	/* Slot 0: Program A at 0x30000000 */
	ret = retain_mem(fd, anepA, lenA, 0x30000000ULL, 0x30008000ULL, 0x280ULL, 0x30010000ULL, 1, &hA);
	if (ret < 0) {
		fprintf(stderr, "multi: retain A failed: %s\n", strerror(-ret));
		goto out;
	}
	/* Overlap guard: retaining B at colliding 0x30000000 MUST fail with -EBUSY */
	ret = retain_mem(fd, anepB, lenB, 0x30000000ULL, 0x30008000ULL, 0x280ULL, 0x30010000ULL, 1, &hDup);
	if (ret != -EBUSY) {
		fprintf(stderr, "multi: overlap guard failed (got %d, want -EBUSY)\n", ret);
		ret = -EPROTO;
		goto out;
	}
	/* Slot 1: Program B at disjoint 0x31000000 */
	ret = retain_mem(fd, anepB, lenB, 0x31000000ULL, 0x31008000ULL, 0x280ULL, 0x31010000ULL, 1, &hB);
	if (ret < 0) {
		fprintf(stderr, "multi: retain B (0x31000000) failed: %s\n", strerror(-ret));
		goto out;
	}
	uint64_t t0 = now_ns();
	uint64_t dA1 = 0, dB1 = 0, dA2 = 0, dB2 = 0;
	for (uint32_t r = 0; r < rounds; r++) {
		struct { uint64_t h; const uint8_t *in; size_t in_l; const uint8_t *ref; size_t ref_l; uint64_t *dig; } seq[4] = {
			{ hA, in1, lenIn1, refA1, lA1, &dA1 },
			{ hB, in1, lenIn1, refB1, lB1, &dB1 },
			{ hA, in2, lenIn2, refA2, lA2, &dA2 },
			{ hB, in2, lenIn2, refB2, lB2, &dB2 },
		};
		for (int s = 0; s < 4; s++) {
			struct ane_h18_resident_result res;
			struct ane_h18_resident_io io = {
				.input = seq[s].in, .output = out_buf,
				.input_id = 5, .input_bytes = (uint32_t)seq[s].in_l,
				.output_id = 4, .output_bytes = 0x4000,
			};
			ret = ane_h18_resident_call_io(fd, seq[s].h, &io, &res);
			if (ret < 0) {
				fprintf(stderr, "multi: round %u step %d failed: %s\n", r, s, strerror(-ret));
				goto out;
			}
			*seq[s].dig = res.digest;
			check_fp16_buf(out_buf, 0x4000, seq[s].ref, seq[s].ref_l, &mis, &pad, &max_err);
		}
	}
	uint64_t t1 = now_ns();

	/* Non-LIFO free: free A first while B stays resident! */
	ret = free_handle(fd, hA);
	if (ret < 0) {
		fprintf(stderr, "multi: free A failed: %s\n", strerror(-ret));
		goto out;
	}
	hA = 0;
	/* Stale handle A must return -ENOENT */
	{
		struct ane_h18_resident_result res;
		struct ane_h18_resident_io io = {
			.input = in1, .output = out_buf,
			.input_id = 5, .input_bytes = (uint32_t)lenIn1,
			.output_id = 4, .output_bytes = 0x4000,
		};
		int stale = ane_h18_resident_call_io(fd, 0x0000000100000000ULL, &io, &res);
		if (stale != -ENOENT) {
			fprintf(stderr, "multi: stale handle returned %d, want -ENOENT\n", stale);
			ret = -EPROTO;
			goto out;
		}
		/* B must still execute bit-exact after A was freed! */
		ret = ane_h18_resident_call_io(fd, hB, &io, &res);
		if (ret < 0) {
			fprintf(stderr, "multi: post-free-A call B failed: %s\n", strerror(-ret));
			goto out;
		}
		check_fp16_buf(out_buf, 0x4000, refB1, lB1, &mis, &pad, &max_err);
	}
	ret = free_handle(fd, hB);
	hB = 0;

	printf("MULTI %s: rc=%d rounds=%u total_switched_calls=%u wall_ms=%.2f us_per_call=%.1f "
	       "digests=A1:%016" PRIx64 ",B1:%016" PRIx64 ",A2:%016" PRIx64 ",B2:%016" PRIx64 " "
	       "overlap_guard=EBUSY non_lifo_free=PASS mismatches=%u max_abs_err=%.6g pad_nz=%u\n",
	       dev, ret, rounds, rounds * 4, (t1 - t0) / 1e6, ((t1 - t0) / 1e3) / (rounds * 4.0),
	       dA1, dB1, dA2, dB2, mis, max_err, pad);

out:
	if (hA) free_handle(fd, hA);
	if (hB) free_handle(fd, hB);
	if (fd >= 0) close(fd);
	free(out_buf); free(refB2); free(refA2); free(refB1); free(refA1);
	free(in2); free(in1); free(anepB); free(anepA);
	return (ret == 0 && mis == 0 && pad == 0) ? 0 : 1;
}

struct thread_arg {
	struct run_cfg cfg;
	struct run_res res;
};

static void *worker(void *p)
{
	struct thread_arg *a = p;
	run_single(&a->cfg, &a->res);
	return NULL;
}

static void print_res(const char *label, const struct run_res *r)
{
	double wall_us = r->calls ? (r->wall_ns / 1000.0) / r->calls : 0.0;
	printf("%s: rc=%d calls=%u min_us=%.1f med_us=%.1f p95_us=%.1f max_us=%.1f wall_us=%.1f wall_ms=%.2f digest=%016" PRIx64 " mismatches=%u max_abs_err=%.6g pad_nz=%u\n",
	       label, r->rc, r->calls,
	       r->min_ns / 1000.0, r->med_ns / 1000.0, r->p95_ns / 1000.0, r->max_ns / 1000.0,
	       wall_us, r->wall_ns / 1e6, r->last_digest, r->mismatches, r->max_abs_err, r->pad_nz);
}

int main(int argc, char **argv)
{
	struct run_cfg cfg = {
		.bufs = 0x30000000ULL,
		.text = 0x30008000ULL,
		.text_const = 0x280ULL,
		.kern = 0x30010000ULL,
		.kern_slot = 1,
		.in_id = 5,
		.out_id = 4,
		.out_bytes = 0x4000,
		.calls = 10,
	};
	int dual = 0;
	const char *dev1 = NULL;
	int argi = 1;

	if (argc < 4) {
		fprintf(stderr, "Usage:\n  %s single <dev> <anep> [opts]\n  %s dual <dev0> <dev1> <anep> [opts]\n  %s multi <dev> <anepA> <anepB> <in1> <refA1> <refB1> <in2> <refA2> <refB2> [rounds]\n",
			argv[0], argv[0], argv[0]);
		return 2;
	}
	if (!strcmp(argv[1], "multi")) {
		if (argc < 11)
			return 2;
		uint32_t rounds = argc >= 12 ? (uint32_t)strtoul(argv[11], NULL, 0) : 25;
		return run_multi(argv[2], argv[3], argv[4], argv[5], argv[6], argv[7],
				 argv[8], argv[9], argv[10], rounds);
	}
	if (!strcmp(argv[1], "dual")) {
		dual = 1;
		if (argc < 5)
			return 2;
		cfg.dev = argv[2];
		dev1 = argv[3];
		cfg.anep_path = argv[4];
		argi = 5;
	} else {
		cfg.dev = argv[2];
		cfg.anep_path = argv[3];
		argi = 4;
	}
	for (; argi < argc; argi++) {
		if (!strcmp(argv[argi], "--in") && argi + 1 < argc) {
			cfg.in_path = argv[++argi];
			cfg.use_call_io = 1;
		} else if (!strcmp(argv[argi], "--ref") && argi + 1 < argc) {
			cfg.ref_path = argv[++argi];
		} else if (!strcmp(argv[argi], "--calls") && argi + 1 < argc) {
			cfg.calls = (uint32_t)strtoul(argv[++argi], NULL, 0);
		} else if (!strcmp(argv[argi], "--in-id") && argi + 1 < argc) {
			cfg.in_id = (uint32_t)strtoul(argv[++argi], NULL, 0);
		} else if (!strcmp(argv[argi], "--out-id") && argi + 1 < argc) {
			cfg.out_id = (uint32_t)strtoul(argv[++argi], NULL, 0);
		} else if (!strcmp(argv[argi], "--out-bytes") && argi + 1 < argc) {
			cfg.out_bytes = (uint32_t)strtoul(argv[++argi], NULL, 0);
		} else if (!strcmp(argv[argi], "--bufs") && argi + 1 < argc) {
			cfg.bufs = strtoull(argv[++argi], NULL, 0);
		} else if (!strcmp(argv[argi], "--text") && argi + 1 < argc) {
			cfg.text = strtoull(argv[++argi], NULL, 0);
		} else if (!strcmp(argv[argi], "--text-const") && argi + 1 < argc) {
			cfg.text_const = strtoull(argv[++argi], NULL, 0);
		} else if (!strcmp(argv[argi], "--kern") && argi + 1 < argc) {
			cfg.kern = strtoull(argv[++argi], NULL, 0);
		} else if (!strcmp(argv[argi], "--kern-slot") && argi + 1 < argc) {
			cfg.kern_slot = (uint32_t)strtoul(argv[++argi], NULL, 0);
		} else if (!strcmp(argv[argi], "--dynamic")) {
			cfg.bufs = cfg.text = cfg.text_const = cfg.kern = 0;
			cfg.kern_slot = 0;
		} else {
			fprintf(stderr, "Unknown arg: %s\n", argv[argi]);
			return 2;
		}
	}

	if (!dual) {
		struct run_res res;
		int rc = run_single(&cfg, &res);
		print_res(cfg.dev, &res);
		return (rc == 0 && res.mismatches == 0 && res.pad_nz == 0) ? 0 : 1;
	} else {
		struct thread_arg a0 = { .cfg = cfg }, a1 = { .cfg = cfg };
		pthread_t t0, t1;
		uint64_t wall0 = now_ns(), wall1;

		a1.cfg.dev = dev1;
		pthread_create(&t0, NULL, worker, &a0);
		pthread_create(&t1, NULL, worker, &a1);
		pthread_join(t0, NULL);
		pthread_join(t1, NULL);
		wall1 = now_ns();
		print_res(a0.cfg.dev, &a0.res);
		print_res(a1.cfg.dev, &a1.res);
		printf("DUAL total_calls=%u wall_ms=%.2f combined_calls_per_sec=%.1f\n",
		       a0.res.calls + a1.res.calls, (wall1 - wall0) / 1e6,
		       (a0.res.calls + a1.res.calls) / ((wall1 - wall0) / 1e9));
		return (a0.res.rc == 0 && a1.res.rc == 0 &&
			a0.res.mismatches == 0 && a1.res.mismatches == 0 &&
			a0.res.pad_nz == 0 && a1.res.pad_nz == 0) ? 0 : 1;
	}
}
