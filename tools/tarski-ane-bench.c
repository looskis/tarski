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

/* The H18G qualification workload produces 256 binary16 values. */
enum { VECTOR_BYTES = 256 * sizeof(uint16_t), OUTPUT_BYTES = 0x4000 };

struct start_gate {
	pthread_mutex_t lock;
	pthread_cond_t changed;
	unsigned ready;
	dev_t first_device;
	int seen_device;
	int cancelled;
};

/* Resolve aliases using the open descriptors before retaining a second program. */
static int register_device(struct start_gate *gate, int fd)
{
	struct stat st;
	if (fstat(fd, &st))
		return -errno;
	if (!S_ISCHR(st.st_mode))
		return -ENODEV;
	pthread_mutex_lock(&gate->lock);
	int duplicate = gate->seen_device && gate->first_device == st.st_rdev;
	gate->first_device = st.st_rdev;
	gate->seen_device = 1;
	pthread_mutex_unlock(&gate->lock);
	return duplicate ? -EEXIST : 0;
}

/* A worker can fail before reaching the gate, including during thread creation. */
static void cancel_start(struct start_gate *gate)
{
	pthread_mutex_lock(&gate->lock);
	gate->cancelled = 1;
	pthread_cond_broadcast(&gate->changed);
	pthread_mutex_unlock(&gate->lock);
}

static int wait_for_peer(struct start_gate *gate)
{
	pthread_mutex_lock(&gate->lock);
	if (++gate->ready == 2)
		pthread_cond_broadcast(&gate->changed);
	while (!gate->cancelled && gate->ready < 2)
		pthread_cond_wait(&gate->changed, &gate->lock);
	int cancelled = gate->cancelled;
	pthread_mutex_unlock(&gate->lock);
	return cancelled ? -ECANCELED : 0;
}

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
	struct start_gate *gate;
};

struct run_res {
	int rc;
	uint32_t calls;
	uint64_t min_ns, med_ns, p95_ns, max_ns, wall_ns, start_ns, end_ns;
	uint64_t last_digest;
	uint64_t mismatches;
	uint64_t pad_nz;
	int verified;
	double max_abs_err;
};

static uint8_t *read_file_all(const char *path, size_t *out_len)
{
	FILE *f = fopen(path, "rb");
	struct stat st;
	uint8_t *buf;

	if (!f)
		return NULL;
	if (fstat(fileno(f), &st) != 0) {
		int err = errno;
		fclose(f);
		errno = err;
		return NULL;
	}
	if (!S_ISREG(st.st_mode) || st.st_size <= 0 || (uintmax_t)st.st_size > UINT32_MAX) {
		fclose(f);
		errno = EINVAL;
		return NULL;
	}
	buf = malloc((size_t)st.st_size);
	if (!buf) {
		fclose(f);
		errno = ENOMEM;
		return NULL;
	}
	if (fread(buf, 1, (size_t)st.st_size, f) != (size_t)st.st_size) {
		free(buf);
		fclose(f);
		errno = EIO;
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

static int all_zero(const uint8_t *p, size_t n)
{
	static const uint8_t zeros[OUTPUT_BYTES];
	while (n) {
		size_t chunk = n < sizeof(zeros) ? n : sizeof(zeros);
		if (memcmp(p, zeros, chunk))
			return 0;
		p += chunk;
		n -= chunk;
	}
	return 1;
}

static int valid_reference(const uint8_t *ref, size_t len)
{
	return len >= VECTOR_BYTES && len % sizeof(uint16_t) == 0 &&
	       all_zero(ref + VECTOR_BYTES, len - VECTOR_BYTES);
}

/* Poison the result before each call so a stale previous match cannot pass. */
static void invalidate_vector(uint8_t *out_buf, const uint8_t *ref)
{
	for (size_t i = 0; i < VECTOR_BYTES; i++)
		out_buf[i] = (uint8_t)~ref[i];
}

static void check_fp16_buf(const uint8_t *out_buf, size_t out_bytes, const uint8_t *ref_buf,
			   uint64_t *mismatches, uint64_t *pad_nz, double *max_abs_err)
{
	/* The common, exact case needs no floating point conversions. */
	if (memcmp(out_buf, ref_buf, VECTOR_BYTES) != 0) {
		for (size_t off = 0; off < VECTOR_BYTES; off += 2) {
			uint16_t got_h, ref_h;
			memcpy(&got_h, out_buf + off, 2);
			memcpy(&ref_h, ref_buf + off, 2);
			if (got_h == ref_h)
				continue;
			(*mismatches)++;
			double err = fabs((double)fp16_to_f32(got_h) - (double)fp16_to_f32(ref_h));
			if (isnan(err))
				err = INFINITY;
			if (err > *max_abs_err)
				*max_abs_err = err;
		}
	}
	if (all_zero(out_buf + VECTOR_BYTES, out_bytes - VECTOR_BYTES))
		return;
	for (size_t off = VECTOR_BYTES; off < out_bytes; off++) {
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
		ret = -errno;
		fprintf(stderr, "cannot read anep %s: %s\n", cfg->anep_path, strerror(-ret));
		goto out_free;
	}
	if (cfg->use_call_io) {
		in_buf = read_file_all(cfg->in_path, &in_len);
		if (!in_buf) {
			ret = -errno;
			fprintf(stderr, "cannot read input %s: %s\n", cfg->in_path, strerror(-ret));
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
			ret = -errno;
			fprintf(stderr, "cannot read ref %s: %s\n", cfg->ref_path, strerror(-ret));
			goto out_free;
		}
		if (!valid_reference(ref_buf, ref_len)) {
			fprintf(stderr, "expected 256 FP16 reference values and optional zero padding\n");
			ret = -EINVAL;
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

	if (cfg->gate && (ret = register_device(cfg->gate, fd)) < 0) {
		fprintf(stderr, "dual requires distinct character devices: %s\n", strerror(-ret));
		goto out_close;
	}
	ret = retain_mem(fd, anep, anep_len, cfg->bufs, cfg->text, cfg->text_const,
			 cfg->kern, cfg->kern_slot, &handle);
	if (ret < 0) {
		fprintf(stderr, "%s: RETAIN_MEM failed: %s\n", cfg->dev, strerror(-ret));
		goto out_close;
	}

	if (cfg->gate && (ret = wait_for_peer(cfg->gate)) < 0)
		goto out_free_handle;
	t0 = now_ns();
	for (uint32_t i = 0; i < cfg->calls; i++) {
		struct ane_h18_resident_result res;

		if (cfg->use_call_io) {
			if (ref_buf)
				invalidate_vector(out_buf, ref_buf);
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
			check_fp16_buf(out_buf, cfg->out_bytes, ref_buf,
				       &out->mismatches, &out->pad_nz, &out->max_abs_err);
	}
	t1 = now_ns();

	qsort(lats, cfg->calls, sizeof(uint64_t), cmp_u64);
	out->calls = cfg->calls;
	out->min_ns = lats[0];
	out->med_ns = lats[cfg->calls / 2];
	out->p95_ns = lats[((uint64_t)cfg->calls * 95 - 1) / 100];
	out->max_ns = lats[cfg->calls - 1];
	out->wall_ns = t1 - t0;
	out->start_ns = t0;
	out->end_ns = t1;
	out->verified = ref_buf && !out->mismatches && !out->pad_nz;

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
	uint8_t *out_buf = calloc(1, OUTPUT_BYTES);
	int fd = -1, ret = 0;
	uint64_t hA = 0, hB = 0, hDup = 0;
	uint64_t mis = 0, pad = 0;
	double max_err = 0.0;

	if (!anepA || !anepB || !in1 || !in2 || !refA1 || !refB1 || !refA2 || !refB2 || !out_buf) {
		fprintf(stderr, "multi: failed to load input files\n");
		ret = -EIO;
		goto out;
	}
	if (!valid_reference(refA1, lA1) || !valid_reference(refA2, lA2) ||
	    !valid_reference(refB1, lB1) || !valid_reference(refB2, lB2)) {
		fprintf(stderr, "multi: invalid FP16 reference\n");
		ret = -EINVAL;
		goto out;
	}
	fd = ane_h18_resident_open(dev);
	if (fd < 0) {
		fprintf(stderr, "multi: open(%s) failed: %s\n", dev, strerror(-fd));
		ret = fd;
		goto out;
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
		if (!ret)
			free_handle(fd, hDup);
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
		struct { uint64_t h; const uint8_t *in; size_t in_l; const uint8_t *ref; uint64_t *dig; } seq[4] = {
			{ hA, in1, lenIn1, refA1, &dA1 },
			{ hB, in1, lenIn1, refB1, &dB1 },
			{ hA, in2, lenIn2, refA2, &dA2 },
			{ hB, in2, lenIn2, refB2, &dB2 },
		};
		for (int s = 0; s < 4; s++) {
			struct ane_h18_resident_result res;
			struct ane_h18_resident_io io = {
				.input = seq[s].in, .output = out_buf,
				.input_id = 5, .input_bytes = (uint32_t)seq[s].in_l,
				.output_id = 4, .output_bytes = OUTPUT_BYTES,
			};
			invalidate_vector(out_buf, seq[s].ref);
			ret = ane_h18_resident_call_io(fd, seq[s].h, &io, &res);
			if (ret < 0) {
				fprintf(stderr, "multi: round %u step %d failed: %s\n", r, s, strerror(-ret));
				goto out;
			}
			*seq[s].dig = res.digest;
			check_fp16_buf(out_buf, OUTPUT_BYTES, seq[s].ref, &mis, &pad, &max_err);
		}
	}
	uint64_t t1 = now_ns();

	/* Non-LIFO free: free A first while B stays resident! */
	uint64_t stale_handle = hA;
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
			.output_id = 4, .output_bytes = OUTPUT_BYTES,
		};
		int stale = ane_h18_resident_call_io(fd, stale_handle, &io, &res);
		if (stale != -ENOENT) {
			fprintf(stderr, "multi: stale handle returned %d, want -ENOENT\n", stale);
			ret = -EPROTO;
			goto out;
		}
		/* B must still execute bit-exact after A was freed! */
		invalidate_vector(out_buf, refB1);
		ret = ane_h18_resident_call_io(fd, hB, &io, &res);
		if (ret < 0) {
			fprintf(stderr, "multi: post-free-A call B failed: %s\n", strerror(-ret));
			goto out;
		}
		check_fp16_buf(out_buf, OUTPUT_BYTES, refB1, &mis, &pad, &max_err);
	}
	ret = free_handle(fd, hB);
	hB = 0;

	printf("MULTI %s: rc=%d rounds=%u total_switched_calls=%" PRIu64 " wall_ms=%.2f us_per_call=%.1f "
	       "digests=A1:%016" PRIx64 ",B1:%016" PRIx64 ",A2:%016" PRIx64 ",B2:%016" PRIx64 " "
	       "overlap_guard=EBUSY non_lifo_free=PASS mismatches=%" PRIu64 " max_abs_err=%.6g pad_nz=%" PRIu64 "\n",
	       dev, ret, rounds, (uint64_t)rounds * 4, (t1 - t0) / 1e6, ((t1 - t0) / 1e3) / (rounds * 4.0),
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
	if (run_single(&a->cfg, &a->res))
		cancel_start(a->cfg.gate);
	return NULL;
}

static void print_res(const char *label, const struct run_res *r)
{
	double wall_us = r->calls ? (r->wall_ns / 1000.0) / r->calls : 0.0;
	printf("%s: rc=%d calls=%u min_us=%.1f med_us=%.1f p95_us=%.1f max_us=%.1f wall_us=%.1f wall_ms=%.2f digest=%016" PRIx64 " mismatches=%" PRIu64 " max_abs_err=%.6g pad_nz=%" PRIu64 " verified=%d\n",
	       label, r->rc, r->calls,
	       r->min_ns / 1000.0, r->med_ns / 1000.0, r->p95_ns / 1000.0, r->max_ns / 1000.0,
	       wall_us, r->wall_ns / 1e6, r->last_digest, r->mismatches, r->max_abs_err, r->pad_nz,
	       r->verified && !r->rc);
}

static int parse_u64(const char *s, uint64_t *out)
{
	char *end;
	errno = 0;
	if (*s < '0' || *s > '9')
		return -1;
	unsigned long long n = strtoull(s, &end, 0);
	if (errno || *end || n > UINT64_MAX)
		return -1;
	*out = (uint64_t)n;
	return 0;
}

static int parse_u32(const char *s, uint32_t *out)
{
	uint64_t n;
	if (parse_u64(s, &n) || n > UINT32_MAX)
		return -1;
	*out = (uint32_t)n;
	return 0;
}

static int run_dual(struct run_cfg cfg, const char *dev1)
{
	struct start_gate gate = {
		.lock = PTHREAD_MUTEX_INITIALIZER,
		.changed = PTHREAD_COND_INITIALIZER,
	};
	cfg.gate = &gate;
	struct thread_arg args[2] = { { .cfg = cfg }, { .cfg = cfg } };
	pthread_t threads[2];
	int started = 0;
	args[1].cfg.dev = dev1;
	uint64_t wall0 = now_ns();

	for (; started < 2; started++) {
		int err = pthread_create(&threads[started], NULL, worker, &args[started]);
		if (err) {
			fprintf(stderr, "thread creation failed: %s\n", strerror(err));
			cancel_start(&gate);
			break;
		}
	}
	for (int i = 0; i < started; i++) {
		int err = pthread_join(threads[i], NULL);
		if (err) {
			fprintf(stderr, "thread join failed: %s\n", strerror(err));
			/* A live thread can still reference our stack. */
			exit(EXIT_FAILURE);
		}
	}
	uint64_t elapsed = now_ns() - wall0;
	pthread_cond_destroy(&gate.changed);
	pthread_mutex_destroy(&gate.lock);
	if (started != 2)
		return 1;
	int failed = 0;
	for (int i = 0; i < 2; i++) {
		struct run_res *r = &args[i].res;
		print_res(args[i].cfg.dev, r);
		if (r->rc || r->calls != cfg.calls || r->mismatches || r->pad_nz ||
		    r->end_ns <= r->start_ns || (cfg.ref_path && !r->verified))
			failed = 1;
	}
	if (failed || !elapsed)
		return 1;

	const struct run_res *a = &args[0].res, *b = &args[1].res;
	uint64_t first = a->start_ns < b->start_ns ? a->start_ns : b->start_ns;
	uint64_t last = a->end_ns > b->end_ns ? a->end_ns : b->end_ns;
	uint64_t ns = last - first;
	uint64_t total = (uint64_t)a->calls + b->calls;
	uint64_t overlap = a->wall_ns + b->wall_ns > ns ? a->wall_ns + b->wall_ns - ns : 0;
	printf("DUAL total_calls=%" PRIu64 " wall_ms=%.2f combined_calls_per_sec=%.1f "
	       "resident_ms=%.3f resident_calls_per_sec=%.1f overlap_ms=%.3f verified=%d\n",
	       total, elapsed / 1e6, total * 1e9 / elapsed, ns / 1e6, total * 1e9 / ns,
	       overlap / 1e6, a->verified && b->verified);
	return 0;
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
		.out_bytes = OUTPUT_BYTES,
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
		uint32_t rounds = 25;
		if (argc < 11 || argc > 12 || (argc == 12 && parse_u32(argv[11], &rounds)) || !rounds)
			return 2;
		return run_multi(argv[2], argv[3], argv[4], argv[5], argv[6], argv[7],
				 argv[8], argv[9], argv[10], rounds);
	}
	if (!strcmp(argv[1], "dual")) {
		dual = 1;
		if (argc < 5 || !strcmp(argv[2], argv[3]))
			return 2;
		cfg.dev = argv[2];
		dev1 = argv[3];
		cfg.anep_path = argv[4];
		argi = 5;
	} else if (!strcmp(argv[1], "single")) {
		cfg.dev = argv[2];
		cfg.anep_path = argv[3];
		argi = 4;
	} else {
		return 2;
	}
	for (; argi < argc; argi++) {
		if (!strcmp(argv[argi], "--in") && argi + 1 < argc) {
			cfg.in_path = argv[++argi];
			cfg.use_call_io = 1;
		} else if (!strcmp(argv[argi], "--ref") && argi + 1 < argc) {
			cfg.ref_path = argv[++argi];
		} else if (!strcmp(argv[argi], "--calls") && argi + 1 < argc) {
			if (parse_u32(argv[++argi], &cfg.calls))
				return 2;
		} else if (!strcmp(argv[argi], "--in-id") && argi + 1 < argc) {
			if (parse_u32(argv[++argi], &cfg.in_id))
				return 2;
		} else if (!strcmp(argv[argi], "--out-id") && argi + 1 < argc) {
			if (parse_u32(argv[++argi], &cfg.out_id))
				return 2;
		} else if (!strcmp(argv[argi], "--out-bytes") && argi + 1 < argc) {
			if (parse_u32(argv[++argi], &cfg.out_bytes))
				return 2;
		} else if (!strcmp(argv[argi], "--bufs") && argi + 1 < argc) {
			if (parse_u64(argv[++argi], &cfg.bufs))
				return 2;
		} else if (!strcmp(argv[argi], "--text") && argi + 1 < argc) {
			if (parse_u64(argv[++argi], &cfg.text))
				return 2;
		} else if (!strcmp(argv[argi], "--text-const") && argi + 1 < argc) {
			if (parse_u64(argv[++argi], &cfg.text_const))
				return 2;
		} else if (!strcmp(argv[argi], "--kern") && argi + 1 < argc) {
			if (parse_u64(argv[++argi], &cfg.kern))
				return 2;
		} else if (!strcmp(argv[argi], "--kern-slot") && argi + 1 < argc) {
			if (parse_u32(argv[++argi], &cfg.kern_slot))
				return 2;
		} else if (!strcmp(argv[argi], "--dynamic")) {
			cfg.bufs = cfg.text = cfg.text_const = cfg.kern = 0;
			cfg.kern_slot = 0;
		} else {
			fprintf(stderr, "Unknown arg: %s\n", argv[argi]);
			return 2;
		}
	}

	if (!cfg.calls || !cfg.out_bytes ||
	    (cfg.ref_path && (!cfg.use_call_io || cfg.out_bytes < VECTOR_BYTES)))
		return 2;
	if (dual)
		return run_dual(cfg, dev1);

	struct run_res res;
	int rc = run_single(&cfg, &res);
	print_res(cfg.dev, &res);
	return (rc == 0 && res.calls == cfg.calls && (!cfg.ref_path || res.verified)) ? 0 : 1;
}
