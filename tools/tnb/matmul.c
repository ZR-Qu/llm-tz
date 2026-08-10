#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

#include "rknn_matmul_api.h"

enum {
	DEFAULT_M = 1,
	MAX_M = 32,
	UP_K = 2048,
	UP_N = 6144,
	DOWN_K = 6144,
	DOWN_N = 2048,
	SMALL_K = 64,
	SMALL_N = 64,
};

static int check(int ret, const char *operation)
{
	if (ret == RKNN_SUCC)
		return 0;

	fprintf(stderr, "%s failed: %d\n", operation, ret);
	return -1;
}

static int dump_buffer(const char *dir, const char *name, const void *data,
		       size_t size)
{
	char path[PATH_MAX];
	FILE *stream;
	int length;

	length = snprintf(path, sizeof(path), "%s/%s", dir, name);
	if (length < 0 || (size_t)length >= sizeof(path)) {
		fprintf(stderr, "dump path is too long\n");
		return -1;
	}

	stream = fopen(path, "wb");
	if (!stream) {
		perror(path);
		return -1;
	}
	if (fwrite(data, 1, size, stream) != size) {
		fprintf(stderr, "failed to write %s\n", path);
		fclose(stream);
		return -1;
	}
	if (fclose(stream)) {
		fprintf(stderr, "failed to close %s\n", path);
		return -1;
	}

	return 0;
}

int main(int argc, char **argv)
{
	rknn_matmul_info info = { 0 };
	rknn_matmul_io_attr attr = { 0 };
	rknn_matmul_ctx ctx = 0;
	rknn_tensor_mem *a = NULL;
	rknn_tensor_mem *b = NULL;
	rknn_tensor_mem *c = NULL;
	rknn_tensor_mem *reserve = NULL;
	int8_t *b_normal = NULL;
	int32_t *reference = NULL;
	int ret = EXIT_FAILURE;
	unsigned long reserve_size = 0;
	const char *dump_dir = NULL;
	rknn_core_mask core_mask = RKNN_NPU_CORE_0;
	char *end = NULL;
	int k_size = UP_K;
	int n_size = UP_N;
	int m_size = DEFAULT_M;
	int i;
	int j;
	int k;

	for (i = 1; i < argc; i++) {
		if (strcmp(argv[i], "--down") == 0) {
			k_size = DOWN_K;
			n_size = DOWN_N;
		} else if (strcmp(argv[i], "--small") == 0) {
			k_size = SMALL_K;
			n_size = SMALL_N;
		} else if (strcmp(argv[i], "--m") == 0 && i + 1 < argc) {
			long value = strtol(argv[++i], &end, 0);

			if (!argv[i][0] || *end || value <= 0 || value > MAX_M) {
				fprintf(stderr, "invalid M: %s\n", argv[i]);
				return EXIT_FAILURE;
			}
			m_size = (int)value;
		} else if (strcmp(argv[i], "--k") == 0 && i + 1 < argc) {
			long value = strtol(argv[++i], &end, 0);

			if (!argv[i][0] || *end || value <= 0 || value > INT_MAX) {
				fprintf(stderr, "invalid K: %s\n", argv[i]);
				return EXIT_FAILURE;
			}
			k_size = (int)value;
		} else if (strcmp(argv[i], "--n") == 0 && i + 1 < argc) {
			long value = strtol(argv[++i], &end, 0);

			if (!argv[i][0] || *end || value <= 0 || value > INT_MAX) {
				fprintf(stderr, "invalid N: %s\n", argv[i]);
				return EXIT_FAILURE;
			}
			n_size = (int)value;
		} else if (strcmp(argv[i], "--core") == 0 && i + 1 < argc) {
			const char *core = argv[++i];

			if (strcmp(core, "0") == 0)
				core_mask = RKNN_NPU_CORE_0;
			else if (strcmp(core, "1") == 0)
				core_mask = RKNN_NPU_CORE_1;
			else if (strcmp(core, "2") == 0)
				core_mask = RKNN_NPU_CORE_2;
			else if (strcmp(core, "all") == 0)
				core_mask = RKNN_NPU_CORE_0_1_2;
			else {
				fprintf(stderr, "invalid core: %s\n", core);
				return EXIT_FAILURE;
			}
		} else if (strcmp(argv[i], "--reserve") == 0 && i + 1 < argc) {
			reserve_size = strtoul(argv[++i], &end, 0);
			if (!argv[i][0] || *end || !reserve_size ||
			    reserve_size > UINT32_MAX) {
				fprintf(stderr, "invalid reserve size: %s\n", argv[i]);
				return EXIT_FAILURE;
			}
		} else if (strcmp(argv[i], "--dump") == 0 && i + 1 < argc) {
			dump_dir = argv[++i];
		} else {
			fprintf(stderr,
				"usage: %s [--down | --small] [--m M] [--k K] [--n N] "
				"[--core 0|1|2|all] [--reserve BYTES] [--dump DIR]\n",
				argv[0]);
			return EXIT_FAILURE;
		}
	}

	info.M = m_size;
	info.K = k_size;
	info.N = n_size;
	info.type = RKNN_INT8_MM_INT8_TO_INT32;
	info.B_layout = RKNN_MM_LAYOUT_NATIVE;
	info.AC_layout = RKNN_MM_LAYOUT_NORM;

	if (check(rknn_matmul_create(&ctx, &info, &attr),
		  "rknn_matmul_create"))
		goto out;
	if (check(rknn_matmul_set_core_mask(ctx, core_mask),
		  "rknn_matmul_set_core_mask"))
		goto out;

	if (reserve_size) {
		reserve = rknn_create_mem(ctx, (uint32_t)reserve_size);
		if (!reserve) {
			fprintf(stderr, "reserve allocation failed\n");
			goto out;
		}
	}

	a = rknn_create_mem(ctx, attr.A.size);
	b = rknn_create_mem(ctx, attr.B.size);
	c = rknn_create_mem(ctx, attr.C.size);
	b_normal = malloc((size_t)k_size * n_size);
	reference = malloc((size_t)m_size * n_size * sizeof(*reference));
	if (!a || !b || !c || !b_normal || !reference) {
		fprintf(stderr, "buffer allocation failed\n");
		goto out;
	}

	for (i = 0; i < m_size; ++i)
		for (k = 0; k < k_size; ++k)
			((int8_t *)a->virt_addr)[(size_t)i * k_size + k] =
				(int8_t)((i + k) % 7 - 3);
	for (k = 0; k < k_size; ++k)
		for (j = 0; j < n_size; ++j)
			b_normal[(size_t)k * n_size + j] =
				(int8_t)((k * 3 + j * 5) % 7 - 3);

	if (check(rknn_B_normal_layout_to_native_layout(
			  b_normal, b->virt_addr, k_size, n_size, &info),
		  "rknn_B_normal_layout_to_native_layout"))
		goto out;

	if (check(rknn_matmul_set_io_mem(ctx, a, &attr.A), "bind A") ||
	    check(rknn_matmul_set_io_mem(ctx, b, &attr.B), "bind B") ||
	    check(rknn_matmul_set_io_mem(ctx, c, &attr.C), "bind C") ||
	    check(rknn_mem_sync(ctx, a, RKNN_MEMORY_SYNC_TO_DEVICE), "sync A") ||
	    check(rknn_mem_sync(ctx, b, RKNN_MEMORY_SYNC_TO_DEVICE), "sync B") ||
	    check(rknn_matmul_run(ctx), "rknn_matmul_run") ||
	    check(rknn_mem_sync(ctx, c, RKNN_MEMORY_SYNC_FROM_DEVICE), "sync C"))
		goto out;

	for (i = 0; i < m_size; ++i) {
		for (j = 0; j < n_size; ++j) {
			int32_t sum = 0;

			for (k = 0; k < k_size; ++k)
				sum += ((int8_t *)a->virt_addr)[(size_t)i * k_size + k] *
				       b_normal[(size_t)k * n_size + j];
			reference[(size_t)i * n_size + j] = sum;
		}
	}

	for (i = 0; i < m_size * n_size; ++i) {
		if (((int32_t *)c->virt_addr)[i] != reference[i]) {
			fprintf(stderr, "mismatch at %d: NPU=%d CPU=%d\n", i,
				((int32_t *)c->virt_addr)[i], reference[i]);
			goto out;
		}
	}

	if (dump_dir &&
	    (dump_buffer(dump_dir, "a.bin", a->virt_addr, attr.A.size) ||
	     dump_buffer(dump_dir, "b.bin", b->virt_addr, attr.B.size) ||
	     dump_buffer(dump_dir, "c.bin", c->virt_addr, attr.C.size)))
		goto out;

	printf("PASS: INT8 %dx%d x %dx%d -> INT32, core_mask=%d reserve=%lu\n",
	       m_size, k_size, k_size, n_size, core_mask, reserve_size);
	ret = EXIT_SUCCESS;

out:
	free(reference);
	free(b_normal);
	if (c)
		rknn_destroy_mem(ctx, c);
	if (b)
		rknn_destroy_mem(ctx, b);
	if (a)
		rknn_destroy_mem(ctx, a);
	if (reserve)
		rknn_destroy_mem(ctx, reserve);
	if (ctx)
		rknn_matmul_destroy(ctx);
	return ret;
}
