#include <stdint.h>
#include <string.h>

#include <tee_internal_api.h>
#include <trace.h>
#include <pta_tnb.h>

#include "ffn_store.h"
#include "include/layer_common.h"
#include "tnb_client.h"
#include "tnb_ffn.h"
#include "tnb_ta.h"

#define FFN_K 2048
#define FFN_N 6144
#define FFN_DOWN_K 6144
#define FFN_DOWN_N FFN_K

static TEE_Result plan(uint32_t n, uint32_t k,
		       const struct tnb_ta_caps *caps,
		       uint32_t *count, uint32_t *base, uint32_t *extra)
{
	uint32_t limit = caps->b_max / k;

	if (limit > caps->n_max)
		limit = caps->n_max;
	limit -= limit % caps->n_align;
	if (limit < caps->n_min || n % caps->n_align)
		return LLM_TZ_ERR_BAD_SHAPE;
	*count = (n + limit - 1) / limit;
	*base = n / *count / caps->n_align * caps->n_align;
	*extra = (n - *base * *count) / caps->n_align;
	return *base >= caps->n_min ? TEE_SUCCESS : LLM_TZ_ERR_BAD_SHAPE;
}

static TEE_Result prepare_batch(const struct tnb_ta_caps *caps, uint32_t m,
				struct tnb_ta_batch *batch)
{
	uint32_t count, base, extra, offset, i, input;
	TEE_Result res;

	batch->b_count = 3;
	for (input = 0; input < 3; input += 2) {
		uint32_t k = input == 2 ? FFN_DOWN_K : FFN_K;
		uint32_t total = input == 2 ? FFN_DOWN_N : FFN_N;
		uint32_t copies = input == 2 ? 1 : 2;

		res = plan(total, k, caps, &count, &base, &extra);
		if (res)
			return res;
		if (batch->job_count + count * copies > TNB_TA_MAX_JOBS)
			return LLM_TZ_ERR_BAD_SHAPE;
		for (i = 0, offset = 0; i < count; i++) {
			uint32_t n = base + (i < extra ? caps->n_align : 0);

			for (uint32_t b = input; b < input + copies; b++) {
				struct tnb_ta_job *job = &batch->job[batch->job_count++];

				job->gemm = (struct tnb_ta_gemm) {
					.abi_version = TNB_TA_ABI_VERSION,
					.mode = TNB_TA_GEMM_W8A8_SINGLE,
					.m = m, .k = k, .n = n,
				};
				job->b_index = b;
				job->b_offset = offset * k;
			}
			offset += n;
		}
	}
	return TEE_SUCCESS;
}

static bool scales_ok(const struct llm_tz_tnb_scale_segment *scales,
		      uint32_t count, uint32_t n)
{
	uint64_t total = 0;
	uint32_t i;

	if (!count || count > LLM_TZ_TNB_MAX_SCALE_SEGMENTS)
		return false;
	for (i = 0; i < count; ++i) {
		if (!scales[i].n || !(scales[i].scale > 0.0f))
			return false;
		total += scales[i].n;
	}
	return total == n;
}

static float scale_at(const struct llm_tz_tnb_scale_segment *scales,
		      uint32_t count, uint32_t column)
{
	uint32_t i;

	for (i = 0; i < count; ++i) {
		if (column < scales[i].n)
			return scales[i].scale;
		column -= scales[i].n;
	}
	return 0.0f;
}

static TEE_Result make_a(struct llm_tz_secure_tensor_pool *pool,
			 const float *src, uint32_t rows, uint32_t k,
			 struct llm_tz_secure_tensor **out)
{
	struct llm_tz_tensor_desc desc = {
		.version = LLM_TZ_TENSOR_DESC_VERSION,
		.flags = LLM_TZ_TENSOR_FLAG_READ,
		.type = LLM_TZ_TENSOR_TYPE_I8,
		.dims = 2,
		.shape = { rows, k },
		.size_bytes = (uint64_t)rows * k,
	};
	struct llm_tz_secure_tensor *a = NULL;
	int8_t *dst;
	uint32_t row;
	TEE_Result res;

	res = llm_tz_secure_tensor_create_internal(pool, &desc, &a);
	if (res)
		return res;
	a->use = LLM_TZ_TENSOR_USE_GEMM_A;
	a->row_scale_count = rows;
	dst = a->data;
	for (row = 0; row < rows; ++row) {
		const float *x = src + (size_t)row * k;
		float amax = 0.0f;
		float scale;
		uint32_t i;

		for (i = 0; i < k; ++i) {
			float value = x[i] < 0.0f ? -x[i] : x[i];
			if (value > amax)
				amax = value;
		}
		scale = amax / 127.0f;
		a->row_scales[row] = scale;
		for (i = 0; i < k; ++i) {
			float value = scale > 0.0f ? x[i] / scale : 0.0f;
			int32_t q = (int32_t)(value >= 0.0f ? value + 0.5f : value - 0.5f);
			dst[(size_t)row * k + i] = (int8_t)q;
		}
	}
	*out = a;
	return TEE_SUCCESS;
}

static TEE_Result run_tile(struct llm_tz_secure_tensor_pool *pool,
			   struct llm_tz_tnb_client *tnb,
			   struct llm_tz_secure_tensor *a,
			   uint32_t exec_m, const int8_t *exec_a,
			   uint32_t k, uint32_t n, uint32_t n_total,
			   uint32_t n_offset, uint32_t job,
			   const struct llm_tz_tnb_scale_segment *scales,
			   uint32_t scale_count, float *out,
			   bool split_rows, uint32_t chunk, uint32_t *step)
{
	struct llm_tz_tensor_desc c_desc = {
		.version = LLM_TZ_TENSOR_DESC_VERSION,
		.flags = LLM_TZ_TENSOR_FLAG_WRITE,
		.type = LLM_TZ_TENSOR_TYPE_I32,
		.dims = 2,
		.shape = { a->desc.shape[0], n },
		.size_bytes = (uint64_t)a->desc.shape[0] * n * sizeof(int32_t),
	};
	struct llm_tz_secure_tensor *c = NULL;
	int32_t *exec_c = NULL;
	int32_t *ci;
	size_t exec_c_size = (size_t)exec_m * n * sizeof(int32_t);
	uint32_t rows = a->desc.shape[0];
	uint32_t row;
	uint32_t col;
	TEE_Result res;
	uint32_t phase = *step;

	if (a->use != LLM_TZ_TENSOR_USE_GEMM_A ||
	    a->desc.type != LLM_TZ_TENSOR_TYPE_I8 || a->desc.dims != 2 ||
	    a->desc.shape[1] != k || exec_m != (rows == 1 ? 2 : rows))
		return LLM_TZ_ERR_BAD_SHAPE;

	*step = phase * 10 + 1;
	res = llm_tz_secure_tensor_create_internal(pool, &c_desc, &c);
	if (res)
		return res;
	c->use = LLM_TZ_TENSOR_USE_GEMM_C;
	*step = phase * 10 + 2;
	exec_c = TEE_Malloc(exec_c_size, TEE_MALLOC_FILL_ZERO);
	if (!exec_c) {
		res = TEE_ERROR_OUT_OF_MEMORY;
		goto out;
	}
	*step = phase * 10 + 3;
	/* Experimental rows=2 path: reuse this job and its mappings for both rows. */
	if (split_rows) {
		if (rows != 2 || exec_m != 2) {
			res = LLM_TZ_ERR_BAD_SHAPE;
			goto out;
		}
		for (row = 0; row < rows; row++) {
			res = llm_tz_tnb_step(tnb, job, 1,
				(void *)(exec_a + (size_t)row * k), k,
				exec_c + (size_t)row * n, (size_t)n * sizeof(int32_t));
			if (res)
				break;
		}
	} else {
		res = llm_tz_tnb_step(tnb, job, exec_m, (void *)exec_a,
				      (size_t)exec_m * k, exec_c, exec_c_size);
	}
	if (res && tnb->diag.valid)
		tnb->diag.offset = n_offset;
	if (res == TEE_ERROR_OUT_OF_MEMORY)
		EMSG("OOM_CTX chunk=%u logical_m=%u exec_m=%u K=%u N=%u A=%zu B=%zu C=%zu",
		     chunk, rows, exec_m, k, n, (size_t)exec_m * k,
		     (size_t)k * n, exec_c_size);
	if (res)
		goto out;
	memcpy(c->data, exec_c, (size_t)rows * n * sizeof(int32_t));
	ci = c->data;
	for (row = 0; row < rows; ++row) {
		for (col = 0; col < n; ++col) {
			uint32_t column = n_offset + col;
			out[(size_t)row * n_total + column] =
				(float)ci[(size_t)row * n + col] *
				a->row_scales[row] *
				scale_at(scales, scale_count, column);
		}
	}
	res = TEE_SUCCESS;
out:
	if (exec_c) {
		TEE_MemFill(exec_c, 0, exec_c_size);
		TEE_Free(exec_c);
	}
	llm_tz_secure_tensor_destroy_internal(pool, c);
	return res;
}

static TEE_Result run_rows(struct llm_tz_secure_tensor_pool *pool,
			   struct llm_tz_tnb_client *tnb,
			   const struct tnb_ta_caps *caps,
			   const struct llm_tz_ffn_meta *meta,
			   const struct llm_tz_tnb_ffn_call *call,
			   const float *x, uint32_t rows,
			   float *y,
			   uint32_t chunk, uint32_t *step)
{
	struct llm_tz_secure_tensor *a = NULL;
	int8_t *exec_a = NULL;
	float *gate = NULL;
	float *up = NULL;
	float *hidden = NULL;
	uint32_t exec_m = rows == 1 ? 2 : rows;
	uint32_t job = 0;
	uint32_t n0;
	uint32_t count;
	uint32_t base;
	uint32_t extra;
	uint32_t i;
	size_t exec_a_size;
	TEE_Result res;

	*step = 1;
	gate = TEE_Malloc((size_t)rows * FFN_N * sizeof(float), 0);
	up = TEE_Malloc((size_t)rows * FFN_N * sizeof(float), 0);
	hidden = TEE_Malloc((size_t)rows * FFN_N * sizeof(float), 0);
	if (!gate || !up || !hidden) {
		res = TEE_ERROR_OUT_OF_MEMORY;
		goto out;
	}
	*step = 2;
	res = make_a(pool, x, rows, FFN_K, &a);
	if (res)
		goto out;
	exec_a_size = (size_t)exec_m * FFN_K;
	*step = 3;
	exec_a = TEE_Malloc(exec_a_size, TEE_MALLOC_FILL_ZERO);
	if (!exec_a) {
		res = TEE_ERROR_OUT_OF_MEMORY;
		goto out;
	}
	memcpy(exec_a, a->data, (size_t)rows * FFN_K);
	res = plan(FFN_N, FFN_K, caps, &count, &base, &extra);
	if (res)
		goto out;
	for (i = 0, n0 = 0; i < count; ++i) {
		uint32_t n = base + (i < extra ? caps->n_align : 0);
		*step = 4;
		res = run_tile(pool, tnb, a, exec_m, exec_a, FFN_K, n,
			       FFN_N, n0, job++,
			       call->gate, call->gate_count, gate,
			       call->rows == 2, chunk, step);
		if (res)
			goto out;
		*step = 5;
		res = run_tile(pool, tnb, a, exec_m, exec_a, FFN_K, n,
			       FFN_N, n0, job++,
			       call->up, call->up_count, up,
			       call->rows == 2, chunk, step);
		if (res)
			goto out;
		n0 += n;
	}
	*step = 6;
	res = llm_tz_ffn_restore_swiglu(meta, x,
			(size_t)rows * FFN_K * sizeof(float),
			gate, (size_t)rows * FFN_N * sizeof(float),
			up, (size_t)rows * FFN_N * sizeof(float),
			hidden, (size_t)rows * FFN_N * sizeof(float), 0);
	if (res)
		goto out;
	llm_tz_secure_tensor_destroy_internal(pool, a);
	a = NULL;
	TEE_MemFill(exec_a, 0, exec_a_size);
	TEE_Free(exec_a);
	exec_a = NULL;
	*step = 7;
	res = make_a(pool, hidden, rows, FFN_DOWN_K, &a);
	if (res)
		goto out;
	exec_m = rows == 1 ? 2 : rows;
	exec_a_size = (size_t)exec_m * FFN_DOWN_K;
	*step = 8;
	exec_a = TEE_Malloc(exec_a_size, TEE_MALLOC_FILL_ZERO);
	if (!exec_a) {
		res = TEE_ERROR_OUT_OF_MEMORY;
		goto out;
	}
	memcpy(exec_a, a->data, (size_t)rows * FFN_DOWN_K);
	res = plan(FFN_DOWN_N, FFN_DOWN_K, caps, &count, &base, &extra);
	if (res)
		goto out;
	for (i = 0, n0 = 0; i < count; ++i) {
		uint32_t n = base + (i < extra ? caps->n_align : 0);

		*step = 9;
		res = run_tile(pool, tnb, a, exec_m, exec_a, FFN_DOWN_K, n,
			       FFN_DOWN_N, n0, job++,
			       call->down, call->down_count, gate,
			       call->rows == 2, chunk, step);
		if (res)
			goto out;
		n0 += n;
	}
	*step = 10;
	res = llm_tz_ffn_restore_down(meta, hidden,
			(size_t)rows * FFN_N * sizeof(float),
			gate, (size_t)rows * FFN_DOWN_N * sizeof(float),
			y, (size_t)rows * FFN_DOWN_N * sizeof(float), 0);
out:
	llm_tz_secure_tensor_destroy_internal(pool, a);
	if (exec_a) {
		TEE_MemFill(exec_a, 0, exec_a_size);
		TEE_Free(exec_a);
	}
	if (gate) {
		TEE_MemFill(gate, 0, (size_t)rows * FFN_N * sizeof(float));
		TEE_Free(gate);
	}
	if (up) {
		TEE_MemFill(up, 0, (size_t)rows * FFN_N * sizeof(float));
		TEE_Free(up);
	}
	if (hidden) {
		TEE_MemFill(hidden, 0, (size_t)rows * FFN_N * sizeof(float));
		TEE_Free(hidden);
	}
	return res;
}

TEE_Result llm_tz_tnb_ffn(struct llm_tz_secure_tensor_pool *pool,
			  struct llm_tz_tnb_client *tnb,
			  uint32_t param_types, TEE_Param params[4])
{
	const uint32_t expected = TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INOUT,
						  TEE_PARAM_TYPE_MEMREF_INPUT,
						  TEE_PARAM_TYPE_MEMREF_INPUT,
						  TEE_PARAM_TYPE_MEMREF_INPUT);
	struct llm_tz_tnb_ffn_call *call = params[0].memref.buffer;
	struct llm_tz_tnb_ffn_call trusted_call;
	struct llm_tz_ffn_meta meta;
	struct tnb_ta_caps caps = { 0 };
	struct tnb_ta_batch batch = { 0 };
	TEE_Param b[3] = { params[1], params[2], params[3] };
	bool active = false;
	TEE_Param cap_param[4] = { 0 };
	float *x = NULL;
	uint8_t *payload;
	uint64_t payload_bytes;
	float *y = NULL;
	uint32_t row;
	uint32_t chunk = 0;
	uint32_t step = 0;
	TEE_Result res;

	if (param_types != expected || !call ||
	    params[0].memref.size < sizeof(trusted_call) ||
	    !params[1].memref.buffer ||
	    !params[2].memref.buffer || !params[3].memref.buffer)
		return TEE_ERROR_BAD_PARAMETERS;
	memcpy(&trusted_call, call, sizeof(trusted_call));
	call->fail_step = 0;
	call->fail_chunk = 0;
	call->oom_stage = 0;
	call->oom_size = 0;
	call->tnb_state = 0;
	call->tnb_stage = 0;
	call->tnb_fault = 0;
	TEE_MemFill(&call->diag, 0, sizeof(call->diag));
	TEE_MemFill(&tnb->diag, 0, sizeof(tnb->diag));
	call = &trusted_call;
	if (!call->rows || call->rows > LLM_TZ_TNB_MAX_BATCH_ROWS ||
	    call->block_index >= LLM_TZ_MAX_FFN_BLOCKS)
		return TEE_ERROR_BAD_PARAMETERS;
	payload_bytes = (uint64_t)call->rows * FFN_K * sizeof(float);
	if (params[0].memref.size != sizeof(*call) + payload_bytes ||
	    params[1].memref.size != (uint64_t)FFN_K * FFN_N ||
	    params[2].memref.size != (uint64_t)FFN_K * FFN_N ||
	    params[3].memref.size != (uint64_t)FFN_DOWN_K * FFN_DOWN_N)
		return LLM_TZ_ERR_BAD_SHAPE;
	if (!scales_ok(call->gate, call->gate_count, FFN_N) ||
	    !scales_ok(call->up, call->up_count, FFN_N) ||
	    !scales_ok(call->down, call->down_count, FFN_DOWN_N))
		return LLM_TZ_ERR_BAD_SHAPE;
	step = 11;
	res = llm_tz_ffn_store_read_meta(call->block_index, &meta);
	if (res)
		goto out;
	if (meta.block_index != call->block_index ||
	    meta.tensors[0].k != FFN_K || meta.tensors[0].n != FFN_N ||
	    meta.tensors[1].k != FFN_K || meta.tensors[1].n != FFN_N ||
	    meta.tensors[2].k != FFN_DOWN_K || meta.tensors[2].n != FFN_DOWN_N)
		return LLM_TZ_ERR_BAD_SHAPE;
	cap_param[0].memref.buffer = &caps;
	cap_param[0].memref.size = sizeof(caps);
	res = llm_tz_tnb_get_caps(tnb,
		TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_OUTPUT,
				TEE_PARAM_TYPE_NONE, TEE_PARAM_TYPE_NONE,
				TEE_PARAM_TYPE_NONE), cap_param);
	if (res)
		goto out;
	if (caps.abi_version != TNB_TA_ABI_VERSION ||
	    caps.mode != TNB_TA_GEMM_W8A8_SINGLE || !caps.n_align)
		return TEE_ERROR_SECURITY;

	payload = (uint8_t *)params[0].memref.buffer + sizeof(*call);
	step = 12;
	x = TEE_Malloc((size_t)payload_bytes, 0);
	y = TEE_Malloc((size_t)payload_bytes, 0);
	if (!x || !y) {
		res = TEE_ERROR_OUT_OF_MEMORY;
		goto out;
	}
	memcpy(x, payload, (size_t)payload_bytes);
	step = 13;
	res = prepare_batch(&caps, call->rows == 1 ? 2 :
			    (call->rows < 4 ? call->rows : 4), &batch);
	if (res)
		goto out;
	res = llm_tz_tnb_begin(tnb, &batch, b);
	if (res)
		goto out;
	active = true;
	for (row = 0; row < call->rows; row += 4) {
		uint32_t rows = call->rows - row < 4 ? call->rows - row : 4;
		chunk = row / 4;
		res = run_rows(pool, tnb, &caps, &meta, call,
			       x + (size_t)row * FFN_K, rows,
			       y + (size_t)row * FFN_K, chunk, &step);
		if (res)
			goto out;
	}
	step = 14;
	active = false;
	res = llm_tz_tnb_end(tnb);
	if (res)
		goto out;
	memcpy(payload, y, (size_t)payload_bytes);
out:
	if (active && tnb->state != PTA_TNB_STATE_LOCKED) {
		TEE_Result close_res = llm_tz_tnb_end(tnb);

		if (close_res)
			res = close_res;
	}
	if (res) {
		struct llm_tz_tnb_ffn_call *result = params[0].memref.buffer;

		result->fail_step = step;
		result->fail_chunk = chunk;
		result->oom_stage = res == TEE_ERROR_OUT_OF_MEMORY && step == 13 ? batch.oom_stage : 0;
		result->oom_size = res == TEE_ERROR_OUT_OF_MEMORY && step == 13 ? batch.oom_size : 0;
		result->tnb_state = tnb->state;
		result->tnb_stage = tnb->stage;
		result->tnb_fault = tnb->fault;
		result->diag = tnb->diag;
	}
	if (x) {
		TEE_MemFill(x, 0, (size_t)payload_bytes);
		TEE_Free(x);
	}
	if (y) {
		TEE_MemFill(y, 0, (size_t)payload_bytes);
		TEE_Free(y);
	}
	return res;
}
