#include <float.h>
#include <arm_neon.h>
#include <string.h>
#include <tee_internal_api.h>
#include <tee_internal_api_extensions.h>
#include "ffn_store.h"
#include "include/layer_common.h"
#include "tnb_ffn.h"
#include <pta_tnb.h>

static struct llm_tz_ffn_profile generic_profile;
static uint64_t now_us(void)
{
    TEE_Time t;
    TEE_GetSystemTime(&t);
    return (uint64_t)t.seconds * 1000000 + (uint64_t)t.millis * 1000;
}
void llm_tz_generic_profile(struct llm_tz_ffn_profile *out)
{
    out->generic_calls = generic_profile.generic_calls;
    out->generic_total_us = generic_profile.generic_total_us;
    out->generic_meta_us = generic_profile.generic_meta_us;
    out->generic_begin_us = generic_profile.generic_begin_us;
    out->generic_step_us = generic_profile.generic_step_us;
    out->generic_quant_us = generic_profile.generic_quant_us;
    out->generic_swiglu_us = generic_profile.generic_swiglu_us;
    out->generic_down_us = generic_profile.generic_down_us;
    out->generic_end_us = generic_profile.generic_end_us;
    out->generic_xy_alloc_us = generic_profile.generic_xy_alloc_us;
    out->generic_chunk_alloc_us = generic_profile.generic_chunk_alloc_us;
    out->generic_xy_wipe_us = generic_profile.generic_xy_wipe_us;
    out->generic_chunk_wipe_us = generic_profile.generic_chunk_wipe_us;
    out->generic_dequant_us = generic_profile.generic_dequant_us;
    out->generic_chunk_calls = generic_profile.generic_chunk_calls;
    out->generic_xy_bytes = generic_profile.generic_xy_bytes;
    out->generic_chunk_bytes = generic_profile.generic_chunk_bytes;
}

/* Dimensions come from the provisioned secret-store metadata. */
static TEE_Result shape(const struct llm_tz_ffn_meta *meta, uint32_t block)
{
    uint32_t k = meta->tensors[0].k, n = meta->tensors[0].n;
    if (meta->block_index != block ||
        k < PTA_TNB_GEMM_K_MIN || k % 32 ||
        n < PTA_TNB_GEMM_K_MIN || n % 32 || k > UINT32_MAX / n ||
        meta->tensors[1].k != k || meta->tensors[1].n != n ||
        meta->tensors[2].k != n || meta->tensors[2].n != k)
        return LLM_TZ_ERR_BAD_SHAPE;
    return TEE_SUCCESS;
}

static bool finite_float(float x)
{
    return x >= -FLT_MAX && x <= FLT_MAX;
}

static TEE_Result plan(uint32_t n, uint32_t k,
                       uint32_t *count, uint32_t *base, uint32_t *extra)
{
    /* Each tile's B offset must start on a page boundary. */
    uint32_t align = PTA_TNB_GEMM_B_ALIGN / (k & (0u - k));
    uint32_t limit = PTA_TNB_GEMM_B_MAX / k;
    if (align < PTA_TNB_GEMM_N_ALIGN)
        align = PTA_TNB_GEMM_N_ALIGN;
    if (limit > PTA_TNB_GEMM_N_MAX)
        limit = PTA_TNB_GEMM_N_MAX;
    limit -= limit % align;
    if (limit < PTA_TNB_GEMM_N_MIN || n % PTA_TNB_GEMM_N_ALIGN)
        return LLM_TZ_ERR_BAD_SHAPE;
    *count = (n + limit - 1) / limit;
    /* Fill three-core waves when the aligned tiles remain in the family. */
    uint32_t balanced = (*count + PTA_TNB_MAX_CORES - 1) /
                        PTA_TNB_MAX_CORES * PTA_TNB_MAX_CORES;
    if (n / balanced / align * align >= PTA_TNB_GEMM_N_MIN)
        *count = balanced;
    *base = n / *count / align * align;
    *extra = (n / align - (*base / align) * *count);
    return *base >= PTA_TNB_GEMM_N_MIN ? TEE_SUCCESS : LLM_TZ_ERR_BAD_SHAPE;
}

static TEE_Result prepare_batch(const struct llm_tz_ffn_meta *meta, uint32_t m,
                                struct pta_tnb_gemm_batch *batch, uint32_t *jobs)
{
    uint32_t count, base, extra, offset, i, input;
    TEE_Result res;
    *jobs = 0;
    for (input = 0; input < 3; input += 2) {
        uint32_t full_k = meta->tensors[input].k;
        uint32_t total = meta->tensors[input].n;
        uint32_t copies = input == 2 ? 1 : 2;
        uint32_t k_offset = 0;
        for (uint32_t part = 0; part < llm_tz_tnb_k_count(full_k); part++) {
            uint32_t k = llm_tz_tnb_k_size(full_k, part);
            uint32_t align = PTA_TNB_GEMM_B_ALIGN / (k & (0u - k));
            if (align < PTA_TNB_GEMM_N_ALIGN)
                align = PTA_TNB_GEMM_N_ALIGN;
            res = plan(total, k, &count, &base, &extra);
            if (res)
                return res;
            if (count > (UINT32_MAX - *jobs) / copies)
                return LLM_TZ_ERR_BAD_SHAPE;
            for (i = 0, offset = 0; i < count; i++) {
                uint32_t n = base + (i < extra ? align : 0);
                if (i + 1 == count)
                    n += total % align;
                if (n > PTA_TNB_GEMM_N_MAX || (uint64_t)n * k > PTA_TNB_GEMM_B_MAX)
                    return LLM_TZ_ERR_BAD_SHAPE;
                for (uint32_t b = input; b < input + copies; b++) {
                    uint32_t index = (*jobs)++;
                    if (!batch)
                        continue;
                    struct pta_tnb_gemm_job *job = &batch->job[index];
                    batch->count = *jobs;
                    job->gemm = (struct pta_tnb_gemm) {
                        .abi_version = PTA_TNB_ABI_VERSION, .mode = PTA_TNB_GEMM_MODE_W8A8,
                        .m = m, .k = k, .n = n,
                    };
                    job->b_index = b;
                    job->b_offset = k_offset * total + offset * k;
                }
                offset += n;
            }
            k_offset += k;
        }
    }
    return TEE_SUCCESS;
}

static bool scales_ok(const struct llm_tz_tnb_scale_segment *s,
                      uint32_t count, uint32_t n, uint32_t k)
{
    uint32_t total = 0, parts = 0;
    if (!count)
        return false;
    for (uint32_t i = 0; i < count; i++) {
        if (!s[i].n || s[i].n > n - total || !(s[i].scale > 0) || !finite_float(s[i].scale))
            return false;
        total += s[i].n;
        if (total == n) { total = 0; parts++; }
    }
    return !total && parts == llm_tz_tnb_k_count(k);
}

/* Scales were validated for the full projection before BEGIN. */
static void dequantize(const int32_t *c, uint32_t rows, uint32_t n,
                       uint32_t total, uint32_t offset, const float *scales,
                       const struct llm_tz_tnb_scale_segment *s,
                       uint32_t count, bool add, float *output)
{
    uint32_t begin = 0;
    for (uint32_t i = 0; i < count && begin < offset + n; i++) {
        uint32_t end = begin + s[i].n;
        uint32_t first = begin > offset ? begin : offset;
        uint32_t last = end < offset + n ? end : offset + n;
        for (uint32_t row = 0; first < last && row < rows; row++)
            for (uint32_t col = first; col < last; col++)
                output[(size_t)row * total + col] =
                    (add ? output[(size_t)row * total + col] : 0) +
                    (float)c[(size_t)row * n + col - offset] * scales[row] *
                    s[i].scale;
        begin = end;
    }
}

static TEE_Result quantize(const float *src, uint32_t rows, uint32_t k, uint32_t stride,
                           int8_t *dst, float *scales)
{
    for (uint32_t row = 0; row < rows; row++) {
        const float *x = src + (size_t)row * stride;
        float32x4_t maximum = vdupq_n_f32(0);
        /* Trusted GEMM K is a multiple of 32, so every vector is complete. */
        for (uint32_t i = 0; i < k; i += 4) {
            float32x4_t v = vabsq_f32(vld1q_f32(x + i));
            if (vminvq_u32(vcleq_f32(v, vdupq_n_f32(FLT_MAX))) != UINT32_MAX)
                return TEE_ERROR_BAD_PARAMETERS;
            maximum = vmaxq_f32(maximum, v);
        }
        float amax = vmaxvq_f32(maximum);
        scales[row] = amax / 127.0f;
        if (amax > 0 && !(scales[row] > 0))
            return TEE_ERROR_BAD_PARAMETERS;
        if (!scales[row]) {
            TEE_MemFill(dst + (size_t)row * k, 0, k);
            continue;
        }
        for (uint32_t i = 0; i < k; i += 4) {
            float32x4_t v = vdivq_f32(vld1q_f32(x + i), vdupq_n_f32(scales[row]));
            float32x4_t bias = vbslq_f32(vcgeq_f32(v, vdupq_n_f32(0)),
                                        vdupq_n_f32(0.5f), vdupq_n_f32(-0.5f));
            int32x4_t q = vcvtq_s32_f32(vaddq_f32(v, bias));
            q = vmaxq_s32(vdupq_n_s32(-127), vminq_s32(q, vdupq_n_s32(127)));
            int8x8_t bytes = vmovn_s16(vcombine_s16(vmovn_s32(q), vdup_n_s16(0)));
            uint32_t packed = vget_lane_u32(vreinterpret_u32_s8(bytes), 0);
            memcpy(dst + (size_t)row * k + i, &packed, sizeof(packed));
        }
    }
    return TEE_SUCCESS;
}

static void wipe_free(void *p, size_t size)
{
    if (p) {
        /* All callers pass TEE_Malloc buffers, aligned for uint64_t stores.
         * Volatile keeps the full wipe observable before freeing the buffer. */
        volatile uint64_t *words = p;
        volatile uint8_t *tail = (volatile uint8_t *)(words + size / sizeof(*words));
        for (size_t i = 0; i < size / sizeof(*words); i++)
            words[i] = 0;
        for (size_t i = 0; i < size % sizeof(*words); i++)
            tail[i] = 0;
        TEE_Free(p);
    }
}

static TEE_Result run_rows(struct llm_tz_tnb_client *client,
                          const struct pta_tnb_gemm_batch *batch,
                          const struct llm_tz_ffn_meta *meta,
                          const struct llm_tz_tnb_ffn_call *call,
                          const float *x, uint32_t rows, float *y, uint32_t *step,
                          struct llm_tz_tnb_ffn_call *result)
{
    uint32_t input_k = meta->tensors[0].k, hidden_n = meta->tensors[0].n;
    uint32_t max_dim = input_k > hidden_n ? input_k : hidden_n;
    size_t hidden_size = (size_t)rows * hidden_n * sizeof(float);
    size_t gate_size = hidden_size;
    size_t a_size = (size_t)rows * max_dim;
    size_t c_size = (size_t)rows * (2 * hidden_n > input_k ? 2 * hidden_n : input_k) * sizeof(int32_t);
    float *gate = NULL, *up = NULL;
    int8_t *a = NULL;
    int32_t *c = NULL;
    float scales[PTA_TNB_GEMM_M_MAX] = { 0 };
    const struct llm_tz_tnb_scale_segment *segments = (const void *)(call + 1);
    uint32_t group_end = 0;
    size_t c_offset = 0;
    TEE_Result res;
    uint64_t tick;

    *step = 1;
    tick = now_us();
    generic_profile.generic_chunk_calls++;
    generic_profile.generic_chunk_bytes += gate_size + hidden_size + a_size + c_size;
    gate = TEE_Malloc(gate_size, TEE_USER_MEM_HINT_NO_FILL_ZERO);
    up = TEE_Malloc(hidden_size, TEE_USER_MEM_HINT_NO_FILL_ZERO);
    a = TEE_Malloc(a_size, TEE_USER_MEM_HINT_NO_FILL_ZERO);
    c = TEE_Malloc(c_size, TEE_USER_MEM_HINT_NO_FILL_ZERO);
    generic_profile.generic_chunk_alloc_us += now_us() - tick;
    if (!gate || !up || !a || !c) {
        res = TEE_ERROR_OUT_OF_MEMORY;
        goto out;
    }
    for (uint32_t i = 0; i < batch->count; i++) {
        const struct pta_tnb_gemm_job *job = &batch->job[i];
        uint32_t k = job->gemm.k, n = job->gemm.n;
        uint32_t total = job->b_index == 2 ? input_k : hidden_n;
        uint32_t full_k = meta->tensors[job->b_index].k;
        uint32_t part = 0, k_offset = 0;
        while (job->b_offset >= (k_offset + llm_tz_tnb_k_size(full_k, part)) * total) {
            k_offset += llm_tz_tnb_k_size(full_k, part++);
        }
        uint32_t offset = (job->b_offset - k_offset * total) / k;
        const struct llm_tz_tnb_scale_segment *s = job->b_index == 0 ?
            segments : job->b_index == 1 ? segments + call->gate_count :
            segments + call->gate_count + call->up_count;
        uint32_t count = job->b_index == 0 ? call->gate_count :
            job->b_index == 1 ? call->up_count : call->down_count;
        for (uint32_t skip = 0; skip < part; skip++) {
            uint32_t covered = 0;
            while (covered < total) { covered += s->n; s++; count--; }
        }
        uint32_t part_count = 0, covered = 0;
        while (covered < total) { covered += s[part_count++].n; }
        count = part_count;
        float *output = job->b_index == 2 ? y : job->b_index == 1 ? up : gate;
        if (job->b_index == 2 && (!i || batch->job[i-1].b_index != 2)) {
            *step = 6;
            tick = now_us();
            res = llm_tz_ffn_restore_swiglu_inplace(meta, x,
                (size_t)rows * input_k * sizeof(float),
                gate, hidden_size, up, hidden_size, 1);
            generic_profile.generic_swiglu_us += now_us() - tick;
            if (res)
                goto out;
        }
        *step = job->b_index == 0 ? 43 : job->b_index == 1 ? 53 : 93;
        result->fail_job = i;
        result->fail_m = rows; result->fail_k = k; result->fail_n = n;
        result->fail_b = job->b_index; result->fail_offset = job->b_offset;
        if (i == group_end) {
            size_t group_size = 0;
            uint32_t failed_job = i;
            tick = now_us();
            res = quantize((job->b_index == 2 ? gate : x) + k_offset,
                           rows, k, full_k, a, scales);
            generic_profile.generic_quant_us += now_us() - tick;
            if (res)
                goto out;
            group_end = i;
            while (group_end < batch->count && group_end - i < PTA_TNB_GEMM_GROUP_MAX_JOBS &&
                   batch->job[group_end].gemm.k == k &&
                   (batch->job[group_end].b_index == 2) == (job->b_index == 2) &&
                   batch->job[group_end].b_offset >= k_offset * total &&
                   batch->job[group_end].b_offset < (k_offset + k) * total) {
                size_t bytes = (size_t)rows * batch->job[group_end].gemm.n * sizeof(int32_t);
                if (bytes > c_size - group_size) {
                    res = TEE_ERROR_BAD_PARAMETERS;
                    goto out;
                }
                group_size += bytes;
                group_end++;
            }
            c_offset = 0;
            tick = now_us();
            res = llm_tz_tnb_group(client, i, group_end - i, rows, a, (size_t)rows * k,
                                  c, group_size, &result->fault, &failed_job);
            generic_profile.generic_step_us += now_us() - tick;
            if (res) {
                if (failed_job >= i && failed_job < group_end) {
                    const struct pta_tnb_gemm_job *failed = &batch->job[failed_job];
                    result->fail_job = failed_job;
                    result->fail_k = failed->gemm.k; result->fail_n = failed->gemm.n;
                    result->fail_b = failed->b_index; result->fail_offset = failed->b_offset;
                    *step = failed->b_index == 0 ? 43 : failed->b_index == 1 ? 53 : 93;
                }
                goto out;
            }
        }
        tick = now_us();
        dequantize(c + c_offset, rows, n, total, offset, scales,
                   s, count, k_offset != 0, output);
        generic_profile.generic_dequant_us += now_us() - tick;
        c_offset += (size_t)rows * n;
    }
    *step = 10;
    tick = now_us();
    res = llm_tz_ffn_restore_down(meta, gate, hidden_size,
        y, (size_t)rows * input_k * sizeof(float),
        y, (size_t)rows * input_k * sizeof(float), 1);
    generic_profile.generic_down_us += now_us() - tick;
out:
    tick = now_us();
    wipe_free(gate, gate_size); wipe_free(up, hidden_size);
    wipe_free(a, a_size); wipe_free(c, c_size);
    generic_profile.generic_chunk_wipe_us += now_us() - tick;
    return res;
}

TEE_Result llm_tz_generic_register(struct llm_tz_tnb_client *client,
                                 struct llm_tz_generic_weights *weights,
                                 uint32_t types, TEE_Param params[4])
{
    uint32_t block = params[0].value.a;
    struct llm_tz_ffn_meta meta;
    TEE_Result res;
    if (types != TEE_PARAM_TYPES(TEE_PARAM_TYPE_VALUE_INPUT,
            TEE_PARAM_TYPE_MEMREF_INPUT,TEE_PARAM_TYPE_MEMREF_INPUT,
            TEE_PARAM_TYPE_MEMREF_INPUT) || params[0].value.b ||
        block >= LLM_TZ_MAX_FFN_BLOCKS)
        return TEE_ERROR_BAD_PARAMETERS;
    if (weights->ready[block])
        return TEE_ERROR_BAD_STATE;
    res = llm_tz_ffn_store_read_meta(block, &meta);
    if (res)
        return res;
    res = shape(&meta, block);
    if (res)
        return res;
    uint32_t jobs;
    res = prepare_batch(&meta, 1, NULL, &jobs);
    if (res)
        return res;
    for (uint32_t i = 0; i < 3; i++)
        if (!params[i + 1].memref.buffer ||
            params[i + 1].memref.size != (size_t)meta.tensors[i].k * meta.tensors[i].n)
            return LLM_TZ_ERR_BAD_SHAPE;
    for (uint32_t i = 0; i < 3; i++) {
        res = llm_tz_tnb_register_weight(client, params[i + 1], &weights->handles[block][i]);
        if (res)
            return res;
    }
    weights->ready[block] = true;
    return TEE_SUCCESS;
}

TEE_Result llm_tz_generic_ffn(struct llm_tz_tnb_client *client,
                            struct llm_tz_generic_weights *weights,
                            uint32_t types, TEE_Param params[4])
{
    struct llm_tz_tnb_ffn_call header = { 0 };
    struct llm_tz_tnb_ffn_call *trusted = NULL;
    struct llm_tz_tnb_scale_segment *scales = NULL;
    struct llm_tz_tnb_ffn_call *result = params[0].memref.buffer;
    struct llm_tz_ffn_meta meta;
    struct pta_tnb_gemm_batch *batch = NULL;
    uint32_t jobs = 0;
    const uint32_t b_type = TEE_PARAM_TYPE_NONE;
    float *x = NULL, *y = NULL;
    uint8_t *payload;
    size_t size = 0, scale_size = 0;
    uint32_t step = 0, chunk = 0;
    bool active = false;
    uint64_t tick, total_start = now_us();
    TEE_Result res;

    if (types != TEE_PARAM_TYPES(TEE_PARAM_TYPE_MEMREF_INOUT,
            b_type,b_type,
            b_type) || !result ||
        params[0].memref.size < sizeof(header))
        return TEE_ERROR_BAD_PARAMETERS;
    TEE_MemMove(&header, result, sizeof(header));
    result->fail_step = result->fail_chunk = 0;
    result->fail_job = UINT32_MAX;
    result->cleanup_result = 0;
    TEE_MemFill(&result->fault, 0, sizeof(result->fault));
    if (!header.rows || header.rows > LLM_TZ_TNB_MAX_BATCH_ROWS ||
        header.block_index >= LLM_TZ_MAX_FFN_BLOCKS)
        return TEE_ERROR_BAD_PARAMETERS;
    if (!weights->ready[header.block_index])
        return TEE_ERROR_BAD_STATE;
    generic_profile.generic_calls++;
    step = 11;
    tick = now_us();
    res = llm_tz_ffn_store_read_meta(header.block_index, &meta);
    generic_profile.generic_meta_us += now_us() - tick;
    if (res)
        goto out;
    res = shape(&meta, header.block_index);
    if (res)
        goto out;
    size = (size_t)header.rows * meta.tensors[0].k * sizeof(float);
    uint64_t scale_count = (uint64_t)header.gate_count + header.up_count + header.down_count;
    if (scale_count > (SIZE_MAX - sizeof(header) - size) / sizeof(*scales)) {
        res = TEE_ERROR_BAD_PARAMETERS;
        goto out;
    }
    scale_size = scale_count * sizeof(*scales);
    if (params[0].memref.size != sizeof(header) + scale_size + size) {
        res = TEE_ERROR_BAD_PARAMETERS;
        goto out;
    }
    trusted = TEE_Malloc(sizeof(header) + scale_size, TEE_USER_MEM_HINT_NO_FILL_ZERO);
    if (!trusted) {
        res = TEE_ERROR_OUT_OF_MEMORY;
        goto out;
    }
    *trusted = header;
    scales = (struct llm_tz_tnb_scale_segment *)(trusted + 1);
    TEE_MemMove(scales, result + 1, scale_size);
    if (!scales_ok(scales, header.gate_count, meta.tensors[0].n, meta.tensors[0].k) ||
        !scales_ok(scales + header.gate_count, header.up_count, meta.tensors[1].n, meta.tensors[1].k) ||
        !scales_ok(scales + header.gate_count + header.up_count, header.down_count, meta.tensors[2].n, meta.tensors[2].k)) {
        res = LLM_TZ_ERR_BAD_SHAPE;
        goto out;
    }
    step = 12;
    tick = now_us();
    generic_profile.generic_xy_bytes += 2 * size;
    x = TEE_Malloc(size, TEE_USER_MEM_HINT_NO_FILL_ZERO); y = TEE_Malloc(size, TEE_USER_MEM_HINT_NO_FILL_ZERO);
    generic_profile.generic_xy_alloc_us += now_us() - tick;
    if (!x || !y) {
        res = TEE_ERROR_OUT_OF_MEMORY;
        goto out;
    }
    payload = (uint8_t *)result + sizeof(header) + scale_size;
    TEE_MemMove(x, payload, size);
    step = 13;
    tick = now_us();
    uint32_t m = llm_tz_tnb_row_limit(meta.tensors[0].k, meta.tensors[0].n,
                                    PTA_TNB_GEMM_M_MAX, PTA_TNB_GEMM_A_MAX);
    if (m > trusted->rows)
        m = trusted->rows;
    res = prepare_batch(&meta, m, NULL, &jobs);
    if (res)
        goto out;
    batch = TEE_Malloc(sizeof(*batch) + (size_t)jobs * sizeof(batch->job[0]), TEE_MALLOC_FILL_ZERO);
    if (!batch) {
        res = TEE_ERROR_OUT_OF_MEMORY;
        goto out;
    }
    res = prepare_batch(&meta, m, batch, &jobs);
    if (res)
        goto out;
    res = llm_tz_tnb_begin_registered(client, batch, weights->handles[trusted->block_index]);
    generic_profile.generic_begin_us += now_us() - tick;
    if (res) {
        active = res == TEE_ERROR_SECURITY;
        goto out;
    }
    active = true;
    for (uint32_t row = 0; row < trusted->rows; row += m) {
        uint32_t rows = trusted->rows - row < m ? trusted->rows - row : m;
        chunk = row / m;
        res = run_rows(client, batch, &meta, trusted,
                       x + (size_t)row * meta.tensors[0].k, rows,
                       y + (size_t)row * meta.tensors[0].k, &step, result);
        if (res)
            goto out;
    }
    step = 14;
    active = false;
    tick = now_us();
    res = llm_tz_tnb_end(client);
    generic_profile.generic_end_us += now_us() - tick;
    if (res == 0x4e585237u) {
        result->cleanup_result = res;
        res = TEE_ERROR_GENERIC;
    }
    if (!res)
        TEE_MemMove(payload, y, size);
out:
    if (active) {
        /* END checks LOCKED before attempting CLOSE. */
        TEE_Result close_res = llm_tz_tnb_end(client);
        result->cleanup_result = close_res;
        if (close_res == 0x4e585237u) {
            /* Checked restoration succeeded; the failed operation stays failed. */
            result->cleanup_result = close_res;
            res = TEE_ERROR_GENERIC;
        }
        /* Preserve the first operation failure; cleanup is reported separately. */
        if (!res)
            res = close_res;
    }
    if (res) {
        result->fail_step = step;
        result->fail_chunk = chunk;
    }
    tick = now_us();
    wipe_free(x, size); wipe_free(y, size);
    wipe_free(trusted, sizeof(header) + scale_size);
    wipe_free(batch, batch ? sizeof(*batch) + (size_t)batch->count * sizeof(batch->job[0]) : 0);
    generic_profile.generic_xy_wipe_us += now_us() - tick;
    generic_profile.generic_total_us += now_us() - total_start;
    return res;
}
