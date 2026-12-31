#include "ggml-rknpu2.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "ggml-quants.h"

#include "rknpu2-quantization.h"
#include "rknpu2-calibration.h"
#include "rknpu2-configuration.h"

#ifdef GGML_RKNPU2_LLM_TZ
#include "llm-tz/matmul_client.h"
#endif

#include <rknn_api.h>
#include <rknn_matmul_api.h>

#include <omp.h>

#include <cassert>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>
#include <tuple>
#include <algorithm>
#include <memory>
#include <unordered_map>
#include <random>
#include <limits>
#include <sys/mman.h>
#include <sstream>
#include <cstdint>
#include <cstdlib>
#include <time.h>

#define UNUSED(x) (void)(x)

#ifdef GGML_RKNPU2_LLM_TZ
static constexpr uint32_t LLM_TZ_TNB_MAX_FULL_MODEL_ROWS = 64;

// SDK-reported buffer addresses; correlation metadata, not MMIO observations.
struct tnb_ree_sample {
    uint64_t sequence = 0, a = 0, b = 0, c = 0;
    uint32_t a_size = 0, b_size = 0, c_size = 0;
    int m = 0, k = 0, n = 0;
    char node[96] = {};
};
static std::mutex tnb_ree_mutex;
static tnb_ree_sample tnb_ree_last;

static void tnb_ree_dump() {
    std::lock_guard<std::mutex> lock(tnb_ree_mutex);
    const auto &s = tnb_ree_last;
    fprintf(stderr, "LLM-TZ: last successful REE core0: sequence=%llu node=%s M=%d K=%d N=%d SDK_A/B/C=0x%llx/0x%llx/0x%llx sizes=%u/%u/%u (SDK metadata, not execution proof)\n",
            (unsigned long long)s.sequence, s.node, s.m, s.k, s.n,
            (unsigned long long)s.a, (unsigned long long)s.b,
            (unsigned long long)s.c, s.a_size, s.b_size, s.c_size);
}


static uint64_t llm_tz_backend_profile_get_x_ns;
static uint64_t llm_tz_backend_profile_get_gate_ns;
static uint64_t llm_tz_backend_profile_get_up_ns;
static uint64_t llm_tz_backend_profile_get_down_ns;
static uint64_t llm_tz_backend_profile_set_hidden_ns;
static uint64_t llm_tz_backend_profile_set_out_ns;
static uint64_t llm_tz_backend_profile_restore_swiglu_ns;
static uint64_t llm_tz_backend_profile_restore_down_ns;
static uint64_t llm_tz_backend_profile_get_x_calls;
static uint64_t llm_tz_backend_profile_get_gate_calls;
static uint64_t llm_tz_backend_profile_get_up_calls;
static uint64_t llm_tz_backend_profile_get_down_calls;
static uint64_t llm_tz_backend_profile_set_hidden_calls;
static uint64_t llm_tz_backend_profile_set_out_calls;
static uint64_t llm_tz_backend_profile_restore_swiglu_calls;
static uint64_t llm_tz_backend_profile_restore_down_calls;
static uint64_t llm_tz_backend_profile_restore_swiglu_m1_calls;
static uint64_t llm_tz_backend_profile_restore_swiglu_mgt1_calls;
static uint64_t llm_tz_backend_profile_restore_swiglu_m_sum;
static uint32_t llm_tz_backend_profile_restore_swiglu_m_max;
static uint64_t llm_tz_backend_profile_restore_down_m1_calls;
static uint64_t llm_tz_backend_profile_restore_down_mgt1_calls;
static uint64_t llm_tz_backend_profile_restore_down_m_sum;
static uint32_t llm_tz_backend_profile_restore_down_m_max;
static int llm_tz_backend_profile_restore_down_prev_block = -1;
static uint64_t llm_tz_backend_profile_restore_down_rounds;
static uint64_t llm_tz_backend_profile_restore_swiglu_block0_count;
static uint64_t llm_tz_backend_profile_restore_down_block0_count;
static uint32_t llm_tz_backend_profile_restore_down_round_m[16];
static uint32_t llm_tz_backend_profile_restore_swiglu_block0_m[16];
static uint32_t llm_tz_backend_profile_restore_down_block0_m[16];

static bool llm_tz_backend_profile_enabled() {
    const char * env = std::getenv("LLM_TZ_PROFILE");
    return env && env[0] != '\0' && std::strcmp(env, "0") != 0;
}

static uint64_t llm_tz_backend_profile_now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t) ts.tv_sec * 1000000000ull + (uint64_t) ts.tv_nsec;
}

static std::string llm_tz_backend_profile_m_list(const uint32_t * values, uint64_t n) {
    std::string out;
    const uint64_t limit = std::min<uint64_t>(n, 16);
    for (uint64_t i = 0; i < limit; ++i) {
        if (!out.empty()) {
            out += ",";
        }
        out += std::to_string(values[i]);
    }
    return out;
}

static void llm_tz_backend_profile_note_swiglu(uint32_t block_index, uint32_t m) {
    llm_tz_backend_profile_restore_swiglu_m_sum += m;
    llm_tz_backend_profile_restore_swiglu_m_max = std::max(llm_tz_backend_profile_restore_swiglu_m_max, m);
    if (m == 1) {
        llm_tz_backend_profile_restore_swiglu_m1_calls++;
    } else {
        llm_tz_backend_profile_restore_swiglu_mgt1_calls++;
    }
    if (block_index == 0 && llm_tz_backend_profile_restore_swiglu_block0_count < 16) {
        llm_tz_backend_profile_restore_swiglu_block0_m[llm_tz_backend_profile_restore_swiglu_block0_count] = m;
    }
    if (block_index == 0) {
        llm_tz_backend_profile_restore_swiglu_block0_count++;
    }
}

static void llm_tz_backend_profile_note_down(uint32_t block_index, uint32_t m) {
    llm_tz_backend_profile_restore_down_m_sum += m;
    llm_tz_backend_profile_restore_down_m_max = std::max(llm_tz_backend_profile_restore_down_m_max, m);
    if (m == 1) {
        llm_tz_backend_profile_restore_down_m1_calls++;
    } else {
        llm_tz_backend_profile_restore_down_mgt1_calls++;
    }
    if (llm_tz_backend_profile_restore_down_prev_block < 0 ||
        block_index <= (uint32_t) llm_tz_backend_profile_restore_down_prev_block) {
        if (llm_tz_backend_profile_restore_down_rounds < 16) {
            llm_tz_backend_profile_restore_down_round_m[llm_tz_backend_profile_restore_down_rounds] = m;
        }
        llm_tz_backend_profile_restore_down_rounds++;
    }
    llm_tz_backend_profile_restore_down_prev_block = (int) block_index;
    if (block_index == 0 && llm_tz_backend_profile_restore_down_block0_count < 16) {
        llm_tz_backend_profile_restore_down_block0_m[llm_tz_backend_profile_restore_down_block0_count] = m;
    }
    if (block_index == 0) {
        llm_tz_backend_profile_restore_down_block0_count++;
    }
}

static void llm_tz_backend_profile_print() {
    if (!llm_tz_backend_profile_enabled()) {
        return;
    }
    fprintf(stderr,
            "LLM_TZ_PROFILE_HOST\tget_x_calls=%llu\tget_x_ms=%.3f\tget_gate_calls=%llu\tget_gate_ms=%.3f\tget_up_calls=%llu\tget_up_ms=%.3f\tget_down_calls=%llu\tget_down_ms=%.3f\n",
            (unsigned long long) llm_tz_backend_profile_get_x_calls,
            (double) llm_tz_backend_profile_get_x_ns / 1000000.0,
            (unsigned long long) llm_tz_backend_profile_get_gate_calls,
            (double) llm_tz_backend_profile_get_gate_ns / 1000000.0,
            (unsigned long long) llm_tz_backend_profile_get_up_calls,
            (double) llm_tz_backend_profile_get_up_ns / 1000000.0,
            (unsigned long long) llm_tz_backend_profile_get_down_calls,
            (double) llm_tz_backend_profile_get_down_ns / 1000000.0);
    fprintf(stderr,
            "LLM_TZ_PROFILE_HOST\tset_hidden_calls=%llu\tset_hidden_ms=%.3f\tset_out_calls=%llu\tset_out_ms=%.3f\trestore_swiglu_calls=%llu\trestore_swiglu_outer_ms=%.3f\trestore_down_calls=%llu\trestore_down_outer_ms=%.3f\n",
            (unsigned long long) llm_tz_backend_profile_set_hidden_calls,
            (double) llm_tz_backend_profile_set_hidden_ns / 1000000.0,
            (unsigned long long) llm_tz_backend_profile_set_out_calls,
            (double) llm_tz_backend_profile_set_out_ns / 1000000.0,
            (unsigned long long) llm_tz_backend_profile_restore_swiglu_calls,
            (double) llm_tz_backend_profile_restore_swiglu_ns / 1000000.0,
            (unsigned long long) llm_tz_backend_profile_restore_down_calls,
            (double) llm_tz_backend_profile_restore_down_ns / 1000000.0);
    fprintf(stderr,
            "LLM_TZ_PROFILE_HOST_FFN_SHAPES\tswiglu_m1_calls=%llu\tswiglu_mgt1_calls=%llu\tswiglu_m_sum=%llu\tswiglu_m_max=%u\tdown_m1_calls=%llu\tdown_mgt1_calls=%llu\tdown_m_sum=%llu\tdown_m_max=%u\n",
            (unsigned long long) llm_tz_backend_profile_restore_swiglu_m1_calls,
            (unsigned long long) llm_tz_backend_profile_restore_swiglu_mgt1_calls,
            (unsigned long long) llm_tz_backend_profile_restore_swiglu_m_sum,
            llm_tz_backend_profile_restore_swiglu_m_max,
            (unsigned long long) llm_tz_backend_profile_restore_down_m1_calls,
            (unsigned long long) llm_tz_backend_profile_restore_down_mgt1_calls,
            (unsigned long long) llm_tz_backend_profile_restore_down_m_sum,
            llm_tz_backend_profile_restore_down_m_max);
    fprintf(stderr,
            "LLM_TZ_PROFILE_HOST_FFN_ROUNDS\tdown_rounds=%llu\tdown_round_m=%s\tswiglu_block0_calls=%llu\tswiglu_block0_m=%s\tdown_block0_calls=%llu\tdown_block0_m=%s\n",
            (unsigned long long) llm_tz_backend_profile_restore_down_rounds,
            llm_tz_backend_profile_m_list(llm_tz_backend_profile_restore_down_round_m, llm_tz_backend_profile_restore_down_rounds).c_str(),
            (unsigned long long) llm_tz_backend_profile_restore_swiglu_block0_count,
            llm_tz_backend_profile_m_list(llm_tz_backend_profile_restore_swiglu_block0_m, llm_tz_backend_profile_restore_swiglu_block0_count).c_str(),
            (unsigned long long) llm_tz_backend_profile_restore_down_block0_count,
            llm_tz_backend_profile_m_list(llm_tz_backend_profile_restore_down_block0_m, llm_tz_backend_profile_restore_down_block0_count).c_str());
}

static void llm_tz_backend_profile_register() {
    static bool registered = false;
    if (!registered && llm_tz_backend_profile_enabled()) {
        std::atexit(llm_tz_backend_profile_print);
        registered = true;
    }
}
#endif

// --- IOMMU Domain Manager ---

// Helper function for parsing complex integer lists
static std::vector<int32_t> parse_domain_list(const std::string& str) {
    std::vector<int32_t> result;
    if (str.empty()) return result;
    std::stringstream ss(str);
    std::string token;
    while (std::getline(ss, token, ',')) {
        if (token.empty()) continue;
        auto dash_pos = token.find('-');
        if (dash_pos != std::string::npos) {
            int start = std::strtol(token.substr(0, dash_pos).c_str(), nullptr, 10);
            int end = std::strtol(token.substr(dash_pos + 1).c_str(), nullptr, 10);
            for (int i = start; i <= end; ++i) result.push_back(i);
        } else {
            result.push_back(std::strtol(token.c_str(), nullptr, 10));
        }
    }
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}

struct IOMMUDomainManager {
    std::mutex mutex;

    // Max domain size for assigning
    const size_t max_domain_size = ((size_t) std::numeric_limits<int32_t>::max() - 65536);

    // Storage for domains and their sizes
    std::unordered_map<int32_t, size_t> domain_sizes;
    std::unordered_map<int32_t, rknn_matmul_ctx> allocator_contexts;

    // Allowed domain IDs defined by the user
    std::vector<int32_t> allowed_domains;

    IOMMUDomainManager() {
        // Read restricted domains from ENV variable
        const char* env_domains = std::getenv("RKNPU_DOMAINS");
        if (env_domains != nullptr) {
            allowed_domains = parse_domain_list(env_domains);

            if (!allowed_domains.empty()) {
                fprintf(stderr, "\n"
                    "RKNPU WARNING: Custom IOMMU domains detected via RKNPU_DOMAINS.\n"
                    "Due to Rockchip library limitations, concurrent execution of\n"
                    "multiple processes accessing the NPU simultaneously WILL LEAD\n"
                    "to a SYSTEM KERNEL PANIC and WILL FREEZE YOUR OPERATING SYSTEM.\n"
                    "Execute models SEQUENTIALLY if using multiple independent processes.\n");
            }
        }
    }

    // Function for assigning the domain for the tensor of given size
    int32_t assign_domain_memory(size_t size) {
        std::lock_guard<std::mutex> lock(mutex);

        // Allocate strictly within the allowed domains
        if (!allowed_domains.empty()) {
            for (int32_t d : allowed_domains) {
                if (domain_sizes[d] + size <= max_domain_size) {
                    domain_sizes[d] += size;
                    ensure_allocator_context(d);
                    return d;
                }
            }

            fprintf(stderr, "RKNPU ERROR: Out of memory in allowed IOMMU domains!\n");
            assert(false);
            return -1;
        // Allocate dynamically
        } else {
            for (int32_t i = 0; i <= 15; ++i) {
                if (domain_sizes[i] + size <= max_domain_size) {
                    domain_sizes[i] += size;
                    ensure_allocator_context(i);
                    return i;
                }
            }
            fprintf(stderr, "RKNPU ERROR: Out of memory in all IOMMU domains!\n");
            assert(false);
            return -1;
        }
    }

    // Function for releasing the given size of the domain memory
    void release_domain_memory(int32_t domain_id, size_t size) {
        std::lock_guard<std::mutex> lock(mutex);
        auto it = domain_sizes.find(domain_id);
        if (it != domain_sizes.end()) {
            if (it->second >= size) {
                it->second -= size;
            } else {
                it->second = 0;
            }
        }
    }

    // Function for getting a new dummy context in the required domain
    rknn_matmul_ctx get_allocator_context(int32_t domain_id) {
        std::lock_guard<std::mutex> lock(mutex);
        ensure_allocator_context(domain_id);
        return allocator_contexts[domain_id];
    }

private:
    // Function for ensuring a dummy context existence in the required domain
    void ensure_allocator_context(int32_t domain_id) {
        if (allocator_contexts.find(domain_id) == allocator_contexts.end()) {
            rknn_matmul_info info;
            memset(&info, 0, sizeof(info));
            info.M = 32; info.K = 32; info.N = 32;
            info.type = RKNN_FLOAT16_MM_FLOAT16_TO_FLOAT32;
            info.iommu_domain_id = domain_id;

            rknn_matmul_io_attr io_attr;
            rknn_matmul_ctx ctx = 0;
            rknn_matmul_create(&ctx, &info, &io_attr);
            allocator_contexts[domain_id] = ctx;
        }
    }
};
static IOMMUDomainManager g_domain_manager;

// Macro for RKNN API calls
#define RKNN_CHECK(stmt, msg)                                           \
    do {                                                                \
        int ret = (stmt);                                               \
        if (ret < 0) {                                                  \
            fprintf(stderr,"RKNN error %d at %s:%d: %s\n", ret,         \
                __FILE__, __LINE__, msg);                               \
            assert(false);                                              \
        }                                                               \
    } while (0)

// --- Hashers ---

// Function for hash combinations
template <class T>
inline void hash_combine(std::size_t& seed, const T& v) {
    std::hash<T> hasher;
    seed ^= hasher(v) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
}

// Hasher for std::pair
struct PairHasher {
    template <class T1, class T2>
    std::size_t operator()(const std::pair<T1, T2>& p) const {
        std::size_t seed = 0;
        hash_combine(seed, p.first);
        hash_combine(seed, p.second);
        return seed;
    }
};

// Hasher for std::tuple
struct TupleHasher {
    template <typename... Ts>
    std::size_t operator()(const std::tuple<Ts...>& t) const {
        std::size_t seed = 0;
        std::apply([&](const auto&... args) {
            (hash_combine(seed, args), ...);
        }, t);
        return seed;
    }
};

// --- Segmenters ---

// Matrix segment information for N dimension
struct MatrixSegmentN {
    int offset_n;
    int size_n;
    int core_id;
};

// Matrix segment information for K dimension
struct MatrixSegmentK {
    int offset_k;
    int size_k;
};

// Split B-matrix into N-segments for cores
static std::vector<MatrixSegmentN> compute_n_segments(int N, const std::vector<int>& active_cores, int alignment) {
    std::vector<MatrixSegmentN> segments;
    int num_cores = active_cores.size();

    if (num_cores == 0) return segments;

    int base_segment_size = (N / num_cores / alignment) * alignment;
    int remaining = N - (base_segment_size * num_cores);

    int offset = 0;
    for (int i = 0; i < num_cores; i++) {
        MatrixSegmentN seg;
        seg.offset_n = offset;
        seg.size_n = base_segment_size;
        seg.core_id = active_cores[i];

        if (i < remaining / alignment) {
            seg.size_n += alignment;
        }

        offset += seg.size_n;
        segments.push_back(seg);
    }
    return segments;
}

// Split B-matrix into K-segments for hardware limit
static std::vector<MatrixSegmentK> compute_k_segments(int K_op, int k_limit, int alignment) {
    std::vector<MatrixSegmentK> segments;

    if (k_limit <= 0 || K_op <= k_limit) {
        segments.push_back({0, K_op});
        return segments;
    }

    int k_limit_aligned = (k_limit / alignment) * alignment;
    int offset = 0;
    while (offset < K_op) {
        int size = std::min(k_limit_aligned, K_op - offset);
        segments.push_back({offset, size});
        offset += size;
    }
    return segments;
}

#ifdef GGML_RKNPU2_LLM_TZ
static bool tnb_weight_layout(const ggml_tensor *tensor) {
    const char *enabled = std::getenv("LLM_TZ_TNB_REAL");
    return enabled && std::strcmp(enabled, "1") == 0 &&
        (std::strstr(tensor->name, ".ffn_gate.weight") ||
         std::strstr(tensor->name, ".ffn_up.weight") ||
         std::strstr(tensor->name, ".ffn_down.weight"));
}

static std::vector<MatrixSegmentK> tnb_k_segments(uint32_t k) {
    std::vector<MatrixSegmentK> segments;
    uint32_t offset = 0;
    for (uint32_t i = 0; i < llm_tz_tnb_k_count(k); i++) {
        uint32_t size = llm_tz_tnb_k_size(k, i);
        segments.push_back({(int)offset, (int)size});
        offset += size;
    }
    return segments;
}
#endif

// --- Structs ---

// RKNN buffer context
struct ggml_backend_rknpu_buffer_context {
    void* virtual_base;
    size_t total_size;
    std::string name;

    // RKNN buffers allocations for each tensor
    struct TensorAllocation {
        rknn_tensor_mem* mem = nullptr;
        size_t size = 0;
        int32_t iommu_domain_id = 0;
    };
    std::unordered_map<size_t, TensorAllocation> tensor_allocs;

    // Per-block scaling factors for quantized weights
    std::unordered_map<const struct ggml_tensor *, std::vector<float>> quantized_tensor_scales;

    // Per-tensor random sign vector for Hadamard Transform
    std::unordered_map<const struct ggml_tensor *, std::vector<float>> hadamard_s_vectors;

    std::mutex mutex;

    // Function for the allocation of a RKNN buffer for the individual tensor
    TensorAllocation get_tensor_allocation(size_t tensor_offset, size_t size) {
        std::lock_guard<std::mutex> lock(mutex);

        // Trying to find an existing buffer
        auto it = tensor_allocs.find(tensor_offset);
        if (it != tensor_allocs.end()) {
            if (it->second.size < size) {
                rknn_matmul_ctx old_ctx = g_domain_manager.get_allocator_context(it->second.iommu_domain_id);
                rknn_destroy_mem(old_ctx, it->second.mem);
                g_domain_manager.release_domain_memory(it->second.iommu_domain_id, it->second.size);

                it->second.iommu_domain_id = g_domain_manager.assign_domain_memory(size);
                rknn_matmul_ctx new_ctx = g_domain_manager.get_allocator_context(it->second.iommu_domain_id);
                it->second.mem = rknn_create_mem(new_ctx, size);
                it->second.size = size;
            }
            return it->second;
        }

        // Acquiring a domain for allocation
        int32_t domain_id = g_domain_manager.assign_domain_memory(size);
        rknn_matmul_ctx alloc_ctx = g_domain_manager.get_allocator_context(domain_id);

        // Allocating a new buffer for the tensor
        TensorAllocation alloc;
        alloc.mem = rknn_create_mem(alloc_ctx, size);
        alloc.size = size;
        alloc.iommu_domain_id = domain_id;

        GGML_ASSERT(alloc.mem != nullptr && "Failed to allocate tensor memory via RKNN API");
        tensor_allocs[tensor_offset] = alloc;

        return alloc;
    }
};

#ifdef GGML_RKNPU2_LLM_TZ
static bool llm_tz_tnb_get_linear_weight(
    const struct ggml_tensor * tensor,
    const rknpu2_configuration::Rknpu2DeviceConfig & config,
    const rknpu2_configuration::Rknpu2HardwarePipeline * pipeline,
    ggml_backend_rknpu_buffer_context * buffer_ctx,
    const void ** weight,
    size_t * weight_size,
    std::vector<struct llm_tz_tnb_scale_segment> & scales) {
    if (!tensor || !pipeline || !buffer_ctx || !weight || !weight_size ||
        pipeline->npu_type_a != rknpu2_configuration::NPU_TYPE_INT8 ||
        pipeline->npu_type_b != rknpu2_configuration::NPU_TYPE_INT8 ||
        pipeline->use_hadamard) {
        return false;
    }

    const int K = (int) tensor->ne[0];
    const int N = (int) tensor->ne[1];
    int k_limit = config.max_k_limit;
    if (pipeline->effective_k > 0) {
        k_limit = k_limit > 0 ? std::min(k_limit, pipeline->effective_k) : pipeline->effective_k;
    }
    const auto k_segments = tnb_k_segments(K);
    for (const auto &segment : k_segments) {
        if (segment.size_k % pipeline->k_align ||
            (k_limit > 0 && segment.size_k > k_limit)) {
            return false;
        }
    }

    const auto n_segments = compute_n_segments(N, config.active_cores, pipeline->n_align);
    size_t tensor_offset = (uintptr_t) tensor->data - (uintptr_t) buffer_ctx->virtual_base;
    std::lock_guard<std::mutex> lock(buffer_ctx->mutex);
    auto allocation = buffer_ctx->tensor_allocs.find(tensor_offset);
    auto scale_grid = buffer_ctx->quantized_tensor_scales.find(tensor);
    if (allocation == buffer_ctx->tensor_allocs.end() ||
        scale_grid == buffer_ctx->quantized_tensor_scales.end() ||
        allocation->second.size != (size_t) K * N || scale_grid->second.empty()) {
        return false;
    }

    scales.clear();
    size_t scale_index = 0;
    uint32_t total_n = 0;
    for (size_t part = 0; part < k_segments.size(); part++) {
        total_n = 0;
        for (const auto &segment : n_segments) {
            if (!segment.size_n) continue;
            if (scale_index >= scale_grid->second.size()) {
                return false;
            }
            scales.push_back({(uint32_t)segment.size_n, scale_grid->second[scale_index++]});
            total_n += (uint32_t)segment.size_n;
        }
        if (total_n != (uint32_t)N) return false;
    }
    if (scale_index != scale_grid->second.size()) return false;

    *weight = allocation->second.mem->virt_addr;
    *weight_size = allocation->second.size;
    return true;
}
#endif


// RKNN matmul operation context
struct rknpu_matmul_context {
    rknn_matmul_info info;
    rknn_matmul_io_attr io_attr;
    rknn_matmul_ctx ctx = 0;

    bool b_bound = false;
    std::shared_ptr<rknn_tensor_mem> mem_B;

    rknpu_matmul_context(int M, int K, int N, rknn_matmul_type type, int32_t domain_id) {
        memset(&info, 0, sizeof(info));
        info.M = M;
        info.K = K;
        info.N = N;
        info.type = type;
        info.B_layout = RKNN_MM_LAYOUT_NATIVE;
        info.AC_layout = RKNN_MM_LAYOUT_NORM;
        info.iommu_domain_id = domain_id;

        int ret = rknn_matmul_create(&ctx, &info, &io_attr);
        if (ret < 0) ctx = 0;
    }

    ~rknpu_matmul_context() {
        mem_B.reset();

        if (ctx != 0) {
            rknn_matmul_destroy(ctx);
        }
    }
};

// Backend main context
struct ggml_backend_rknpu_context {
    std::string name;
    std::mutex mutex;

#ifdef GGML_RKNPU2_LLM_TZ
    struct {
        std::vector<float> x;
        std::vector<float> gate_public;
        std::vector<float> up_public;
        std::vector<float> hidden;
        std::vector<llm_tz_tnb_scale_segment> gate_scales;
        std::vector<llm_tz_tnb_scale_segment> up_scales;
        int block_index = -1;
        uint32_t m = 0;
        uint32_t input_k = 0;
        uint32_t hidden_n = 0;
        const void * tnb_gate_weight = nullptr;
        size_t tnb_gate_weight_size = 0;
        const void * tnb_up_weight = nullptr;
        size_t tnb_up_weight_size = 0;
        bool have_gate = false;
        bool have_up = false;
    } llm_tz_ffn;
    bool llm_tz_tnb_path_logged = false;
#endif

    // RKNN matmul contexts cache (tensor_fd, offset, M, K, N, core_id, type, domain_id)
    std::unordered_map<std::tuple<uintptr_t, size_t, int, int, int, int, int, int>, std::shared_ptr<rknpu_matmul_context>, TupleHasher> matmul_ctx_cache;

    // A-matrices cache (M, K, npu_type_a, domain_id)
    std::unordered_map<std::tuple<int, int, int, int>, std::shared_ptr<rknn_tensor_mem>, TupleHasher> a_buffer_cache;

    // C-matrices cache (M, N, core_id, npu_type_c, domain_id)
    std::unordered_map<std::tuple<int, int, int, int, int>, std::shared_ptr<rknn_tensor_mem>, TupleHasher> c_buffer_cache;

    std::shared_ptr<rknpu_matmul_context> get_matmul_ctx(uintptr_t tensor_id, size_t offset, int M, int K, int N, int core_id, rknn_matmul_type type, int32_t domain_id) {
        std::lock_guard<std::mutex> lock(mutex);

        auto key = std::make_tuple(tensor_id, offset, M, K, N, core_id, (int)type, (int)domain_id);
        auto it = matmul_ctx_cache.find(key);
        if (it != matmul_ctx_cache.end()) {
            return it->second;
        }

        auto ctx = std::make_shared<rknpu_matmul_context>(M, K, N, type, domain_id);
        if (ctx->ctx == 0) {
            return nullptr;
        }

        rknn_core_mask core_mask;
        switch(core_id) {
            case 0: core_mask = RKNN_NPU_CORE_0; break;
            case 1: core_mask = RKNN_NPU_CORE_1; break;
            case 2: core_mask = RKNN_NPU_CORE_2; break;
            default: core_mask = RKNN_NPU_CORE_AUTO; break;
        }

        int ret = rknn_matmul_set_core_mask(ctx->ctx, core_mask);
        if (ret != RKNN_SUCC) {
            // Handle error
        }

        matmul_ctx_cache[key] = ctx;
        return ctx;
    }
};

#ifdef GGML_RKNPU2_LLM_TZ
static void llm_tz_tnb_reset(ggml_backend_rknpu_context * backend_ctx) {
    auto & state = backend_ctx->llm_tz_ffn;
    state.x.clear();
    state.gate_public.clear();
    state.up_public.clear();
    state.hidden.clear();
    state.gate_scales.clear();
    state.up_scales.clear();
    state.block_index = -1;
    state.m = 0;
    state.input_k = 0;
    state.hidden_n = 0;
    state.tnb_gate_weight = nullptr;
    state.tnb_gate_weight_size = 0;
    state.tnb_up_weight = nullptr;
    state.tnb_up_weight_size = 0;
    state.have_gate = false;
    state.have_up = false;
}

static int llm_tz_tnb_run_chunk(
        uint32_t block_index, uint32_t rows, const float * input,
        const void * gate_weight, size_t gate_weight_size,
        const std::vector<llm_tz_tnb_scale_segment> & gate_scales,
        const void * up_weight, size_t up_weight_size,
        const std::vector<llm_tz_tnb_scale_segment> & up_scales,
        const void * down_weight, size_t down_weight_size,
        const std::vector<llm_tz_tnb_scale_segment> & down_scales,
        float * output, uint32_t input_k) {
    return llm_tz_client_tnb_ffn_io(
        1, block_index, rows, input,
        gate_weight, gate_weight_size,
        gate_scales.data(), (uint32_t) gate_scales.size(),
        up_weight, up_weight_size,
        up_scales.data(), (uint32_t) up_scales.size(),
        down_weight, down_weight_size,
        down_scales.data(), (uint32_t) down_scales.size(),
        output, sizeof(float) * (size_t) rows * input_k);
}
#endif


//
// Backend
//

static const char * ggml_backend_rknpu_name(ggml_backend_t backend) {
    UNUSED(backend);
    return "RKNPU";
}

static void ggml_backend_rknpu_free(ggml_backend_t backend) {
    ggml_backend_rknpu_context * ctx = (ggml_backend_rknpu_context *)backend->context;
#ifdef GGML_RKNPU2_LLM_TZ
    llm_tz_tnb_reset(ctx);
#endif
    delete ctx;
    delete backend;
}

// Function for acquiring a pointer for tensor data
static void* get_tensor_real_ptr(const struct ggml_tensor* tensor) {
    if (!tensor || !tensor->data) return nullptr;

    const auto& config = rknpu2_configuration::Rknpu2ConfigManager::get_instance().get_current_config();
    const auto* pipeline = config.resolve_op_support(tensor);

    if (pipeline) {
        auto* ctx = (ggml_backend_rknpu_buffer_context*)tensor->buffer->context;
        size_t offset = (uintptr_t)tensor->data - (uintptr_t)ctx->virtual_base;

        std::lock_guard<std::mutex> lock(ctx->mutex);
        auto it = ctx->tensor_allocs.find(offset);
        if (it != ctx->tensor_allocs.end()) {
            return it->second.mem->virt_addr;
        }
    }

    return tensor->data;
}

// Function for getting buffer from cache or creating new one
template <typename CacheKeyType>
static std::shared_ptr<rknn_tensor_mem> get_tensor_buffer(
    ggml_backend_rknpu_context* backend_ctx,
    rknn_matmul_ctx matmul_ctx,
    size_t size,
    const CacheKeyType& key,
    std::unordered_map<CacheKeyType, std::shared_ptr<rknn_tensor_mem>, TupleHasher>& cache
) {
    std::lock_guard<std::mutex> lock(backend_ctx->mutex);
    auto it = cache.find(key);
    if (it != cache.end()) {
        if (it->second->size >= size) {
            return it->second;
        }
    }

    rknn_tensor_mem* mem = rknn_create_mem(matmul_ctx, size);
    if (!mem) { return nullptr; }

    auto deleter = [matmul_ctx](rknn_tensor_mem* m) {
        if (m != 0) {
            rknn_destroy_mem(matmul_ctx, m);
        }
    };

    std::shared_ptr<rknn_tensor_mem> mem_shared(mem, deleter);
    cache[key] = mem_shared;
    return mem_shared;
}

static enum ggml_status ggml_backend_rknpu_graph_compute(ggml_backend_t backend, struct ggml_cgraph* cgraph) {
    auto* backend_ctx = (ggml_backend_rknpu_context*)backend->context;

    // Getting the current device configuration once
    const auto& config = rknpu2_configuration::Rknpu2ConfigManager::get_instance().get_current_config();

#ifdef GGML_RKNPU2_LLM_TZ
    int llm_tz_status = llm_tz_client_init();
    if (llm_tz_status < 0) {
        return GGML_STATUS_FAILED;
    }
    const char * tnb_real_env = std::getenv("LLM_TZ_TNB_REAL");
    const bool llm_tz_tnb_requested = tnb_real_env && std::strcmp(tnb_real_env, "1") == 0;
    if (llm_tz_tnb_requested && llm_tz_status != 0) {
        fprintf(stderr, "LLM-TZ: LLM_TZ_TNB_REAL=1 requires an active protected-linear runtime policy\n");
        return GGML_STATUS_FAILED;
    }
    auto& llm_tz_ffn = backend_ctx->llm_tz_ffn;
#endif

    for (int node_i = 0; node_i < cgraph->n_nodes; node_i++) {
        struct ggml_tensor* node = cgraph->nodes[node_i];

#ifdef GGML_RKNPU2_LLM_TZ
        if (node->op == GGML_OP_GLU && llm_tz_tnb_requested) {
            const struct ggml_tensor * gate = node->src[0];
            const struct ggml_tensor * up = node->src[1];
            if (ggml_get_glu_op(node) != GGML_GLU_OP_SWIGLU ||
                !gate || !up || gate->type != GGML_TYPE_F32 ||
                up->type != GGML_TYPE_F32 || !ggml_is_contiguous(gate) ||
                !ggml_is_contiguous(up) || gate->ne[0] != llm_tz_ffn.hidden_n ||
                up->ne[0] != llm_tz_ffn.hidden_n || gate->ne[1] <= 0 ||
                gate->ne[1] > LLM_TZ_TNB_MAX_FULL_MODEL_ROWS ||
                gate->ne[0] != up->ne[0] || gate->ne[1] != up->ne[1] ||
                !llm_tz_ffn.have_gate || !llm_tz_ffn.have_up ||
                !llm_tz_ffn.tnb_gate_weight || !llm_tz_ffn.tnb_up_weight ||
                llm_tz_ffn.block_index < 0 ||
                llm_tz_ffn.m != (uint32_t)gate->ne[1]) {
                fprintf(stderr, "LLM-TZ: unsupported TNB secure GLU node\n");
                llm_tz_tnb_reset(backend_ctx);
                return GGML_STATUS_FAILED;
            }
            continue;
        }
#endif

        if (node->op != GGML_OP_MUL_MAT) continue;

        const struct ggml_tensor* src0 = node->src[0]; // Weights      :  (K x N)
        struct ggml_tensor* src1 = node->src[1]; // Activations  :  (M x K)
        struct ggml_tensor* dst = node;

        const int M = (int)src1->ne[1];
        const int K = (int)src0->ne[0];
        const int N = (int)src0->ne[1];

        // Skipping zero-dimension matmuls
        if (M == 0 || K == 0 || N == 0) {
            continue;
        }

#ifdef GGML_RKNPU2_LLM_TZ
        const int llm_tz_ffn_gate_block = llm_tz_status == 0 ? llm_tz_client_ffn_gate_block(src0->name, K, N) : -1;
        const int llm_tz_ffn_up_block = llm_tz_status == 0 ? llm_tz_client_ffn_up_block(src0->name, K, N) : -1;
        const int llm_tz_ffn_down_block = llm_tz_status == 0 ? llm_tz_client_ffn_down_block(src0->name, K, N) : -1;
        const bool llm_tz_tnb_linear = llm_tz_tnb_requested &&
            (llm_tz_ffn_gate_block >= 0 || llm_tz_ffn_up_block >= 0 || llm_tz_ffn_down_block >= 0);
        uint32_t llm_tz_act_block = 0;
        uint32_t llm_tz_act_location = 0;
        uint32_t llm_tz_act_max_tokens = 0;
        uint32_t llm_tz_act_channels = 0;
        uint32_t llm_tz_act_group_block = 0;
        uint32_t llm_tz_act_group_location = 0;
        uint32_t llm_tz_act_group_max_tokens = 0;
        uint32_t llm_tz_act_group_channels = 0;
        uint32_t llm_tz_act_group_size = 0;
        uint32_t llm_tz_act_orthmix_block = 0;
        uint32_t llm_tz_act_orthmix_location = 0;
        uint32_t llm_tz_act_orthmix_channels = 0;
        uint32_t llm_tz_act_orthmix_group_size = 0;
        const int llm_tz_act_orthmix = llm_tz_status == 0 ?
            llm_tz_client_act_orthmix_match(src1->name, &llm_tz_act_orthmix_block,
                                             &llm_tz_act_orthmix_location,
                                             &llm_tz_act_orthmix_channels,
                                             &llm_tz_act_orthmix_group_size) : 0;
        if (llm_tz_act_orthmix) {
            char expected_weight_name[GGML_MAX_NAME];
            const uint32_t n_tokens = (uint32_t)src1->ne[1];
            snprintf(expected_weight_name, sizeof(expected_weight_name),
                     "blk.%u.attn_output.weight", llm_tz_act_orthmix_block);
            if (src1->type != GGML_TYPE_F32 || !ggml_is_contiguous(src1) ||
                strcmp(src0->name, expected_weight_name) != 0 ||
                src1->ne[0] != (int64_t)llm_tz_act_orthmix_channels || n_tokens == 0 ||
                src1->nb[0] != (int64_t)sizeof(float) ||
                src1->nb[1] != (int64_t)llm_tz_act_orthmix_channels * (int64_t)sizeof(float)) {
                fprintf(stderr, "LLM-TZ: bad orthmix activation layout name=%s\n", src1->name);
                return GGML_STATUS_FAILED;
            }
            std::vector<float> act_host((size_t)n_tokens * llm_tz_act_orthmix_channels);
            ggml_backend_tensor_get(src1, act_host.data(), 0, act_host.size() * sizeof(float));
            if (llm_tz_client_act_forward_orthmix(act_host.data(), act_host.data(),
                                                  llm_tz_act_orthmix_block,
                                                  llm_tz_act_orthmix_location, n_tokens,
                                                  llm_tz_act_orthmix_channels,
                                                  llm_tz_act_orthmix_group_size) != 0) return GGML_STATUS_FAILED;
            ggml_backend_tensor_set(src1, act_host.data(), 0, act_host.size() * sizeof(float));
        }
        const int llm_tz_act_group_perm = llm_tz_status == 0 ?
            llm_tz_client_act_group_perm_match(src1->name, &llm_tz_act_group_block,
                                               &llm_tz_act_group_location,
                                               &llm_tz_act_group_max_tokens,
                                               &llm_tz_act_group_channels,
                                               &llm_tz_act_group_size) : 0;
        if (llm_tz_act_group_perm) {
            const uint32_t n_tokens = (uint32_t)src1->ne[1];
            if (src1->type != GGML_TYPE_F32 || !ggml_is_contiguous(src1) ||
                src1->ne[0] != (int64_t)llm_tz_act_group_channels ||
                n_tokens == 0 ||
                src1->nb[0] != (int64_t)sizeof(float) ||
                src1->nb[1] != (int64_t)llm_tz_act_group_channels * (int64_t)sizeof(float)) {
                fprintf(stderr, "LLM-TZ: bad activation group permutation tensor layout name=%s type=%d ne=%lld,%lld nb=%zu,%zu channels=%u group_size=%u max_tokens=%u\n",
                        src1->name, src1->type,
                        (long long)src1->ne[0], (long long)src1->ne[1],
                        (size_t)src1->nb[0], (size_t)src1->nb[1],
                        llm_tz_act_group_channels, llm_tz_act_group_size, llm_tz_act_group_max_tokens);
                return GGML_STATUS_FAILED;
            }
            std::vector<float> act_host((size_t)n_tokens * llm_tz_act_group_channels);
            ggml_backend_tensor_get(src1, act_host.data(), 0, act_host.size() * sizeof(float));
            if (llm_tz_client_act_forward_groups(act_host.data(), act_host.data(),
                                                 llm_tz_act_group_block,
                                                 llm_tz_act_group_location,
                                                 n_tokens,
                                                 llm_tz_act_group_channels,
                                                 llm_tz_act_group_size) != 0) {
                return GGML_STATUS_FAILED;
            }
            ggml_backend_tensor_set(src1, act_host.data(), 0, act_host.size() * sizeof(float));
        }
        const int llm_tz_act_perm = llm_tz_status == 0 ?
            llm_tz_client_act_perm_match(src1->name, &llm_tz_act_block, &llm_tz_act_location,
                                         &llm_tz_act_max_tokens, &llm_tz_act_channels) : 0;
        if (llm_tz_act_perm) {
            const uint32_t n_tokens = (uint32_t)src1->ne[1];
            if (src1->type != GGML_TYPE_F32 || !ggml_is_contiguous(src1) ||
                src1->ne[0] != (int64_t)llm_tz_act_channels ||
                n_tokens == 0 || n_tokens > llm_tz_act_max_tokens ||
                src1->nb[0] != (int64_t)sizeof(float) ||
                src1->nb[1] != (int64_t)llm_tz_act_channels * (int64_t)sizeof(float)) {
                fprintf(stderr, "LLM-TZ: bad activation permutation tensor layout name=%s type=%d ne=%lld,%lld nb=%zu,%zu channels=%u max_tokens=%u\n",
                        src1->name, src1->type,
                        (long long)src1->ne[0], (long long)src1->ne[1],
                        (size_t)src1->nb[0], (size_t)src1->nb[1],
                        llm_tz_act_channels, llm_tz_act_max_tokens);
                return GGML_STATUS_FAILED;
            }
            std::vector<float> act_host((size_t)n_tokens * llm_tz_act_channels);
            std::vector<float> act_permuted((size_t)n_tokens * llm_tz_act_channels);
            std::vector<int32_t> channel_perm(llm_tz_act_channels);
            ggml_backend_tensor_get(src1, act_host.data(), 0, act_host.size() * sizeof(float));
            if (llm_tz_client_act_forward_channel_perm(llm_tz_act_block, llm_tz_act_location,
                                                       channel_perm.data(), llm_tz_act_channels) != 0) {
                return GGML_STATUS_FAILED;
            }
            for (uint32_t t = 0; t < n_tokens; ++t) {
                for (uint32_t new_c = 0; new_c < llm_tz_act_channels; ++new_c) {
                    const int32_t old_c = channel_perm[new_c];
                    if (old_c < 0 || old_c >= (int32_t)llm_tz_act_channels) {
                        fprintf(stderr, "LLM-TZ: bad activation channel permutation index %d at %u\n",
                                old_c, new_c);
                        return GGML_STATUS_FAILED;
                    }
                    act_permuted[(size_t)t * llm_tz_act_channels + new_c] =
                        act_host[(size_t)t * llm_tz_act_channels + (uint32_t)old_c];
                }
            }
            if (getenv("LLM_TZ_DISABLE_ACT_INVERSE")) {
                if (getenv("LLM_TZ_ACT_DEBUG")) {
                    fprintf(stderr, "LLM-TZ: activation inverse disabled block=%u n_tokens=%u channels=%u\n",
                            llm_tz_act_block, n_tokens, llm_tz_act_channels);
                }
                ggml_backend_tensor_set(src1, act_permuted.data(), 0, act_permuted.size() * sizeof(float));
            } else {
                if (llm_tz_client_act_inverse_channels(act_permuted.data(), act_permuted.data(),
                                                       llm_tz_act_block, llm_tz_act_location,
                                                       n_tokens, llm_tz_act_channels) != 0) {
                    return GGML_STATUS_FAILED;
                }
                ggml_backend_tensor_set(src1, act_permuted.data(), 0, act_permuted.size() * sizeof(float));
            }
        }
        if (llm_tz_status == 0 && llm_tz_client_matches(src0->name, K, N)) {
            if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
                fprintf(stderr, "LLM-TZ: protected tensor %s requires contiguous F32 activation/output\n", src0->name);
                return GGML_STATUS_FAILED;
            }
            std::vector<float> input_host((size_t)M * K);
            std::vector<float> output_host((size_t)M * N);
            ggml_backend_tensor_get(src1, input_host.data(), 0, input_host.size() * sizeof(float));
            if (llm_tz_client_matmul(input_host.data(), output_host.data(), (uint32_t)M, (uint32_t)K, (uint32_t)N) != 0) {
                return GGML_STATUS_FAILED;
            }
            ggml_backend_tensor_set(dst, output_host.data(), 0, output_host.size() * sizeof(float));
            continue;
        }
        const auto* pipeline = config.resolve_op_support(src0);
        if (llm_tz_tnb_linear) {
            const bool valid_common = pipeline && M > 0 &&
                M <= (int) LLM_TZ_TNB_MAX_FULL_MODEL_ROWS &&
                src1->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(src1) && pipeline->npu_type_a == rknpu2_configuration::NPU_TYPE_INT8 &&
                pipeline->npu_type_b == rknpu2_configuration::NPU_TYPE_INT8 &&
                !pipeline->use_hadamard;
            if (!valid_common ||
                (llm_tz_ffn.block_index >= 0 &&
                 llm_tz_ffn.block_index != (llm_tz_ffn_gate_block >= 0 ? llm_tz_ffn_gate_block :
                                             llm_tz_ffn_up_block >= 0 ? llm_tz_ffn_up_block :
                                             llm_tz_ffn_down_block))) {
                fprintf(stderr, "LLM-TZ: TNB linear path does not support %s M=%d K=%d N=%d\n",
                        src0->name, M, K, N);
                llm_tz_tnb_reset(backend_ctx);
                return GGML_STATUS_FAILED;
            }
            llm_tz_ffn.block_index = llm_tz_ffn.block_index >= 0 ? llm_tz_ffn.block_index :
                (llm_tz_ffn_gate_block >= 0 ? llm_tz_ffn_gate_block :
                 llm_tz_ffn_up_block >= 0 ? llm_tz_ffn_up_block : llm_tz_ffn_down_block);

            const void * weight = nullptr;
            size_t weight_size = 0;
            std::vector<struct llm_tz_tnb_scale_segment> scales;
            auto * src0_buf_ctx = (ggml_backend_rknpu_buffer_context *) src0->buffer->context;
            if (!llm_tz_tnb_get_linear_weight(src0, config, pipeline, src0_buf_ctx,
                                              &weight, &weight_size, scales)) {
                fprintf(stderr, "LLM-TZ: TNB linear weight layout/scale mismatch for %s\n", src0->name);
                llm_tz_tnb_reset(backend_ctx);
                return GGML_STATUS_FAILED;
            }

            if (llm_tz_ffn_gate_block >= 0 || llm_tz_ffn_up_block >= 0) {
                if (llm_tz_ffn.x.empty()) {
                    llm_tz_ffn.x.resize((size_t) M * K);
                    ggml_backend_tensor_get(src1, llm_tz_ffn.x.data(), 0,
                                            llm_tz_ffn.x.size() * sizeof(float));
                    llm_tz_ffn.m = (uint32_t) M;
                    llm_tz_ffn.input_k = (uint32_t) K;
                    llm_tz_ffn.hidden_n = (uint32_t) N;
                }
                if (llm_tz_ffn.m != (uint32_t) M ||
                    llm_tz_ffn.input_k != (uint32_t) K ||
                    llm_tz_ffn.hidden_n != (uint32_t) N) {
                    llm_tz_tnb_reset(backend_ctx);
                    return GGML_STATUS_FAILED;
                }
                if (llm_tz_ffn_gate_block >= 0) {
                    if (llm_tz_ffn.have_gate) {
                        llm_tz_tnb_reset(backend_ctx);
                        return GGML_STATUS_FAILED;
                    }
                    llm_tz_ffn.tnb_gate_weight = weight;
                    llm_tz_ffn.tnb_gate_weight_size = weight_size;
                    llm_tz_ffn.gate_scales = scales;
                    llm_tz_ffn.have_gate = true;
                } else {
                    if (llm_tz_ffn.have_up) {
                        llm_tz_tnb_reset(backend_ctx);
                        return GGML_STATUS_FAILED;
                    }
                    llm_tz_ffn.tnb_up_weight = weight;
                    llm_tz_ffn.tnb_up_weight_size = weight_size;
                    llm_tz_ffn.up_scales = scales;
                    llm_tz_ffn.have_up = true;
                }
                continue;
            }

            if (!llm_tz_ffn.have_gate || !llm_tz_ffn.have_up ||
                !llm_tz_ffn.tnb_gate_weight || !llm_tz_ffn.tnb_up_weight ||
                llm_tz_ffn.input_k != (uint32_t) N || llm_tz_ffn.hidden_n != (uint32_t) K ||
                llm_tz_ffn.m != (uint32_t) M ||
                llm_tz_ffn.x.size() != (size_t) M * llm_tz_ffn.input_k ||
                dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst)) {
                fprintf(stderr, "LLM-TZ: incomplete TNB linear state before %s\n", src0->name);
                llm_tz_tnb_reset(backend_ctx);
                return GGML_STATUS_FAILED;
            }
            float * output = (float *) get_tensor_real_ptr(dst);
            // Align full host batches to Layer's hardware row chunks.
            const uint32_t batch_rows = llm_tz_client_tnb_batch_rows(
                (uint32_t)llm_tz_ffn_down_block, llm_tz_ffn.m);
            if (!batch_rows) {
                llm_tz_tnb_reset(backend_ctx);
                return GGML_STATUS_FAILED;
            }
            for (uint32_t row = 0; row < llm_tz_ffn.m;
                 row += batch_rows) {
                const uint32_t rows = std::min<uint32_t>(
                    batch_rows, llm_tz_ffn.m - row);
                if (llm_tz_tnb_run_chunk(
                        (uint32_t) llm_tz_ffn_down_block, rows,
                        llm_tz_ffn.x.data() + (size_t) row * llm_tz_ffn.input_k,
                        llm_tz_ffn.tnb_gate_weight,
                        llm_tz_ffn.tnb_gate_weight_size,
                        llm_tz_ffn.gate_scales,
                        llm_tz_ffn.tnb_up_weight,
                        llm_tz_ffn.tnb_up_weight_size,
                        llm_tz_ffn.up_scales,
                        weight, weight_size, scales,
                        output + (size_t) row * llm_tz_ffn.input_k, llm_tz_ffn.input_k) != 0) {
                    tnb_ree_dump();
                    llm_tz_tnb_reset(backend_ctx);
                    return GGML_STATUS_FAILED;
                }
            }
            if (!backend_ctx->llm_tz_tnb_path_logged) {
                fprintf(stderr,
                        "LLM-TZ: TNB FFN path active block=%d rows=%u chunks=%u\n",
                        llm_tz_ffn_down_block, llm_tz_ffn.m,
                        (llm_tz_ffn.m + batch_rows - 1) / batch_rows);
                backend_ctx->llm_tz_tnb_path_logged = true;
            }
            llm_tz_tnb_reset(backend_ctx);
            continue;
        }

        if (llm_tz_ffn_down_block >= 0) {
            if (llm_tz_ffn.block_index != llm_tz_ffn_down_block ||
                !llm_tz_ffn.have_gate || !llm_tz_ffn.have_up ||
                llm_tz_ffn.m != (uint32_t)M || llm_tz_ffn.hidden_n != (uint32_t)K ||
                src1->type != GGML_TYPE_F32 || !ggml_is_contiguous(src1)) {
                fprintf(stderr, "LLM-TZ: bad FFN block %d down input state or tensor layout\n", llm_tz_ffn_down_block);
                return GGML_STATUS_FAILED;
            }
            llm_tz_ffn.hidden.resize((size_t)M * K);
            llm_tz_backend_profile_register();
            if (llm_tz_backend_profile_enabled()) {
                uint64_t start_ns = llm_tz_backend_profile_now_ns();
                if (llm_tz_client_restore_swiglu(llm_tz_ffn.x.data(),
                                                 llm_tz_ffn.gate_public.data(),
                                                 llm_tz_ffn.up_public.data(),
                                                 llm_tz_ffn.hidden.data(),
                                                 (uint32_t)llm_tz_ffn_down_block,
                                                 (uint32_t)M, llm_tz_ffn.input_k, (uint32_t)K) != 0) {
                    return GGML_STATUS_FAILED;
                }
                llm_tz_backend_profile_restore_swiglu_calls++;
                llm_tz_backend_profile_note_swiglu((uint32_t)llm_tz_ffn_down_block, (uint32_t)M);
                llm_tz_backend_profile_restore_swiglu_ns += llm_tz_backend_profile_now_ns() - start_ns;
                start_ns = llm_tz_backend_profile_now_ns();
                ggml_backend_tensor_set(src1, llm_tz_ffn.hidden.data(), 0, llm_tz_ffn.hidden.size() * sizeof(float));
                llm_tz_backend_profile_set_hidden_calls++;
                llm_tz_backend_profile_set_hidden_ns += llm_tz_backend_profile_now_ns() - start_ns;
            } else {
            if (llm_tz_client_restore_swiglu(llm_tz_ffn.x.data(),
                                             llm_tz_ffn.gate_public.data(),
                                             llm_tz_ffn.up_public.data(),
                                             llm_tz_ffn.hidden.data(),
                                             (uint32_t)llm_tz_ffn_down_block,
                                             (uint32_t)M, llm_tz_ffn.input_k, (uint32_t)K) != 0) {
                return GGML_STATUS_FAILED;
            }
            ggml_backend_tensor_set(src1, llm_tz_ffn.hidden.data(), 0, llm_tz_ffn.hidden.size() * sizeof(float));
            }
        }
#endif

        // Using next power of two for M for efficient caching
        int M_op = M;
        if (M > 1) {
            M_op = rknpu2_calibration::next_power_of_two(M);
        }

        if (!pipeline) continue;

        // Initializing Hadamard Transform Logic
        const bool is_hadamard = (pipeline->use_hadamard);
        const int K_op = is_hadamard ? rknpu2_calibration::next_power_of_two(K) : K;

        const rknn_matmul_type matmul_type = pipeline->mm_type;
        const int alignment = pipeline->n_align;

        // Computing specific hardware segments
        int k_limit = config.max_k_limit;
        if (pipeline->effective_k > 0) {
            k_limit = (k_limit > 0) ? std::min(k_limit, pipeline->effective_k) : pipeline->effective_k;
        }
        auto all_k_segments = compute_k_segments(K_op, k_limit, pipeline->k_align);
#ifdef GGML_RKNPU2_LLM_TZ
        if (tnb_weight_layout(src0)) {
            all_k_segments = tnb_k_segments(K_op);
        }
#endif
        auto all_n_segments = compute_n_segments(N, config.active_cores, alignment);

        std::vector<MatrixSegmentN> active_n_segments;
        for (const auto& seg : all_n_segments) {
            if (seg.size_n > 0) active_n_segments.push_back(seg);
        }

        if (active_n_segments.empty()) continue;

        // Initializing variables
        const size_t num_active_segments = active_n_segments.size();
        std::vector<std::shared_ptr<rknpu_matmul_context>> matmul_ctxs(num_active_segments);
        std::shared_ptr<rknn_tensor_mem> mem_A_shared;
        std::vector<std::shared_ptr<rknn_tensor_mem>> mem_C_segments(num_active_segments);

        // Acquiring the B-matrix buffer
        ggml_backend_buffer_t src0_buffer = src0->buffer;
        auto* src0_buf_ctx = (ggml_backend_rknpu_buffer_context*)src0_buffer->context;
        size_t tensor_offset_in_virtual = (uintptr_t)src0->data - (uintptr_t)src0_buf_ctx->virtual_base;

        int32_t b_domain_id = 0;
        int tensor_fd = -1;
        void* tensor_virt_addr = nullptr;
        {
            std::lock_guard<std::mutex> lock(src0_buf_ctx->mutex);
            auto it = src0_buf_ctx->tensor_allocs.find(tensor_offset_in_virtual);
            GGML_ASSERT(it != src0_buf_ctx->tensor_allocs.end() && "B-matrix RKNN buffer not found");

            tensor_fd = it->second.mem->fd;
            tensor_virt_addr = it->second.mem->virt_addr;
            b_domain_id = it->second.iommu_domain_id;
        }

        // Cleaning the C-matrix buffer
        float* dst_data = (float*)get_tensor_real_ptr(dst);
        memset(dst_data, 0, (size_t)M * N * sizeof(float));

        // Acquiring the Hadamard vector
        std::vector<float> s_vec;
        if (is_hadamard) {
            std::lock_guard<std::mutex> lock(src0_buf_ctx->mutex);
            auto it = src0_buf_ctx->hadamard_s_vectors.find(src0);
            GGML_ASSERT(it != src0_buf_ctx->hadamard_s_vectors.end() && "Hadamard 's' vector not found");
            s_vec = it->second;
        }

        // Calculating the B-matrix scale
        std::vector<float> scales_B_grid;
        if (pipeline->npu_type_b == rknpu2_configuration::NPU_TYPE_INT8 || pipeline->npu_type_b == rknpu2_configuration::NPU_TYPE_INT4) {
            std::lock_guard<std::mutex> lock(src0_buf_ctx->mutex);
            auto it = src0_buf_ctx->quantized_tensor_scales.find(src0);
            GGML_ASSERT(it != src0_buf_ctx->quantized_tensor_scales.end() && "Quantized scales grid not found");
            scales_B_grid = it->second;
        }

        // Calculating tensor packed size
        size_t type_size_packed = 0;
        if (pipeline->npu_type_b == rknpu2_configuration::NPU_TYPE_FP16) type_size_packed = 2;
        else if (pipeline->npu_type_b == rknpu2_configuration::NPU_TYPE_INT8) type_size_packed = 1;

        // Computing K dimensions segments
        size_t current_offset_in_tensor = 0;
        for (size_t k_idx = 0; k_idx < all_k_segments.size(); ++k_idx) {
            const auto& k_seg = all_k_segments[k_idx];
            const int K_seg_op = k_seg.size_k;

            // ===========================================
            // ========== 1. Preparing Contexts ==========
            // ===========================================
            for (const auto& n_seg : all_n_segments) {
                for (size_t idx = 0; idx < num_active_segments; ++idx) {
                    if (active_n_segments[idx].offset_n == n_seg.offset_n) {
                        size_t offset_in_dma = current_offset_in_tensor;

                        // Getting matmul context from cache
                        matmul_ctxs[idx] = backend_ctx->get_matmul_ctx(
                            (uintptr_t)tensor_virt_addr, offset_in_dma, M_op, K_seg_op, n_seg.size_n,
                            n_seg.core_id, matmul_type, b_domain_id
                        );
                        if (!matmul_ctxs[idx] || matmul_ctxs[idx]->ctx == 0) return GGML_STATUS_FAILED;

                        auto& matmul_ctx = matmul_ctxs[idx];

                        // Assigning B-matrix only once to reduce computation overhead
                        if (!matmul_ctx->b_bound) {
                            size_t segment_size_bytes = matmul_ctx->io_attr.B.size;

                            rknn_tensor_mem* mem = rknn_create_mem_from_fd(
                                matmul_ctx->ctx,
                                tensor_fd,
                                tensor_virt_addr,
                                segment_size_bytes,
                                offset_in_dma
                            );
                            if (!mem) return GGML_STATUS_FAILED;

                            auto deleter = [ctx = matmul_ctx->ctx](rknn_tensor_mem* m) { if (m) rknn_destroy_mem(ctx, m); };
                            matmul_ctx->mem_B = std::shared_ptr<rknn_tensor_mem>(mem, deleter);

                            RKNN_CHECK(rknn_matmul_set_io_mem(matmul_ctx->ctx, matmul_ctx->mem_B.get(), &matmul_ctx->io_attr.B), "set_io_mem B segment");

                            matmul_ctx->b_bound = true;
                        }
                        break;
                    }
                }

                if (n_seg.size_n > 0) {
                    current_offset_in_tensor += type_size_packed > 0 ? (size_t)n_seg.size_n * K_seg_op * type_size_packed : (size_t)n_seg.size_n * K_seg_op / 2;
                }
            }

            // ===========================================
            // ========== 2. Preparing A-matrix ==========
            // ===========================================
            std::vector<float> scales_A(M, 1.0f);
            {
                auto cache_key = std::make_tuple(M_op, K_seg_op, (int)pipeline->npu_type_a, b_domain_id);
                auto& matmul_ctx_0 = matmul_ctxs[0];

                // Getting A-buffer from cache
                mem_A_shared = get_tensor_buffer(backend_ctx, matmul_ctx_0->ctx, matmul_ctx_0->io_attr.A.size, cache_key, backend_ctx->a_buffer_cache);
                if (!mem_A_shared) return GGML_STATUS_FAILED;

                const float* x = (const float*)get_tensor_real_ptr(src1);
                const int row_stride = (int)(src1->nb[1] / sizeof(float));
                void* dst_base = mem_A_shared->virt_addr;

                #pragma omp parallel for
                for (int m = 0; m < M; ++m) {
                    const float* src_row = x + (size_t)m * row_stride;
                    std::vector<float> ready_row(K_seg_op);

                    // Applying Hadamard Transform
                    if (is_hadamard) {
                        std::vector<float> signed_row(K);
                        std::vector<float> full_hadamard_row(K_op);
                        for(int k=0; k<K; ++k) signed_row[k] = src_row[k] * s_vec[k];
                        rknpu2_calibration::hadamard_transform(full_hadamard_row.data(), signed_row.data(), K, K_op);

                        memcpy(ready_row.data(), full_hadamard_row.data() + k_seg.offset_k, K_seg_op * sizeof(float));
                    } else {
                        memcpy(ready_row.data(), src_row + k_seg.offset_k, K_seg_op * sizeof(float));
                    }

                    // Handling types and quantizations
                    if (pipeline->npu_type_a == rknpu2_configuration::NPU_TYPE_FP16) {
                        uint16_t* dst_ptr = (uint16_t*)dst_base;
                        uint16_t* dst_row = dst_ptr + (size_t)m * K_seg_op;
                        rknpu2_quantization::convert_fp32_to_fp16(ready_row.data(), dst_row, K_seg_op);
                    }
                    else if (pipeline->npu_type_a == rknpu2_configuration::NPU_TYPE_INT8) {
                        float amax_m = 0.0f;
                        for (int k = 0; k < K_seg_op; ++k) amax_m = std::max(amax_m, std::abs(ready_row[k]));
                        scales_A[m] = amax_m / 127.0f;

                        int8_t* dst_ptr = (int8_t*)dst_base;
                        int8_t* dst_row = dst_ptr + (size_t)m * K_seg_op;
                        rknpu2_quantization::quantize_fp32_to_int8(ready_row.data(), dst_row, K_seg_op, scales_A[m]);
                    }
                    else if (pipeline->npu_type_a == rknpu2_configuration::NPU_TYPE_INT4) {
                        float amax_m = 0.0f;
                        for (int k = 0; k < K_seg_op; ++k) amax_m = std::max(amax_m, std::abs(ready_row[k]));
                        scales_A[m] = amax_m / 7.0f;

                        uint8_t* dst_ptr = (uint8_t*)dst_base;
                        uint8_t* dst_row = dst_ptr + (size_t)m * (K_seg_op / 2);
                        rknpu2_quantization::quantize_fp32_to_int4_packed(ready_row.data(), dst_row, K_seg_op, scales_A[m]);
                    }
                }

                // Assigning A-matrix to all contexts for the parallel execution
                for (size_t idx = 0; idx < num_active_segments; idx++) {
                    RKNN_CHECK(rknn_matmul_set_io_mem(matmul_ctxs[idx]->ctx, mem_A_shared.get(), &matmul_ctxs[idx]->io_attr.A), "set_io_mem A for core");
                }

                RKNN_CHECK(rknn_mem_sync(matmul_ctxs[0]->ctx, mem_A_shared.get(), RKNN_MEMORY_SYNC_TO_DEVICE), "sync A TO_DEVICE");
            }

            // ===========================================
            // ========== 3. Preparing C-matrix ==========
            // ===========================================
            {
                for (size_t idx = 0; idx < num_active_segments; idx++) {
                    auto& matmul_ctx = matmul_ctxs[idx];
                    auto cache_key = std::make_tuple(M_op, active_n_segments[idx].size_n, active_n_segments[idx].core_id, (int)pipeline->npu_type_c, b_domain_id);

                    // Getting C-buffer from cache
                    mem_C_segments[idx] = get_tensor_buffer(backend_ctx, matmul_ctx->ctx, matmul_ctx->io_attr.C.size, cache_key, backend_ctx->c_buffer_cache);
                    if (!mem_C_segments[idx]) return GGML_STATUS_FAILED;

                    // Assigning C-matrix to current context for the parallel execution
                    RKNN_CHECK(rknn_matmul_set_io_mem(matmul_ctx->ctx, mem_C_segments[idx].get(), &matmul_ctx->io_attr.C), "set_io_mem C");
                }
            }

            // ==========================================
            // ========== 4. Running operation ==========
            // ==========================================
            {
                std::vector<int> results(num_active_segments, RKNN_SUCC);
                #pragma omp parallel for num_threads(num_active_segments)
                for (size_t idx = 0; idx < num_active_segments; idx++) {
                    results[idx] = rknn_matmul_run(matmul_ctxs[idx]->ctx);
                }
                // The implicit barrier joins every call before checking errors.
                for (size_t idx = 0; idx < num_active_segments; idx++) {
                    if (results[idx] != RKNN_SUCC) {
                        fprintf(stderr, "RKNPU: matmul failed: node=%s core=%d M=%d K=%d N=%d ret=%d\n",
                                node->name, active_n_segments[idx].core_id,
                                M_op, K_seg_op, active_n_segments[idx].size_n, results[idx]);
                        return GGML_STATUS_FAILED;
                    }
                }
#ifdef GGML_RKNPU2_LLM_TZ
                // All rknn_matmul_run calls have joined and succeeded.
                for (size_t idx = 0; idx < num_active_segments; idx++) {
                    if (active_n_segments[idx].core_id != 0) continue;
                    std::lock_guard<std::mutex> lock(tnb_ree_mutex);
                    auto &s = tnb_ree_last;
                    ++s.sequence;
                    snprintf(s.node, sizeof(s.node), "%s", node->name);
                    s.m = M_op; s.k = K_seg_op; s.n = active_n_segments[idx].size_n;
                    s.a = mem_A_shared->phys_addr; s.a_size = mem_A_shared->size;
                    s.b = matmul_ctxs[idx]->mem_B->phys_addr;
                    s.b_size = matmul_ctxs[idx]->mem_B->size;
                    s.c = mem_C_segments[idx]->phys_addr;
                    s.c_size = mem_C_segments[idx]->size;
                }
#endif
            }

            // ===========================================
            // ========== 5. Collecting results ==========
            // ===========================================
            {
                for (size_t idx = 0; idx < num_active_segments; idx++) {
                    RKNN_CHECK(rknn_mem_sync(matmul_ctxs[idx]->ctx, mem_C_segments[idx].get(), RKNN_MEMORY_SYNC_FROM_DEVICE), "sync C FROM_DEVICE");
                }

                const float hadamard_divisor = pipeline->use_hadamard ? (float)K_op : 1.0f;

                #pragma omp parallel for
                for (int m = 0; m < M; m++) {
                    // Handling types and quantizations
                    switch (pipeline->npu_type_c) {
                        case rknpu2_configuration::NPU_TYPE_FP32: {
                            for (size_t idx = 0; idx < num_active_segments; idx++) {
                                float scale_B = scales_B_grid.empty() ? 1.0f : scales_B_grid[k_idx * num_active_segments + idx];
                                float dequant_scale = (scales_A[m] * scale_B) / hadamard_divisor;

                                int N_offset = active_n_segments[idx].offset_n;
                                int N_segment = active_n_segments[idx].size_n;
                                float* src_segment_base = (float*)mem_C_segments[idx]->virt_addr;
                                float* dst_ptr = dst_data + (size_t)m * N + N_offset;
                                float* src_ptr = src_segment_base + (size_t)m * N_segment;

                                for(int n=0; n<N_segment; ++n) {
                                    dst_ptr[n] += src_ptr[n] * dequant_scale;
                                }
                            }
                            break;
                        }

                        case rknpu2_configuration::NPU_TYPE_INT32: {
                            for (size_t idx = 0; idx < num_active_segments; idx++) {
                                float scale_B = scales_B_grid.empty() ? 1.0f : scales_B_grid[k_idx * num_active_segments + idx];
                                float dequant_scale = (scales_A[m] * scale_B) / hadamard_divisor;

                                int N_offset = active_n_segments[idx].offset_n;
                                int N_segment = active_n_segments[idx].size_n;
                                float* dst_ptr = dst_data + (size_t)m * N + N_offset;
                                int32_t* src_ptr = (int32_t*)mem_C_segments[idx]->virt_addr + (size_t)m * N_segment;

                                for(int n=0; n<N_segment; ++n) {
                                    dst_ptr[n] += (float)src_ptr[n] * dequant_scale;
                                }
                            }
                            break;
                        }

                        case rknpu2_configuration::NPU_TYPE_INT16: {
                            for (size_t idx = 0; idx < num_active_segments; idx++) {
                                float scale_B = scales_B_grid.empty() ? 1.0f : scales_B_grid[k_idx * num_active_segments + idx];
                                float dequant_scale = (scales_A[m] * scale_B) / hadamard_divisor;

                                int N_offset = active_n_segments[idx].offset_n;
                                int N_segment = active_n_segments[idx].size_n;
                                float* dst_ptr = dst_data + (size_t)m * N + N_offset;
                                int16_t* src_ptr = (int16_t*)mem_C_segments[idx]->virt_addr + (size_t)m * N_segment;

                                for(int n=0; n<N_segment; ++n) {
                                    dst_ptr[n] += (float)src_ptr[n] * dequant_scale;
                                }
                            }
                            break;
                        }

                        default:
                            // This should not be reached if config is correct
                            break;
                    }
                }
            }
        }

#ifdef GGML_RKNPU2_LLM_TZ
        if (llm_tz_ffn_gate_block >= 0) {
            if (src1->type != GGML_TYPE_F32 || !ggml_is_contiguous(src1)) {
                fprintf(stderr, "LLM-TZ: FFN block %d ffn_gate requires contiguous F32 input\n", llm_tz_ffn_gate_block);
                return GGML_STATUS_FAILED;
            }
            if (llm_tz_ffn.block_index >= 0 && llm_tz_ffn.block_index != llm_tz_ffn_gate_block) {
                fprintf(stderr, "LLM-TZ: active FFN block %d cannot accept gate block %d\n",
                        llm_tz_ffn.block_index, llm_tz_ffn_gate_block);
                return GGML_STATUS_FAILED;
            }
            if (llm_tz_ffn.have_up &&
                (llm_tz_ffn.m != (uint32_t)M ||
                 llm_tz_ffn.input_k != (uint32_t)K ||
                 llm_tz_ffn.hidden_n != (uint32_t)N)) {
                fprintf(stderr, "LLM-TZ: FFN block %d ffn_gate shape did not match earlier ffn_up\n",
                        llm_tz_ffn_gate_block);
                return GGML_STATUS_FAILED;
            }
            llm_tz_ffn.block_index = llm_tz_ffn_gate_block;
            llm_tz_ffn.x.resize((size_t)M * K);
            llm_tz_ffn.gate_public.resize((size_t)M * N);
            llm_tz_backend_profile_register();
            if (llm_tz_backend_profile_enabled()) {
                uint64_t start_ns = llm_tz_backend_profile_now_ns();
                ggml_backend_tensor_get(src1, llm_tz_ffn.x.data(), 0, llm_tz_ffn.x.size() * sizeof(float));
                llm_tz_backend_profile_get_x_calls++;
                llm_tz_backend_profile_get_x_ns += llm_tz_backend_profile_now_ns() - start_ns;
                start_ns = llm_tz_backend_profile_now_ns();
                ggml_backend_tensor_get(dst, llm_tz_ffn.gate_public.data(), 0, llm_tz_ffn.gate_public.size() * sizeof(float));
                llm_tz_backend_profile_get_gate_calls++;
                llm_tz_backend_profile_get_gate_ns += llm_tz_backend_profile_now_ns() - start_ns;
            } else {
                ggml_backend_tensor_get(src1, llm_tz_ffn.x.data(), 0, llm_tz_ffn.x.size() * sizeof(float));
                ggml_backend_tensor_get(dst, llm_tz_ffn.gate_public.data(), 0, llm_tz_ffn.gate_public.size() * sizeof(float));
            }
            llm_tz_ffn.m = (uint32_t)M;
            llm_tz_ffn.input_k = (uint32_t)K;
            llm_tz_ffn.hidden_n = (uint32_t)N;
            llm_tz_ffn.have_gate = true;
        } else if (llm_tz_ffn_up_block >= 0) {
            if (llm_tz_ffn.block_index >= 0 && llm_tz_ffn.block_index != llm_tz_ffn_up_block) {
                fprintf(stderr, "LLM-TZ: active FFN block %d cannot accept up block %d\n",
                        llm_tz_ffn.block_index, llm_tz_ffn_up_block);
                return GGML_STATUS_FAILED;
            }
            llm_tz_ffn.block_index = llm_tz_ffn_up_block;
            if (llm_tz_ffn.have_gate &&
                (llm_tz_ffn.m != (uint32_t)M ||
                 llm_tz_ffn.input_k != (uint32_t)K ||
                 llm_tz_ffn.hidden_n != (uint32_t)N)) {
                fprintf(stderr, "LLM-TZ: FFN block %d ffn_up shape did not match cached ffn_gate\n",
                        llm_tz_ffn_up_block);
                return GGML_STATUS_FAILED;
            }
            llm_tz_ffn.up_public.resize((size_t)M * N);
            llm_tz_backend_profile_register();
            if (llm_tz_backend_profile_enabled()) {
                uint64_t start_ns = llm_tz_backend_profile_now_ns();
                ggml_backend_tensor_get(dst, llm_tz_ffn.up_public.data(), 0, llm_tz_ffn.up_public.size() * sizeof(float));
                llm_tz_backend_profile_get_up_calls++;
                llm_tz_backend_profile_get_up_ns += llm_tz_backend_profile_now_ns() - start_ns;
            } else {
                ggml_backend_tensor_get(dst, llm_tz_ffn.up_public.data(), 0, llm_tz_ffn.up_public.size() * sizeof(float));
            }
            llm_tz_ffn.m = (uint32_t)M;
            llm_tz_ffn.input_k = (uint32_t)K;
            llm_tz_ffn.hidden_n = (uint32_t)N;
            llm_tz_ffn.have_up = true;
        } else if (llm_tz_ffn_down_block >= 0) {
            if (llm_tz_ffn.block_index != llm_tz_ffn_down_block) {
                fprintf(stderr, "LLM-TZ: active FFN block %d cannot accept down block %d\n",
                        llm_tz_ffn.block_index, llm_tz_ffn_down_block);
                return GGML_STATUS_FAILED;
            }
            if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
                fprintf(stderr, "LLM-TZ: FFN block %d ffn_down restore requires contiguous F32 tensors\n",
                        llm_tz_ffn_down_block);
                return GGML_STATUS_FAILED;
            }
            std::vector<float> down_public_host((size_t)M * N);
            std::vector<float> out_host((size_t)M * N);
            llm_tz_backend_profile_register();
            if (llm_tz_backend_profile_enabled()) {
                uint64_t start_ns = llm_tz_backend_profile_now_ns();
                ggml_backend_tensor_get(dst, down_public_host.data(), 0, down_public_host.size() * sizeof(float));
                llm_tz_backend_profile_get_down_calls++;
                llm_tz_backend_profile_get_down_ns += llm_tz_backend_profile_now_ns() - start_ns;
                start_ns = llm_tz_backend_profile_now_ns();
                if (llm_tz_client_restore_down(llm_tz_ffn.hidden.data(), down_public_host.data(), out_host.data(),
                                               (uint32_t)llm_tz_ffn_down_block, (uint32_t)M, (uint32_t)K, (uint32_t)N) != 0) {
                    return GGML_STATUS_FAILED;
                }
                llm_tz_backend_profile_restore_down_calls++;
                llm_tz_backend_profile_note_down((uint32_t)llm_tz_ffn_down_block, (uint32_t)M);
                llm_tz_backend_profile_restore_down_ns += llm_tz_backend_profile_now_ns() - start_ns;
                start_ns = llm_tz_backend_profile_now_ns();
                ggml_backend_tensor_set(dst, out_host.data(), 0, out_host.size() * sizeof(float));
                llm_tz_backend_profile_set_out_calls++;
                llm_tz_backend_profile_set_out_ns += llm_tz_backend_profile_now_ns() - start_ns;
            } else {
                ggml_backend_tensor_get(dst, down_public_host.data(), 0, down_public_host.size() * sizeof(float));
                if (llm_tz_client_restore_down(llm_tz_ffn.hidden.data(), down_public_host.data(), out_host.data(),
                                               (uint32_t)llm_tz_ffn_down_block, (uint32_t)M, (uint32_t)K, (uint32_t)N) != 0) {
                    return GGML_STATUS_FAILED;
                }
                ggml_backend_tensor_set(dst, out_host.data(), 0, out_host.size() * sizeof(float));
            }
            llm_tz_ffn.x.clear();
            llm_tz_ffn.gate_public.clear();
            llm_tz_ffn.up_public.clear();
            llm_tz_ffn.hidden.clear();
            llm_tz_ffn.block_index = -1;
            llm_tz_ffn.m = 0;
            llm_tz_ffn.input_k = 0;
            llm_tz_ffn.hidden_n = 0;
            llm_tz_ffn.have_gate = false;
            llm_tz_ffn.have_up = false;
        }
#endif
    }

    return GGML_STATUS_SUCCESS;
}


//
// Buffer
//

// Function for calculating a real tensor size for the NPU
static size_t get_tensor_packed_size(const struct ggml_tensor * tensor) {
    const auto& config = rknpu2_configuration::Rknpu2ConfigManager::get_instance().get_current_config();
    const auto* pipeline = config.resolve_op_support(tensor);

    if (pipeline) {
        const int K = (int)tensor->ne[0];
        const int N = (int)tensor->ne[1];

        const int K_op = pipeline->use_hadamard ? rknpu2_calibration::next_power_of_two(K) : K;

        int k_limit = config.max_k_limit;
        if (pipeline->effective_k > 0) {
            k_limit = (k_limit > 0) ? std::min(k_limit, pipeline->effective_k) : pipeline->effective_k;
        }

        auto k_segments = compute_k_segments(K_op, k_limit, pipeline->k_align);
        auto n_segments = compute_n_segments(N, config.active_cores, pipeline->n_align);

        size_t total_size = 0;
        for (const auto& k_seg : k_segments) {
            for (const auto& seg : n_segments) {
                if (seg.size_n > 0) {
                    if (pipeline->npu_type_b == rknpu2_configuration::NPU_TYPE_INT4) {
                        total_size += (size_t)seg.size_n * k_seg.size_k / 2;
                    } else if (pipeline->npu_type_b == rknpu2_configuration::NPU_TYPE_INT8) {
                        total_size += (size_t)seg.size_n * k_seg.size_k;
                    } else if (pipeline->npu_type_b == rknpu2_configuration::NPU_TYPE_FP16) {
                        total_size += (size_t)seg.size_n * k_seg.size_k * 2;
                    }
                }
            }
        }
        return total_size;
    }
    return ggml_nbytes(tensor);
}

static void ggml_backend_rknpu_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_rknpu_buffer_context * ctx = (ggml_backend_rknpu_buffer_context *)buffer->context;

    // Freeing an every individual RKNN buffer using the allocator context
    for (auto& pair : ctx->tensor_allocs) {
        if (pair.second.mem) {
            rknn_matmul_ctx alloc_ctx = g_domain_manager.get_allocator_context(pair.second.iommu_domain_id);
            rknn_destroy_mem(alloc_ctx, pair.second.mem);
            g_domain_manager.release_domain_memory(pair.second.iommu_domain_id, pair.second.size);
        }
    }

    // Freeing the virtual memory block
    munmap(ctx->virtual_base, ctx->total_size);

    delete ctx;
}

static void * ggml_backend_rknpu_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_rknpu_buffer_context * ctx = (ggml_backend_rknpu_buffer_context *)buffer->context;
    return ctx->virtual_base;
}

static enum ggml_status ggml_backend_rknpu_buffer_init_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor) {
    auto * ctx = (ggml_backend_rknpu_buffer_context *)buffer->context;

    const auto& config = rknpu2_configuration::Rknpu2ConfigManager::get_instance().get_current_config();
    const auto* pipeline = config.resolve_op_support(tensor);

    // Initialize tensor only if it is supported by the pipeline
    if (pipeline) {
        size_t offset = (uintptr_t)tensor->data - (uintptr_t)ctx->virtual_base;
        size_t size = get_tensor_packed_size(tensor);
        ctx->get_tensor_allocation(offset, size);
    }

    return GGML_STATUS_SUCCESS;
}

// Function for dequantizing a single row from GGUF format to FP32
static void dequantize_row(
    const struct ggml_tensor * tensor,
    const void * raw_data,
    int n, int K,
    float * row_out)
{
    if (tensor->type == GGML_TYPE_F32) {
        const float* src = (const float*)raw_data;
        memcpy(row_out, src + (size_t)n * K, K * sizeof(float));
    } else if (tensor->type == GGML_TYPE_F16) {
        const ggml_fp16_t* src = (const ggml_fp16_t*)raw_data;
        const ggml_fp16_t* src_row = src + (size_t)n * K;
        for (int k = 0; k < K; ++k) row_out[k] = ggml_fp16_to_fp32(src_row[k]);
    } else if (tensor->type == GGML_TYPE_Q8_0) {
        const block_q8_0* src = (const block_q8_0*)raw_data;
        dequantize_row_q8_0(src + (size_t)n * (K / QK8_0), row_out, K);
    } else if (tensor->type == GGML_TYPE_Q6_K) {
        const block_q6_K* src = (const block_q6_K*)raw_data;
        dequantize_row_q6_K(src + (size_t)n * (K / QK_K), row_out, K);
    } else if (tensor->type == GGML_TYPE_Q4_0) {
        const block_q4_0* src = (const block_q4_0*)raw_data;
        dequantize_row_q4_0(src + (size_t)n * (K / QK4_0), row_out, K);
    } else {
        GGML_ASSERT(false && "Unsupported weight type for NPU pipeline");
    }
}

// Function for extracting a specific tensor segment and converting it to FP32
static void dequantize_tensor_segment(
    std::vector<float>& out_segment,
    const struct ggml_tensor * tensor,
    ggml_backend_rknpu_buffer_context * ctx,
    const void * raw_data,
    int K, int N, int K_op,
    const MatrixSegmentK & k_seg,
    const MatrixSegmentN & n_seg,
    bool use_hadamard)
{
    size_t seg_elements = (size_t)n_seg.size_n * k_seg.size_k;
    out_segment.resize(seg_elements);

    std::vector<float> s_vec;
    if (use_hadamard) {
        std::lock_guard<std::mutex> lock(ctx->mutex);
        s_vec = ctx->hadamard_s_vectors[tensor];
    }

    #pragma omp parallel for
    for (int i = 0; i < n_seg.size_n; ++i) {
        int global_n = n_seg.offset_n + i;

        if (global_n < N) {
            std::vector<float> row_raw(K);
            std::vector<float> row_processed(K_op, 0.0f);

            dequantize_row(tensor, raw_data, global_n, K, row_raw.data());

            if (use_hadamard) {
                std::vector<float> signed_row(K);
                for (int k = 0; k < K; ++k) signed_row[k] = row_raw[k] * s_vec[k];
                rknpu2_calibration::hadamard_transform(row_processed.data(), signed_row.data(), K, K_op);
            } else {
                memcpy(row_processed.data(), row_raw.data(), K * sizeof(float));
            }

            memcpy(&out_segment[i * k_seg.size_k], &row_processed[k_seg.offset_k], k_seg.size_k * sizeof(float));
        } else {
            memset(&out_segment[i * k_seg.size_k], 0, k_seg.size_k * sizeof(float));
        }
    }
}

// Function for quantizing the FP32 segment to the target NPU format
static void quantize_tensor_segment(
    const std::vector<float>& fp32_segment,
    std::vector<uint8_t>& out_quantized,
    const MatrixSegmentK & k_seg,
    const MatrixSegmentN & n_seg,
    float scale,
    rknpu2_configuration::Rknpu2NpuType npu_type)
{
    size_t seg_elements = (size_t)n_seg.size_n * k_seg.size_k;

    if (npu_type == rknpu2_configuration::NPU_TYPE_FP16) {
        out_quantized.resize(seg_elements * 2);
        rknpu2_quantization::convert_fp32_to_fp16(
            fp32_segment.data(),
            (uint16_t*)out_quantized.data(),
            seg_elements);
    }
    else if (npu_type == rknpu2_configuration::NPU_TYPE_INT8) {
        out_quantized.resize(seg_elements);
        rknpu2_quantization::quantize_fp32_to_int8(
            fp32_segment.data(),
            (int8_t*)out_quantized.data(),
            seg_elements,
            scale);
    }
    else if (npu_type == rknpu2_configuration::NPU_TYPE_INT4) {
        out_quantized.resize(seg_elements / 2);
        rknpu2_quantization::quantize_fp32_to_int4_packed(
            fp32_segment.data(),
            out_quantized.data(),
            seg_elements,
            scale);
    }
}

// Function for packing
static void pack_native(
    uint8_t* dst, const uint8_t* src,
    int K_total, int k_offset, int k_segment, int k_align,
    int N_total, int n_offset, int n_segment, int n_align,
    int element_bits)
{
    UNUSED(N_total);

    GGML_ASSERT(k_segment % k_align == 0 && "k_segment must be aligned to k_align");
    GGML_ASSERT(n_segment % n_align == 0 && "n_segment must be aligned to n_align");

    const size_t k_sub_bytes     = (size_t)k_align * element_bits / 8;
    const size_t src_row_bytes  = (size_t)K_total * element_bits / 8;
    const size_t n_blocks       = n_segment / n_align;
    const size_t k_blocks       = k_segment / k_align;
    const size_t kblock_stride  = (size_t)n_align * k_sub_bytes;
    const size_t nblock_stride  = k_blocks * kblock_stride;

    for (size_t ni = 0; ni < n_blocks; ++ni) {
        for (size_t ki = 0; ki < k_blocks; ++ki) {
            uint8_t* dst_tile = dst + ni * nblock_stride + ki * kblock_stride;

            for (int nn = 0; nn < n_align; ++nn) {
                const size_t n_global = (size_t)n_offset + ni * n_align + nn;
                const size_t k_start  = (size_t)k_offset + ki * k_align;

                const uint8_t* src_ptr = src + n_global * src_row_bytes
                                             + k_start * element_bits / 8;
                uint8_t* dst_ptr = dst_tile + nn * k_sub_bytes;

                size_t off = 0;
                for (; off + 16 <= k_sub_bytes; off += 16) {
                    vst1q_u8(dst_ptr + off, vld1q_u8(src_ptr + off));
                }
                for (; off < k_sub_bytes; ++off) {
                    dst_ptr[off] = src_ptr[off];
                }
            }
        }
    }
}

// Function for packing the quantized segment into the native NPU layout and writing to DMA
static size_t pack_tensor_segment(
    const std::vector<uint8_t>& quantized_segment,
    uint8_t * dst_dma_ptr,
    const MatrixSegmentK & k_seg,
    const MatrixSegmentN & n_seg,
    const rknpu2_configuration::Rknpu2HardwarePipeline * pipeline)
{
    int element_bits = 0;
    size_t segment_packed_size = 0;

    if (pipeline->npu_type_b == rknpu2_configuration::NPU_TYPE_FP16) {
        element_bits = 16;
        segment_packed_size = (size_t)n_seg.size_n * k_seg.size_k * 2;
    } else if (pipeline->npu_type_b == rknpu2_configuration::NPU_TYPE_INT8) {
        element_bits = 8;
        segment_packed_size = (size_t)n_seg.size_n * k_seg.size_k;
    } else if (pipeline->npu_type_b == rknpu2_configuration::NPU_TYPE_INT4) {
        element_bits = 4;
        segment_packed_size = (size_t)n_seg.size_n * k_seg.size_k / 2;
    }

    pack_native(dst_dma_ptr, quantized_segment.data(),
                k_seg.size_k, 0, k_seg.size_k, pipeline->k_align,
                n_seg.size_n, 0, n_seg.size_n, pipeline->n_align,
                element_bits);

    return segment_packed_size;
}

static void ggml_backend_rknpu_buffer_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    auto * ctx = (ggml_backend_rknpu_buffer_context *) buffer->context;

    const auto& config = rknpu2_configuration::Rknpu2ConfigManager::get_instance().get_current_config();
    const auto* pipeline = config.resolve_op_support(tensor);

    size_t tensor_offset_in_virtual = (uintptr_t)tensor->data - (uintptr_t)ctx->virtual_base;

    if (pipeline) {
        const int K = (int)tensor->ne[0];
        const int N = (int)tensor->ne[1];
        const int K_op = pipeline->use_hadamard ? rknpu2_calibration::next_power_of_two(K) : K;

        // Initializing Hadamard Transform Logic
        if (pipeline->use_hadamard) {
            std::vector<float> s_vec(K_op, 1.0f);
            std::mt19937 gen(reinterpret_cast<uintptr_t>(tensor));
            std::uniform_int_distribution<int> distrib(0, 1);

            for(int k = 0; k < K_op; ++k) {
                s_vec[k] = (distrib(gen) == 0) ? -1.0f : 1.0f;
            }

            std::lock_guard<std::mutex> lock(ctx->mutex);
            ctx->hadamard_s_vectors[tensor] = s_vec;
        }

        // Computing global scale
        int k_limit = config.max_k_limit;
        if (pipeline->effective_k > 0) {
            k_limit = (k_limit > 0) ? std::min(k_limit, pipeline->effective_k) : pipeline->effective_k;
        }

        // Allocating a new buffer for a tensor
        size_t required_size = get_tensor_packed_size(tensor);
        auto alloc = ctx->get_tensor_allocation(tensor_offset_in_virtual, required_size);
        uint8_t* tensor_dma_ptr = (uint8_t*)alloc.mem->virt_addr;

        // Computing specific hardware segments
        auto k_segments = compute_k_segments(K_op, k_limit, pipeline->k_align);
#ifdef GGML_RKNPU2_LLM_TZ
        if (tnb_weight_layout(tensor)) {
            GGML_ASSERT(!pipeline->use_hadamard && pipeline->npu_type_b == rknpu2_configuration::NPU_TYPE_INT8);
            k_segments = tnb_k_segments(K_op);
            for (const auto &segment : k_segments) {
                GGML_ASSERT(segment.size_k % pipeline->k_align == 0 &&
                            (k_limit <= 0 || segment.size_k <= k_limit));
            }
        }
#endif
        auto n_segments = compute_n_segments(N, config.active_cores, pipeline->n_align);

        std::vector<float> seg_fp32;
        std::vector<uint8_t> seg_npu;
        uint8_t* current_write_ptr = tensor_dma_ptr + offset;

        std::vector<float> tensor_block_scales;

        // Processing individual segments block-by-block
        for (const auto& k_seg : k_segments) {
            for (const auto& n_seg : n_segments) {
                if (n_seg.size_n == 0) continue;

                // Dequantizing the block
                dequantize_tensor_segment(seg_fp32, tensor, ctx, data, K, N, K_op, k_seg, n_seg, pipeline->use_hadamard);

                // Calculating local scale of the block
                float block_scale = 1.0f;
                if (pipeline->npu_type_b != rknpu2_configuration::NPU_TYPE_FP16) {
                    float amax = 0.0f;
                    if (pipeline->npu_type_b == rknpu2_configuration::NPU_TYPE_INT4) {
                        amax = rknpu2_calibration::calculate_entropy_amax(seg_fp32.data(), seg_fp32.size());
                    } else {
                        for (float val : seg_fp32) {
                            amax = std::max(amax, std::abs(val));
                        }
                    }
                    float quant_divisor = (pipeline->npu_type_b == rknpu2_configuration::NPU_TYPE_INT4) ? 7.0f : 127.0f;
                    block_scale = (amax == 0.0f) ? 1.0f : amax / quant_divisor;
                }
                tensor_block_scales.push_back(block_scale);

                // Quantizing
                quantize_tensor_segment(seg_fp32, seg_npu, k_seg, n_seg, block_scale, pipeline->npu_type_b);

                // Packing into chip native layout
                size_t bytes_written = pack_tensor_segment(seg_npu, current_write_ptr, k_seg, n_seg, pipeline);

                current_write_ptr += bytes_written;
            }
        }

        {
            std::lock_guard<std::mutex> lock(ctx->mutex);
            ctx->quantized_tensor_scales[tensor] = tensor_block_scales;
        }

        rknn_matmul_ctx sync_ctx = g_domain_manager.get_allocator_context(alloc.iommu_domain_id);
        RKNN_CHECK(rknn_mem_sync(sync_ctx, alloc.mem, RKNN_MEMORY_SYNC_TO_DEVICE), "sync B TO_DEVICE");
    } else {
        memcpy((uint8_t*)tensor->data + offset, data, size);
    }
}

static void ggml_backend_rknpu_buffer_get_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    auto * ctx = (ggml_backend_rknpu_buffer_context*)buffer->context;
    size_t tensor_offset_in_virtual = (uintptr_t)tensor->data - (uintptr_t)ctx->virtual_base;

    std::lock_guard<std::mutex> lock(ctx->mutex);
    auto it = ctx->tensor_allocs.find(tensor_offset_in_virtual);
    if (it != ctx->tensor_allocs.end()) {
        memcpy(data, (uint8_t*)it->second.mem->virt_addr + offset, size);
    } else {
        memcpy(data, (uint8_t*)tensor->data + offset, size);
    }
}

static void ggml_backend_rknpu_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * ctx = (ggml_backend_rknpu_buffer_context *)buffer->context;
    std::lock_guard<std::mutex> lock(ctx->mutex);

    for (auto& pair : ctx->tensor_allocs) {
        memset((uint8_t*)pair.second.mem->virt_addr, value, pair.second.size);
    }
}


//
// Buffer Type
//

static const char * ggml_backend_rknpu_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    UNUSED(buft);
    return "RKNPU";
}

static ggml_backend_buffer_t ggml_backend_rknpu_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    UNUSED(buft);

    // Reserving virtual memory block
    void* virtual_base = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (virtual_base == MAP_FAILED) {
        return NULL;
    }

    // Initializing buffer context
    ggml_backend_rknpu_buffer_context * ctx = new ggml_backend_rknpu_buffer_context();
    ctx->virtual_base = virtual_base;
    ctx->total_size = size;
    ctx->name = "rknpu_virtual_buffer";

    static const ggml_backend_buffer_i rknpu_buffer_interface = {
        /* .free_buffer   = */ ggml_backend_rknpu_buffer_free_buffer,
        /* .get_base      = */ ggml_backend_rknpu_buffer_get_base,
        /* .init_tensor   = */ ggml_backend_rknpu_buffer_init_tensor,
        /* .memset_tensor = */ NULL,
        /* .set_tensor    = */ ggml_backend_rknpu_buffer_set_tensor,
        /* .get_tensor    = */ ggml_backend_rknpu_buffer_get_tensor,
        /* .cpy_tensor    = */ NULL,
        /* .clear         = */ ggml_backend_rknpu_buffer_clear,
        /* .reset         = */ NULL,
    };

    return ggml_backend_buffer_init(buft, rknpu_buffer_interface, ctx, size);
}

static size_t ggml_backend_rknpu_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    UNUSED(buft);
    return 64;
}

static size_t ggml_backend_rknpu_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor) {
    UNUSED(buft);
    return get_tensor_packed_size(tensor);
}


//
// Device
//

static const char * ggml_backend_rknpu_device_get_name(ggml_backend_dev_t dev) {
    UNUSED(dev);
    return "RKNPU";
}

static const char * ggml_backend_rknpu_device_get_description(ggml_backend_dev_t dev) {
    UNUSED(dev);
    return "Rockchip NPU";
}

static void ggml_backend_rknpu_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    UNUSED(dev);
    *free = 0;
    *total = 0;
}

static enum ggml_backend_dev_type ggml_backend_rknpu_device_get_type(ggml_backend_dev_t dev) {
    UNUSED(dev);
    return GGML_BACKEND_DEVICE_TYPE_ACCEL;
}

static void ggml_backend_rknpu_device_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name = ggml_backend_rknpu_device_get_name(dev);
    props->description = ggml_backend_rknpu_device_get_description(dev);
    props->type = ggml_backend_rknpu_device_get_type(dev);
    ggml_backend_rknpu_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->device_id = NULL;

    props->caps.async = false;
    props->caps.host_buffer = false;
    props->caps.buffer_from_host_ptr = false;
    props->caps.events = false;
}

static bool ggml_backend_rknpu_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    UNUSED(dev);

    // Getting the current device configuration
    const auto& config = rknpu2_configuration::Rknpu2ConfigManager::get_instance().get_current_config();

    switch (op->op) {
        case GGML_OP_NONE:
            return true;

        case GGML_OP_MUL_MAT: {
            const struct ggml_tensor * src0 = op->src[0]; // Weights
            const struct ggml_tensor * src1 = op->src[1]; // Activations

            // Searching for available hardware pipeline for this tensor
            const auto* pipeline = config.resolve_op_support(src0);
            if (!pipeline) {
                return false;
            }

            // Rejecting zero-dimension ops
            if (src0->ne[0] == 0 || src0->ne[1] == 0 ||
                src1->ne[0] == 0 || src1->ne[1] == 0) {
                return false;
            }

            // Checking if activation type matches the supported operation
            if (src1->type != GGML_TYPE_F32) {
                return false;
            }

            // Checking for K alignment
            if (src0->ne[0] % pipeline->k_align != 0) {
                return false;
            }

            // Checking for N alignment
            if (src0->ne[1] % pipeline->n_align != 0) {
                return false;
            }

            // Checking for exact dimensions
            if (src1->ne[0] != src0->ne[0]) {
                 return false;
            }

            // Checking contiguous memory
            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
                return false;
            }

            return true;
        }

        case GGML_OP_GLU: {
#ifdef GGML_RKNPU2_LLM_TZ
            const char * env = std::getenv("LLM_TZ_TNB_REAL");
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            return env && std::strcmp(env, "1") == 0 &&
                ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU && src0 && src1 &&
                src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(src0) && ggml_is_contiguous(src1) &&
                src0->ne[0] > 0 &&
                src0->ne[1] > 0 &&
                src0->ne[1] <= LLM_TZ_TNB_MAX_FULL_MODEL_ROWS &&
                src0->ne[0] == src1->ne[0] && src0->ne[1] == src1->ne[1];
#else
            return false;
#endif
        }

        default:
            return false;
    }
}

static ggml_backend_t ggml_backend_rknpu_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    UNUSED(dev);
    UNUSED(params);

    // Fetch device from environment variable, default to RK3588 if not set
    const char* env_device = std::getenv("RKNPU_DEVICE");
    std::string target_device = env_device ? env_device : "RK3588";
    if (!rknpu2_configuration::Rknpu2ConfigManager::get_instance().select_device(target_device)) return NULL;

    ggml_backend_rknpu_context * ctx = new ggml_backend_rknpu_context();

    static const struct ggml_backend_i rknpu_backend_interface = {
        /* .get_name           = */ ggml_backend_rknpu_name,
        /* .free               = */ ggml_backend_rknpu_free,
        /* .set_tensor_async   = */ NULL,
        /* .get_tensor_async   = */ NULL,
        /* .cpy_tensor_async   = */ NULL,
        /* .synchronize        = */ NULL,
        /* .graph_plan_create  = */ NULL,
        /* .graph_plan_free    = */ NULL,
        /* .graph_plan_update  = */ NULL,
        /* .graph_plan_compute = */ NULL,
        /* .graph_compute      = */ ggml_backend_rknpu_graph_compute,
        /* .event_record       = */ NULL,
        /* .event_wait         = */ NULL,
        /* .graph_optimize     = */ NULL,
    };

    return new ggml_backend{
        /* .guid    = */ {0},
        /* .iface   = */ rknpu_backend_interface,
        /* .device  = */ dev,
        /* .context = */ ctx,
    };
}


//
// Registry
//

static const char * ggml_backend_rknpu_reg_get_name(ggml_backend_reg_t reg) {
    UNUSED(reg);
    return "RKNPU";
}

static size_t ggml_backend_rknpu_reg_get_device_count(ggml_backend_reg_t reg) {
    UNUSED(reg);
    return 1;
}

static ggml_backend_dev_t ggml_backend_rknpu_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    if (index != 0) {
        return NULL;
    }

    static const struct ggml_backend_buffer_type_i rknpu_buffer_type_interface = {
        /* .get_name       = */ ggml_backend_rknpu_buffer_type_get_name,
        /* .alloc_buffer   = */ ggml_backend_rknpu_buffer_type_alloc_buffer,
        /* .get_alignment  = */ ggml_backend_rknpu_buffer_type_get_alignment,
        /* .get_max_size   = */ NULL,
        /* .get_alloc_size = */ ggml_backend_rknpu_buffer_type_get_alloc_size,
        /* .is_host        = */ NULL,
    };

    static struct ggml_backend_buffer_type rknpu_buffer_type = {
        /* .iface   = */ rknpu_buffer_type_interface,
        /* .device  = */ NULL,
        /* .context = */ NULL,
    };

    static const struct ggml_backend_device_i rknpu_device_interface = {
        /* .get_name             = */ ggml_backend_rknpu_device_get_name,
        /* .get_description      = */ ggml_backend_rknpu_device_get_description,
        /* .get_memory           = */ ggml_backend_rknpu_device_get_memory,
        /* .get_type             = */ ggml_backend_rknpu_device_get_type,
        /* .get_props            = */ ggml_backend_rknpu_device_get_props,
        /* .init_backend         = */ ggml_backend_rknpu_device_init_backend,
        /* .get_buffer_type      = */ [](ggml_backend_dev_t dev) { UNUSED(dev); return &rknpu_buffer_type; },
        /* .get_host_buffer_type = */ NULL,
        /* .buffer_from_host_ptr = */ NULL,
        /* .supports_op          = */ ggml_backend_rknpu_device_supports_op,
        /* .supports_buft        = */ [](ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) { UNUSED(dev); return buft == &rknpu_buffer_type; },
        /* .offload_op           = */ NULL,
        /* .event_new            = */ NULL,
        /* .event_free           = */ NULL,
        /* .event_synchronize    = */ NULL,
    };

    static struct ggml_backend_device rknpu_device = {
        /* .iface   = */ rknpu_device_interface,
        /* .reg     = */ reg,
        /* .context = */ NULL,
    };

    if (rknpu_buffer_type.device == NULL) {
        rknpu_buffer_type.device = &rknpu_device;
    }

    return &rknpu_device;
}


//
// Public API
//

GGML_API ggml_backend_reg_t ggml_backend_rknpu2_reg(void) {
    static const struct ggml_backend_reg_i rknpu_reg_interface = {
        /* .get_name         = */ ggml_backend_rknpu_reg_get_name,
        /* .get_device_count = */ ggml_backend_rknpu_reg_get_device_count,
        /* .get_device       = */ ggml_backend_rknpu_reg_get_device,
        /* .get_proc_address = */ NULL,
    };

    static struct ggml_backend_reg rknpu_backend_reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ rknpu_reg_interface,
        /* .context     = */ NULL,
    };

    return &rknpu_backend_reg;
}

#ifdef GGML_BACKEND_DL
GGML_BACKEND_DL_IMPL(ggml_backend_rknpu2_reg)
#endif
