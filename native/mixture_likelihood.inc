// Compiled in the CUDA likelihood translation unit for the IQ-TREE 3 mixture build.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>

namespace {

constexpr int mixture_states = 20;
constexpr int mixture_threads = 128;
constexpr int mixture_max_categories = 1024;
constexpr std::size_t mixture_tile_values = (32 * 1024 * 1024) / sizeof(double);

int mixture_tile(int patterns, int width, int terms) {
    if (patterns <= 0 || (width != 1 && width != 2 && width != 4 && width != 8)
        || patterns % width || terms <= 0 || terms > mixture_max_categories * mixture_states) {
        throw std::invalid_argument("Invalid mixture packet dimensions");
    }
    const auto capacity = std::max<std::size_t>(width, mixture_tile_values / terms / width * width);
    return static_cast<int>(std::min<std::size_t>(patterns, capacity));
}

template<class T>
struct MixtureBuffer {
    DeviceBuffer<T> data;
    std::size_t capacity = 0;

    void reserve(std::size_t count) {
        if (count > capacity) {
            data.allocate(count);
            capacity = count;
        }
    }

    T *get() { return data.get(); }

    void upload(std::size_t count, const T *source, cudaStream_t stream) {
        reserve(count);
        data.upload_slice(0, count, source, stream);
    }

    void download(std::size_t count, T *target, cudaStream_t stream) {
        check(cudaMemcpyAsync(target, data.get(), count * sizeof(T), cudaMemcpyDeviceToHost, stream),
              "download mixture packet");
    }
};

struct MixtureReadback {
    PinnedSpectralArray host;
    cudaEvent_t ready = nullptr;
    double *output = nullptr;
    std::uint16_t *scale = nullptr;
    std::size_t values = 0, scales = 0;

    ~MixtureReadback() {
        if (ready && !runtime_unloading.load(std::memory_order_relaxed))
            cleanup_cuda_error(cudaEventDestroy(ready));
    }

    void reserve(std::size_t value_count, std::size_t scale_count) {
        constexpr auto per_slot = sizeof(double) / sizeof(std::uint16_t);
        const auto scale_slots = scale_count / per_slot + (scale_count % per_slot != 0);
        if (scale_slots > std::numeric_limits<std::size_t>::max() - value_count)
            throw std::length_error("Mixture pinned readback size overflow");
        host.reserve(value_count + scale_slots);
        if (!ready)
            check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming), "create mixture readback event");
    }

    void enqueue(MixtureBuffer<double> &device_values, MixtureBuffer<std::uint16_t> &device_scales,
                 std::size_t value_count, std::size_t scale_count, double *target, std::uint16_t *scale_target,
                 cudaStream_t stream) {
        device_values.download(value_count, host.get(), stream);
        // The region after the doubles is aligned for the integer scale counts.
        auto *host_scale = reinterpret_cast<std::uint16_t *>(host.get() + value_count);
        device_scales.download(scale_count, host_scale, stream);
        check(cudaEventRecord(ready, stream), "record mixture readback event");
        output = target;
        scale = scale_target;
        values = value_count;
        scales = scale_count;
    }

    void flush() {
        if (!output)
            return;
        check(cudaEventSynchronize(ready), "wait for mixture readback");
        std::memcpy(output, host.get(), values * sizeof(double));
        std::memcpy(scale, host.get() + values, scales * sizeof(std::uint16_t));
        output = nullptr;
    }
};

struct MixtureReadbackStats {
    const char *stage;
    std::atomic<std::size_t> calls{0}, multitile_calls{0}, tiles{0}, bytes{0}, denied{0};

    ~MixtureReadbackStats() {
        if (env_enabled("IQTREE_CUDA_TRACE"))
            std::fprintf(stderr, "IQTREE_CUDA_MIXTURE_%s calls=%zu multitile_calls=%zu tiles=%zu bytes=%zu denied=%zu\n",
                stage, calls.load(), multitile_calls.load(), tiles.load(), bytes.load(), denied.load());
    }
};

MixtureReadbackStats &mixture_readback_stats() {
    static MixtureReadbackStats stats{"READBACK"};
    return stats;
}

MixtureReadbackStats &mixture_derivative_readback_stats() {
    static MixtureReadbackStats stats{"DERIVATIVE_READBACK"};
    return stats;
}

struct MixtureWorkspace {
    DeviceStream stream;
    MixtureBuffer<double> left, right, output, coefficients, extra, invariant;
    MixtureBuffer<double> left_matrices, right_matrices;
    MixtureBuffer<int> left_tips, right_tips, numeric_error;
    MixtureBuffer<std::uint16_t> left_scale, right_scale, output_scale;
    std::unique_ptr<MixtureReadback[]> readback;
    PinnedSpectralArray derivative_readback;
    using Clock = std::chrono::steady_clock;
    Clock::time_point prune_readback_retry{}, derivative_readback_retry{};

    bool prepare_derivative_readback(int patterns) {
        static const bool enabled = [] {
            const char *value = std::getenv("IQTREE_CUDA_MIXTURE_PINNED_DERIVATIVES");
            return value && std::strcmp(value, "1") == 0;
        }();
        if (!enabled || Clock::now() < derivative_readback_retry)
            return false;
        static const auto limit = mixture_mib_limit("IQTREE_CUDA_MIXTURE_PINNED_DERIVATIVES_LIMIT_MIB", 1);
        const auto count = std::size_t(2) * patterns;
        if (count <= limit / sizeof(double)) {
            try {
                derivative_readback.reserve(count);
                return true;
            } catch (const std::exception &error) {
                recover_cuda_error(error);
                if (iqgpu_runtime_failed())
                    throw;
                derivative_readback_retry = Clock::now() + std::chrono::seconds(30);
            }
        }
        ++mixture_derivative_readback_stats().denied;
        return false;
    }

    int prepare_readback(int tile, int tiles, int terms, int scale_width) {
        static const bool enabled = [] {
            const char *value = std::getenv("IQTREE_CUDA_MIXTURE_PINNED_PRUNE");
            return value && std::strcmp(value, "1") == 0;
        }();
        if (!enabled || Clock::now() < prune_readback_retry)
            return 0;
        const int slots = std::min(tiles, 2);
        try {
            if (!readback)
                readback.reset(new MixtureReadback[2]);
            for (int slot = 0; slot < slots; ++slot)
                readback[slot].reserve(std::size_t(tile) * terms, std::size_t(tile) * scale_width);
            return slots;
        } catch (const std::exception &error) {
            readback.reset();
            recover_cuda_error(error);
            if (iqgpu_runtime_failed())
                throw;
            prune_readback_retry = Clock::now() + std::chrono::seconds(30);
            ++mixture_readback_stats().denied;
            return 0;
        }
    }
};

thread_local std::unique_ptr<MixtureWorkspace> mixture_workspace;

thread_local int mixture_workspace_device = -1;

MixtureWorkspace &get_mixture_workspace() {
    if (!mixture_workspace)
        mixture_workspace.reset(new MixtureWorkspace);
    return *mixture_workspace;
}

enum class MixtureStage { prune, root, derivatives, buffered };
using MixtureDimensions = std::array<int, 7>;

template<MixtureStage stage, class Evaluate>
int run_mixture(const MixtureDimensions &dimensions, Evaluate evaluate) {
    if (!cuda_runtime_ready())
        return -1;
    using Clock = std::chrono::steady_clock;
    struct Failure {
        int device = -1;
        MixtureDimensions dimensions{};
        Clock::time_point until{};
    };
    // One bounded history per worker and operation. Changes of CUDA device
    // have independent admission; expired entries let freed capacity recover.
    static thread_local std::array<Failure, 8> failures{};
    static thread_local std::size_t next_failure = 0;
    int device = -1;
    try {
        iqgpu_take_cuda_failure();
        check(cudaGetDevice(&device), "get mixture workspace device");
        if (device != mixture_workspace_device) {
            mixture_workspace.reset();
            mixture_workspace_device = device;
        }
    } catch (const std::exception &error) {
        recover_cuda_error(error);
        return -1;
    }
    auto prior = std::find_if(failures.begin(), failures.end(), [&](const Failure &entry) {
        return entry.device == device && entry.dimensions == dimensions;
    });
    if (prior != failures.end() && prior->until > Clock::now()) {
        last_error = "CUDA mixture workspace is in allocation backoff";
        return -1;
    }
    for (int attempt = 0; attempt < 2; ++attempt) {
        try {
            return evaluate();
        } catch (const std::exception &error) {
            const bool oom = last_cuda_status == cudaErrorMemoryAllocation;
            recover_cuda_error(error);
            if (mixture_workspace) {
                if (!runtime_unloading.load(std::memory_order_relaxed))
                    cleanup_cuda_error(cudaStreamSynchronize(mixture_workspace->stream.value));
                mixture_workspace.reset();
            }
            if (!oom || iqgpu_runtime_failed())
                return -1;
            if (attempt == 0 && evict_idle_mixture_theta(device))
                continue;
            if (prior == failures.end()) {
                prior = failures.begin() + next_failure;
                next_failure = (next_failure + 1) % failures.size();
            }
            *prior = {device, dimensions, Clock::now() + std::chrono::seconds(30)};
            return -1;
        }
    }
    return -1;
}

__device__ double mixture_dot20(const double *coefficients, const double *values,
                                int stride, bool fused, bool dual_right = false) {
    double accumulator[4];
    #pragma unroll
    for (int lane = 0; lane < 4; ++lane)
        accumulator[lane] = __dmul_rn(coefficients[lane], values[lane * stride]);
    #pragma unroll
    for (int term = 4; term < mixture_states; ++term) {
        const int lane = term & 3;
        accumulator[lane] = theta_multiply_add(coefficients[term], values[term * stride], accumulator[lane], fused);
    }
    const double first = __dadd_rn(accumulator[0], accumulator[1]);
    // IQ-TREE 3 dotProductDualVec uses this grouping for the right dot product.
    return dual_right ? __dadd_rn(__dadd_rn(first, accumulator[2]), accumulator[3])
                      : __dadd_rn(first, __dadd_rn(accumulator[2], accumulator[3]));
}

struct MixtureDeviceSide {
    const double *values;
    const double *matrices;
    const std::uint16_t *scale;
    const int *tip;
};

__global__ void mixture_sites_shared_theta_kernel(const double *theta, const double *coefficients, const double *invariant,
    int patterns, int width, int terms, bool fused, double *first, double *curvature) {
    const int pattern = blockIdx.x * blockDim.x + threadIdx.x;
    if (pattern >= patterns)
        return;
    const int lane = pattern % width;
    const auto *site = theta + std::size_t(pattern - lane) * terms + lane;
    const auto *first_coefficients = coefficients + terms;
    const auto *second_coefficients = first_coefficients + terms;
    const double first_even = site[0], first_odd = site[width];
    double lh_even = __dmul_rn(coefficients[0], first_even);
    double lh_odd = __dmul_rn(coefficients[1], first_odd);
    double df_even = __dmul_rn(first_coefficients[0], first_even);
    double df_odd = __dmul_rn(first_coefficients[1], first_odd);
    double ddf_even = __dmul_rn(second_coefficients[0], first_even);
    double ddf_odd = __dmul_rn(second_coefficients[1], first_odd);
    for (int i = 2; i < terms; i += 2) {
        const double even = site[std::size_t(i) * width];
        const double odd = site[std::size_t(i + 1) * width];
        lh_even = theta_multiply_add(coefficients[i], even, lh_even, fused);
        lh_odd = theta_multiply_add(coefficients[i + 1], odd, lh_odd, fused);
        df_even = theta_multiply_add(first_coefficients[i], even, df_even, fused);
        df_odd = theta_multiply_add(first_coefficients[i + 1], odd, df_odd, fused);
        ddf_even = theta_multiply_add(second_coefficients[i], even, ddf_even, fused);
        ddf_odd = theta_multiply_add(second_coefficients[i + 1], odd, ddf_odd, fused);
    }
    const double likelihood = __dadd_rn(lh_even, lh_odd);
    const double df = __dadd_rn(df_even, df_odd);
    const double ddf = __dadd_rn(ddf_even, ddf_odd);
    const double denominator = __dadd_rn(fabs(likelihood), invariant[pattern]);
    const double inverse = __ddiv_rn(1.0, denominator);
    const double gradient = __dmul_rn(df, inverse);
    const double second = theta_multiply_add(-gradient, gradient, __dmul_rn(ddf, inverse), fused);
    const bool valid = denominator > 0 && isfinite(denominator) && isfinite(gradient) && isfinite(second);
    first[pattern] = valid ? gradient : CUDART_NAN;
    curvature[pattern] = valid ? second : CUDART_NAN;
}

struct MixtureSharedThetaStats {
    std::atomic<std::size_t> packets{0};

    ~MixtureSharedThetaStats() {
        if (env_enabled("IQTREE_CUDA_TRACE"))
            std::fprintf(stderr, "IQTREE_CUDA_MIXTURE_SHARED_THETA packets=%zu\n", packets.load());
    }
};

MixtureSharedThetaStats &mixture_shared_theta_stats() {
    static MixtureSharedThetaStats stats;
    return stats;
}

__global__ void mixture_pruning_kernel(MixtureDeviceSide left, MixtureDeviceSide right,
    const double *inverse, const double *invariant, double *output, std::uint16_t *scale_out,
    int patterns, int width, int categories, int rates_per_component, int inverse_stride,
    bool fused, bool safe, double floor, int scale_exp, int *numeric_error) {
    const int pattern = blockIdx.x * blockDim.x + threadIdx.x;
    const int category = blockIdx.y;
    if (pattern >= patterns) {
        return;
    }
    const auto terms = categories * mixture_states;
    const int lane = pattern % width;
    const auto offset = std::size_t(pattern - lane) * terms + category * mixture_states * width + lane;
    const auto matrix_index = std::size_t(category) * mixture_states * mixture_states;
    const double *left_values = left.tip ? left.values + std::size_t(left.tip[pattern]) * terms + std::size_t(category) * mixture_states
                                        : left.values + offset;
    const double *right_values = right.tip ? right.values + std::size_t(right.tip[pattern]) * terms + std::size_t(category) * mixture_states
                                            : right.values + offset;
    const double *left_matrix = left.tip ? nullptr : left.matrices + matrix_index;
    const double *right_matrix = right.tip ? nullptr : right.matrices + matrix_index;
    const double *invert = inverse + std::size_t(category / rates_per_component) * inverse_stride;
    double product[mixture_states];
    #pragma unroll
    for (int state = 0; state < mixture_states; ++state) {
        const double a = left_matrix
            ? mixture_dot20(left_matrix + state * mixture_states, left_values, width, fused) : left_values[state];
        const double b = right_matrix
            ? mixture_dot20(right_matrix + state * mixture_states, right_values, width, fused, left_matrix != nullptr)
            : right_values[state];
        product[state] = __dmul_rn(a, b);
    }

    double maximum = 0.0;
    double *site = output + offset;
    #pragma unroll
    for (int state = 0; state < mixture_states; ++state) {
        const double value = mixture_dot20(invert + state * mixture_states, product, 1, fused);
        site[state * width] = value;
        maximum = fmax(maximum, fabs(value));
    }
    if (safe) {
        const auto index = std::size_t(pattern) * categories + category;
        unsigned int scale = (left.tip ? 0 : left.scale[index]) + (right.tip ? 0 : right.scale[index]);
        // The upstream cherry path has no scaling pass.
        if ((!left.tip || !right.tip) && maximum < floor && invariant[pattern] == 0.0) {
            for (int state = 0; state < mixture_states; ++state)
                site[state * width] = ldexp(site[state * width], scale_exp);
            ++scale;
        }
        if (scale > UINT16_MAX)
            atomicExch(numeric_error, 1);
        else
            scale_out[index] = static_cast<std::uint16_t>(scale);
    }
}

__global__ void mixture_scale_packet(MixtureDeviceSide left, MixtureDeviceSide right,
    const double *invariant, double *output, std::uint16_t *scales, int patterns, int width, int terms,
    double floor, int scale_exp, int *numeric_error) {
    const int pattern = blockIdx.x * blockDim.x + threadIdx.x;
    if (pattern >= patterns) {
        return;
    }
    unsigned int scale = (left.tip ? 0 : left.scale[pattern]) + (right.tip ? 0 : right.scale[pattern]);
    if ((!left.tip || !right.tip) && invariant[pattern] == 0.0) {
        const int lane = pattern % width;
        double *site = output + std::size_t(pattern - lane) * terms + lane;
        double maximum = 0.0;
        for (int term = 0; term < terms; ++term)
            maximum = fmax(maximum, fabs(site[term * width]));
        if (maximum < floor) {
            for (int term = 0; term < terms; ++term)
                site[term * width] = ldexp(site[term * width], scale_exp);
            ++scale;
        }
    }
    if (scale > UINT16_MAX)
        atomicExch(numeric_error, 1);
    else
        scales[pattern] = static_cast<std::uint16_t>(scale);
}

void check_mixture_side(const IqGpuMixtureSide &side, int state_count, int patterns) {
    if (!side.values || (side.tips ? (side.matrices || side.scale) : (!side.matrices || !side.scale)))
        throw std::invalid_argument("Invalid mixture child inputs");
    if (side.tips) {
        for (int i = 0; i < patterns; ++i) {
            if (side.tips[i] < 0 || side.tips[i] >= state_count)
                throw std::invalid_argument("Mixture tip state out of bounds");
        }
    }
}

}  // namespace

struct IqGpuMixtureThetaLease {
    struct Packet {
        std::size_t offset = 0;
        std::size_t values = 0;
    };

    std::mutex mutex;
    MixtureBuffer<double> buffer;
    std::vector<Packet> packets;
    const double *host = nullptr;
    std::size_t epoch = 0;
    std::size_t values = 0;
    int terms = 0;
    int device = -1;
    bool active = false;
};

namespace {

struct MixtureThetaTransfers {
    std::atomic<std::size_t> uploaded{0}, reused{0}, hits{0}, denied{0}, peak{0};

    ~MixtureThetaTransfers() {
        if (env_enabled("IQTREE_CUDA_TRACE"))
            std::fprintf(stderr, "IQTREE_CUDA_MIXTURE_THETA uploaded_bytes=%zu reused_bytes=%zu hits=%zu denied=%zu peak_bytes=%zu\n",
                uploaded.load(), reused.load(), hits.load(), denied.load(), peak.load());
    }
};

MixtureThetaTransfers &mixture_theta_transfers() {
    static MixtureThetaTransfers stats;
    return stats;
}

thread_local const void *theta_scope_tree = nullptr;
thread_local std::size_t theta_scope_epoch = 0;

IqGpuMixtureThetaLease &mixture_theta_cache() {
    static IqGpuMixtureThetaLease cache;
    return cache;
}

bool evict_idle_mixture_theta(int device) {
    auto &cache = mixture_theta_cache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    if (cache.active || cache.device != device || !cache.buffer.capacity)
        return false;
    cache.buffer.data.release();
    cache.buffer.capacity = 0;
    cache.host = nullptr;
    cache.epoch = 0;
    cache.values = 0;
    cache.device = -1;
    cache.packets.clear();
    return true;
}

std::size_t mixture_theta_limit() {
    return mixture_mib_limit("IQTREE_CUDA_MIXTURE_THETA_LIMIT_MIB", 16384);
}

}  // namespace

void iqgpu_mixture_theta_begin(const void *tree) {
    theta_scope_tree = tree;
    theta_scope_epoch = 0;
}

void iqgpu_mixture_theta_end(const void *tree) {
    if (theta_scope_tree == tree)
        iqgpu_mixture_theta_begin(nullptr);
}

std::size_t iqgpu_mixture_theta_epoch(const void *tree, bool recompute) {
    if (theta_scope_tree != tree)
        return 0;
    static std::atomic<std::size_t> epoch{0};
    if (recompute)
        theta_scope_epoch = ++epoch;
    return theta_scope_epoch;
}

IqGpuMixtureThetaLease *iqgpu_mixture_theta_acquire(std::size_t epoch, const double *theta,
    int patterns, int terms, int packets) {
    static const bool enabled = [] {
        const char *setting = std::getenv("IQTREE_CUDA_MIXTURE_THETA");
        return setting && std::string(setting) == "1";
    }();
    if (!enabled || !cuda_runtime_ready() || !epoch || !theta || patterns <= 0 || terms <= 0 || packets <= 0)
        return nullptr;
    auto &stats = mixture_theta_transfers();
    const auto limit = mixture_theta_limit() / sizeof(double);
    if (std::size_t(patterns) > limit / terms) {
        ++stats.denied;
        return nullptr;
    }
    const auto values = std::size_t(patterns) * terms;
    auto &cache = mixture_theta_cache();
    std::unique_lock<std::mutex> lock(cache.mutex);
    int dev = -1;
    try {
        check(cudaGetDevice(&dev), "get mixture theta device");
        if (cache.active || (cache.device >= 0 && dev != cache.device)) {
            ++stats.denied;
            return nullptr;
        }
        using Clock = std::chrono::steady_clock;
        static thread_local int oom_device = -1;
        static thread_local std::size_t oom_values = 0;
        static thread_local Clock::time_point retry_after{};
        if (values > cache.buffer.capacity) {
            if (dev == oom_device && values == oom_values && Clock::now() < retry_after) {
                ++stats.denied;
                return nullptr;
            }
            std::size_t free_bytes = 0, total_bytes = 0;
            check(cudaMemGetInfo(&free_bytes, &total_bytes), "get mixture theta capacity");
            constexpr std::size_t reserve_bytes = std::size_t(2) << 30;
            if (free_bytes < reserve_bytes || values > (free_bytes - reserve_bytes) / sizeof(double)) {
                ++stats.denied;
                return nullptr;
            }
            try {
                cache.buffer.reserve(values);
            } catch (const std::exception &error) {
                if (last_cuda_status != cudaErrorMemoryAllocation)
                    throw;
                recover_cuda_error(error);
                lock.unlock();
                evict_idle_mixture_theta(dev);
                oom_device = dev;
                oom_values = values;
                retry_after = Clock::now() + std::chrono::seconds(30);
                ++stats.denied;
                return nullptr;
            }
            cache.device = dev;
            cache.epoch = 0;
            stats.peak = values * sizeof(double);
        }
        if (cache.epoch != epoch || cache.host != theta || cache.values != values
            || cache.terms != terms || cache.packets.size() != std::size_t(packets)) {
            cache.packets.assign(packets, {});
            cache.epoch = epoch;
            cache.host = theta;
            cache.values = values;
            cache.terms = terms;
        }
        cache.active = true;
        return &cache;
    } catch (const std::exception &error) {
        recover_cuda_error(error);
        ++stats.denied;
        return nullptr;
    }
}

void iqgpu_mixture_theta_release(IqGpuMixtureThetaLease *lease) {
    if (lease) {
        std::lock_guard<std::mutex> lock(lease->mutex);
        lease->active = false;
    }
}

int iqgpu_mixture_prune(const IqGpuMixtureSide *left, const IqGpuMixtureSide *right,
    const double *inverse, const double *invariant, int patterns, int width, int categories,
    int rates_per_component, int inverse_stride, int state_count, int fused, int safe,
    double floor, int scale_exp, double *output, std::uint16_t *output_scale) {
    return run_mixture<MixtureStage::prune>({patterns, width, categories, rates_per_component, inverse_stride, state_count, safe}, [&] {
        if (!left || !right || !inverse || !invariant || !output || !output_scale || categories <= 0
            || categories > mixture_max_categories || rates_per_component <= 0 || categories % rates_per_component
            || inverse_stride < mixture_states * mixture_states || state_count <= 0 || state_count > 256) {
            throw std::invalid_argument("Invalid mixture pruning dimensions");
        }
        const int terms = categories * mixture_states;
        const auto tile = std::size_t(mixture_tile(patterns, width, terms));
        const auto total_patterns = std::size_t(patterns);
        checked_elements({total_patterns, std::size_t(terms), sizeof(double)});
        check_mixture_side(*left, state_count, patterns);
        check_mixture_side(*right, state_count, patterns);
        auto &work = get_mixture_workspace();
        const auto stream = work.stream.value;
        const auto matrix_count = checked_elements({std::size_t(categories), mixture_states, mixture_states, sizeof(double)}) / sizeof(double);
        checked_elements({std::size_t(patterns), std::size_t(terms), sizeof(double)});
        checked_elements({std::size_t(state_count), std::size_t(terms), sizeof(double)});
        const auto scale_width = safe ? categories : 1;
        const int tiles = 1 + (patterns - 1) / tile;
        const int readback_slots = work.prepare_readback(tile, tiles, terms, scale_width);
        const auto inverse_count = checked_elements({std::size_t(categories / rates_per_component),
                                                    std::size_t(inverse_stride), sizeof(double)}) / sizeof(double);
        const auto *device_inverse = resident_mixture_input(MixtureInputKind::inverse, inverse, inverse_count, stream);
        if (!device_inverse) {
            work.coefficients.upload(inverse_count, inverse, stream);
            device_inverse = work.coefficients.get();
            record_mixture_input_upload(MixtureInputKind::inverse, inverse_count * sizeof(double));
        }
        const auto *cached_left_tips = left->tips
            ? resident_mixture_input(MixtureInputKind::tips, left->tips, patterns, stream) : nullptr;
        const auto *cached_right_tips = right->tips
            ? resident_mixture_input(MixtureInputKind::tips, right->tips, patterns, stream) : nullptr;
        const auto *cached_invariant = resident_mixture_input(MixtureInputKind::invariant, invariant, patterns, stream);
        work.output.reserve(std::size_t(tile) * terms);
        work.output_scale.reserve(checked_elements({tile, std::size_t(scale_width)}));
        work.numeric_error.reserve(1);
        check(cudaMemsetAsync(work.numeric_error.get(), 0, sizeof(int), stream), "clear mixture scale check");
        if (left->tips) work.left.upload(std::size_t(state_count) * terms, left->values, stream);
        else work.left_matrices.upload(matrix_count, left->matrices, stream);
        if (right->tips) work.right.upload(std::size_t(state_count) * terms, right->values, stream);
        else work.right_matrices.upload(matrix_count, right->matrices, stream);
        for (std::size_t offset = 0; offset < total_patterns; offset += tile) {
            const auto count = static_cast<int>(std::min(tile, total_patterns - offset));
            const std::size_t start = std::size_t(offset) * terms;
            const std::size_t values = std::size_t(count) * terms;
            const std::size_t scale_start = std::size_t(offset) * scale_width;
            const std::size_t scales = std::size_t(count) * scale_width;
            if (left->tips) {
                if (!cached_left_tips) {
                    work.left_tips.upload(count, left->tips + offset, stream);
                    record_mixture_input_upload(MixtureInputKind::tips, std::size_t(count) * sizeof(int));
                }
            } else {
                work.left.upload(values, left->values + start, stream);
                work.left_scale.upload(scales, left->scale + scale_start, stream);
            }
            if (right->tips) {
                if (!cached_right_tips) {
                    work.right_tips.upload(count, right->tips + offset, stream);
                    record_mixture_input_upload(MixtureInputKind::tips, std::size_t(count) * sizeof(int));
                }
            } else {
                work.right.upload(values, right->values + start, stream);
                work.right_scale.upload(scales, right->scale + scale_start, stream);
            }
            if (!cached_invariant) {
                work.invariant.upload(count, invariant + offset, stream);
                record_mixture_input_upload(MixtureInputKind::invariant, std::size_t(count) * sizeof(double));
            }
            const auto *tile_invariant = cached_invariant ? cached_invariant + offset : work.invariant.get();
            MixtureDeviceSide a{work.left.get(), work.left_matrices.get(), work.left_scale.get(),
                                cached_left_tips ? cached_left_tips + offset : (left->tips ? work.left_tips.get() : nullptr)};
            MixtureDeviceSide b{work.right.get(), work.right_matrices.get(), work.right_scale.get(),
                                cached_right_tips ? cached_right_tips + offset : (right->tips ? work.right_tips.get() : nullptr)};
            const int blocks = (count - 1) / mixture_threads + 1;
            mixture_pruning_kernel<<<dim3(blocks, categories), mixture_threads, 0, stream>>>(
                a, b, device_inverse, tile_invariant, work.output.get(), work.output_scale.get(),
                count, width, categories, rates_per_component, inverse_stride, fused != 0, safe != 0, floor, scale_exp, work.numeric_error.get());
            check(cudaGetLastError(), "launch mixture pruning");
            if (!safe) {
                mixture_scale_packet<<<blocks, mixture_threads, 0, stream>>>(a, b, tile_invariant,
                    work.output.get(), work.output_scale.get(), count, width, terms, floor, scale_exp, work.numeric_error.get());
                check(cudaGetLastError(), "launch mixture packet scaling");
            }
            if (readback_slots) {
                auto &slot = work.readback[(offset / tile) % readback_slots];
                slot.flush();
                slot.enqueue(work.output, work.output_scale, values, scales,
                             output + start, output_scale + scale_start, stream);
            } else {
                work.output.download(values, output + start, stream);
                work.output_scale.download(scales, output_scale + scale_start, stream);
            }
        }
        for (int slot = 0; slot < readback_slots; ++slot)
            work.readback[slot].flush();
        int numeric_error = 0;
        PendingCopies result_copy(stream);
        work.numeric_error.download(1, &numeric_error, stream);
        result_copy.finish("finish mixture pruning");
        if (numeric_error)
            throw std::overflow_error("Mixture scale count exceeds uint16_t");
        if (readback_slots) {
            auto &stats = mixture_readback_stats();
            ++stats.calls;
            stats.multitile_calls += tiles > 1;
            stats.tiles += tiles;
            stats.bytes += std::size_t(patterns) * (terms * sizeof(double) + scale_width * sizeof(std::uint16_t));
        }
        return 0;
    });
}

int iqgpu_mixture_root(const double *first, const double *second, const double *coefficients,
    const int *tips, int state_count, int patterns, int width, int categories, int model_states, int fused, double *output) {
    return run_mixture<MixtureStage::root>({patterns, width, categories, model_states, state_count, 0, 0}, [&] {
        if (!first || !coefficients || !output || model_states != mixture_states || categories <= 0 || categories > mixture_max_categories
            || (tips ? (state_count <= 0 || state_count > 256 || second) : (!second || state_count != 0))) {
            throw std::invalid_argument("Invalid mixture root operands");
        }
        const int terms = mixture_states * categories;
        const auto tile = std::size_t(mixture_tile(patterns, width, terms));
        const auto total_patterns = std::size_t(patterns);
        checked_elements({total_patterns, std::size_t(terms), sizeof(double)});
        if (tips) {
            for (int i = 0; i < patterns; ++i) {
                if (tips[i] < 0 || tips[i] >= state_count)
                    throw std::invalid_argument("Mixture root tip state out of bounds");
            }
        }
        auto &work = get_mixture_workspace();
        const auto stream = work.stream.value;
        const auto *cached_tips = tips ? resident_mixture_input(MixtureInputKind::tips, tips, patterns, stream) : nullptr;
        work.coefficients.upload(std::size_t(tips ? state_count : 1) * terms, coefficients, stream);
        work.output.reserve(std::size_t(tile) * categories);
        for (std::size_t offset = 0; offset < total_patterns; offset += tile) {
            const auto count = static_cast<int>(std::min(tile, total_patterns - offset));
            const auto values = std::size_t(count) * terms;
            const auto start = std::size_t(offset) * terms;
            const int blocks = (count - 1) / mixture_threads + 1;
            work.left.upload(values, first + start, stream);
            if (tips) {
                if (!cached_tips) {
                    work.left_tips.upload(count, tips + offset, stream);
                    record_mixture_input_upload(MixtureInputKind::tips, std::size_t(count) * sizeof(int));
                }
                theta_root_categories_kernel<true><<<blocks, mixture_threads, 0, stream>>>(work.left.get(), nullptr,
                    work.coefficients.get(), cached_tips ? cached_tips + offset : work.left_tips.get(),
                    count, width, categories, mixture_states,
                    fused != 0, work.output.get());
            } else {
                work.right.upload(values, second + start, stream);
                theta_root_categories_kernel<false><<<blocks, mixture_threads, 0, stream>>>(work.left.get(), work.right.get(),
                    work.coefficients.get(), nullptr, count, width, categories, mixture_states, fused != 0, work.output.get());
            }
            check(cudaGetLastError(), "launch mixture root likelihood");
            work.output.download(std::size_t(count) * categories, output + std::size_t(offset) * categories, stream);
        }
        check(cudaStreamSynchronize(stream), "finish mixture root likelihood");
        return 0;
    });
}

int iqgpu_mixture_sites_resident(const double *theta, const double *coefficients, const double *invariant,
    int patterns, int width, int terms, int fused, double *first, double *curvatures,
    IqGpuMixtureThetaLease *lease, int packet, int pattern_offset) {
    return run_mixture<MixtureStage::derivatives>({patterns, width, terms, 0, 0, 0, 0}, [&] {
        if (!theta || !coefficients || !invariant || !first || !curvatures || terms % mixture_states)
            throw std::invalid_argument("Invalid mixture derivative operands");
        const auto tile = std::size_t(mixture_tile(patterns, width, terms));
        const auto total_patterns = std::size_t(patterns);
        checked_elements({total_patterns, std::size_t(terms), sizeof(double)});
        auto &work = get_mixture_workspace();
        const auto stream = work.stream.value;
        const auto values = std::size_t(patterns) * terms;
        const auto start = pattern_offset < 0 ? 0 : checked_elements({std::size_t(pattern_offset), std::size_t(terms)});
        IqGpuMixtureThetaLease::Packet *resident = nullptr;
        if (lease && packet >= 0 && std::size_t(packet) < lease->packets.size() && pattern_offset >= 0
            && lease->terms == terms && start <= lease->values && values <= lease->values - start
            && theta == lease->host + start)
            resident = &lease->packets[packet];
        const bool hit = resident && resident->offset == start && resident->values == values;
        if (resident && !hit)
            resident->values = 0;
        const auto *cached_invariant = resident_mixture_input(MixtureInputKind::invariant, invariant, patterns, stream);
        const bool packed_readback = work.prepare_derivative_readback(patterns);
        static const bool shared_theta = [] {
            const char *value = std::getenv("IQTREE_CUDA_MIXTURE_SHARED_THETA");
            return value && std::strcmp(value, "1") == 0;
        }();
        work.coefficients.upload(std::size_t(3) * terms, coefficients, stream);
        work.output.reserve(packed_readback ? 2 * std::size_t(tile) : tile);
        if (!packed_readback)
            work.extra.reserve(tile);
        for (std::size_t offset = 0; offset < total_patterns; offset += tile) {
            const int count = static_cast<int>(std::min(tile, total_patterns - offset));
            const int blocks = (count - 1) / mixture_threads + 1;
            const auto step = std::size_t(offset) * terms;
            const auto count_values = std::size_t(count) * terms;
            const double *gpu_theta;
            if (resident) {
                if (!hit)
                    lease->buffer.data.upload_slice(start + step, count_values, theta + step, stream);
                gpu_theta = lease->buffer.get() + start + step;
            } else {
                work.left.upload(count_values, theta + step, stream);
                gpu_theta = work.left.get();
            }
            if (!cached_invariant) {
                work.invariant.upload(count, invariant + offset, stream);
                record_mixture_input_upload(MixtureInputKind::invariant, std::size_t(count) * sizeof(double));
            }
            const auto *tile_invariant = cached_invariant ? cached_invariant + offset : work.invariant.get();
            auto *device_curvatures = packed_readback ? work.output.get() + count : work.extra.get();
            if (shared_theta) {
                mixture_sites_shared_theta_kernel<<<blocks, mixture_threads, 0, stream>>>(gpu_theta, work.coefficients.get(),
                    tile_invariant, count, width, terms, fused != 0, work.output.get(), device_curvatures);
            } else {
                theta_sites_kernel<<<blocks, mixture_threads, 0, stream>>>(gpu_theta, work.coefficients.get(),
                    tile_invariant, count, width, terms, fused != 0, work.output.get(), device_curvatures);
            }
            check(cudaGetLastError(), "launch mixture derivatives");
            if (packed_readback) {
                work.output.download(2 * std::size_t(count), work.derivative_readback.get() + 2 * std::size_t(offset), stream);
            } else {
                work.output.download(count, first + offset, stream);
                work.extra.download(count, curvatures + offset, stream);
            }
        }
        check(cudaStreamSynchronize(stream), "finish mixture derivatives");
        if (shared_theta)
            ++mixture_shared_theta_stats().packets;
        if (packed_readback) {
            for (std::size_t offset = 0; offset < total_patterns; offset += tile) {
                const int count = static_cast<int>(std::min(tile, total_patterns - offset));
                const auto *results = work.derivative_readback.get() + 2 * std::size_t(offset);
                std::memcpy(first + offset, results, count * sizeof(double));
                std::memcpy(curvatures + offset, results + count, count * sizeof(double));
            }
            const int tiles = 1 + (patterns - 1) / tile;
            auto &readback = mixture_derivative_readback_stats();
            ++readback.calls;
            readback.multitile_calls += tiles > 1;
            readback.tiles += tiles;
            readback.bytes += std::size_t(2) * patterns * sizeof(double);
        }
        for (std::size_t pattern = 0; pattern < total_patterns; ++pattern) {
            if (!std::isfinite(first[pattern]) || !std::isfinite(curvatures[pattern])) {
                if (resident)
                    resident->values = 0;
                throw std::domain_error("Mixture derivatives have a nonpositive denominator or nonfinite value");
            }
        }
        if (resident)
            *resident = {start, values};
        auto &stats = mixture_theta_transfers();
        if (hit) {
            stats.reused += values * sizeof(double);
            ++stats.hits;
        } else {
            stats.uploaded += values * sizeof(double);
        }
        return 0;
    });
}

int iqgpu_mixture_sites(const double *theta, const double *coefficients, const double *invariant,
    int patterns, int width, int terms, int fused, double *first, double *curvatures) {
    return iqgpu_mixture_sites_resident(theta, coefficients, invariant, patterns, width, terms, fused,
        first, curvatures, nullptr, 0, 0);
}

int iqgpu_mixture_likelihood(const double *theta, const double *coefficients, int patterns, int width,
                             int terms, int fused, double *output) {
    return run_mixture<MixtureStage::buffered>({patterns, width, terms, 0, 0, 0, 0}, [&] {
        if (!theta || !coefficients || !output || terms % mixture_states)
            throw std::invalid_argument("Invalid buffered mixture likelihood operands");
        const auto tile = std::size_t(mixture_tile(patterns, width, terms));
        const auto total_patterns = std::size_t(patterns);
        checked_elements({total_patterns, std::size_t(terms), sizeof(double)});
        auto &work = get_mixture_workspace();
        const auto stream = work.stream.value;
        work.coefficients.upload(terms, coefficients, stream);
        work.output.reserve(tile);
        for (std::size_t offset = 0; offset < total_patterns; offset += tile) {
            const int count = static_cast<int>(std::min(tile, total_patterns - offset));
            const int blocks = (count - 1) / mixture_threads + 1;
            work.left.upload(std::size_t(count) * terms, theta + std::size_t(offset) * terms, stream);
            theta_likelihood_kernel<<<blocks, mixture_threads, 0, stream>>>(work.left.get(), work.coefficients.get(),
                count, width, terms, fused != 0, work.output.get());
            check(cudaGetLastError(), "launch buffered mixture likelihood");
            work.output.download(count, output + offset, stream);
        }
        check(cudaStreamSynchronize(stream), "finish buffered mixture likelihood");
        return 0;
    });
}
