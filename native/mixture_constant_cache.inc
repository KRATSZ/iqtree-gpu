#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace {

enum class MixtureInputKind { tips, inverse, invariant };

bool evict_idle_mixture_theta(int device);

struct MixtureInputTally {
    std::atomic<std::size_t> uploads{0}, bytes{0}, hits{0}, reused{0};
};

struct MixtureInputTransfers {
    std::array<MixtureInputTally, 3> kinds;
    std::atomic<std::size_t> denied{0}, peak{0};

    ~MixtureInputTransfers() {
        if (env_enabled("IQTREE_CUDA_TRACE")) {
            const auto &tips = kinds[0];
            const auto &inverse = kinds[1];
            const auto &invariant = kinds[2];
            std::fprintf(stderr,
                "IQTREE_CUDA_MIXTURE_INPUTS tips_uploads=%zu tips_bytes=%zu tips_hits=%zu tips_reused_bytes=%zu"
                " inverse_uploads=%zu inverse_bytes=%zu inverse_hits=%zu inverse_reused_bytes=%zu"
                " invariant_uploads=%zu invariant_bytes=%zu invariant_hits=%zu invariant_reused_bytes=%zu"
                " denied=%zu peak_bytes=%zu\n",
                tips.uploads.load(), tips.bytes.load(), tips.hits.load(), tips.reused.load(),
                inverse.uploads.load(), inverse.bytes.load(), inverse.hits.load(), inverse.reused.load(),
                invariant.uploads.load(), invariant.bytes.load(), invariant.hits.load(), invariant.reused.load(),
                denied.load(), peak.load());
        }
    }
};

MixtureInputTransfers &mixture_input_transfers() {
    static MixtureInputTransfers transfers;
    return transfers;
}

void record_mixture_input_upload(MixtureInputKind kind, std::size_t bytes) {
    auto &tally = mixture_input_transfers().kinds[std::size_t(kind)];
    ++tally.uploads;
    tally.bytes += bytes;
}

std::size_t mixture_mib_limit(const char *key, std::size_t fallback) {
    constexpr std::size_t mib = 1024 * 1024;
    const char *setting = std::getenv(key);
    if (!setting)
        return fallback * mib;
    if (*setting < '0' || *setting > '9')
        return 0;
    char *end = nullptr;
    errno = 0;
    const auto limit = std::strtoull(setting, &end, 10);
    return !errno && !*end && limit <= std::numeric_limits<std::size_t>::max() / mib
        ? std::size_t(limit) * mib : 0;
}

std::uint64_t mixture_input_signature(const unsigned char *source, std::size_t bytes) {
    std::uint64_t hash = 14695981039346656037ULL ^ bytes;
    for (; bytes >= sizeof(std::uint64_t); bytes -= sizeof(std::uint64_t), source += sizeof(std::uint64_t)) {
        std::uint64_t word;
        std::memcpy(&word, source, sizeof(word));
        hash = (hash ^ word) * 1099511628211ULL;
    }
    std::uint64_t remainder = 0;
    if (bytes)
        std::memcpy(&remainder, source, bytes);
    return (hash ^ remainder) * 1099511628211ULL;
}

struct MixtureInputEntry {
    MixtureInputKind kind;
    int device;
    std::vector<unsigned char> host;
    DeviceBuffer<unsigned char> buffer;

    MixtureInputEntry(MixtureInputKind entry_kind, int entry_device, const unsigned char *source, std::size_t bytes)
        : kind(entry_kind), device(entry_device), host(source, source + bytes) {}
};

struct MixtureInputCache {
    std::mutex mutex;
    std::size_t allocated = 0;
    std::unordered_multimap<std::uint64_t, std::unique_ptr<MixtureInputEntry>> entries;
};

MixtureInputCache &mixture_input_cache() {
    static MixtureInputCache cache;
    return cache;
}

// A successful insertion is immutable and visible to every worker stream.
// Once the bounded cache fills, misses take the original streaming path.
template<class T>
const T *resident_mixture_input(MixtureInputKind kind, const T *source, std::size_t count, cudaStream_t stream) {
    static const bool enabled = [] {
        const char *setting = std::getenv("IQTREE_CUDA_MIXTURE_INPUTS");
        return setting && std::strcmp(setting, "1") == 0;
    }();
    if (!enabled || !cuda_runtime_ready() || !source || !count)
        return nullptr;
    static const auto limit = mixture_mib_limit("IQTREE_CUDA_MIXTURE_INPUTS_LIMIT_MIB", 512);
    auto &transfers = mixture_input_transfers();
    if (count > limit / sizeof(T)) {
        ++transfers.denied;
        return nullptr;
    }
    const auto bytes = count * sizeof(T);
    const auto *host = reinterpret_cast<const unsigned char *>(source);
    const auto signature = mixture_input_signature(host, bytes);
    auto &cache = mixture_input_cache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    using Clock = std::chrono::steady_clock;
    struct AllocationFailure {
        int device = -1;
        std::size_t bytes = 0;
        Clock::time_point until{};
    };
    static thread_local std::array<AllocationFailure, 3> failures{};
    auto &failure = failures[std::size_t(kind)];
    int device = -1;
    try {
        check(cudaGetDevice(&device), "get mixture input device");
        const auto range = cache.entries.equal_range(signature);
        for (auto entry = range.first; entry != range.second; ++entry) {
            const auto &value = *entry->second;
            if (value.kind == kind && value.device == device && value.host.size() == bytes
                && std::memcmp(value.host.data(), host, bytes) == 0) {
                auto &tally = transfers.kinds[std::size_t(kind)];
                ++tally.hits;
                tally.reused += bytes;
                return reinterpret_cast<const T *>(value.buffer.get());
            }
        }
        if (failure.device == device && failure.bytes == bytes && Clock::now() < failure.until) {
            ++transfers.denied;
            return nullptr;
        }
        std::size_t free_bytes = 0, total_bytes = 0;
        check(cudaMemGetInfo(&free_bytes, &total_bytes), "get mixture input capacity");
        constexpr auto workspace_reserve = std::size_t(2) << 30;
        if (bytes > limit - cache.allocated || free_bytes < workspace_reserve || bytes > free_bytes - workspace_reserve) {
            ++transfers.denied;
            return nullptr;
        }
        auto entry = std::make_unique<MixtureInputEntry>(kind, device, host, bytes);
        entry->buffer.allocate(bytes);
        entry->buffer.upload(entry->host.data(), stream);
        check(cudaStreamSynchronize(stream), "publish mixture input to worker streams");
        const auto *device_input = reinterpret_cast<const T *>(entry->buffer.get());
        cache.entries.emplace(signature, std::move(entry));
        cache.allocated += bytes;
        transfers.peak = cache.allocated;
        record_mixture_input_upload(kind, bytes);
        return device_input;
    } catch (const std::exception &error) {
        const bool oom = last_cuda_status == cudaErrorMemoryAllocation;
        recover_cuda_error(error);
        if (iqgpu_runtime_failed())
            throw;
        if (oom) {
            evict_idle_mixture_theta(device);
            failure = {device, bytes, Clock::now() + std::chrono::seconds(30)};
        }
        ++transfers.denied;
        return nullptr;
    }
}

}  // namespace
