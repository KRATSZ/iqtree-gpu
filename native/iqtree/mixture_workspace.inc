#include <cerrno>
#include <mutex>
#include <stdexcept>
#include <system_error>

#ifdef __linux__
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace {
struct MixtureMappings {
    std::mutex lock;
    std::unordered_map<double *, std::size_t> sizes;
};

MixtureMappings &mixture_mappings() {
    static MixtureMappings mappings;
    return mappings;
}

const char *mixture_workspace_name(IqGpuMixtureWorkspace workspace) {
    switch (workspace) {
    case IqGpuMixtureWorkspace::theta: return "theta";
    case IqGpuMixtureWorkspace::nni: return "nni";
    case IqGpuMixtureWorkspace::partials: return "partials";
    }
    throw std::logic_error("Unknown mixture likelihood workspace");
}

double *map_mixture_workspace(const char *directory, std::size_t bytes, const char *workspace_name) {
    if (bytes > std::size_t(std::numeric_limits<off_t>::max())) {
        throw std::length_error("Mixture workspace is larger than the file offset limit");
    }
    const std::string path = std::string(directory) + "/.iqtree-lh-XXXXXX";
    std::vector<char> name(path.begin(), path.end());
    name.push_back('\0');
    const int fd = mkstemp(name.data());
    if (fd < 0)
        throw std::system_error(errno, std::generic_category(), "create mixture workspace");
    // Keep the file private and release disk space even if the run is interrupted.
    if (unlink(name.data()) != 0) {
        const int error = errno;
        close(fd);
        throw std::system_error(error, std::generic_category(), "unlink mixture workspace");
    }
    const int reserved = posix_fallocate(fd, 0, static_cast<off_t>(bytes));
    if (reserved != 0) {
        close(fd);
        throw std::system_error(reserved, std::generic_category(), "reserve mixture workspace on disk");
    }
    void *address = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    const int error = errno;
    close(fd);
    if (address == MAP_FAILED)
        throw std::system_error(error, std::generic_category(), "map mixture workspace");
    auto *data = static_cast<double *>(address);
    try {
        auto &registry = mixture_mappings();
        std::lock_guard<std::mutex> guard(registry.lock);
        registry.sizes.emplace(data, bytes);
    } catch (...) {
        munmap(data, bytes);
        throw;
    }
    std::fprintf(stderr, "IQTREE_MIXTURE_WORKSPACE bytes=%zu storage=file workspace=%s\n", bytes, workspace_name);
    return data;
}
}  // namespace
#endif

double *iqtreeMixtureWorkspaceAllocate(std::size_t count, bool mixture, IqGpuMixtureWorkspace workspace) {
    const char *directory = std::getenv("IQTREE_LH_SPILL_DIR");
    if (!mixture || !directory || !*directory || !count)
        return aligned_alloc<double>(count);
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(double))
        throw std::length_error("Mixture workspace size overflow");
#ifdef __linux__
    const auto bytes = count * sizeof(double);
    const auto *workspace_name = mixture_workspace_name(workspace);
    const auto *nni_only = std::getenv("IQTREE_LH_SPILL_NNI_ONLY");
    if (nni_only && std::strcmp(nni_only, "1") == 0 && workspace != IqGpuMixtureWorkspace::nni) {
        auto *result = aligned_alloc<double>(count);
        std::fprintf(stderr, "IQTREE_MIXTURE_WORKSPACE bytes=%zu storage=ram workspace=%s\n", bytes, workspace_name);
        return result;
    }
    return map_mixture_workspace(directory, bytes, workspace_name);
#else
    throw std::runtime_error("IQTREE_LH_SPILL_DIR requires Linux");
#endif
}

void iqtreeMixtureWorkspaceFree(double *&pointer) {
    if (!pointer)
        return;
#ifdef __linux__
    std::size_t bytes = 0;
    {
        auto &registry = mixture_mappings();
        std::lock_guard<std::mutex> guard(registry.lock);
        auto entry = registry.sizes.find(pointer);
        if (entry != registry.sizes.end()) {
            bytes = entry->second;
            registry.sizes.erase(entry);
        }
    }
    if (bytes) {
        munmap(pointer, bytes);
        pointer = nullptr;
        return;
    }
#endif
    aligned_free(pointer);
}
