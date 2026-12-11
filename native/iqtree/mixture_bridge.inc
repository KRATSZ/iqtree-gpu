namespace {
struct MixtureExecutions {
    std::atomic<unsigned long> prune{0}, root{0}, derivatives{0}, buffered{0}, failures{0};
    bool trace = cuda_option_enabled("IQTREE_CUDA_TRACE");

    ~MixtureExecutions() {
        if (trace) {
            std::fprintf(stderr,
                "IQTREE_CUDA_MIXTURE_STATS prune=%lu root=%lu derivatives=%lu buffered=%lu errors=%lu\n",
                prune.load(), root.load(), derivatives.load(), buffered.load(), failures.load());
        }
    }
};

MixtureExecutions &mixture_executions() {
    static MixtureExecutions executions;
    return executions;
}
}  // namespace

bool iqtreeCudaMixtureSelected(PhyloTree *tree) {
    static const bool enabled = [] {
        const char *value = std::getenv("IQTREE_CUDA_MIXTURE");
        return !value || std::strcmp(value, "1") == 0;
    }();
    return enabled && iqtreeCudaWorkloadAllowed(tree, true) && iqtreeCudaSelected();
}

void iqtreeCudaMixtureRecord(IqGpuMixtureStage stage, int status) {
    auto &stats = mixture_executions();
    if (status != 0) {
        if (stats.failures.fetch_add(1, std::memory_order_relaxed) == 0 && stats.trace)
            std::fprintf(stderr, "IQTREE_CUDA_MIXTURE_FALLBACK %s\n", iqgpu_error());
        return;
    }
    switch (stage) {
        case IqGpuMixtureStage::prune: ++stats.prune; break;
        case IqGpuMixtureStage::root: ++stats.root; break;
        case IqGpuMixtureStage::derivatives: ++stats.derivatives; break;
        case IqGpuMixtureStage::buffered: ++stats.buffered; break;
    }
}
