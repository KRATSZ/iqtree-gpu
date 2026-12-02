#!/usr/bin/env python3
"""Assemble a CUDA likelihood backend in a dedicated IQ-TREE source tree."""

import argparse
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


def apply_patches(root, patch_root, names):
    for name in names:
        with (patch_root / f"{name}.patch").open("rb") as patch:
            subprocess.run(["patch", "--batch", "--forward", "-p1", "-d", str(root)], stdin=patch, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Dedicated IQ-TREE 3.1.4 or 2.4.0 source directory")
    parser.add_argument("mode", choices=("linked", "buffer", "root", "production", "optimized", "resident",
                                         "partition-resident", "partition-lru", "mixture", "mixture-spill", "mixture-resident"))
    args = parser.parse_args()
    upstream = args.source.resolve()
    native = Path(__file__).resolve().parent
    cmake = upstream / "CMakeLists.txt"
    if not cmake.is_file():
        parser.error("Select an IQ-TREE source tree with a CMakeLists.txt file.")
    root_cmake = cmake.read_text()
    parts = re.findall(r'set\s*\(iqtree_VERSION_(?:MAJOR|MINOR|PATCH)\s+"?\.?([0-9]+)"?\)', root_cmake)
    version = ".".join(parts)
    mixture = args.mode in {"mixture", "mixture-spill", "mixture-resident"}
    spill = args.mode in {"mixture-spill", "mixture-resident"}
    crossover = args.mode == "mixture-resident"
    if version not in {"3.1.4", "2.4.0"} or (version == "2.4.0" and (args.mode in {"buffer", "optimized"} or mixture)):
        parser.error("Select IQ-TREE 3.1.4 or 2.4.0. Buffer, optimized, and mixture modes require 3.1.4.")
    if "IQTREE_CUDA_THETA" in root_cmake:
        parser.error("Select an official or standard CUDA source tree for this installation.")

    gpu_sources = ("cuda_likelihood.cu", "likelihood_api.h", "iqtree/gpu_bridge.cpp", "iqtree/gpu_bridge.h")
    upstream_sources = ["CMakeLists.txt", "tree/phylokernelnew.h"]
    native_changes = ["theta-cuda-sites", "theta-scratch-reuse", "linked-theta-bridge"]
    resident = args.mode in {"resident", "partition-resident", "partition-lru"} or mixture
    default_spectral = args.mode in {"production", "optimized"} or resident
    if version == "3.1.4":
        upstream_sources.append("tree/CMakeLists.txt")
        upstream_changes = ["linked-theta-integrated"]
        if args.mode in {"buffer", "root"} or default_spectral:
            upstream_changes.append("theta-buffer-score-iqtree")
            native_changes.append("theta-buffer-score")
        if args.mode == "root" or default_spectral:
            upstream_changes.extend(("theta-root-score-iqtree", "theta-root-rounding-iqtree"))
            native_changes.extend(("theta-root-score", "theta-root-rounding"))
        if default_spectral:
            upstream_changes.append("theta-root-state-models-iqtree")
            native_changes.append("theta-root-state-models")
    else:
        native_changes.append("theta-fractions-v2")
        upstream_changes = ["linked-theta-integrated-v2"]
        if args.mode == "root" or default_spectral:
            native_changes.append("theta-root-v2-native")
            upstream_changes.append("theta-root-v2-iqtree")
    if default_spectral:
        native_changes.append("spectral-linked-default")
        if version == "3.1.4":
            native_changes.extend(("spectral-score-default", "spectral-dna-rate-dispatch"))
            upstream_changes.append("spectral-dna-rate-dispatch-iqtree")
        else:
            native_changes.append("spectral-dna-rate-dispatch-v2")
            upstream_changes.append("spectral-dna-rate-dispatch-v2-iqtree")
    if version == "3.1.4" and (args.mode == "optimized" or resident):
        native_changes.extend(("theta-resident-inputs", "theta-pinned-transfers", "spectral-residency-integration",
                               "linked-theta-packets-bridge"))
        upstream_changes.append("linked-theta-packets-iqtree")
    if resident:
        native_changes.extend(("model-resident-parameters", "model-residency-default"))
    if args.mode in {"partition-resident", "partition-lru"} or mixture:
        native_changes.append("partition-resident-alignments")
    if args.mode == "partition-lru" or mixture:
        native_changes.append("partition-workspace-lru")
    if version == "3.1.4" and default_spectral:
        upstream_changes.append("modelfinder-cached-score-iqtree")
    if mixture:
        upstream_changes.append("mixture-spectral-iqtree")
    if spill:
        upstream_sources.append("tree/phylotree.cpp")
        upstream_changes.append("mixture-workspace-iqtree")
    if args.mode == "mixture-resident":
        upstream_changes.append("mixture-theta-resident-iqtree")
    if version == "3.1.4" and (args.mode == "optimized" or resident):
        upstream_changes.append("modelfinder-packet-reductions-iqtree")
    if crossover:
        upstream_sources.extend(("tree/phylotreesse.cpp", "tree/phylosupertree.cpp", "tree/phylosupertreeplen.cpp",
                                 "model/partitionmodelplen.cpp"))
        upstream_changes.extend(("backend-crossover-iqtree", "partition-derivative-check-iqtree",
                                 "ordered-partition-sums-iqtree"))
        native_changes.extend(("backend-crossover-bridge", "equal-partition-spectral", "aa-invariant-spectral",
                               "ordered-dna-packet-sums-iqtree"))

    subprocess.run([sys.executable, str(native / "apply_iqtree.py"), str(upstream)], check=True)
    with TemporaryDirectory(prefix="iqtree-spectral-") as directory:
        stage = Path(directory)
        (stage / "tree").mkdir()
        (stage / "native/iqtree").mkdir(parents=True)
        if crossover:
            (stage / "model").mkdir()
        for relative in upstream_sources:
            shutil.copyfile(upstream / relative, stage / relative)
        for relative in gpu_sources:
            shutil.copyfile(native / relative, stage / "native" / relative)
        apply_patches(stage, native / "benchmarks", upstream_changes)
        apply_patches(stage, native / "benchmarks", native_changes)
        for relative in upstream_sources:
            shutil.copyfile(stage / relative, upstream / relative)
        for relative in gpu_sources:
            shutil.copyfile(stage / "native" / relative, upstream / "tree/gpu" / Path(relative).name)
        if mixture:
            bridge = upstream / "tree/gpu"
            additions = (
                ("cuda_likelihood.cu", "mixture_constant_cache.inc"),
                ("cuda_likelihood.cu", "mixture_likelihood.inc"),
                ("likelihood_api.h", "mixture_api.inc"),
                ("gpu_bridge.cpp", "iqtree/mixture_bridge.inc"),
            )
            for target, source in additions:
                with (bridge / target).open("a") as output:
                    output.write("\n" + (native / source).read_text())
            with (bridge / "gpu_bridge.h").open("a") as output:
                output.write("""
enum class IqGpuMixtureStage { prune, root, derivatives, buffered };
bool iqtreeCudaMixtureSelected();
void iqtreeCudaMixtureRecord(IqGpuMixtureStage stage, int status);
""")
        if spill:
            bridge = upstream / "tree/gpu"
            with (bridge / "gpu_bridge.cpp").open("a") as output:
                output.write("\n" + (native / "iqtree/mixture_workspace.inc").read_text())
            with (bridge / "gpu_bridge.h").open("a") as output:
                output.write("""
#include <cstddef>
enum class IqGpuMixtureWorkspace { theta, nni, partials };
double *iqtreeMixtureWorkspaceAllocate(std::size_t count, bool mixture, IqGpuMixtureWorkspace workspace);
void iqtreeMixtureWorkspaceFree(double *&pointer);
""")
        if crossover:
            with (bridge / "gpu_bridge.h").open("a") as output:
                output.write("""
#include <memory>

class IqGpuMixtureThetaScope {
public:
    explicit IqGpuMixtureThetaScope(const void *tree) : tree_(tree) {
        if (tree_)
            iqgpu_mixture_theta_begin(tree_);
    }
    ~IqGpuMixtureThetaScope() {
        if (tree_)
            iqgpu_mixture_theta_end(tree_);
    }
    IqGpuMixtureThetaScope(const IqGpuMixtureThetaScope &) = delete;
    IqGpuMixtureThetaScope &operator=(const IqGpuMixtureThetaScope &) = delete;

private:
    const void *tree_;
};
""")
                output.write("""
class Alignment;
bool iqtreeCudaAutoSelected();
void iqtreeCudaConfigureAuto(const Alignment *alignment);
bool iqtreeCudaPartitionDerivativeCheckSelected();
void iqtreeCudaRecordPartitionDerivativeCheck(double gradient, double curvature, const IqGpuResult &gpu);
""")
            shutil.copyfile(native / "iqtree/backend_crossover.h", bridge / "backend_crossover.h")
            shutil.copyfile(native / "iqtree/partition_sum_order.h", upstream / "utils/partition_sum_order.h")
            with (bridge / "gpu_bridge.cpp").open("a") as output:
                output.write("\n" + (native / "iqtree/backend_crossover.inc").read_text())
                output.write("\n" + (native / "iqtree/partition_derivative_check.inc").read_text())
            with (bridge / "cuda_likelihood.cu").open("a") as output:
                output.write("""
#include <cstring>

bool iqgpu_matches_calibrated_device(const char *name) {
    int device = -1;
    cudaDeviceProp properties{};
    return cudaGetDevice(&device) == cudaSuccess
        && cudaGetDeviceProperties(&properties, device) == cudaSuccess
        && std::strcmp(properties.name, name) == 0;
}
""")


if __name__ == "__main__":
    main()
