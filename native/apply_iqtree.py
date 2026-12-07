#!/usr/bin/env python3
"""Install the opt-in CUDA backend into a dedicated IQ-TREE 3.1.4 or 2.4.0 checkout."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory


UPSTREAM_SOURCES = ("CMakeLists.txt", "tree/CMakeLists.txt", "tree/phylotree.cpp", "tree/phylotreesse.cpp")
GPU_SOURCES = ("cuda_likelihood.cu", "likelihood_api.h", "iqtree/gpu_bridge.cpp", "iqtree/gpu_bridge.h")


def insert(path, replacements, marker):
    source = path.read_bytes().decode()
    if marker in source:
        return
    newline = "\r\n" if "\r\n" in source else "\n"
    source = source.replace("\r\n", "\n")
    for anchor, replacement in replacements:
        if source.count(anchor) != 1:
            raise ValueError(f"Expected one insertion point in {path}: {anchor!r}")
        source = source.replace(anchor, replacement)
    path.write_bytes(source.replace("\n", newline).encode())


def install(root):
    here = Path(__file__).resolve().parent
    bridge = root / "tree/gpu"
    bridge.mkdir(exist_ok=True)
    for relative in GPU_SOURCES:
        source = here / relative
        shutil.copyfile(source, bridge / source.name)

    insert(root / "CMakeLists.txt", [
        ("project(iqtree)", """project(iqtree)

option(USE_CUDA "Enable the experimental FP64 CUDA branch likelihood backend" OFF)
if (USE_CUDA)
    if (CMAKE_VERSION VERSION_LESS 3.18)
        message(FATAL_ERROR "USE_CUDA requires CMake 3.18 or newer")
    endif()
    cmake_policy(SET CMP0104 NEW)
    if (NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 80)
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit 11.0 REQUIRED)
endif()
"""),
    ], "Enable the experimental FP64 CUDA branch likelihood backend")

    insert(root / "tree/CMakeLists.txt", [
        ("target_link_libraries(tree pll model alignment)", """target_link_libraries(tree pll model alignment)

if (USE_CUDA)
    add_library(iqgpu_likelihood STATIC gpu/cuda_likelihood.cu)
    set_target_properties(iqgpu_likelihood PROPERTIES CUDA_STANDARD 14 CUDA_STANDARD_REQUIRED ON)
    target_link_libraries(iqgpu_likelihood PUBLIC CUDA::cudart)
    target_sources(tree PRIVATE gpu/gpu_bridge.cpp)
    target_link_libraries(tree iqgpu_likelihood)
    set_property(SOURCE phylotreesse.cpp phylotree.cpp APPEND PROPERTY COMPILE_DEFINITIONS IQTREE_USE_CUDA)
endif()"""),
    ], "add_library(iqgpu_likelihood")

    include_anchor = '#include "phylotree.h"'
    include = include_anchor + """
#ifdef IQTREE_USE_CUDA
#include "gpu/gpu_bridge.h"
#endif"""
    insert(root / "tree/phylotree.cpp", [
        (include_anchor, include),
        ("void PhyloTree::setAlignment(Alignment *alignment) {\n    aln = alignment;\n",
        """void PhyloTree::setAlignment(Alignment *alignment) {
#ifdef IQTREE_USE_CUDA
    iqtreeCudaInvalidate();
#endif
    aln = alignment;
"""),
        ("void PhyloTree::clearAllPartialLH(bool make_null) {",
         """void PhyloTree::clearAllPartialLH(bool make_null) {
#ifdef IQTREE_USE_CUDA
    iqtreeCudaInvalidate();
#endif"""),
    ], "iqtreeCudaInvalidate()")

    derv = "void PhyloTree::computeLikelihoodDerv(PhyloNeighbor *dad_branch, PhyloNode *dad, double *df, double *ddf) {"
    from_buffer = "double PhyloTree::computeLikelihoodFromBuffer() {\n\tASSERT(current_it && current_it_back);"
    branch_statistics = ""
    if "double *gradient_vector;" in (root / "tree/phylotree.h").read_text():
        branch_statistics = """
        if (gradient_vector && hessian_diagonal && dad_branch->id >= 0 && dad_branch->id < branchNum) {
            gradient_vector[dad_branch->id] = *df;
            hessian_diagonal[dad_branch->id] = *ddf;
        }"""
    insert(root / "tree/phylotreesse.cpp", [
        (include_anchor, include),
        (derv, derv + """
#ifdef IQTREE_USE_CUDA
    IqGpuResult gpu{};
    if (params && params->dating_method.empty() && tryIqtreeCudaBranch(*this, dad_branch, dad, gpu)) {
        if (!central_partial_lh) {
            initializeAllPartialLh();
        }
        *df = gpu.first;
        *ddf = gpu.second;""" + branch_statistics + """
        // The native CUDA path leaves the SIMD theta cache invalid.
        theta_computed = false;
        return;
    }
#endif"""),
        (from_buffer, from_buffer + """
#ifdef IQTREE_USE_CUDA
    if (iqtreeCudaSelected() && !theta_computed) {
        return (this->*computeLikelihoodBranchPointer)(current_it, (PhyloNode*)current_it_back->node, true);
    }
#endif"""),
    ], "tryIqtreeCudaBranch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    root = parser.parse_args().source
    if "IQTREE_CUDA_THETA" in (root / "CMakeLists.txt").read_text():
        parser.error("Select an official or standard CUDA source tree for this installation.")
    with TemporaryDirectory(prefix="iqtree-offload-") as directory:
        stage = Path(directory)
        (stage / "tree").mkdir()
        for relative in (*UPSTREAM_SOURCES, "tree/phylotree.h"):
            shutil.copyfile(root / relative, stage / relative)
        install(stage)
        (root / "tree/gpu").mkdir(exist_ok=True)
        for relative in (*UPSTREAM_SOURCES, *(f"tree/gpu/{Path(name).name}" for name in GPU_SOURCES)):
            source = stage / relative
            target = root / relative
            if not target.is_file() or target.read_bytes() != source.read_bytes():
                shutil.copyfile(source, target)


if __name__ == "__main__":
    main()
