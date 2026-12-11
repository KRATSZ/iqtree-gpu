# IQ-TREE GPU

An experimental CUDA extension for [IQ-TREE](https://iqtree.github.io/). It evaluates likelihoods for maximum-likelihood phylogenetics, including finite profile mixtures. The repository contains the CUDA source, patches and assembly tools.

| Path | Upstream | Scope |
| --- | --- | --- |
| GPU offload | IQ-TREE 3.1.4 and 2.4.0 | Supported likelihood operations run on the GPU with a host-managed workspace. |
| Device-resident prototype | IQ-TREE 3.1.4 | First fixed-topology fitting, pattern sharding on one GPU and fixed-model local nearest-neighbour interchange (NNI). Partial likelihoods and scaling factors stay on the device. |

Full resident tree search, resident ultrafast bootstrap and multi-GPU execution remain outside the validated scope of this release.

## Build from source

The documented build uses Linux, a C++ compiler, CMake, Ninja, Python 3, Eigen, Boost, zlib and the NVIDIA CUDA Toolkit. Use an architecture supported by your device and toolkit. The archived build used CUDA 11.7 and architecture `86`. Use CUDA 11.8 or later to target `89` directly.

Fetch a dedicated upstream source tree from this repository's root.

```sh
curl -fL https://codeload.github.com/iqtree/iqtree3/tar.gz/refs/tags/v3.1.4 -o iqtree-3.1.4.tar.gz
printf '%s\n' '8bcba50d25263fb7e5d52d308f7d2a35545dd53f96e04cf44e6a0515be0f823b  iqtree-3.1.4.tar.gz' | sha256sum -c
mkdir source
tar -xzf iqtree-3.1.4.tar.gz --strip-components=1 -C source
```

For the **offload path**, assemble the CUDA backend.

```sh
python3 native/prepare_spectral.py source partition-resident
```

Running assembly again with the same mode keeps the assembled tree intact. Use a fresh upstream tree to change modes or pick up changes to the assembly sources.

For the **device-resident path**, apply the following series to a fresh, unmodified 3.1.4 source tree. The first patch supplies the 3.1.4 mixture-resident offload baseline. The SHA-256 manifest covers every source file added or changed by the series.

```sh
for patch_file in patches/0*.patch; do
    patch --batch --forward --fuzz=0 -sp1 -d source < "$patch_file" || exit 1
done
sha256sum -c patches/resident-source.sha256
```

Build the selected tree. Adjust the Eigen path and CUDA architecture for your system.

```sh
cmake -S source -B build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 \
    -DEIGEN3_INCLUDE_DIR=/usr/include/eigen3 \
    -DUSE_CUDA=ON -DUSE_CMAPLE=OFF -DUSE_LSD2=OFF -DUSE_MUTSEL=OFF \
    -DCMAKE_CXX_FLAGS=-DIQTREE_BENCH_LIKELIHOOD
cmake --build build --target iqtree3
```

For the 2.4.0 offload build, use a fresh tree from the [IQ-TREE 2.4.0 release](https://github.com/iqtree/iqtree2/releases/tag/v2.4.0) and build target `iqtree2`.

## Select the backend

- Set `IQTREE_LIKELIHOOD_BACKEND=auto` or `IQTREE_LIKELIHOOD_BACKEND=cuda` to enable guarded CUDA offload. By default, offload requires at least 1,024 distinct site patterns and at least 4.0 patterns per taxon. Tune these thresholds with `IQTREE_CUDA_MIN_PATTERNS` and `IQTREE_CUDA_MIN_PATTERNS_PER_TAXON`. Guarded offload uses the CPU for unpartitioned four-state DNA runs that fit branch lengths, where the repeated tree traversals can dominate runtime. Fixed branch lengths (`-blfix`) remain eligible. `IQTREE_CUDA_FORCE=1` bypasses the workload checks. Avoid forcing CUDA on alignments with few distinct patterns, such as TIGR00037 with 109 patterns. Repeated branch derivatives can be extremely slow, and the program warns below 1,024 patterns. Use `auto` for these datasets.
- An unavailable CUDA driver routes the process to the CPU. After a branch allocation failure, a worker skips repeated attempts for that alignment and workload. After a spectral root allocation failure, the worker skips repeated attempts for the same workspace dimensions. `IQTREE_CUDA_TRACE=1` reports CUDA decisions, activity and fallbacks.
- Set `IQTREE_RESIDENT_FIXED_FIT=1` for first fitting on a single reversible C60+G4 tree with `-safe -n 0`. An explicit CPU backend keeps likelihood evaluation on the CPU.
- `IQTREE_RESIDENT_SHARDS` accepts `1`, `2` or `4`. Leaving it unset uses one shard. Explicit sharding and resident NNI use memory-saving likelihood slots, enabled with `--mem`, and need enough nonempty SIMD packets for the requested shards. Shards share one device and split at packet boundaries among the real patterns.
- `IQTREE_NNI_ROUND=gpu-local` uses resident partials for local trials on a supplied bifurcating starting tree with `-safe -n 0` and `--mem`. The resident round supports a single reversible four-state DNA model with four rates or C60+G4. `gpu-full` uses the same resident backend and recomputes partials for each trial. The device planner checks both default and explicit shard counts against available memory. It can reduce the regular-slot allocation to the traversal and pinning minimum. `IQTREE_RESIDENT_DEVICE_BUDGET_MIB` sets an additional device memory cap. `IQTREE_NNI_ROUND_SLOTS` is a positive combined slot limit and includes three trial equivalents for one-branch NNI or seven for five-branch NNI.
- `IQTREE_NNI_ROUND=cpu-native` runs the native CPU round and `cpu-full` recomputes CPU partials per trial. The active round backend is resolved and logged before fitting. CPU modes reject explicit `cuda` and `IQTREE_RESIDENT_FIXED_FIT=1`. GPU modes reject explicit `cpu`. They select resident fitting and accept `IQTREE_RESIDENT_FIXED_FIT=1` on both DNA and protein paths. `IQTREE_NNI_B1=1` selects the separate one-edge probe and requires `-nni1`. Keep B1 and the round harness in separate runs.
- `IQTREE_NNI_ROUND_STEPS` takes a nonnegative integer. Omit it or use `0` for the normal convergence limit. `IQTREE_RESIDENT_FIXED_FIT`, `IQTREE_NNI_B1`, `IQTREE_NNI_ROUND_FAULT` and `IQTREE_NNI_ROUND_BOUNDARY` accept only `0` or `1` when set. A fault can be injected in an eligible GPU trial. `IQTREE_CUDA_TRACE` and `IQGPU_PARALLEL_CATEGORIES` enable their options only with the exact value `1`.
- If the driver, device memory, an upload or a kernel fails, resident fitting releases its layout and recomputes on the CPU. NNI restores the last accepted topology and branch lengths before recovery, invalidates cached partials and θ, and rescans on the CPU for a round. Per-category output is recomputed with CPU partials when a resident root score left it stale. A scale count above 65,535 is a hard error because the CPU scale buffer also uses 16-bit counts.

For the standalone FP64 scorer, build with `cmake -S native -B build-native -DUSE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86`. Install Biopython, NumPy and SciPy, then use `python3 native/score.py --help` and pass the built `libiqgpu_likelihood.so` to `--library`.

The standalone scorer uses a separate base-2 exponent for each partial when a transition or derivative matrix contains subnormal values. Run the boundary regression on a CUDA device with `python3 native/test_cuda_likelihood_boundaries.py build-native/libiqgpu_likelihood.so`.

## Known limitations

- For IQ-TREE 2.4.0 compatibility checks, compare corresponding branch lengths with an absolute tolerance of `1e-9`. Printed branch lengths may differ in the final digits. The compatibility target is matching topology and printed log-likelihood with branch lengths within that tolerance.

## Licence

The IQ-TREE-derived code is distributed under the GNU General Public License. See [GPL version 2](LICENSE) and the notices in the source files. Upstream IQ-TREE authors and contributors retain their copyright. This is a separate experimental project.
