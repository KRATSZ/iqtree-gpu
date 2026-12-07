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

For the **device-resident path**, apply the following series to a fresh, unmodified 3.1.4 source tree. The first patch supplies the offload baseline for this series.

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

- Set `IQTREE_LIKELIHOOD_BACKEND=auto` or `IQTREE_LIKELIHOOD_BACKEND=cuda` to enable guarded CUDA offload. By default, the branch offload requires at least 1,024 distinct site patterns and at least 4.0 patterns per taxon. Short markers with many taxa, such as TIGR00037 (1,355 taxa × 109 sites), automatically use the CPU to avoid a slowdown. Tune the thresholds with `IQTREE_CUDA_MIN_PATTERNS` and `IQTREE_CUDA_MIN_PATTERNS_PER_TAXON`, or set `IQTREE_CUDA_FORCE=1` to bypass them. An unavailable CUDA driver routes the process to the CPU. After a branch allocation failure, a worker skips repeated attempts for that alignment and workload. After a spectral root allocation failure, the worker skips repeated attempts for the same workspace dimensions. `IQTREE_CUDA_TRACE=1` reports CUDA activity and fallbacks.
- On the resident build, set `IQTREE_LIKELIHOOD_BACKEND=cuda` and `IQTREE_RESIDENT_FIXED_FIT=1` for first fitting. `IQTREE_RESIDENT_SHARDS` selects the number of logical shards, which can share one device.
- On the resident build, `IQTREE_NNI_ROUND=gpu-local` selects the fixed-model local NNI harness. It uses the resident fitter and a supplied starting tree. `IQTREE_NNI_ROUND_STEPS=1` limits the harness to one round.

For the standalone FP64 scorer, build with `cmake -S native -B build-native -DUSE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86`. Install Biopython, NumPy and SciPy, then use `python3 native/score.py --help` and pass the built `libiqgpu_likelihood.so` to `--library`.

## Licence

The IQ-TREE-derived code is distributed under the GNU General Public License. See [GPL version 2](LICENSE) and the notices in the source files. Upstream IQ-TREE authors and contributors retain their copyright. This is a separate experimental project.
