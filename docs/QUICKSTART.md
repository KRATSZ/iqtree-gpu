# Run IQ-TREE on an NVIDIA GPU

Use **fit** for a known tree topology, **nni** to refine a fitted tree locally,
or **search** to infer a tree from the alignment. All examples use the bundled
[97-taxon, 2,048-site protein alignment](../tests/data/README.md).

The wrapper targets Linux, one node, one unpartitioned protein alignment and
one reversible **LG+C60+G4** tree. It sets the resident backend, safe scaling,
seed 4090 and `--mem 76G`. It excludes DNA, partitions, UFBoot, ModelFinder,
non-reversible models, tree mixtures and multi-node runs. The low-level DNA
NNI option is described separately in the [technical README](../README.md).

## 1. Install once

On a cluster, load the C++ and CUDA modules first. If your site provides
containers, you can skip the local compiler setup and [use a container](#containers).
If you already have a checkout, start at the third command from the repository root.

```sh
git clone https://github.com/KRATSZ/iqtree-gpu.git
cd iqtree-gpu
scripts/install_resident.sh
export PATH="$HOME/.local/iqtree-gpu/bin:$PATH"
iqtree-gpu doctor
tests/smoke_test.sh
```

The installer requires Bash, curl, tar, patch, sha256sum, C and C++17
compilers with OpenMP, CMake ≥ 3.18, Ninja, Eigen 3, Boost, zlib and the CUDA
Toolkit with `nvcc`. It verifies the IQ-TREE 3.1.4 download, applies patches
01–06, verifies the source manifest and installs both commands under
`~/.local/iqtree-gpu/bin`. It leaves your shell profile and system packages
alone. Repeat the `export PATH` line in each new shell or batch script.

**Building on a login node without a GPU?** Give the target architecture
explicitly. Run `doctor` and the smoke test inside a GPU allocation.

```sh
scripts/install_resident.sh --cuda-arch 80 --jobs 4 --prefix "$HOME/iqtree-gpu"
export PATH="$HOME/iqtree-gpu/bin:$PATH"
```

Use 80 for A100/A800, 86 for RTX 3090, 89 for RTX 4090, or 120 for an
SM 120 card with a compatible toolkit. To target several architectures, use
`--cuda-arch '80;86;89'`. For offline builds, pass `--tarball FILE` with
the [official v3.1.4 archive](https://codeload.github.com/iqtree/iqtree3/tar.gz/refs/tags/v3.1.4).
Use `--build-dir DIR` to keep a fresh build subdirectory for inspection.

**No GPU yet?** Preview all three commands from a checkout with
`tests/smoke_test.sh --dry-run --full`. This checks command generation only.
`tests/cli_test.sh` exercises error handling with mock programs.

## 2. Choose a workflow

Use a fresh output directory for each run. Replace the example files with
your own protein alignment and Newick tree. Their taxon names must match.
The wrapper sets `-st AA` explicitly, so confirm the file contains amino acids.

### A. Fit on one GPU, then refine with local NNI

```sh
iqtree-gpu fit -s tests/data/simion-2048.fa -t tests/data/guide.treefile -o fit
iqtree-gpu nni -s tests/data/simion-2048.fa -t fit/run.treefile -o nni
```

Fit keeps the topology fixed and estimates branch lengths and model parameters.
NNI reads `Gamma shape alpha` from the matching `fit/run.iqtree` alongside
the tree. If you renamed the tree, pass `--fit-report fit/run.iqtree` or
`--alpha VALUE` from the fit for that alignment. NNI uses fixed-model local
moves. For a broader search, use workflow C.

### B. Split one fit across GPUs

Use **one process on one node**. Request two GPUs and two CPU threads.
With Slurm, keep the GPU mask set by the scheduler.

```sh
srun -N 1 -n 1 -c 2 -G 2 iqtree-gpu fit \
    -s tests/data/simion-2048.fa -t tests/data/guide.treefile \
    --gpus 2 --shards 4 --threads 2 -o fit-slurm
```

On a workstation where GPUs 0 and 1 are yours to use, run

```sh
CUDA_VISIBLE_DEVICES=0,1 iqtree-gpu fit \
    -s tests/data/simion-2048.fa -t tests/data/guide.treefile \
    --gpus 2 --shards 2 -o fit-two
```

- `--gpus N` selects the first N visible devices in order. It does not
  reserve GPUs. The default is one, even on a machine with several cards.
- `--shards` splits patterns into 1, 2 or 4 groups. Start with one per GPU.
  Try four on two cards if their loads differ. Three GPUs require four shards.
  On one GPU, multiple shards share the same memory pool.
- `--threads` defaults to the GPU count, with a minimum of two for multiple
  shards. IQ-TREE needs multiple CPU work packets to divide the alignment.
  Use the same options for multi-GPU NNI. Small inputs can be faster on one GPU.

### C. Full ML tree search on one GPU

```sh
iqtree-gpu search -s tests/data/simion-2048.fa --trace -o search
```

This runs a normal stochastic search with IQ-TREE's stopping rules. It can
take much longer than a fit. An optional `-t FILE` supplies a starting tree.
The wrapper limits search to one GPU and one shard. For a **one-iteration
check** use the following command and keep its results separate from an
inference run.

```sh
iqtree-gpu search -s tests/data/simion-2048.fa --trace -o search-check -- -n 1 --ninit 1
```

Add `--dry-run` before `--` to preview any command. See `iqtree-gpu --help`
for the small set of IQ-TREE flags allowed after `--`. Model, seed, memory,
thread count and output prefix are controlled by the wrapper. A preview checks
an explicit GPU mask. Without a mask it assumes the requested devices will
be available. A real run checks `nvidia-smi -L` in that case.

## 3. Check the result and the GPU count

Open `run.treefile` for the tree and `run.iqtree` for the model report.
`run.log` is IQ-TREE's log. Fit also writes per-site log likelihoods to
`run.sitelh`. **Use `run.gpu.log` for the GPU checks** because it captures
both standard output and standard error. The wrapper clears inherited mode,
trace and fault-injection settings and respects a per-device memory limit
set with `IQTREE_RESIDENT_DEVICE_BUDGET_MIB`.

```sh
grep -E 'IQTREE_RESIDENT_(PLAN|SHARD |FALLBACK)|IQTREE_ROUND_END|IQTREE_SEARCH_PHASE' fit/run.gpu.log
```

Change `fit` to your output directory. Look for `devices=2` in
`IQTREE_RESIDENT_PLAN` on a two-card run and `device=0` and `device=1` in
`IQTREE_RESIDENT_SHARD`. IDs are local to the visible GPU list. For example,
a mask of `3,5` maps those IDs to physical cards 3 and 5. A smaller
`max_device_stride` means less work on the busiest card for the same input.
NNI ends with `IQTREE_ROUND_END`. Search with `--trace` adds phase and iteration
lines.

| What happened | What to do |
| --- | --- |
| Exit 0 | IQ-TREE succeeded, outputs and GPU markers were found, and no resident fallback was reported. |
| `IQTREE_RESIDENT_FALLBACK` | Computation switched to CPU. Keep the files for diagnosis and exclude this run from GPU benchmarks. The wrapper returns 3 if IQ-TREE itself succeeded. |
| Missing files, plan, shards or completion markers | The wrapper returns 4 after an otherwise successful command. Check `run.gpu.log`, the GPU allocation and that `IQTREE_GPU_BIN` points to the patched executable. |
| IQ-TREE failed | Its nonzero status is preserved, including when fallback was logged. Read the first error in `run.gpu.log`. Wrapper input errors return 2 before launch. |

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| Missing `nvcc` or unsupported architecture | Load the CUDA **Toolkit** module matching your compiler and GPU. A driver alone cannot compile CUDA. Set `CUDACXX=/path/to/nvcc` if necessary. |
| Missing headers or tools | On Ubuntu, ask for `build-essential cmake ninja-build libeigen3-dev libboost-dev zlib1g-dev curl patch`. For a local Eigen installation use `--eigen-dir /path/to/include/eigen3`, the directory containing `Eigen/Core`. |
| Fewer GPUs visible than requested | Check the allocation, `echo "$CUDA_VISIBLE_DEVICES"` and `nvidia-smi -L`. Reduce `--gpus` or request more GPUs. Avoid overriding Slurm's mask. |
| Too little GPU memory | Free VRAM, use a larger card or distribute fit/NNI across cards. `--mem` controls host likelihood slots, not a hard VRAM cap. Choose a value below your host allocation, e.g. `--mem 8G`. The device planner also checks free VRAM. |
| Cannot cut shards or invalid SIMD layout | Retry with `--gpus 1 --shards 1`. For larger inputs try `--threads 2` or `--threads 4`. The number of nonempty work packets limits the available cuts. |
| Unsupported model or options | Use `LG+C60+G4` and a single protein alignment. For other analyses, use a suitable standard IQ-TREE workflow. |
| Missing alpha or previous files | Use the report from the matching fit. For each retry choose a new `-o DIR` to avoid mixing old checkpoints and new results. |

## Containers

Build once from the repository root on a Linux Docker host. Running requires
the NVIDIA driver and GPU support in Docker. Mount the working directory so
your outputs survive the container.

```sh
containers/build.sh
docker run --rm --gpus 1 iqtree-gpu:local doctor
docker run --rm --gpus 1 --user "$(id -u):$(id -g)" -v "$PWD:/work" \
    iqtree-gpu:local fit -s tests/data/simion-2048.fa -t tests/data/guide.treefile -o fit-docker
tests/smoke_test.sh --container iqtree-gpu:local
```

The image defaults to CUDA 12.4.1 with architectures 80, 86 and 89.
For another target supply compatible build arguments, for example
`containers/build.sh --build-arg 'CMAKE_CUDA_ARCHITECTURES=80;89' --build-arg JOBS=2`.
Use `--build-arg CUDA_VERSION=...` to change both NVIDIA base images.
The runtime image omits the compiler and Eigen. Their absence in `doctor` is expected.

For Apptainer or Singularity, convert the local `iqtree-gpu:local` image
[using the Docker daemon](https://apptainer.org/docs/user/main/appendix.html#docker-daemon-bootstrap-agent)
on the build host. Copy the SIF to the cluster, then run inside a GPU allocation.

```sh
apptainer build iqtree-gpu.sif containers/iqtree-gpu.def
apptainer run --nv --bind "$PWD:/work" --pwd /work iqtree-gpu.sif \
    fit -s tests/data/simion-2048.fa -t tests/data/guide.treefile -o fit-sif
```

## Smoke tests and CI

`tests/smoke_test.sh` runs a real one-GPU fit and checks files and GPU logs.
Add `--full` for NNI and a one-iteration search. Use `--bin /path/to/iqtree3`
or `IQTREE_GPU_BIN` for a custom binary. The default results directory is
printed at startup. For other data supply both `--alignment` and `--tree`.

```sh
tests/smoke_test.sh --full --out-dir smoke-results
```

Use `--expected-sitelh-sha HEX` only with a known SHA-256 for the **same
alignment, guide and settings**. The 8,192-site hashes in the
[validation table](../README.md#validation-snapshot-cuda-124-build-nvidia-a800-sxm4-80gb)
do not apply to the bundled 2,048-site example.
