# IQ-TREE GPU

An experimental CUDA extension for [IQ-TREE](https://iqtree.github.io/). It evaluates likelihoods for maximum-likelihood phylogenetics, including finite profile mixtures, with both a host-managed GPU offload path and a device-resident FP64 path. The repository contains the CUDA source, patches and assembly tools.

**[New users start here](docs/QUICKSTART.md)** for setup, containers, Slurm, multi-GPU fitting and full ML search. On a Linux GPU host with the build dependencies loaded, try the bundled protein example.

```sh
scripts/install_resident.sh
export PATH="$HOME/.local/iqtree-gpu/bin:$PATH"
iqtree-gpu fit -s tests/data/simion-2048.fa -t tests/data/guide.treefile
iqtree-gpu nni -s tests/data/simion-2048.fa -t fit/run.treefile
```

The wrapper checks the GPU log and reports CPU fallback with a nonzero status.

| Path | Upstream | Scope |
| --- | --- | --- |
| GPU offload | IQ-TREE 3.1.4 and 2.4.0 | Supported likelihood operations run on the GPU with a host-managed workspace. |
| Device-resident prototype | IQ-TREE 3.1.4 | First fixed-topology fitting, pattern sharding, fixed-model local nearest-neighbour interchange (NNI), full ML tree search, and single-job multi-GPU sharding. Partial likelihoods and scaling factors stay on the device in FP64. |

Validated model scope for the resident path is an unpartitioned, reversible protein `LG+C60+G4` (C60 profile mixture with four gamma rates) on a single tree; `IQTREE_NNI_ROUND` additionally accepts a reversible four-state DNA model with four rates. Resident UFBoot, partitioned resident likelihoods, mixed-precision search and multi-node/distributed execution are outside the validated scope.

## Build from source

The documented build uses Linux, a C++ compiler, CMake, Ninja, Python 3, Eigen, Boost, zlib and the NVIDIA CUDA Toolkit. Use an architecture supported by the device and toolkit (for example `80` for A100/A800, `86` for RTX 3090/4090, `89` for RTX 4090 with CUDA 11.8+, or `120` for Blackwell with CUDA 12.9+). Python 3 is needed for the offload assembly and standalone scorer; the resident patch series only needs the normal C++/CUDA build.

Fetch a dedicated upstream source tree from this repository's root.

```sh
curl -fL https://codeload.github.com/iqtree/iqtree3/tar.gz/refs/tags/v3.1.4 -o iqtree-3.1.4.tar.gz
printf '%s\n' '8bcba50d25263fb7e5d52d308f7d2a35545dd53f96e04cf44e6a0515be0f823b  iqtree-3.1.4.tar.gz' | sha256sum -c
mkdir source
tar -xzf iqtree-3.1.4.tar.gz --strip-components=1 -C source
```

For the **device-resident path** (including full-search and multi-GPU support), apply the complete series `01`--`06` to a fresh, unmodified 3.1.4 source tree. Patch `01` supplies the 3.1.4 mixture-resident offload baseline; `02`--`05` add resident fitting, pattern shards and local NNI; `06` adds full ML search and single-job multi-GPU sharding. The SHA-256 manifest covers every source file added or changed by the series.

```sh
for patch_file in patches/0*.patch; do
    patch --batch --forward --fuzz=0 -sp1 -d source < "$patch_file" || exit 1
done
sha256sum -c patches/resident-source.sha256
```

Build the assembled tree. Adjust the Eigen include path and CUDA architecture for your system.

```sh
cmake -S source -B build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=80 \
    -DEIGEN3_INCLUDE_DIR=/usr/include/eigen3 \
    -DUSE_CUDA=ON -DUSE_CMAPLE=OFF -DUSE_LSD2=OFF -DUSE_MUTSEL=OFF \
    -DCMAKE_CXX_FLAGS=-DIQTREE_BENCH_LIKELIHOOD
cmake --build build --target iqtree3 -j 16
./build/iqtree3 --version
```

Notes:
- `-DUSE_CUDA=ON` needs a working `nvcc` matching the selected architecture. If CMake cannot find it, pass `-DCMAKE_CUDA_COMPILER=/path/to/nvcc`.
- On clusters, load the compiler/CUDA modules before building and at run time (for example `module load compiler/gcc/10.1.0` and CUDA 12.4 for `sm_80` builds).
- The resident path is Linux/CUDA only. The offload path for IQ-TREE 2.4.0 is built from the [2.4.0 release](https://github.com/iqtree/iqtree2/releases/tag/v2.4.0) target `iqtree2` after `python3 native/prepare_spectral.py source partition-resident`.

## Quick start: resident fitting, NNI and full search

All resident runs below use `LG+C60+G4`, safe scaling, one thread per GPU unless noted, and `--mem` to enable the memory-saving slot layout. `--mem 76G` worked on 80 GiB A800 cards; choose a value that leaves headroom for the host and card. Use `IQTREE_LIKELIHOOD_BACKEND=cuda` (or `auto`) to allow the GPU. Use `cpu` for CPU controls. The backend name is case-sensitive. A build without CUDA rejects requests for resident fitting, resident search, GPU NNI rounds and the B1 probe.

Resident fitting, search and GPU NNI require the reversible kernel. For `--kernel-nonrev -wsl`, unset the resident and NNI switches and use `IQTREE_LIKELIHOOD_BACKEND=cpu`. An explicit resident request with `--kernel-nonrev` stops before fitting.

### 1. First fixed-topology fit (one GPU)

```sh
export IQTREE_LIKELIHOOD_BACKEND=cuda
export IQTREE_RESIDENT_FIXED_FIT=1
export IQTREE_RESIDENT_SHARDS=1          # optional; unset means one shard

./build/iqtree3 -s alignment.fa -te guide.treefile -st AA -m LG+C60+G4 \
    -T 1 -safe -n 0 --mem 76G -seed 4090 -wsl --prefix fit/run
```

Outputs include `fit/run.treefile`, `fit/run.iqtree` (fitted alpha) and, with `-wsl`, `fit/run.sitelh` (site log-likelihoods). On a white-listed GPU this routes fitting through the resident kernels; the stderr lines `IQTREE_RESIDENT_PLAN` and `IQTREE_RESIDENT_SHARD` report the planned slots and the device/pattern range of each shard.

### 2. Fixed-model local NNI (one or more GPUs)

Use the fitted `alpha` from `fit/run.iqtree` (`Gamma shape alpha: ...`) and a starting tree.

```sh
export IQTREE_LIKELIHOOD_BACKEND=cuda
export IQTREE_RESIDENT_FIXED_FIT=1
export IQTREE_NNI_ROUND=gpu-local
export IQTREE_RESIDENT_SHARDS=1

./build/iqtree3 -s alignment.fa -te starting.treefile -st AA -m LG+C60+G4 \
    -a 0.5902 -blfix -T 1 -safe -n 0 --mem 76G -seed 4090 --prefix nni/run
```

`gpu-local` reuses resident partials for local trial moves. `gpu-full` is the resident variant that recomputes partials per trial. `cpu-native` and `cpu-full` are CPU controls used by the validation harness. The resident round supports C60+G4 protein or a reversible four-state DNA model with four rates. The GPU rounds accept `IQTREE_RESIDENT_FIXED_FIT=1` as shown above. CPU controls require it to be off. All round modes conflict with `IQTREE_NNI_B1=1` and `IQTREE_RESIDENT_SEARCH=1`.

### 3. Full ML tree search

```sh
unset IQTREE_RESIDENT_FIXED_FIT IQTREE_NNI_ROUND IQTREE_NNI_B1
export IQTREE_LIKELIHOOD_BACKEND=cuda
export IQTREE_RESIDENT_SEARCH=1
export IQTREE_RESIDENT_SHARDS=1          # unset also means one shard
export IQTREE_SEARCH_TRACE=1             # optional: emits IQTREE_SEARCH_* stderr lines

./build/iqtree3 -s alignment.fa -st AA -m LG+C60+G4 \
    -T 1 -safe --mem 76G -seed 4090 --prefix search/run
```

`IQTREE_RESIDENT_SEARCH=1` performs the ordinary IQ-TREE stochastic ML search while keeping the fixed-fit/refinement likelihood workspace resident. It requires an unpartitioned protein C60+G4 model with `-safe` and a positive iteration count. Omit `-n` for IQ-TREE's default search length, or use `-n 1 --ninit 1` for a short check. `-n 0`, `-pll`, `-tree_spr`, UFBoot/boot-stop options and tree mixtures are rejected for this mode. `IQTREE_SEARCH_TRACE=1` is optional and only allowed together with `IQTREE_RESIDENT_SEARCH=1`. It writes phase timing (`IQTREE_SEARCH_PHASE`), initial topology (`IQTREE_SEARCH_INITIAL`), iteration scores (`IQTREE_SEARCH_ITER`) and per-call NNI boundaries (`IQTREE_SEARCH_NNI_BEGIN/END`) to stderr. Call numbers continue after CPU fallback. A failure at the end of an NNI batch triggers CPU recomputation before the end score is reported.

Validated examples: 8,192 Simion sites on an RTX 4090 and 32,768 Simion sites on an A800 (102 iterations, 8.26 h). A 100,000-site full search was not completed.

### 4. Single-job multi-GPU sharding

One process/job can use several visible GPUs. Give each job its devices through the scheduler (`#SBATCH -G 2` / `-G 4`, or `CUDA_VISIBLE_DEVICES=0,1`), then choose the shard count. Shards are assigned to visible devices in CUDA order by a deterministic greedy rule (next shard goes to the device with the least assigned padded stride). If there are more shards than devices, several shards share a GPU.

Example on a two-GPU allocation (100,000-site first fit, four shards across two A800 cards):

```sh
unset IQTREE_RESIDENT_SEARCH IQTREE_SEARCH_TRACE IQTREE_NNI_ROUND
export IQTREE_LIKELIHOOD_BACKEND=cuda
export IQTREE_RESIDENT_FIXED_FIT=1
export IQTREE_RESIDENT_SHARDS=4

./build/iqtree3 -s alignment.fa -te guide.treefile -st AA -m LG+C60+G4 \
    -T 2 -safe -n 0 --mem 76G -seed 4090 -wsl --prefix fit2gpu/run
```

Practical rules:
- `IQTREE_RESIDENT_SHARDS` accepts `1`, `2` or `4`. At most one device per shard is used. With two GPUs, `2` gives one shard per card. With `4`, the split depends on padded strides. All four shards can also run on one GPU.
- With `-T 1` there is only one packet, so use one shard. Otherwise the packet count is `2 * threads`. Try `-T 2` and `-T 4` for a new alignment and compare `IQTREE_RESIDENT_PLAN ... devices=2 max_device_stride=...`. A smaller `max_device_stride` indicates a more balanced plan. At 8,192 sites, `SHARDS=4 -T 2` gave `max_device_stride=4116` and `SHARDS=2 -T 2` gave 5140. The earlier `57a642b` test with `SHARDS=4 -T 4` gave 4608. Check the per-shard `IQTREE_RESIDENT_SHARD id=... device=... begin=... stride=...` lines to see the actual assignment.
- For a resident request, `-T AUTO` benchmarks CPU thread counts first. The GPU planner runs with the selected team. If it chooses one thread, a two- or four-shard run falls back to CPU. Set `-T 2` explicitly for four packets.
- Shard boundaries must coincide with IQ-TREE SIMD packet boundaries. A request that cannot be cut cleanly falls back to CPU (look for `IQTREE_RESIDENT_FALLBACK`).
- `IQTREE_RESIDENT_DEVICE_BUDGET_MIB` caps the planning budget on **each** used device. The smallest per-device slot limit wins. The planner budgets for worker buffers based on the largest packet assigned to each GPU (`max_device_packet_bytes` reports the largest such reserve across GPUs), plus separate headroom for model tables and CUDA allocation overhead. Free memory can change after planning.
- If a driver, allocation, upload or kernel fails, the resident path records `IQTREE_RESIDENT_FALLBACK`, releases the device layout and continues on the CPU. If the GPU fails during NNI, the CPU retries the interrupted step from the last accepted tree and branch lengths, preserving speed-NNI and tabu filters. A failure during local cache warm-up releases pinned slots before the retry. A scale count above 65,535 is a hard error because the host scale buffer uses 16-bit counts.

## Backend selection and tuning reference

- `IQTREE_LIKELIHOOD_BACKEND` accepts only `auto`, `cuda` and `cpu`. The offload path requires at least 1,024 distinct site patterns and at least 4.0 patterns per taxon by default; tune with `IQTREE_CUDA_MIN_PATTERNS` and `IQTREE_CUDA_MIN_PATTERNS_PER_TAXON`, or bypass with `IQTREE_CUDA_FORCE=1` (only for benchmarks; tiny alignments such as TIGR00037 with 109 patterns are very slow under forced CUDA). `IQTREE_CUDA_TRACE=1` logs CUDA decisions and fallbacks.
- `IQTREE_RESIDENT_FIXED_FIT=1`: resident first fitting on a single reversible C60+G4 tree with `-safe -n 0` and `--mem`.
- `IQTREE_RESIDENT_SHARDS=1|2|4` splits real site patterns into canonical packet-aligned shards. Sharding and resident NNI require `--mem` and enough nonempty SIMD packets. The planner (`IQTREE_RESIDENT_PLAN`) reports `devices`, `max_device_stride` and `max_device_packet_bytes`.
- `IQTREE_RESIDENT_SEARCH=1`: full ML search with the resident backend (see section 3); conflicts with `IQTREE_NNI_ROUND`, `IQTREE_NNI_B1` and `IQTREE_RESIDENT_FIXED_FIT`.
- `IQTREE_SEARCH_TRACE=1`: diagnostic trace for `IQTREE_RESIDENT_SEARCH=1` only.
- `IQTREE_NNI_ROUND=gpu-local|gpu-full|cpu-native|cpu-full` selects a fixed-model round. `IQTREE_NNI_ROUND_STEPS` limits rounds. Use `1` for one step, or `0` (default) to continue until convergence. `IQTREE_NNI_ROUND_SLOTS` is a positive combined regular+trial slot limit (three trial equivalents for `-nni1`, seven for the default five-branch NNI). The same limit applies during resident search. The counts include two or six trial partials plus one theta workspace. `IQTREE_NNI_ROUND_FAULT=1`/`IQTREE_NNI_ROUND_BOUNDARY=1` inject faults/boundaries for validation. `IQTREE_NNI_B1=1` selects the separate one-edge probe and requires `-nni1`.
- `IQTREE_RESIDENT_DEVICE_BUDGET_MIB`: per-device memory cap for planning.
- Boolean switches (`IQTREE_RESIDENT_FIXED_FIT`, `IQTREE_RESIDENT_SEARCH`, `IQTREE_SEARCH_TRACE`, `IQTREE_NNI_B1`, `IQTREE_NNI_ROUND_FAULT`, `IQTREE_NNI_ROUND_BOUNDARY`) accept only `0` or `1` when set; `IQTREE_CUDA_TRACE` and `IQGPU_PARALLEL_CATEGORIES` enable their options only with the exact value `1`.

## Numerical behaviour and limitations

- Single-device resident fitting and local NNI reproduce CPU `treefile` and `sitelh` outputs at IQ-TREE's reporting precision on the validated C60+G4 cases (SHA-256 byte-identical outputs in the benchmark logs).
- Multi-GPU sharding preserves the ordered reduction: each shard writes lane partial sums on its owning device, the host combines shard lanes in canonical order, and then reduces across SIMD lanes. Cross-shard additions occur on the host instead of inside one FMA chain, so intermediate branch-length trials can differ from a single-GPU run in the last printed digits (about `1e-10` observed at 100,000 sites, affecting one of 191 reported branch lengths). Site log-likelihoods and final NNI trees matched the single-GPU result in the two-GPU validation described below; do not assume bitwise identity for every multi-GPU output without comparing the files.
- The number of ordinary resident slots is chosen by the planner from free memory; `max_device_stride` may be larger than `ceil(stride / shards)` because cuts follow canonical SIMD packets rather than raw pattern counts. Check the `IQTREE_RESIDENT_SHARD` lines when tuning.
- One resident layout is supported per process. Packet workers can run concurrently on disjoint ranges. Layout changes and release wait for active calls. Keep the OpenMP team stable because each thread retains its per-device buffers until release. The caller still owns the order of tree updates and trials.
- When replacing an alignment on the same tree, call `setAlignment` outside an NNI round. With the same taxa and model alphabet, it rebuilds resident and host buffers for the new alignment. Changing taxa or the alphabet requires reinitializing the tree and model.
- Full search was validated only on the C60+G4 protein path; resident UFBoot, partition models, non-reversible models and multi-node execution are future work.
- For IQ-TREE 2.4.0 offload compatibility checks, compare corresponding branch lengths with an absolute tolerance of `1e-9`; printed branch lengths may differ in the final digits.

## Validation snapshot (CUDA 12.4 build, NVIDIA A800-SXM4-80GB)

The `ed5126f` robustness build for `sm_80` passed all ten runs below without resident fallback. The input was 8,192 Simion sites (97 taxa, `LG+C60+G4`, seed 4090, `-safe --mem 76G`). Times are single observations in seconds.

| A800s | Shards | `-T` | Max device stride | First fit | Local NNI | Short search |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 8212 | 110.38 | 85.03 | 221.88 |
| 1 | 4 | 2 | 8212 | 167.12 | 141.73 | — |
| 2 | 2 | 2 | 5140 | 156.87 | 135.21 | — |
| 2 | 4 | 2 | 4116 | 156.31 | 135.17 | 329.13 |

All four fits reported `-397717.287`. All four local NNI runs reported `-397512.853` after 4 steps and 8 accepted swaps. Across 304 corresponding candidate scores and 1,520 trial branch lengths per run, maximum absolute differences from the one-shard run were `8.15e-10` and `2.53e-14` or less, respectively. The four-shard two-card run assigned shards 0 and 2 to CUDA device 0 and shards 1 and 3 to device 1. The one-shard configuration was fastest at this size.

The two short searches used `IQTREE_RESIDENT_SEARCH=1 IQTREE_SEARCH_TRACE=1` and `-n 1 --ninit 1`. Both accepted 15 swaps. Final scores were `-397498.1188628139` on one GPU and `-397498.1188628143` on two. The default-length search was outside this regression.

| Output | SHA-256 across the tested configurations |
| --- | --- |
| First fit tree | `4e5695a7efb40c053e76e191cbd2a10bed690b5efcd2d85dbe769127c894c1ab` |
| First fit site likelihoods | `ca69b43491c208715f8907355d6e3fd43029e8ef22338ac3855d8427e813401d` |
| Local NNI tree | `0e09919ce05b8a5c311baf5d45510552e013e439a5bb255e94e7b2e591a929ef` |
| Short search tree | `f4e169a633b5c7232ec4cec88c80005b0fa8d6fd68dc014c8a7bc93da1e5411e` |

Additional checks used smaller inputs. With an injected NNI shard failure, both the single- and dual-GPU runs recovered on the CPU and matched the CPU control tree byte for byte. Compute Sanitizer memcheck reported zero errors and zero leaked bytes for a four-shard C60 fixed-model evaluation on one GPU and a four-worker resident API test on two GPUs with reversed visibility. Only one- and two-GPU configurations were tested on hardware.

### v0.3.0 hardened build and user tooling acceptance

The final merged tree was reassembled from a fresh IQ-TREE 3.1.4 archive with patches `01`--`06` using `scripts/install_resident.sh --prepare-only` (`--fuzz=0`, 24/24 manifest entries OK), then compiled independently with CUDA 12.4 for `sm_80` on A800. Acceptance on the final binary:
- `tests/cli_test.sh`: 30 CLI checks passed without a GPU.
- `tests/smoke_test.sh --full --bin ...` on the bundled 2,048-site / 97-taxon fixture: `PASS: fit`, `PASS: nni`, `PASS: search`; exit code 0. Outputs: fit tree `a6e1af4a70455d6936bb0107877ca650725c8a4193cebe5dd514b18eda77c5d2`, fit site file `44424cf0f56db9b6d7b539b3aacb3052a0a985bbb25287aec543bf85fd75e889`, NNI tree `9bff210c311ad1b01d5b4736d25fc7e1dfe635e1e0e416cbc3b6d76dd43da820`.
- `tests/resident_regression.sh --gpus 2 --also-t2 --nni-tree ... --search-smoke` on the same fixture: **9 PASS, 0 FAIL**. Fits (`shards/threads = 1/1, 2/2, 4/2, 4/4`) all reported `-100976.360` and wrote the same tree/site hashes above. NNI configurations (`1/1, 2/2, 4/2, 4/4`) all reported best `-100950.844` with tree `65719c9df76e251c71c6aa35cb0b160743decb185a8a8fd549ce346b67d0ad3e` and site file `1ff8e194ce5cdfea124513f1f0ec9ea775d0c4e650899de5a09932e4dfe03b0f`. Search smoke reported `-100966.953`, tree `f8939c9adbfa6c5c6323a339552c1f25c69c75904490e48e184a5d680f082b1c`.
- `iqtree-gpu search` with no `-n` (the ordinary user command) passed the iteration check and produced `IQTREE_SEARCH_NNI_BEGIN call=1 iteration=0` followed by `call=2 iteration=1` in its trace; a 150-second wrapper timeout then stopped it, so convergence was not tested.
- The hardening audit on the same final source additionally ran 8,192-site A800 checks: single-card fit `-397717.287` in 109.447 s, single-card NNI `-397512.853` in 84.361 s, dual-card four-shard fit `-397717.287` in 154.645 s; five output files matched the baseline SHA-256 values above. Hardware testing covered one and two GPUs only. The independent v0.2.0 audit and its resolution status are archived in [docs/VERIFICATION_REPORT.md](docs/VERIFICATION_REPORT.md).

## Standalone FP64 scorer

Build with `cmake -S native -B build-native -DUSE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80`. Install Biopython, NumPy and SciPy, then use `python3 native/score.py --help` and pass the built `libiqgpu_likelihood.so` to `--library`. The standalone scorer uses a separate base-2 exponent for each partial when a transition or derivative matrix contains subnormal values. Run `python3 native/test_cuda_likelihood_boundaries.py build-native/libiqgpu_likelihood.so` on a CUDA device as a boundary regression.

## Licence

The IQ-TREE-derived code is distributed under the GNU General Public License. See [GPL version 2](LICENSE) and the notices in the source files. Upstream IQ-TREE authors and contributors retain their copyright. This is a separate experimental project.
