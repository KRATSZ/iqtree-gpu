# IQ-TREE assembly patches

`../prepare_spectral.py` defines the supported IQ-TREE inputs, mode combinations, and patch order. It applies each patch with `patch --batch --forward --fuzz=0 -p1` to a staged tree. A completed assembly records the target file hashes in `tree/gpu/assembly.sha256.json`.

The directory contains **44 assembly patches and 17 historical patches**. The 17 supported builds are 11 modes on IQ-TREE 3.1.4 and six on IQ-TREE 2.4.0. In particular, `ordered-c60-packet-sums-iqtree.patch` is a historical C60-specific follow-on and `ordered-dna-packet-sums-iqtree.patch` is used by the mixture-resident assembly.

## Assembly patches

| Stage or mode | Patch names (append `.patch`) | Required input |
| --- | --- | --- |
| All modes | `theta-cuda-sites`, `theta-scratch-reuse`, `linked-theta-bridge` | Native sources and the branch adapter from `apply_iqtree.py` |
| All modes, after the mode-specific patches | `likelihood-benchmark-iqtree` | Adds the same opt-in atomic fixed-tree likelihood timing hook as resident patch 01 |
| 3.1.4 linked core | `linked-theta-integrated` | 3.1.4 plus the branch adapter |
| 2.4.0 linked core | `theta-fractions-v2`, `linked-theta-integrated-v2` | 2.4.0 plus the branch adapter and theta scratch reuse |
| 3.1.4 buffer and later | `theta-buffer-score`, `theta-buffer-score-iqtree` | 3.1.4 linked core |
| 3.1.4 root and later | `theta-root-score`, `theta-root-score-iqtree`, `theta-root-rounding`, `theta-root-rounding-iqtree` | 3.1.4 buffer scoring; the rounding changes advance root ABI 1 to 2 |
| 2.4.0 root and later | `theta-root-v2-native`, `theta-root-v2-iqtree` | 2.4.0 linked core; the root API is ABI 3 |
| 3.1.4 production and later | `theta-root-state-models`, `theta-root-state-models-iqtree`, `spectral-score-default`, `spectral-dna-rate-dispatch`, `spectral-dna-rate-dispatch-iqtree`, `modelfinder-cached-score-iqtree` | 3.1.4 rounded root; multi-state root advances ABI 2 to 3 |
| Production and later | `spectral-linked-default`; 2.4.0 adds `spectral-dna-rate-dispatch-v2`, `spectral-dna-rate-dispatch-v2-iqtree` | Version-specific spectral roots |
| 3.1.4 optimized and resident variants | `theta-resident-inputs`, `theta-pinned-transfers`, `spectral-residency-integration`, `linked-theta-packets-bridge`, `linked-theta-packets-iqtree`, `modelfinder-packet-reductions-iqtree` | 3.1.4 production spectral core |
| Resident variants | `model-resident-parameters`, `model-residency-default` | Version-specific production core, plus 3.1.4 optimized features where applicable |
| Partition variants and mixture variants | `partition-resident-alignments`; LRU and mixture add `partition-workspace-lru` | Resident model parameters |
| 3.1.4 mixture variants | `mixture-spectral-iqtree` | 3.1.4 optimized kernel, ABI 3; assembly also embeds the mixture CUDA and bridge sources |
| 3.1.4 mixture-spill / mixture-resident | `mixture-workspace-iqtree` | Mixture kernel; assembly embeds the spill allocator |
| 3.1.4 mixture-resident | `mixture-theta-resident-iqtree`, `backend-crossover-bridge`, `backend-crossover-iqtree`, `equal-partition-spectral`, `aa-invariant-spectral`, `partition-derivative-check-iqtree`, `ordered-partition-sums-iqtree`, `ordered-dna-packet-sums-iqtree` | Mixture + spill and the resident/LRU branch bridge; assembly embeds crossover, the theta lease scope, and partition helpers |

Crossover profile V2 uses distinct pattern counts. V1 profiles can be used when site and pattern counts coincide. Refit profiles on distinct counts for alignments with repeated sites.

## Historical patches

Dry-running the first eight entries individually against the current native tree with zero fuzz returned status 1 in each case. Apply any historical patch only to the matching historical source snapshot and prerequisite sequence.

| Patch | Historical baseline or prerequisite |
| --- | --- |
| `plain-score` | Early branch bridge and installer. Adds an optional per-pattern output to the original branch API and a plain-score adapter; the old declarations and context anchors have since changed. |
| `buffered-score` | Early branch bridge and pre-resident root-side CUDA buffers. Changes branch scoring and cached theta dispatch across the C API, installer and tests; the current bridge and scaled root cache use different interfaces. |
| `dna-block-size` | Early CUDA pruning with configurable 64-thread launch and the old scalar `scale_threshold`. This patch touches the CUDA source only. |
| `dna-shared` | Pre-singleton CUDA implementation with global pruning slots. Replaces the slot stride with a shared-memory variant and assumes the old device input, transform and score kernels. |
| `dna-tip-pairs` | CUDA pruning before the tip-pair table existed. The current backend already has the table and per-combination scale. |
| `dna-tip-pair-scaling` | Alternative tip-pair introduction on the same pre-table baseline. Its insertion is already represented by the current table and now uses pre-multiplication scaling. |
| `edge-transfer` | Early CUDA pruning and bridge with separate focal matrix and derivative uploads. The patch changes launch layout, C ABI, Python adapter and bridge together. The historical API and launch context are required. |
| `medium-dna-singleton` | CUDA tip-mask loads before specialization for singleton states. The specialization is already present in `LoadedChild`. |
| `buffered-allocated`, `buffered-score-gates` | Follow-on installer experiments requiring the historical `buffered-score` route. |
| `plain-score-resident`, `plain-score-safe-shadow` | Follow-ons requiring the historical plain-score bridge or installer, respectively. |
| `edge-equal-backend`, `linked-prime-cpu` | Early branch-analysis experiments using the pre-spectral partition-routing and branch-context code. |
| `linked-derivatives`, `linked-theta-capture` | Independent CPU/SIMD diagnostics targeting the historical `phylotreesse.cpp` adapter. |
| `ordered-c60-packet-sums-iqtree` | C60 benchmark add-on applied to a previously assembled 3.1.4 mixture-resident kernel, with the mixture validation script providing the reference order. |
