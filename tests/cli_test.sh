#!/usr/bin/env bash
# Local wrapper regressions. No GPU, downloads or scientific results.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
tmp=$(mktemp -d "${TMPDIR:-/tmp}/iqtree-cli.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
export PATH="$tmp:$PATH"
unset CUDA_VISIBLE_DEVICES
export IQTREE_GPU_BIN="$tmp/mock iqtree3"
# Old modes and test settings must not leak into a new invocation.
export IQTREE_NNI_B1=1 IQTREE_NNI_ROUND=cpu-native IQTREE_NNI_ROUND_STEPS=1 IQTREE_NNI_ROUND_FAULT=1
export IQTREE_RESIDENT_SEARCH=1 IQTREE_SEARCH_TRACE=1 IQTREE_RESIDENT_FIXED_FIT=1 IQTREE_LIKELIHOOD_BACKEND=cpu
cat > "$tmp/nvidia-smi" <<'MOCK'
#!/usr/bin/env bash
printf 'GPU 0: Mock\nGPU 1: Mock\n'
MOCK
cat > "$IQTREE_GPU_BIN" <<'MOCK'
#!/usr/bin/env bash
set -euo pipefail
if [[ $1 == --version ]]; then echo 'IQ-TREE version 3.1.4 (mock)'; exit 0; fi
[[ $IQTREE_LIKELIHOOD_BACKEND == cuda && -z ${IQTREE_NNI_B1+x}${IQTREE_NNI_ROUND_STEPS+x}${IQTREE_NNI_ROUND_FAULT+x} ]]
[[ " $* " == *" -safe "* && " $* " == *" -st AA -m LG+C60+G4 "* ]]
if [[ ${IQTREE_RESIDENT_SEARCH:-} == 1 ]]; then
    [[ -z ${IQTREE_RESIDENT_FIXED_FIT+x}${IQTREE_NNI_ROUND+x} && $IQTREE_SEARCH_TRACE == 1 ]]
    [[ " $* " == *" -n 1 --ninit 1 "* && " $* " != *" -n 0 "* && " $* " != *" -te "* ]]
    echo 'IQTREE_SEARCH_PHASE name=start' >&2
    echo 'IQTREE_SEARCH_ITER iteration=1' >&2
else
    [[ -z ${IQTREE_RESIDENT_SEARCH+x}${IQTREE_SEARCH_TRACE+x} && $IQTREE_RESIDENT_FIXED_FIT == 1 ]]
    [[ " $* " == *" -te "* && " $* " == *" -n 0 "* ]]
    if [[ -n ${IQTREE_NNI_ROUND+x} ]]; then
        [[ $IQTREE_NNI_ROUND == gpu-local && " $* " == *" -a 0.5902 -blfix "* ]]
        echo 'IQTREE_ROUND_END steps=1' >&2
    else
        [[ " $* " == *' -wsl '* ]]
    fi
fi
while [[ $1 != --prefix ]]; do shift; done
prefix=$2
printf 'Gamma shape alpha: 0.5902\n' > "$prefix.iqtree"
echo '(one,two,three);' > "$prefix.treefile"
echo mock > "$prefix.log"
if [[ ${SCENARIO:-} != missing ]]; then printf abc > "$prefix.sitelh"; fi
case ${SCENARIO:-} in
    fallback|fail) echo 'IQTREE_RESIDENT_FALLBACK mock' >&2 ;;
    cpu) exit 0 ;;
    multi) [[ $CUDA_VISIBLE_DEVICES == 7,4 && $IQTREE_RESIDENT_SHARDS == 4 ]] ;;
esac
if [[ ${SCENARIO:-} == fail ]]; then exit 37; fi
IFS=, read -r -a ids <<< "$CUDA_VISIBLE_DEVICES"
echo "IQTREE_RESIDENT_PLAN devices=${#ids[@]} max_device_stride=2048" >&2
for ((i=0; i<IQTREE_RESIDENT_SHARDS; i++)); do
    device=$((i % ${#ids[@]}))
    if [[ ${SCENARIO:-} == wrong_device ]]; then device=0; fi
    echo "IQTREE_RESIDENT_SHARD id=$i device=$device begin=0" >&2
done
MOCK
chmod +x "$IQTREE_GPU_BIN" "$tmp/nvidia-smi"

checks=0
expect() {
    local want=$1 pattern=$2 rc=0
    shift 2
    "$@" >"$tmp/output" 2>&1 || rc=$?
    if [[ $want != "$rc" ]] || ! grep -qF -- "$pattern" "$tmp/output"; then
        printf 'FAIL: expected status %s and "%s", got %s for ' "$want" "$pattern" "$rc" >&2
        printf '%q ' "$@" >&2
        printf '\n' >&2
        cat "$tmp/output" >&2
        exit 1
    fi
    checks=$((checks+1))
}

cli=scripts/iqtree-gpu
aln=tests/data/simion-2048.fa
tree=tests/data/guide.treefile
fit=("$cli" fit -s "$aln" -t "$tree")
expect 0 'IQ-TREE version 3.1.4' "$cli" doctor
expect 0 'PASS: search' tests/smoke_test.sh --bin "$IQTREE_GPU_BIN" --out-dir "$tmp/test space" --full \
    --expected-sitelh-sha ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad
expect 0 '-a 0.5902 -blfix' "$cli" nni -s "$aln" -t "$tmp/test space/fit/run.treefile" --dry-run
expect 0 '-a 0.42 -blfix' "$cli" nni -s "$aln" -t "$tree" --alpha 0.42 --dry-run
expect 0 '2 GPU(s), 4 shard(s)' env CUDA_VISIBLE_DEVICES=7,4,6 SCENARIO=multi \
    "${fit[@]}" --gpus 2 --shards 4 -o "$tmp/multi"
expect 0 '-T 2 -safe' "${fit[@]}" --shards 2 --dry-run
expect 2 'fresh --out-dir' "${fit[@]}" -o "$tmp/multi"
expect 2 'only 2 visible' "${fit[@]}" --gpus 4 -o "$tmp/bad"
expect 2 'only 1 visible' env CUDA_VISIBLE_DEVICES=2 "${fit[@]}" --gpus 2 --dry-run
expect 2 'repeated' env CUDA_VISIBLE_DEVICES=3,3 "${fit[@]}" --dry-run
expect 2 'disabled' env CUDA_VISIBLE_DEVICES= "${fit[@]}" --dry-run
expect 2 'at least one shard' "${fit[@]}" --gpus 2 --shards 1 --dry-run
expect 2 'SIMD packet' "${fit[@]}" --threads 1 --shards 2 --dry-run
expect 2 'Invalid --mem' "${fit[@]}" --mem 4GB --dry-run
expect 2 'Invalid --mem' "${fit[@]}" --mem 101% --dry-run
expect 2 'LG+C60+G4' "${fit[@]}" --model MFP --dry-run
expect 2 'Unsupported' "${fit[@]}" --dry-run -- -m GTR
expect 2 'Expected exactly one' "$cli" nni -s "$aln" -t "$tree" --fit-report "$tree" --dry-run
printf 'Gamma shape alpha: 0.5\nGamma shape alpha: 0.6\n' > "$tmp/ambiguous.iqtree"
expect 2 'Expected exactly one' "$cli" nni -s "$aln" -t "$tree" --fit-report "$tmp/ambiguous.iqtree" --dry-run
expect 2 'positive fitted' "$cli" nni -s "$aln" -t "$tree" --alpha 0 --dry-run
expect 2 'fitted alpha' "$cli" nni -s "$aln" -t "$tree" --dry-run
expect 2 'Alignment' "$cli" search -s "$tmp/missing" --dry-run
expect 2 'Validated search' "$cli" search -s "$aln" --gpus 2 --dry-run
expect 2 'positive integer' "$cli" search -s "$aln" --dry-run -- -n 0
expect 3 'Switched to CPU' env SCENARIO=fallback "${fit[@]}" -o "$tmp/fallback"
expect 37 'status 37' env SCENARIO=fail "${fit[@]}" -o "$tmp/failed"
expect 4 'No resident plan' env SCENARIO=cpu "${fit[@]}" -o "$tmp/cpu"
expect 4 'No shard on device 1' env SCENARIO=wrong_device "${fit[@]}" --gpus 2 -o "$tmp/wrong-device"
expect 4 'Missing or empty' env SCENARIO=missing "${fit[@]}" -o "$tmp/no-sitelh"
expect 1 'SHA-256 mismatch' tests/smoke_test.sh --out-dir "$tmp/hash" --expected-sitelh-sha "$(printf '%064d' 0)"
echo "PASS: $checks CLI checks using mock programs (no GPU execution)."
