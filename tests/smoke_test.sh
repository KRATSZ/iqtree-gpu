#!/usr/bin/env bash
# End-to-end smoke test. Only --dry-run can run without CUDA.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
usage() {
    cat <<'HELP'
Usage: tests/smoke_test.sh [options]
Fit the bundled 97-taxon, 2,048-site protein example on one GPU.

  --bin FILE            Patched iqtree3 executable (or IQTREE_GPU_BIN)
  --container IMAGE     Use a local Docker image with the iqtree-gpu entrypoint
  --alignment FILE      Replace the bundled alignment (also pass --tree)
  --tree FILE           Matching Newick guide (also pass --alignment)
  --out-dir DIR         Keep results here (default new temporary directory)
  --expected-sitelh-sha HEX
                        Check the fit/run.sitelh SHA-256 against a reference
  --full                Add NNI and one search iteration, not a full inference
  --dry-run             Preview commands without Docker, GPU or output files
  -h, --help            Show this help
HELP
}
die() { echo "smoke_test: $*" >&2; exit 1; }

alignment='' tree='' out='' expected='' image='' dry=0 full=0
while (($#)); do
    case $1 in
        -h|--help) usage; exit 0 ;;
        --dry-run) dry=1 ;;
        --full) full=1 ;;
        --bin|--container|--alignment|--tree|--out-dir|--expected-sitelh-sha)
            [[ -n ${2:-} && $2 != -* ]] || die "$1 needs a value. See --help."
            case $1 in
                --bin) export IQTREE_GPU_BIN=$2 ;;
                --container) image=$2 ;;
                --alignment) alignment=$2 ;;
                --tree) tree=$2 ;;
                --out-dir) out=$2 ;;
                --expected-sitelh-sha) expected=$2 ;;
            esac
            shift ;;
        *) die "Unknown option $1. See --help." ;;
    esac
    shift
done
if [[ -z $alignment && -z $tree ]]; then
    alignment=$root/tests/data/simion-2048.fa
    tree=$root/tests/data/guide.treefile
elif [[ -z $alignment || -z $tree ]]; then
    die 'For custom inputs, supply both --alignment FILE and --tree FILE.'
fi
for file in "$alignment" "$tree"; do
    [[ -f $file && -r $file && -s $file ]] || die "Missing or unreadable input: $file"
done
[[ -z $expected || $expected =~ ^[[:xdigit:]]{64}$ ]] || die 'Expected 64 hex digits for --expected-sitelh-sha.'
[[ -z $image || -z ${IQTREE_GPU_BIN:-} ]] || die 'Choose --container or a local --bin/IQTREE_GPU_BIN, not both.'
if ((dry)); then
    out=${out:-smoke-preview}
    echo 'Preview only. No IQ-TREE execution or result checks.'
elif [[ -z $out ]]; then
    out=$(mktemp -d "${TMPDIR:-/tmp}/iqtree-gpu-smoke.XXXXXXXX")
else
    mkdir -p -- "$out"
fi
printf 'Smoke output: %s\n' "$out"

cmd=("$root/scripts/iqtree-gpu")
run_dir=$out
if [[ -n $image ]]; then
    # Expose just these inputs and a writable results directory to Docker.
    if ((!dry)); then command -v docker >/dev/null || die 'Docker is required for --container.'; fi
    if [[ $alignment != /* ]]; then alignment=$PWD/$alignment; fi
    if [[ $tree != /* ]]; then tree=$PWD/$tree; fi
    if [[ $out != /* ]]; then out=$PWD/$out; fi
    gpu=1
    if [[ -n ${CUDA_VISIBLE_DEVICES+x} ]]; then
        first=${CUDA_VISIBLE_DEVICES%%,*}
        [[ $first =~ ^([0-9]+|GPU-[[:alnum:]-]+)$ ]] || die 'Docker needs a visible GPU index or GPU UUID.'
        gpu=device=$first
    fi
    cmd=(docker run --rm --gpus "$gpu" --user "$(id -u):$(id -g)"
        -v "$alignment:/input/${alignment##*/}:ro" -v "$tree:/guide/${tree##*/}:ro" -v "$out:/results" "$image")
    alignment=/input/${alignment##*/}
    tree=/guide/${tree##*/}
    run_dir=/results
elif [[ -z ${IQTREE_GPU_BIN:-} ]] && command -v iqtree-gpu >/dev/null; then
    cmd=(iqtree-gpu)
fi

run_phase() {
    local phase=$1
    shift
    local dir=$out/$phase
    local -a args
    args=("$phase" -s "$alignment" -o "$run_dir/$phase")
    if ((dry)); then
        if [[ -n $image ]]; then
            printf '%q ' "${cmd[@]}" "${args[@]}" "$@"
            printf '\n'
        else
            "${cmd[@]}" "${args[@]}" --dry-run "$@"
        fi
        return
    fi
    "${cmd[@]}" "${args[@]}" "$@"
    local suffix
    for suffix in log iqtree treefile gpu.log; do
        [[ -s $dir/run.$suffix ]] || die "Missing or empty $dir/run.$suffix"
    done
    local transcript=$dir/run.gpu.log
    if grep -qF IQTREE_RESIDENT_FALLBACK "$transcript"; then die "CPU fallback in $transcript"; fi
    grep -Eq 'IQTREE_RESIDENT_PLAN .*devices=1([[:space:]]|$)' "$transcript" || die "No one-GPU plan in $transcript"
    grep -q 'IQTREE_RESIDENT_SHARD id=0 device=0' "$transcript" || die "No first GPU shard in $transcript"
    case $phase in
        fit) [[ -s $dir/run.sitelh ]] || die 'Missing fit/run.sitelh' ;;
        nni) grep -q IQTREE_ROUND_END "$transcript" || die 'NNI did not finish' ;;
        search) grep -q IQTREE_SEARCH_ITER "$transcript" || die 'No search iteration recorded' ;;
    esac
    echo "PASS: $phase"
}

run_phase fit -t "$tree"
if ((!dry)) && [[ -n $expected ]]; then
    if command -v sha256sum >/dev/null; then
        checksum=$(sha256sum < "$out/fit/run.sitelh")
    else
        checksum=$(shasum -a 256 < "$out/fit/run.sitelh")
    fi
    [[ ${checksum%% *} == "$(tr '[:upper:]' '[:lower:]' <<< "$expected")" ]] ||
        die "fit/run.sitelh SHA-256 mismatch. Got ${checksum%% *}."
    echo 'PASS: site likelihood SHA-256'
fi
if ((full)); then
    if ((dry)); then
        echo 'NNI preview uses the input guide and an example alpha. A real run reads both from fit.'
        run_phase nni -t "$tree" --alpha 0.5
    else
        run_phase nni -t "$run_dir/fit/run.treefile" --fit-report "$run_dir/fit/run.iqtree"
    fi
    run_phase search --trace -- -n 1 --ninit 1
fi
