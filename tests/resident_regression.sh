#!/usr/bin/env bash
# Strict comparison of the IQ-TREE 3.1.4 resident CUDA paths. No scheduler calls.
set -euo pipefail
export LC_ALL=C

usage() {
    cat <<'HELP'
Usage: tests/resident_regression.sh --bin PATH --alignment FILE --guide-tree FILE [options]

Required inputs (or set IQTREE_BIN, IQTREE_ALIGNMENT, IQTREE_GUIDE_TREE)
  --bin PATH         CUDA-enabled iqtree3 from the resident patch series
  --alignment FILE   Unpartitioned AA alignment for LG+C60+G4
  --guide-tree FILE  Fixed topology for the fit

Options
  --gpus N           Allocated GPUs (default 1). Use only the first two if N >= 2.
                     Respect CUDA_VISIBLE_DEVICES, including scheduler GPU IDs.
  --shards-list CSV  Default 1,4 on one GPU or 1,2,4 on two. Run 1 first
                     even when omitted. Normally -T equals the shard count.
  --also-t2          Add the four-shard -T 2 case when 4 is selected.
  --mem SIZE         IQ-TREE --mem value (default 76G, choose for host RAM).
                     IQTREE_RESIDENT_DEVICE_BUDGET_MIB still limits each GPU.
  --nni-tree FILE    Add gpu-local NNI using this fixed starting tree.
  --alpha VALUE      Add NNI with a fixed positive alpha. When either NNI option
                     is missing, use the single-shard fit tree or fitted alpha.
  --search-smoke     Add one single-GPU search (-n 1 --ninit 1) with trace checks.
  --out-dir DIR      Parent of a new unique results directory (default .).
  --dry-run          Print the plan without checking files, writing or running IQ-TREE.
  -h, --help         Show this help.

Each fit/NNI phase has its own single-GPU reference. Compare both printed
scores and SHA-256 of run.treefile and run.sitelh exactly. A fallback, missing
GPU evidence, failed command or mismatch fails the suite. Search is trace-only
with respect to equivalence. Exit 0 for PASS, 1 for FAIL, 2 for invalid input.

Example:
  tests/resident_regression.sh --bin ./build/iqtree3 --alignment data.fa \
    --guide-tree guide.tree --gpus 2 --also-t2 --nni-tree start.tree \
    --alpha 0.5902 --search-smoke
HELP
}
die() { printf 'ERROR: %s\n' "$*" >&2; exit 2; }

bin=${IQTREE_BIN:-}
alignment=${IQTREE_ALIGNMENT:-}
guide=${IQTREE_GUIDE_TREE:-}
gpus=1 shards_list= mem=76G parent=. nni_tree= alpha=
nni=0 search=0 dry=0 also_t2=0
while (($#)); do
    case $1 in
        -h|--help) usage; exit 0 ;;
        --dry-run) dry=1 ;;
        --search-smoke) search=1 ;;
        --also-t2) also_t2=1 ;;
        --bin|--alignment|--guide-tree|--nni-tree|--alpha|--gpus|--shards-list|--mem|--out-dir)
            [[ -n ${2:-} && $2 != --* ]] || die "Missing value for $1"
            case $1 in
                --bin) bin=$2 ;;
                --alignment) alignment=$2 ;;
                --guide-tree) guide=$2 ;;
                --nni-tree) nni_tree=$2; nni=1 ;;
                --alpha) alpha=$2; nni=1 ;;
                --gpus) gpus=$2 ;;
                --shards-list) shards_list=$2 ;;
                --mem) mem=$2 ;;
                --out-dir) parent=$2 ;;
            esac
            shift ;;
        *) die "Unknown option $1 (see --help)" ;;
    esac
    shift
done
[[ -n $bin && -n $alignment && -n $guide ]] || die 'Need --bin, --alignment and --guide-tree (see --help)'
[[ $gpus =~ ^[1-9][0-9]*$ ]] || die '--gpus must be a positive integer'
if [[ $gpus == 1 ]]; then
    shards_list=${shards_list:-1,4}
else
    shards_list=${shards_list:-1,2,4}
fi
[[ $shards_list =~ ^[124](,[124])*$ ]] || die '--shards-list must contain comma-separated 1,2,4'
[[ $mem =~ ^[0-9]+([.][0-9]+)?[GM%]?$ ]] || die 'Invalid --mem (e.g. 76G, 512M, 50%)'
case $mem in
    *[GM]) ;;
    *%) awk -v m="${mem%\%}" 'BEGIN {exit (m+0 > 100)}' || die '--mem percentage exceeds 100%' ;;
    *) awk -v m="$mem" 'BEGIN {exit (m+0 > 1)}' || die '--mem above 1 needs G, M or %' ;;
esac
valid_alpha() {
    [[ $1 =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$ ]] &&
        awk -v a="$1" 'BEGIN { exit !(a+0 > 0 && a+0 < 1e308) }'
}
[[ -z $alpha ]] || valid_alpha "$alpha" || die 'Invalid --alpha'
# Never expand a scheduler mask. CUDA renumbers visible devices starting at 0.
mask=${CUDA_VISIBLE_DEVICES-0,1}
[[ -n $mask && $mask != *[[:space:]]* ]] || die 'Empty or invalid CUDA_VISIBLE_DEVICES'
IFS=, read -r first second rest <<< "$mask"
[[ -n $first && $first != -1 ]] || die 'No first visible GPU'
if [[ $gpus != 1 && $shards_list == *[24]* ]]; then
    [[ -n $second && $second != -1 && $second != "$first" ]] || die 'Need two distinct visible GPUs'
fi

if ((dry)); then
    out="$parent/resident.DRY-RUN"
else
    [[ -f $bin && -x $bin ]] || die "Not executable: $bin"
    [[ $bin == */* ]] || bin="./$bin"
    for file in "$alignment" "$guide" "${nni_tree:-$guide}"; do
        [[ -f $file && -s $file && -r $file ]] || die "Missing or empty input: $file"
    done
    if command -v sha256sum >/dev/null; then
        hash_cmd=(sha256sum)
    elif command -v shasum >/dev/null; then
        hash_cmd=(shasum -a 256)
    else
        die 'Need sha256sum or shasum'
    fi
    mkdir -p -- "$parent"
    out=$(mktemp -d "$parent/resident.XXXXXXXX")
    printf 'Results: %s\n' "$out"
fi

# Prevent an inherited benchmark mode, fault injection or step limit from
# changing what is exercised. Preserve device budget and scheduler settings.
unset IQTREE_NNI_B1 IQTREE_NNI_ROUND IQTREE_NNI_ROUND_STEPS IQTREE_NNI_ROUND_SLOTS
unset IQTREE_NNI_ROUND_FAULT IQTREE_NNI_ROUND_BOUNDARY IQTREE_RESIDENT_FIXED_FIT
unset IQTREE_RESIDENT_SEARCH IQTREE_SEARCH_TRACE IQTREE_LH_BENCH_REPEATS

# Check every layout, including a re-bind. stderr carries CUDA markers and
# stdout carries scores. Read both in case the executable redirects messages.
check_log() {
    awk -v phase="$1" -v shards="$2" -v devices="$3" '
    function fail(why) { print "  " why > "/dev/stderr"; failed=1 }
    function field(name, i) {
        for (i=2; i<=NF; i++)
            if (index($i, name "=")==1) return substr($i, length(name)+2)
        return ""
    }
    function finish_layout() {
        if (n != shards || distinct != devices || offset != stride)
            fail("incomplete shard layout or wrong device count")
    }
    function number(s) {
        return s ~ /^[-+]?([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][-+]?[0-9]+)?$/
    }
    /IQTREE_RESIDENT_FALLBACK|IQTREE_ROUND_RECOVERY|IQTREE_CUDA(_MIXTURE)?_FALLBACK/ {
        fail("CUDA fallback or CPU recovery")
    }
    $1=="IQTREE_RESIDENT_PLAN" {
        if (plans) finish_layout()
        plans++
        n=distinct=offset=0
        stride=field("stride"); slots=field("slots")
        if (field("devices")!=devices || stride !~ /^[1-9][0-9]*$/ || slots !~ /^[1-9][0-9]*$/)
            fail("unexpected PLAN")
    }
    $1=="IQTREE_RESIDENT_SHARD" {
        d=field("device"); s=field("stride"); p=field("patterns")
        if (!plans || field("id") !~ /^[0-9]+$/ || field("id")+0!=n ||
            d !~ /^[0-9]+$/ || d+0>=devices || field("begin") !~ /^[0-9]+$/ ||
            field("begin")+0!=offset || s !~ /^[1-9][0-9]*$/ || p !~ /^[1-9][0-9]*$/ ||
            p+0>s+0 || (n<shards-1 && p!=s) || field("slots")!=slots)
            fail("invalid SHARD id, range or device")
        if (!seen[plans,d]++) distinct++
        offset+=s
        n++
    }
    $1=="IQTREE_CUDA_MIXTURE_STATS" {
        if (field("errors")!="0") fail("CUDA mixture errors")
        if (field("prune") ~ /^[1-9][0-9]*$/) pruned=1
    }
    $1=="IQTREE_ROUND_BEGIN" && field("mode")=="gpu-local" { local_round=1 }
    $1=="IQTREE_ROUND_END" && number(field("logl")) { round_end=1 }
    $1=="IQTREE_SEARCH_NNI_BEGIN" {
        calls++
        call=field("call")
        if (open_call || call !~ /^[1-9][0-9]*$/ || call+0!=calls) fail("unexpected NNI_BEGIN")
        open_call=call
    }
    $1=="IQTREE_SEARCH_NNI_END" {
        if (!open_call || field("call")!=open_call || !number(field("score"))) fail("unmatched NNI_END")
        open_call=0
    }
    $1=="IQTREE_SEARCH_ITER" && field("iteration")=="1" && number(field("current")) { iter=1 }
    /Optimal log-likelihood:/ { optimal=$NF }
    /BEST SCORE FOUND[[:space:]]*:/ { best=$NF }
    END {
        if (!plans) fail("missing IQTREE_RESIDENT_PLAN")
        else finish_layout()
        if (!pruned) fail("missing successful CUDA pruning evidence")
        if (!number(best)) fail("missing or invalid final score")
        if (phase!="search" && !number(optimal)) fail("missing or invalid optimal log-likelihood")
        if (phase=="nni" && !(local_round && round_end)) fail("missing gpu-local NNI round")
        if (phase=="search" && (!calls || open_call || !iter)) fail("missing or incomplete search trace")
        if (failed) exit 1
        print (optimal=="" ? "-" : optimal), best
    }' "$4" "$5"
}

hash_file() { "${hash_cmd[@]}" < "$1" | awk '{print $1}'; }
passed=0 failed=0
failure() {
    printf 'FAIL %s  %s\n' "$1" "$2" >&2
    failed=$((failed+1))
}

run_case() {
    local phase=$1 sh=$2 threads=$3 visible=$first devices=1 rc=0
    local name="$phase-sh$sh-t$threads" dir scores tree_sha site_sha result
    dir="$out/$name"
    if [[ $gpus != 1 && $sh != 1 ]]; then
        devices=2
        visible="$first,$second"
    fi
    local -a env_args args
    env_args=("CUDA_VISIBLE_DEVICES=$visible" IQTREE_LIKELIHOOD_BACKEND=cuda
              IQTREE_CUDA_TRACE=1 "IQTREE_RESIDENT_SHARDS=$sh")
    args=(-s "$alignment" -st AA -m LG+C60+G4 -T "$threads" -safe --mem "$mem"
          -seed 4090 -wsl --prefix "$dir/run")
    case $phase in
        fit)
            env_args+=(IQTREE_RESIDENT_FIXED_FIT=1)
            args+=(-te "$guide" -n 0) ;;
        nni)
            env_args+=(IQTREE_RESIDENT_FIXED_FIT=1 IQTREE_NNI_ROUND=gpu-local)
            args+=(-te "$nni_tree" -a "$alpha" -blfix -n 0) ;;
        search)
            env_args+=(IQTREE_RESIDENT_SEARCH=1 IQTREE_SEARCH_TRACE=1)
            args+=(-n 1 --ninit 1) ;;
    esac
    if ((dry)); then
        printf 'DRY-RUN %s  ' "$name"
        printf '%q ' env "${env_args[@]}" "$bin" "${args[@]}"
        printf '\n'
        return
    fi
    if [[ $sh != 1 && -z $reference ]]; then
        failure "$name" 'no valid reference, skipped'
        return
    fi
    mkdir -- "$dir"
    printf 'RUN  %s\n' "$name"
    env "${env_args[@]}" "$bin" "${args[@]}" >"$dir/stdout.log" 2>"$dir/stderr.log" || rc=$?
    printf '%s\n' "$rc" > "$dir/exit-code"
    if ((rc)); then
        failure "$name" "exit $rc (see $dir)"
        return
    fi
    if ! scores=$(check_log "$phase" "$sh" "$devices" "$dir/stderr.log" "$dir/stdout.log"); then
        failure "$name" "log checks (see $dir)"
        return
    fi
    if [[ ! -s $dir/run.treefile || ! -s $dir/run.sitelh ]] ||
       ! tree_sha=$(hash_file "$dir/run.treefile") || ! site_sha=$(hash_file "$dir/run.sitelh") ||
       [[ ! $tree_sha =~ ^[[:xdigit:]]{64}$ || ! $site_sha =~ ^[[:xdigit:]]{64}$ ]]; then
        failure "$name" 'missing, empty or unreadable treefile/sitelh'
        return
    fi
    result="$scores $tree_sha $site_sha"
    printf '%s\n' "$result" > "$dir/result.txt"
    if [[ $sh == 1 ]]; then
        reference=$result
    elif [[ $result != "$reference" ]]; then
        failure "$name" 'optimal, final score, tree or site SHA-256 mismatch'
        printf '  reference  %s\n  observed   %s\n' "$reference" "$result" >&2
        return
    fi
    printf 'PASS %s  %s\n' "$name" "$result"
    passed=$((passed+1))
}

run_phase() {
    reference=
    run_case "$1" 1 1
    if [[ ,$shards_list, == *,2,* ]]; then run_case "$1" 2 2; fi
    if [[ ,$shards_list, == *,4,* ]]; then
        if ((also_t2)); then run_case "$1" 4 2; fi
        run_case "$1" 4 4
    fi
}

run_phase fit
if ((nni)); then
    fit="$out/fit-sh1-t1/run"
    nni_tree=${nni_tree:-$fit.treefile}
    if [[ -z $alpha ]]; then
        if ((dry)); then
            alpha=FIT_ALPHA
        elif [[ -s $fit.iqtree ]]; then
            alpha=$(awk '/Gamma shape alpha:/ {print $NF; exit}' "$fit.iqtree")
        fi
    fi
    if ((dry)) || { [[ -n $reference ]] && valid_alpha "$alpha"; }; then
        run_phase nni
    else
        failure nni 'need a successful fit and a positive alpha (use --alpha if missing)'
    fi
fi
if ((search)); then run_case search 1 1; fi
if ((dry)); then
    printf 'DRY-RUN only. FIT_ALPHA denotes the value from the reference run.iqtree.\n'
    exit 0
fi
printf 'Summary: %d PASS, %d FAIL  %s\n' "$passed" "$failed" "$out"
if ((failed)); then exit 1; fi
