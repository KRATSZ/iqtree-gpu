#!/usr/bin/env bash
# Build the exact resident patch series in an isolated source tree.
set -euo pipefail
export LC_ALL=C
root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
url=https://codeload.github.com/iqtree/iqtree3/tar.gz/refs/tags/v3.1.4
digest=8bcba50d25263fb7e5d52d308f7d2a35545dd53f96e04cf44e6a0515be0f823b

usage() {
    cat <<'HELP'
Usage: scripts/install_resident.sh [options]
Build IQ-TREE 3.1.4 with resident patches 01-06 on Linux. No sudo.

  --prefix DIR        Install bin/iqtree3 and bin/iqtree-gpu here
                      (default $HOME/.local/iqtree-gpu)
  --build-dir DIR     Keep a fresh build subdirectory here (default temporary)
  --jobs N            Parallel build jobs (default 4, try 1 on small hosts)
  --cuda-arch LIST    CUDA codes, e.g. 80, 86, 89, 120 or '80;86;89'
                      (default detect via nvidia-smi)
  --eigen-dir DIR     Directory containing Eigen/Core (or EIGEN3_INCLUDE_DIR)
  --tarball FILE      Use a local v3.1.4 source archive instead of downloading
  --prepare-only      Verify and patch sources only, keep them without building
  --skip-deps-check   Skip compiler/toolchain preflight, never skip checksums
  --dry-run           Show the plan without downloading or writing files
  -h, --help          Show this help
HELP
}

die() { printf 'install_resident: %s\n' "$*" >&2; exit 1; }
need() { command -v "$1" >/dev/null || die "Missing $1. $2"; }

prefix=${HOME:-}/.local/iqtree-gpu
build_dir=
arch=
jobs=4
eigen=${EIGEN3_INCLUDE_DIR:-}
archive=
skip=0
prepare=0
dry=0
while (($#)); do
    case $1 in
        -h|--help) usage; exit 0 ;;
        --skip-deps-check) skip=1 ;;
        --prepare-only) prepare=1 ;;
        --dry-run) dry=1 ;;
        --prefix|--build-dir|--cuda-arch|--jobs|--eigen-dir|--tarball)
            [[ -n ${2:-} && $2 != --* ]] || die "$1 needs a value. See --help."
            case $1 in
                --prefix) prefix=$2 ;;
                --build-dir) build_dir=$2 ;;
                --cuda-arch) arch=$2 ;;
                --jobs) jobs=$2 ;;
                --eigen-dir) eigen=$2 ;;
                --tarball) archive=$2 ;;
            esac
            shift ;;
        *) die "Unknown option $1. See --help." ;;
    esac
    shift
done
[[ $jobs =~ ^[1-9][0-9]*$ ]] || die '--jobs must be a positive integer.'
arch_pattern='^[1-9][0-9]{1,2}(;[1-9][0-9]{1,2})*$'
[[ -z $arch || $arch =~ $arch_pattern ]] || die "Use --cuda-arch 80 or --cuda-arch '80;86;89'."
[[ -z $archive || ( -f $archive && -r $archive ) ]] || die "Cannot read tarball $archive."
[[ -x $root/scripts/iqtree-gpu && -f $root/patches/resident-source.sha256 ]] ||
    die 'Run the installer from a complete iqtree-gpu checkout.'

if ((dry)); then
    printf 'Source: %s\nSHA-256: %s\n' "${archive:-$url}" "$digest"
    printf 'Apply patches 01-06 in a new directory under %s and verify resident-source.sha256\n' \
        "${build_dir:-${TMPDIR:-/tmp}}"
    if ((!prepare)); then
        printf 'CMake + Ninja: iqtree3, CUDA %s, Eigen %s, jobs %s\n' "${arch:-auto}" "${eigen:-auto}" "$jobs"
        printf 'Install iqtree3 and iqtree-gpu in %s/bin\n' "$prefix"
    fi
    exit 0
fi

need tar 'Install tar and gzip.'
need gzip 'Install gzip to unpack the upstream archive.'
need patch 'Install patch.'
need sha256sum 'Install coreutils for SHA-256 checks.'
if [[ -z $archive ]]; then need curl 'Install curl and CA certificates, or use --tarball.'; fi

if ((!prepare)); then
    nvcc=${CUDACXX:-${CUDA_HOME:+$CUDA_HOME/bin/nvcc}}
    nvcc=${nvcc:-nvcc}
    if ((!skip)); then
        [[ $(uname -s) == Linux ]] || die 'The CUDA build requires Linux. Use --prepare-only for source verification.'
        need "$nvcc" 'Load the CUDA Toolkit (including nvcc), or set CUDACXX to its nvcc path.'
        need cmake 'Install CMake 3.18 or newer.'
        cmake --version | awk 'NR==1 {split($3,v,"."); exit !(v[1]>3 || (v[1]==3 && v[2]>=18))}' ||
            die 'Install CMake 3.18 or newer for CUDA architectures.'
        need ninja 'Install ninja-build or load a Ninja module.'
        need "${CC:-cc}" 'Install a C compiler (e.g. build-essential).'
        need "${CXX:-c++}" 'Install a C++17 compiler compatible with CUDA (e.g. GCC 9+).'
        for header in boost/version.hpp zlib.h; do
            if ! printf '#include <%s>\n' "$header" | "${CXX:-c++}" -E -x c++ - >/dev/null 2>&1; then
                die "Cannot include $header. Install libboost-dev and zlib1g-dev or load their modules. For CMake-only paths use --skip-deps-check."
            fi
        done
    fi
    nvcc=$(command -v "$nvcc") || die 'Cannot locate nvcc. Load CUDA Toolkit or set CUDACXX.'
    if [[ -z $eigen ]]; then
        for candidate in "${CONDA_PREFIX:-}/include/eigen3" /usr/local/include/eigen3 /usr/include/eigen3; do
            if [[ -f $candidate/Eigen/Core ]]; then eigen=$candidate; break; fi
        done
        if [[ -z $eigen ]] && command -v pkg-config >/dev/null; then
            eigen=$(pkg-config --variable=includedir eigen3 2>/dev/null || :)
        fi
    fi
    [[ -n $eigen && -f $eigen/Eigen/Core ]] ||
        die 'Eigen not found. Install libeigen3-dev or pass --eigen-dir /path/to/include/eigen3 (containing Eigen/Core).'
    eigen=$(cd -- "$eigen" && pwd -P)

    if [[ -z $arch ]]; then
        need nvidia-smi 'On a build host without GPUs use --cuda-arch 80 (or the target code).'
        arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader |
            awk -F. '{gsub(/[[:space:]]/, "")}
                /^[0-9]+\.[0-9]+$/ && !seen[$0]++ {printf "%s%s%s", sep, $1, $2; sep=";"}') ||
            die 'GPU detection failed. Pass --cuda-arch explicitly, e.g. 80 for A100.'
        [[ $arch =~ $arch_pattern ]] || die 'No compute capability detected. Pass --cuda-arch explicitly.'
    fi
    if ((!skip)) && codes=$("$nvcc" --list-gpu-code 2>/dev/null); then
        IFS=';' read -r -a targets <<< "$arch"
        for code in "${targets[@]}"; do
            grep -qx "sm_$code" <<< "$codes" ||
                die "This nvcc does not support sm_$code. Load a compatible CUDA Toolkit or change --cuda-arch."
        done
    fi
fi

# Never reuse a half-patched source tree or remove a caller-provided directory.
parent=${build_dir:-${TMPDIR:-/tmp}}
mkdir -p -- "$parent"
work=$(mktemp -d "$parent/iqtree-gpu.XXXXXXXX")
work=$(cd -- "$work" && pwd -P)
if [[ -z $build_dir && $prepare == 0 ]]; then
    trap 'rm -rf -- "$work"' EXIT
fi
printf 'Working directory: %s\n' "$work"
if [[ -z $archive ]]; then
    archive=$work/iqtree-3.1.4.tar.gz
    curl -fsSL --retry 3 --connect-timeout 20 "$url" -o "$archive" ||
        die "Download failed. Fetch $url on a connected machine and use --tarball FILE."
fi
actual=$(sha256sum < "$archive")
[[ ${actual%% *} == "$digest" ]] || die "IQ-TREE 3.1.4 SHA-256 mismatch. Download a fresh copy of $url."
printf 'IQ-TREE 3.1.4 archive SHA-256 OK\n'
mkdir "$work/source"
tar -xzf "$archive" --strip-components=1 -C "$work/source"
for number in 01 02 03 04 05 06; do
    files=("$root/patches/$number"-*.patch)
    [[ ${#files[@]} == 1 && -f ${files[0]} ]] || die "Expected one patches/$number-*.patch."
    printf 'Applying %s\n' "${files[0]##*/}"
    patch -t -N -F 0 -s -p1 -d "$work/source" < "${files[0]}" || die "Patch $number failed. Check the checkout."
done
(cd -- "$work" && sha256sum -c "$root/patches/resident-source.sha256") ||
    die 'Patched source verification failed. Restore a consistent patch series and manifest.'
if ((prepare)); then
    printf 'Verified source: %s/source\n' "$work"
    exit 0
fi

printf 'Building iqtree3 for CUDA %s with Eigen in %s\n' "$arch" "$eigen"
cmake -S "$work/source" -B "$work/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CUDA_ARCHITECTURES=$arch" \
    "-DCMAKE_CUDA_COMPILER=$nvcc" "-DEIGEN3_INCLUDE_DIR=$eigen" \
    -DUSE_CUDA=ON -DUSE_CMAPLE=OFF -DUSE_LSD2=OFF -DUSE_MUTSEL=OFF \
    -DCMAKE_CXX_FLAGS=-DIQTREE_BENCH_LIKELIHOOD ||
    die 'CMake failed. Check the compiler/CUDA modules, Eigen, Boost and zlib shown above.'
cmake --build "$work/build" --target iqtree3 -j "$jobs" ||
    die 'Build failed. Check the first compiler error. If memory ran out, retry with --jobs 1.'
"$work/build/iqtree3" --version
mkdir -p -- "$prefix/bin"
install -m 755 "$work/build/iqtree3" "$root/scripts/iqtree-gpu" "$prefix/bin/"
printf "Installed. Run these commands in your shell:\n  export PATH=%q:\"\$PATH\"\n  iqtree-gpu doctor\n" "$prefix/bin"
