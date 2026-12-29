#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
case ${1:-} in
    -h|--help)
        cat <<'HELP'
Usage: containers/build.sh [--dry-run] [docker build options]
Build iqtree-gpu:local for CUDA 12.4.1 and SM 80, 86 and 89 (four build jobs).
Example: containers/build.sh --build-arg 'CMAKE_CUDA_ARCHITECTURES=80;89' --build-arg JOBS=2
Override both CUDA_VERSION and CMAKE_CUDA_ARCHITECTURES for newer GPUs.
HELP
        exit 0 ;;
    --dry-run) dry=1; shift ;;
    *) dry=0 ;;
esac
cmd=(docker build -t iqtree-gpu:local -f "$root/containers/Dockerfile" "$@" "$root")
if ((dry)); then printf '%q ' "${cmd[@]}"; printf '\n'; exit 0; fi
command -v docker >/dev/null || { echo 'Install Docker or use scripts/install_resident.sh.' >&2; exit 1; }
exec "${cmd[@]}"
