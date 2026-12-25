#!/usr/bin/env bash
# Extract upstream SGLang target files from an Enroot container (or local checkout)
# and apply the verified Ascend 910C NPU patches (0001, 0002, 0003) into patches/sglang/.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PATCH_DIR="${REPO_ROOT}/patches/sglang"

CONTAINER="${SGLANG_CONTAINER:-sglang-ascend}"
ENROOT_BASE="${ENROOT_BASE:-/opt/enroot}"
ENROOT_TOOLS="${ENROOT_TOOLS:-/opt/enroot/tools}"
SGLANG_ROOT=""
CHECK_ONLY=0

usage() {
  cat <<'EOF'
Usage: scripts/prepare_patches.sh [OPTIONS]

Materialize patched SGLang Python files in patches/sglang/ required by Enroot bind mounts:
  - patches/sglang/expert_location_updater.py  (from 0001-fix-npu-eplb-zerocopy-chunk1.patch)
  - patches/sglang/eplb_manager.py             (from 0002-npu-eplb-tp-prewarm.patch)
  - patches/sglang/mla.py                      (from 0003-npu-hicache-mla-tp-dedup-broadcast.patch)

Options:
  --sglang-root <dir>   Read original files from a local SGLang repo/install root
                        (e.g. /sgl-workspace/sglang/python) instead of Enroot container.
  --container <name>    Enroot container name (default: $SGLANG_CONTAINER or sglang-ascend).
  --check               Dry-run verify that all patches apply cleanly without overwriting targets.
  -h, --help            Show this help message.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --sglang-root) SGLANG_ROOT="$2"; shift 2 ;;
    --container) CONTAINER="$2"; shift 2 ;;
    --check) CHECK_ONLY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

declare -a SPECS=(
  "sglang/srt/eplb/expert_location_updater.py|expert_location_updater.py|0001-fix-npu-eplb-zerocopy-chunk1.patch"
  "sglang/srt/eplb/eplb_manager.py|eplb_manager.py|0002-npu-eplb-tp-prewarm.patch"
  "sglang/srt/mem_cache/pool_host/mla.py|mla.py|0003-npu-hicache-mla-tp-dedup-broadcast.patch"
)

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

extract_from_source() {
  local rel_path="$1"
  local dst_file="$2"
  if [[ -n "${SGLANG_ROOT}" ]]; then
    local src="${SGLANG_ROOT}/${rel_path}"
    if [[ ! -f "${src}" ]]; then
      echo "ERROR: Original SGLang file not found: ${src}" >&2
      exit 1
    fi
    cp "${src}" "${dst_file}"
  else
    local enroot_bin="${ENROOT_TOOLS}/usr/bin/enroot"
    if [[ ! -x "${enroot_bin}" ]]; then
      enroot_bin="$(command -v enroot || true)"
    fi
    if [[ -z "${enroot_bin}" ]]; then
      echo "ERROR: enroot binary not found. Pass --sglang-root <path> or set ENROOT_TOOLS." >&2
      exit 1
    fi
    ENROOT_DATA_PATH="${ENROOT_DATA_PATH:-${ENROOT_BASE}/data}" \
    ENROOT_LIBRARY_PATH="${ENROOT_TOOLS}/usr/lib/enroot" \
    ENROOT_SYSCONF_PATH="${ENROOT_TOOLS}/etc/enroot" \
      "${enroot_bin}" start --root "${CONTAINER}" \
      /bin/cat "/sgl-workspace/sglang/python/${rel_path}" > "${dst_file}"
  fi
}

for spec in "${SPECS[@]}"; do
  IFS='|' read -r rel_path base_name patch_name <<< "${spec}"
  patch_file="${PATCH_DIR}/${patch_name}"
  if [[ ! -f "${patch_file}" ]]; then
    echo "ERROR: Missing patch file: ${patch_file}" >&2
    exit 1
  fi
  orig_tmp="${TMP_DIR}/${base_name}.orig"
  work_tmp="${TMP_DIR}/${base_name}"
  echo "[prepare_patches] Extracting ${rel_path} ..."
  extract_from_source "${rel_path}" "${orig_tmp}"
  cp "${orig_tmp}" "${work_tmp}"

  echo "[prepare_patches] Applying ${patch_name} ..."
  if [[ "${CHECK_ONLY}" -eq 1 ]]; then
    patch --dry-run --batch --forward -p0 "${work_tmp}" < "${patch_file}"
  else
    patch --batch --forward -p0 "${work_tmp}" < "${patch_file}"
    python3 -m py_compile "${work_tmp}"
    cp "${orig_tmp}" "${PATCH_DIR}/${base_name}.orig"
    cp "${work_tmp}" "${PATCH_DIR}/${base_name}"
    echo "[prepare_patches] Materialized ${PATCH_DIR}/${base_name} (syntax OK)"
  fi
done

echo "[prepare_patches] All 3 SGLang NPU patches verified successfully."
