#!/usr/bin/bash

set -e

base_url='https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.1.0'
packages=(
  Ascend-cann-toolkit_9.1.0_linux-aarch64.run
  Ascend-cann-910b-ops_9.1.0_linux-aarch64.run
  Ascend-cann-nnal_9.1.0_linux-aarch64.run
)
checksums=("${CANN_TOOLKIT_SHA256:-}" "${CANN_910B_OPS_SHA256:-}" "${CANN_NNAL_SHA256:-}")
for checksum in "${checksums[@]}"; do
  if [[ ! "$checksum" =~ ^[0-9a-fA-F]{64}$ ]]; then
    echo "Provide trusted SHA-256 values in CANN_TOOLKIT_SHA256, CANN_910B_OPS_SHA256 and CANN_NNAL_SHA256." >&2
    exit 1
  fi
done

download_dir=$(mktemp -d)
trap 'rm -rf -- "$download_dir"' EXIT
cd "$download_dir"
for i in "${!packages[@]}"; do
  package=${packages[i]}
  curl --fail --output "$package" "$base_url/$package"
  printf '%s  %s\n' "${checksums[i],,}" "$package" | sha256sum --check --strict -
done

chmod u+x -- "${packages[@]}"
"./${packages[0]}" --full --quiet --install-path=/usr/local/Ascend
source /usr/local/Ascend/ascend-toolkit/set_env.sh || exit 1
echo "toolkit install success"
"./${packages[1]}" --install --quiet --install-path=/usr/local/Ascend
echo "ops install success"
"./${packages[2]}" --install --quiet --install-path=/usr/local/Ascend
source /usr/local/Ascend/nnal/atb/set_env.sh || exit 1
echo "nnal install success"
