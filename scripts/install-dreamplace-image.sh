#!/usr/bin/env bash
set -euo pipefail

# Resumable installer for the official limbo018/dreamplace:cuda image.  The
# mirror is accepted only when it serves the pinned official manifest digest.
registry="${DREAMPLACE_REGISTRY:-docker.m.daocloud.io}"
repository="limbo018/dreamplace"
tag="cuda"
expected_manifest="6444ba47d5f160dd30e923aead7689984504f73c7c57ef8551cbe03c9f3b4c26"
work="${DREAMPLACE_IMAGE_WORKDIR:-/tmp/dreamplace-image}"
image_dir="$work/image"
manifest="$work/manifest.json"
archive="$work/dreamplace-cuda.tar"
mkdir -p "$image_dir"
token="$(curl --fail --location --retry 20 --retry-all-errors \
  "https://$registry/auth/token?service=$registry&scope=repository:$repository:pull" | \
  python3 -c 'import json,sys; print(json.load(sys.stdin)["token"])')"

actual_manifest=""
[[ -f "$manifest" ]] && actual_manifest="$(sha256sum "$manifest" | cut -d' ' -f1)"
if [[ "$actual_manifest" != "$expected_manifest" ]]; then
  curl --fail --location --retry 20 --retry-all-errors \
    --connect-timeout 20 --speed-time 60 --speed-limit 1024 \
    -H "Authorization: Bearer $token" \
    -H 'Accept: application/vnd.docker.distribution.manifest.v2+json' \
    -o "$manifest.part" "https://$registry/v2/$repository/manifests/$tag"
  actual_manifest="$(sha256sum "$manifest.part" | cut -d' ' -f1)"
  mv "$manifest.part" "$manifest"
fi
if [[ "$actual_manifest" != "$expected_manifest" ]]; then
  echo "Manifest digest mismatch: expected $expected_manifest, got $actual_manifest" >&2
  exit 2
fi

python3 - "$manifest" > "$work/blobs.txt" <<'PY'
import json, sys
manifest = json.load(open(sys.argv[1], encoding="utf-8"))
items = [manifest["config"], *manifest["layers"]]
for item in items:
    print(item["digest"], item["size"])
PY

download_blob() {
  local digest="$1" expected_size="$2" name="${1#sha256:}"
  local final="$image_dir/$name" part="$image_dir/$name.part"
  if [[ -f "$final" ]] && [[ "$(stat -c %s "$final")" == "$expected_size" ]] && \
     [[ "$(sha256sum "$final" | cut -d' ' -f1)" == "$name" ]]; then
    echo "cached $name"
    return
  fi
  rm -f "$final"
  curl --fail --location --retry 100 --retry-all-errors --retry-delay 2 \
    --connect-timeout 20 --speed-time 60 --speed-limit 1024 \
    -H "Authorization: Bearer $token" \
    --continue-at - --output "$part" \
    "https://$registry/v2/$repository/blobs/$digest"
  [[ "$(stat -c %s "$part")" == "$expected_size" ]]
  [[ "$(sha256sum "$part" | cut -d' ' -f1)" == "$name" ]]
  mv "$part" "$final"
  echo "verified $name"
}
export registry repository image_dir token
export -f download_blob
xargs -a "$work/blobs.txt" -n 2 -P "${DREAMPLACE_DOWNLOAD_JOBS:-4}" bash -c 'download_blob "$@"' _

cp "$manifest" "$image_dir/manifest.json"
printf 'Directory Transport Version: 1.1\n' > "$image_dir/version"
rm -f "$archive"
skopeo copy "dir:$image_dir" "docker-archive:$archive:limbo018/dreamplace:cuda"
docker load --input "$archive"
docker image inspect limbo018/dreamplace:cuda --format '{{index .RepoDigests 0}} {{.Id}}'
