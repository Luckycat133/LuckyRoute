#!/usr/bin/env bash
# Prepare separate anonymous source bundles locally. Never upload or edit docs/.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PAPER="${ROOT}/docs/paper"
if [[ $# -gt 1 ]]; then echo "Usage: $0 [output-directory]" >&2; exit 2; fi
mkdir -p "${1:-${ROOT}/dist}"
OUT="$(cd "${1:-${ROOT}/dist}" && pwd)"
WORK="$(mktemp -d "${OUT}/.luckyroute-bundle.XXXXXX")"
trap 'rm -rf "${WORK}"' EXIT

compile_source() {
  local path="$1" name="$2"
  (cd "${path}" && tectonic --keep-logs --keep-intermediates "${name}.tex")
  test -s "${path}/${name}.pdf" && test -s "${path}/${name}.log" || return 1
  grep -qF '\bibitem' "${path}/${name}.bbl"
  if grep -Ei 'undefined (references|citations|control sequence)|[Ww]arning: (Citation|Reference).*undefined|Missing character|multiply defined' "${path}/${name}.log"; then
    echo "Incomplete TeX output for ${name}" >&2
    return 1
  fi
}

build_bundle() {
  local name="$1" variant="$2"
  local stage="${WORK}/${variant}" build="${WORK}/build-${variant}" verify="${WORK}/verify-${variant}"
  local archive="${WORK}/luckyroute-${variant}-source.tar.gz"
  mkdir -p "${stage}" "${build}" "${verify}"
  for src in "${name}.tex" preamble.tex evidence.tex references.bib; do
    cp "${PAPER}/${src}" "${stage}/"
  done
  if [[ "${variant}" == main ]]; then
    cp "${PAPER}/related_work.tex" "${stage}/"
    mkdir -p "${stage}/figures"
    cp "${PAPER}"/figures/verification_{prefix,placement,effects}.pdf "${stage}/figures/"
  else
    cp "${PAPER}/appendix.tex" "${stage}/"
  fi
  cp -R "${stage}/." "${build}/"
  compile_source "${build}" "${name}"
  cp "${build}/${name}.bbl" "${stage}/"
  # Only the allowlisted inputs go into the archive. Strip owner, host,
  # time, filesystem attributes and compression metadata.
  python3 - "${stage}" "${archive}" <<'PY'
import gzip
import io
from pathlib import Path
import sys
import tarfile

root = Path(sys.argv[1])
with open(sys.argv[2], "wb") as out, gzip.GzipFile(filename="", mode="wb", fileobj=out, mtime=0) as stream:
    with tarfile.open(fileobj=stream, mode="w|", format=tarfile.USTAR_FORMAT) as tar:
        for path in sorted(root.rglob("*")):
            if path.is_dir() or path.name.startswith("."):
                continue
            data = path.read_bytes()
            if any(prefix in data for prefix in (b"/Users/", b"/Volumes/", b"/home/", b"../")):
                raise SystemExit(f"Found nonportable reference in {path.name}")
            info = tarfile.TarInfo(path.relative_to(root).as_posix())
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
PY
  tar -xzf "${archive}" -C "${verify}"
  compile_source "${verify}" "${name}"
}

build_bundle luckyroute_paper main
build_bundle luckyroute_supplement supplement
for archive in "${WORK}"/*.tar.gz; do
  mv -f "${archive}" "${OUT}/"
  echo "Verified ${OUT}/${archive##*/}"
done
