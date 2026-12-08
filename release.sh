#!/usr/bin/env bash
# Auto-release openfluke/welvet for the current scorecard version.
#
# What it does:
#   1. Read version from ./README.md (scorecard)
#   2. Smoke-build the Go module (optional skip)
#   3. Commit engine source if dirty (nested w2a / book / apps stay gitignored)
#   4. Push main → origin
#   5. Tag + GitHub Release (create or update)
#
# Usage:
#   ./release.sh                 # full release
#   ./release.sh --dry-run       # generate notes + smoke; no git/publishing
#   ./release.sh --notes-only    # render release Markdown only
#   ./release.sh --no-push       # commit locally, skip push/release
#   ./release.sh --skip-build    # skip go build smoke
#   ./release.sh --retag         # force-move existing tag to HEAD + refresh release
#
# Sibling releases (optional, after this one):
#   cd w2a && ./release.sh                 # suite logs
#   cd openfluke.github.io && ./release.sh # feature book PDF
#
# Needs: git, go, and either gh (authenticated) or GITHUB_TOKEN.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

REPO_SLUG="openfluke/welvet"
API="https://api.github.com/repos/${REPO_SLUG}"

DRY_RUN=0
NO_PUSH=0
SKIP_BUILD=0
RETAG=0
NOTES_ONLY=0

for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    --notes-only) NOTES_ONLY=1 ;;
    --no-push) NO_PUSH=1 ;;
    --skip-build) SKIP_BUILD=1 ;;
    --retag) RETAG=1 ;;
    -h|--help)
      sed -n '2,29p' "$0"
      exit 0
      ;;
    *)
      echo "unknown flag: $arg" >&2
      exit 2
      ;;
  esac
done

# ---------------------------------------------------------------------------
# Version from README.md scorecard
# ---------------------------------------------------------------------------
read_version() {
  python3 - <<'PY'
from pathlib import Path
import re
text = Path("README.md").read_text(encoding="utf-8")

ver = None
m = re.search(r"\|\s*\*\*Version\*\*\s*\|\s*\*\*(v[\d.]+)\*\*", text)
if m:
    ver = m.group(1)

earned = None
m = re.search(r"\*\*(\d+(?:\.\d+)?)\s*/\s*100\*\*\s*pts", text)
if m:
    earned = float(m.group(1))

if earned is None and ver:
    if ver.startswith("v1."):
        earned = 100.0
    elif ver.startswith("v0."):
        # v0.95 / v0.95.1 → scorecard major from first component after v0.
        head = ver[3:].split(".", 1)[0]
        earned = float(head)

if ver is None:
    if earned is None:
        raise SystemExit("could not parse Welvet version from README.md")
    ver = "v1.0" if earned >= 100 else f"v0.{int(round(earned)):02d}"

if earned is None:
    raise SystemExit("could not parse Welvet scorecard points from README.md")

print(f"{ver} {earned}")
PY
}

have_gh() { command -v gh >/dev/null 2>&1; }

token() {
  if [[ -n "${GITHUB_TOKEN:-}" ]]; then
    echo "$GITHUB_TOKEN"
  elif [[ -n "${GH_TOKEN:-}" ]]; then
    echo "$GH_TOKEN"
  else
    echo ""
  fi
}

need_publish_tools() {
  if have_gh; then
    return 0
  fi
  if [[ -n "$(token)" ]]; then
    return 0
  fi
  echo "ERROR: need GitHub CLI (gh) or GITHUB_TOKEN to publish a release." >&2
  echo "  install: https://cli.github.com/  then  gh auth login" >&2
  echo "  or:      export GITHUB_TOKEN=ghp_…" >&2
  exit 1
}

smoke_build() {
  echo "→ go build (engine packages smoke)…"
  # Explicit roots — apps/w2a/book may exist on disk but are gitignored / not engine.
  # Module deps resolve from the proxy (webgpu / go-sentencepiece) — no local replaces.
  local roots=(
    . ./core/... ./weights/... ./quant/... ./simd/... ./webgpu/... ./tiling/...
    ./architecture/... ./layers/... ./runtime/... ./systems/... ./model/...
    ./fusedgpu/... ./stub/...
  )
  if ! go build "${roots[@]}"; then
    echo "ERROR: go build failed. Fix compile errors or pass --skip-build." >&2
    exit 1
  fi
  echo "→ build OK"
}

release_exists() {
  local tag="$1"
  if have_gh; then
    gh release view "$tag" --repo "$REPO_SLUG" >/dev/null 2>&1
  else
    local code
    code=$(curl -sS -o /dev/null -w "%{http_code}" \
      -H "Authorization: Bearer $(token)" \
      -H "Accept: application/vnd.github+json" \
      "${API}/releases/tags/${tag}")
    [[ "$code" == "200" ]]
  fi
}

# A quoted Python heredoc keeps Markdown backticks literal on macOS Bash 3.2.
# Render before any git mutation, including --dry-run, so quoting is validated.
write_release_notes() {
  local tag="$1"
  local earned="$2"
  local destination="$3"
  python3 - "$tag" "$earned" "$destination" <<'PY_NOTES'
from pathlib import Path
import sys
body = r"""## Welvet @VERSION@

Pure Go AI engine — scorecard **@EARNED@/100** → **@VERSION@**.

### Module
```bash
go get github.com/openfluke/welvet@@VERSION@
```

### What's new in v1.8.2
- **Windows amd64 OpenCL**: bundled `native/opencl/windows_amd64/libwelvet_opencl.dll`, `nativeopencl` artifact discovery on `windows/amd64`, and `accel` OpenCL probe for desktop GPUs.
- Pin remains **welvet.opencl 0.79** (model ABI **1**).

### From v1.8.1
- **Windows ARM64 OpenCL**: bundled `native/opencl/windows_arm64/libwelvet_opencl.dll`, `nativeopencl` cgo on `windows/arm64`, and `accel` OpenCL availability on Snapdragon-class hosts.
- **[installation.md](installation.md)**: cross-platform “install with Go” reference, effort tiers, OpenCL/QNN sections, Intel Mac note.

### From v1.8.0
- Minor: **OpenCL GPU integration** through `nativeopencl` — explicit model sessions and opt-in JSON/Exec.Backend routing, no CPU fallback.
- Bundled **welvet.opencl 0.79** (model ABI **1**) for Linux x86_64 and Android x86/x86_64/arm64-v8a.
- `-tags welvet_opencl` disables the linked CPU sibling binding.

### From v1.7.4
- Patch: root `doc.go` (`package welvet`) with keyword-rich docs so [pkg.go.dev](https://pkg.go.dev/github.com/openfluke/welvet) indexes the module for AI engine / neural network / quantization / GPU·NPU search
- Go engine board remains **100/100**
- Independent pins unchanged: **welvet.cpp 0.67**, **welvet.qnn 1.1.0**, **welvet.metal 0.71**, **welvet.mlx 1.0.0**, **welvet.cuda 0.79**, **welvet.rocm 0.79**, **welvet.vulkan 0.79.1**

### From v1.7.3
- Patch: `runtime/accel` — process-wide `Ensure` / `EnableRouting` for Cuda / Metal / ROCm / Vulkan, plus `Probe` for polyglot CABI/Python

### From v1.7.2
- Patch: refresh `native/qnn/android_arm64/libwelvet_qnn.so` to a **QAIRT-built** HTP binary (pin still **welvet.qnn 1.1.0**)

### From v1.7.1
- Patch: bundled **welvet.qnn 1.1.0** — Android arm64-v8a `libwelvet_qnn.so` under `native/qnn/android_arm64/` (API 28+), beside Windows ARM64
- Go `nativeqnn` builds on `cgo && (windows/arm64 || android/arm64)`

### From v1.7.0
- **Apple MLX GPU integration** through Go's `nativemlx` package (`BackendMLX` / `PreferMLX`)
- User-owned `SyncToMLX` / `SyncFromMLX`; forward-only Dense prepare/exec + Softmax / RMSNorm / LayerNorm / Sequential (and capped siblings)
- Bundled **welvet.mlx 1.0.0** (`native/mlx/darwin_arm64/libwelvet_mlx.dylib`); runtime needs Homebrew **mlx** / Metal GPU (no CPU fallback)

### From v1.6.1
- Patch: bundled **welvet.vulkan 0.79.1** — Android arm64-v8a + x86_64 `libwelvet_vulkan.so` under `native/vulkan/android_*` (API 28+), beside Linux x86_64

### From v1.6.0
- **Vulkan GPU integration** through Go's `nativevulkan` package
- Mount supported Go layers / Stack / Parallel / Grid, run repeated `Forward` / `TrainMSE`, then explicitly `SyncToGo()` before saving through Go
- Bundled **welvet.vulkan** (model ABI **1**); JSON/Exec.Backend routing through `EnableRouting`
- `-tags welvet_vulkan` builds Vulkan-only applications without the CPU sibling binding

### From v1.5.0
- **AMD ROCm GPU integration** through Go's `nativerocm` package
- Bundled **welvet.rocm 0.79** (model ABI **1**) for Linux x86_64

### From v1.4.0
- **NVIDIA CUDA GPU integration** through Go's `nativecuda` package
- Bundled **welvet.cuda 0.79** (model ABI **1**) for Linux x86_64 + Windows amd64
- `-tags welvet_cuda`; mixed Go/C++/CUDA routing via `EnableRouting`

### From v1.3.2
- Patch: bundled **welvet.metal 0.71** — `@autoreleasepool` on Metal hot paths

### From v1.3.0
- **Apple Metal GPU integration** through Go's `nativemetal` package

### Platform selection
- Existing Go CPU / SIMD / WebGPU / NativeCPU / QNN / Metal / MLX / CUDA / ROCm / Vulkan behavior is preserved for ordinary builds
- OpenCL, MLX, Vulkan, ROCm, CUDA and Metal are optional: installing Go Welvet does not require those GPUs
- Library resolution and supported model limits: see `native/opencl/README.md`, `native/mlx/README.md`, `native/vulkan/README.md`, `native/rocm/README.md`, `native/cuda/README.md` and `native/metal/README.md`

### Related
- Docs: https://pkg.go.dev/github.com/openfluke/welvet
- NativeCPU / C++: https://github.com/openfluke/welvet.cpp
- Apple Metal: https://github.com/openfluke/welvet.metal
- Apple MLX: https://github.com/openfluke/welvet.mlx
- NVIDIA CUDA: https://github.com/openfluke/welvet.cuda
- AMD ROCm: https://github.com/openfluke/welvet.rocm
- Vulkan: https://github.com/openfluke/welvet.vulkan
- OpenCL: https://github.com/openfluke/welvet.opencl
- Hexagon HTP: https://github.com/openfluke/welvet.qnn
- Validation: https://github.com/openfluke/w2a
- Site: https://openfluke.com

Prior v1.2.0: Qualcomm HTP / nativeqnn. Earlier tags (v1.0…v1.1.10): CamSync, multi-OS `libwelvet`, NativeCPU train modes — see older GitHub releases.

### Regenerate
```bash
cd welvet && ./release.sh
```
"""
Path(sys.argv[3]).write_text(body.replace('@VERSION@', sys.argv[1]).replace('@EARNED@', sys.argv[2]), encoding='utf-8')
PY_NOTES
}

create_or_update_release() {
  local tag="$1"
  local earned="$2"
  local notes_file="$ROOT/dist/release-${tag}.md"

  if have_gh; then
    if release_exists "$tag"; then
      echo "  updating existing release ${tag}…"
      gh release edit "$tag" --repo "$REPO_SLUG" \
        --title "Welvet ${tag}" \
        --notes-file "$notes_file"
    else
      echo "  creating release ${tag}…"
      # Source-only release (Go module tag). No binary assets required.
      gh release create "$tag" --repo "$REPO_SLUG" \
        --title "Welvet ${tag}" \
        --notes-file "$notes_file"
    fi
    return
  fi

  local auth="Authorization: Bearer $(token)"
  if release_exists "$tag"; then
    local id
    id=$(curl -sS -H "$auth" -H "Accept: application/vnd.github+json" \
      "${API}/releases/tags/${tag}" | python3 -c "import sys,json; print(json.load(sys.stdin)['id'])")
    local body
    body=$(VERSION="$tag" NOTES_FILE="$notes_file" python3 - <<'PY'
import json, os
from pathlib import Path
print(json.dumps({
  "name": f"Welvet {os.environ['VERSION']}",
  "body": Path(os.environ["NOTES_FILE"]).read_text(encoding="utf-8"),
  "draft": False,
  "prerelease": False,
}))
PY
)
    curl -fsS -X PATCH -H "$auth" -H "Accept: application/vnd.github+json" \
      -H "Content-Type: application/json" \
      -d "$body" "${API}/releases/${id}" >/dev/null
  else
    local body
    body=$(VERSION="$tag" NOTES_FILE="$notes_file" python3 - <<'PY'
import json, os
from pathlib import Path
print(json.dumps({
  "tag_name": os.environ["VERSION"],
  "name": f"Welvet {os.environ['VERSION']}",
  "body": Path(os.environ["NOTES_FILE"]).read_text(encoding="utf-8"),
  "draft": False,
  "prerelease": False,
}))
PY
)
    curl -fsS -H "$auth" -H "Accept: application/vnd.github+json" \
      -H "Content-Type: application/json" \
      -d "$body" "${API}/releases" >/dev/null
  fi
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if [[ ! -f "$ROOT/README.md" ]]; then
  echo "ERROR: README.md not found in $ROOT" >&2
  exit 1
fi

read -r VERSION EARNED <<<"$(read_version)"

echo "════════════════════════════════════════"
echo " Welvet engine release"
echo " version:  ${VERSION}  (${EARNED}/100)"
echo " repo:     ${REPO_SLUG}"
echo "════════════════════════════════════════"

mkdir -p "$ROOT/dist"
NOTES_FILE="$ROOT/dist/release-${VERSION}.md"
write_release_notes "$VERSION" "$EARNED" "$NOTES_FILE"
echo "→ release notes: $NOTES_FILE"
if [[ "$NOTES_ONLY" -eq 1 ]]; then
  echo "notes-only: no build, commit, tag, push or release"
  exit 0
fi

if [[ "$SKIP_BUILD" -eq 0 ]]; then
  smoke_build
else
  echo "→ --skip-build: skipping go build"
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo ""
  echo "dry-run: skipping commit / push / release"
  echo "would release: ${VERSION}"
  exit 0
fi

echo ""
echo "→ git status"
git status --short || true

if [[ -n "$(git status --porcelain)" ]]; then
  echo "→ committing engine source…"
  git add -A
  # belt + suspenders — never stage nested / generated trees
  git reset -q -- w2a openfluke.github.io apps dist .cache .gotmp 2>/dev/null || true
  if [[ -n "$(git diff --cached --name-only)" ]]; then
    git commit -m "$(cat <<EOF
Release Welvet ${VERSION}

Scorecard ${EARNED}/100. Engine source tagged for Go module consumers.
EOF
)"
  else
    echo "→ nothing staged — skip commit"
  fi
else
  echo "→ working tree clean — nothing to commit"
fi

if [[ "$NO_PUSH" -eq 1 ]]; then
  echo "→ --no-push: skipping push + GitHub release"
  echo "  tag when ready: git tag -a ${VERSION} && git push origin ${VERSION}"
  exit 0
fi

need_publish_tools

echo "→ pushing main…"
git push origin HEAD

echo "→ publishing GitHub Release ${VERSION}…"
if git rev-parse "$VERSION" >/dev/null 2>&1; then
  if [[ "$RETAG" -eq 1 ]]; then
    echo "  --retag: moving tag ${VERSION} → HEAD"
    git tag -d "$VERSION"
    git tag -a "$VERSION" -m "Welvet ${VERSION} (scorecard ${EARNED}/100)"
    git push origin "refs/tags/${VERSION}" --force
  else
    echo "  tag ${VERSION} already exists locally (pass --retag to move it to HEAD)"
    # still try to push in case remote is missing it
    git push origin "$VERSION" 2>/dev/null || git push origin "refs/tags/${VERSION}" || true
  fi
else
  git tag -a "$VERSION" -m "Welvet ${VERSION} (scorecard ${EARNED}/100)"
  git push origin "$VERSION" 2>/dev/null || git push origin "refs/tags/${VERSION}"
fi

create_or_update_release "$VERSION" "$EARNED"

echo ""
echo "════════════════════════════════════════"
echo " Done · ${VERSION}"
echo " Repo:    https://github.com/${REPO_SLUG}"
echo " Release: https://github.com/${REPO_SLUG}/releases/tag/${VERSION}"
echo " Module:  go get github.com/openfluke/welvet@${VERSION}"
echo " Docs:    https://pkg.go.dev/github.com/openfluke/welvet@${VERSION}"
echo "════════════════════════════════════════"
echo ""
echo "Next (optional):"
echo "  open https://pkg.go.dev/github.com/openfluke/welvet@${VERSION}  # request index refresh if stale"
echo "  cd w2a && ./release.sh"
echo "  cd openfluke.github.io && ./release.sh"
