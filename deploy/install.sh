#!/bin/sh
# install.sh — one-line installer for `trantor`, the Fused Agent Kernel.
#
#   curl -fsSL https://github.com/firstfoundation-labs/trantor/releases/latest/download/install.sh | sh
#
# Downloads the prebuilt binary for your OS/arch from the latest GitHub
# release (attached by .github/workflows/release-assets.yml), verifies its
# SHA-256 against the release's SHA256SUMS, and installs it onto your PATH. No
# clone, no Go toolchain; Apple Silicon defaults to Metal, NVIDIA Linux builds
# CUDA from source, and other Linux / Intel macOS hosts fall back to CPU with
# a clear notice.
# POSIX sh; needs curl (or wget), tar, and sha256sum (or shasum).
#
# Variant (command-line):
#   --variant auto    Metal on darwin/arm64, CUDA on NVIDIA Linux, or CPU fallback
#                     with notice on non-NVIDIA Linux / Intel macOS (default)
#   --variant cpu     pure-Go reference build, explicitly selected
#   --variant metal   darwin/arm64 (Apple Silicon) only - CGO build with the Metal
#                     backend compiled in, published as
#                     trantor_<VERSION>_darwin_arm64_metal.tar.gz
#   --variant vulkan  opt-in linux/amd64 GPU build (not auto-selected until a
#                     Vulkan release job ships)
#   --variant cuda    Linux NVIDIA build compiled from source on this host via
#                     go run ./internal/releasebuild/trantorbuild (no CUDA archive
#                     is published); needs git, Go, a C++ compiler and the CUDA
#                     toolkit (nvcc). Auto-selected when nvidia-smi sees a GPU.
#
# Knobs (environment):
#   TRANTOR_VERSION       pin a version, e.g. 0.65.0 (default: latest release; for
#                     --variant cuda, the source ref defaults to main)
#   TRANTOR_INSTALL_DIR   install target (default: /usr/local/bin, else ~/.local/bin)
#   TRANTOR_PREFER_DIRECT bypass Homebrew on macOS and force direct binary download (default: 0)
#   CUDA_HOME         CUDA toolkit root for --variant cuda (default: from nvcc on
#                     PATH, else /usr/local/cuda or /opt/cuda)
#   TRANTOR_CUDA_ARCH     GPU arch for --variant cuda, e.g. sm_120f (default: nvidia-smi;
#                     CC 12.0/12.1 auto-selects sm_120f for native NVFP4 W4A4)
#   TRANTOR_SRC_DIR       source checkout for --variant cuda (default: ~/.cache/trantor/src)
#   TRANTOR_REF           git ref for --variant cuda (default: v$TRANTOR_VERSION, else main)
#   PUBLISH_REPO      owner/repo every published URL derives from — clone,
#                     install, and releases (default: firstfoundation-labs/trantor;
#                     TRANTOR_REPO is a back-compat alias)
set -eu

# --- variant selection (--variant auto|cpu|metal|vulkan|cuda) -------------------------------
VARIANT=auto
while [ $# -gt 0 ]; do
  case "$1" in
    --variant)
      [ $# -ge 2 ] || { printf 'install.sh: --variant requires an argument (auto|cpu|metal|vulkan|cuda)\n' >&2; exit 2; }
      VARIANT="$2"; shift 2 ;;
    --variant=*) VARIANT="${1#--variant=}"; shift ;;
    -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print } /^set -eu$/ { exit }' "$0"; exit 0 ;;
    *) printf 'install.sh: unknown argument %s — usage: install.sh [--variant auto|cpu|metal|vulkan|cuda]\n' "$1" >&2; exit 2 ;;
  esac
done
case "$VARIANT" in
  auto|cpu|metal|vulkan|cuda) : ;;
  *) printf 'install.sh: unknown variant %s — usage: install.sh [--variant auto|cpu|metal|vulkan|cuda]\n' "$VARIANT" >&2; exit 2 ;;
esac

# Single source of truth for every published URL (clone, install, releases).
PUBLISH_REPO="${PUBLISH_REPO:-${TRANTOR_REPO:-firstfoundation-labs/trantor}}"
REPO="$PUBLISH_REPO"
API="https://api.github.com/repos/${REPO}"
DL="https://github.com/${REPO}/releases/download"

err() { printf 'install.sh: %s\n' "$1" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

# --- fetch helper (curl or wget) ------------------------------------------------
fetch() { # fetch URL DEST
  if have curl; then curl -fsSL "$1" -o "$2"
  elif have wget; then wget -qO "$2" "$1"
  else err "need curl or wget"; fi
}
fetch_stdout() { # fetch URL -> stdout
  if have curl; then curl -fsSL "$1"
  elif have wget; then wget -qO- "$1"
  else err "need curl or wget"; fi
}

# Pick an install dir we can actually write to, without auto-sudo.
pick_dest() {
  DEST="${TRANTOR_INSTALL_DIR:-}"
  if [ -z "$DEST" ]; then
    if [ -w /usr/local/bin ] 2>/dev/null; then DEST=/usr/local/bin
    elif [ "$GOOS" = "darwin" ] && [ -w /opt/homebrew/bin ] 2>/dev/null; then DEST=/opt/homebrew/bin
    else DEST="${HOME}/.local/bin"; fi
  fi
  mkdir -p "$DEST" || err "cannot create install dir ${DEST}"
  [ -w "$DEST" ] || err "no write permission to ${DEST} — re-run with TRANTOR_INSTALL_DIR=~/.local/bin, or sudo"
}

path_hint() {
  case ":${PATH}:" in
    *":${DEST}:"*) : ;;
    *)
      rc="${HOME}/.profile"
      case "${SHELL:-}" in
        */zsh) rc="${HOME}/.zshrc" ;;
        */bash) rc="${HOME}/.bashrc" ;;
      esac
      printf 'install.sh: note — %s is not on your PATH. Run now, and persist it:\n' "$DEST" >&2
      printf '  export PATH="%s:$PATH"\n' "$DEST" >&2
      printf "  echo 'export PATH=\"%s:\$PATH\"' >> %s\n" "$DEST" "$rc" >&2 ;;
  esac
}

# CUDA toolkit root: CUDA_HOME/CUDA_PATH, else the nvcc on PATH, else the
# conventional install roots (Ubuntu/NVIDIA .run: /usr/local/cuda, Arch: /opt/cuda).
detect_cuda_home() {
  for c in "${CUDA_HOME:-}" "${CUDA_PATH:-}"; do
    [ -n "$c" ] && [ -x "${c}/bin/nvcc" ] && { printf '%s\n' "$c"; return 0; }
  done
  if have nvcc; then
    nvcc_path="$(command -v nvcc)"
    printf '%s\n' "$(dirname "$(dirname "$nvcc_path")")"; return 0
  fi
  for c in /usr/local/cuda /opt/cuda; do
    [ -x "${c}/bin/nvcc" ] && { printf '%s\n' "$c"; return 0; }
  done
  return 1
}

# sm_XY from TRANTOR_CUDA_ARCH or the first GPU's compute capability.
# Blackwell consumer / SM12x (12.0 RTX 50-series, 12.1 DGX Spark) maps to
# sm_120f so native NVFP4 W4A4 prefill compiles in instead of falling back to
# int8 silently (requires CUDA 12.9+; set TRANTOR_CUDA_ARCH=sm_120a on CUDA 12.8).
detect_cuda_arch() {
  if [ -n "${TRANTOR_CUDA_ARCH:-}" ]; then printf '%s\n' "$TRANTOR_CUDA_ARCH"; return 0; fi
  cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d ' .\r')"
  case "$cap" in
    ''|*[!0-9]*) return 1 ;;
    120|121) printf 'sm_120f\n' ;;
    *) printf 'sm_%s\n' "$cap" ;;
  esac
}

# No CUDA archive is published (the CUDA binary links the host driver and toolkit
# runtime), so the native NVIDIA route compiles on this host and pins the toolkit
# library dir into the binary's rpath so `trantor` runs without LD_LIBRARY_PATH.
install_cuda_from_source() {
  for tool in git go nvidia-smi; do
    have "$tool" || err "--variant cuda needs ${tool} on PATH (Go 1.26+: https://go.dev/dl/) — or explicitly select --variant cpu for a CPU reference build"
  done
  have c++ || have g++ || err "--variant cuda needs a C++ compiler (g++) on PATH"
  cuda_home="$(detect_cuda_home)" || err "CUDA toolkit not found — install it (nvcc) and set CUDA_HOME, e.g. CUDA_HOME=/opt/cuda"
  cuda_arch="$(detect_cuda_arch)" || err "could not read the GPU compute capability from nvidia-smi — set TRANTOR_CUDA_ARCH, e.g. TRANTOR_CUDA_ARCH=sm_120f"
  cuda_lib=""
  for c in "${cuda_home}"/targets/*-linux/lib "${cuda_home}/lib64" "${cuda_home}/lib"; do
    [ -d "$c" ] && { cuda_lib="$c"; break; }
  done
  [ -n "$cuda_lib" ] || err "no CUDA library dir under ${cuda_home} (looked for targets/*-linux/lib, lib64)"

  ref="${TRANTOR_REF:-}"
  if [ -z "$ref" ]; then
    ref=main
    [ -n "${TRANTOR_VERSION:-}" ] && ref="v${TRANTOR_VERSION#v}"
  fi
  src="${TRANTOR_SRC_DIR:-${XDG_CACHE_HOME:-${HOME}/.cache}/trantor/src}"
  printf 'install.sh: CUDA source build — ref %s, %s, CUDA_HOME=%s, checkout %s\n' "$ref" "$cuda_arch" "$cuda_home" "$src" >&2
  if [ -d "${src}/.git" ]; then
    git -C "$src" fetch --depth 1 origin "$ref" || err "git fetch ${ref} failed in ${src}"
    git -C "$src" checkout --force --detach FETCH_HEAD || err "git checkout ${ref} failed in ${src}"
  else
    mkdir -p "$(dirname "$src")"
    git clone --depth 1 --branch "$ref" "https://github.com/${REPO}.git" "$src" || err "git clone of ${REPO}@${ref} failed"
  fi

  cuda_ver="${TRANTOR_VERSION:-}"
  cuda_ver="${cuda_ver#v}"
  pick_dest
  (
    cd "$src" || exit 1
    export CUDA_HOME="$cuda_home" CGO_ENABLED=1
    export PATH="${cuda_home}/bin:${PATH}"
    export LIBRARY_PATH="${cuda_lib}:${cuda_lib}/stubs${LIBRARY_PATH:+:${LIBRARY_PATH}}"
    export CGO_LDFLAGS="-L${cuda_lib} -Wl,-rpath,${cuda_lib} ${CGO_LDFLAGS:-}"
    go run ./internal/releasebuild/trantorbuild \
      --profile release \
      --pkg ./cmd/trantor \
      --out "${DEST}/trantor.new" \
      --version "${cuda_ver}" \
      --tags cuda \
      --cuda-build \
      --cuda-arch "$cuda_arch" \
      --cuda-home "$cuda_home"
  ) || err "CUDA source build failed in ${src} — see the output above; the build recipe is INSTALL.md 'Build from source' (NVIDIA CUDA)"
  mv "${DEST}/trantor.new" "${DEST}/trantor"
  "${DEST}/trantor" version || err "installed CUDA binary failed to run — check the NVIDIA driver (nvidia-smi) and ${cuda_lib}"
  printf 'install.sh: installed CUDA trantor (%s, %s) to %s/trantor; source kept in %s for rebuilds\n' "$ref" "$cuda_arch" "$DEST" "$src" >&2
  path_hint
}

# --- detect target -------------------------------------------------------------
os="$(uname -s)"; arch="$(uname -m)"
case "$os" in
  Linux)  GOOS=linux ;;
  Darwin) GOOS=darwin ;;
  *) err "unsupported OS '$os' — see INSTALL.md §2 (Manual download), or build from source: go build ./cmd/trantor" ;;
esac
case "$arch" in
  x86_64|amd64) GOARCH=amd64 ;;
  arm64|aarch64) GOARCH=arm64 ;;
  *) err "unsupported arch '$arch' — see INSTALL.md §2 (Manual download), or build from source: go build ./cmd/trantor" ;;
esac
# Every combination the OS/arch cases above can produce — {linux,darwin}/{amd64,arm64} —
# is now a published .tar.gz target, including linux/arm64 (Raspberry Pi / Jetson / arm64
# gateway). Windows already errored in the OS case above (it ships a .zip, not this tarball).

# Align --variant auto with published release assets:
# - darwin/arm64: Metal archive
# - linux with NVIDIA GPU: native host CUDA source build via pure-Go trantorbuild
# - non-NVIDIA Linux / darwin/amd64: explicit CPU fallback with clear notice
#   (--variant vulkan remains opt-in until a Vulkan release job ships)
if [ "$VARIANT" = "auto" ]; then
  case "${GOOS}/${GOARCH}" in
    darwin/arm64) VARIANT=metal ;;
    linux/amd64|linux/arm64)
      if have nvidia-smi && nvidia-smi -L >/dev/null 2>&1; then
        printf 'install.sh: NVIDIA GPU detected — building the native CUDA variant from source (--variant cpu for a CPU reference build)\n' >&2
        VARIANT=cuda
      else
        printf 'install.sh: no NVIDIA GPU detected on %s/%s — falling back to CPU archive (pass --variant vulkan to opt into a Vulkan archive when published)\n' "$GOOS" "$GOARCH" >&2
        VARIANT=cpu
      fi ;;
    darwin/amd64)
      printf 'install.sh: Intel macOS (%s/%s) — falling back to CPU archive\n' "$GOOS" "$GOARCH" >&2
      VARIANT=cpu ;;
    *) err "no default archive for ${GOOS}/${GOARCH} — explicitly select --variant cpu for a CPU reference build" ;;
  esac
fi
case "$VARIANT" in
  metal) SUPPORTED=darwin/arm64 ;;
  vulkan) SUPPORTED=linux/amd64 ;;
  cuda) SUPPORTED=linux/amd64; [ "$GOOS" = linux ] && SUPPORTED="linux/${GOARCH}" ;;
  cpu) SUPPORTED="${GOOS}/${GOARCH}" ;;
esac
[ "${GOOS}/${GOARCH}" = "$SUPPORTED" ] || err "the ${VARIANT} variant supports ${SUPPORTED} only; this host is ${GOOS}/${GOARCH} — choose a supported GPU host or explicitly select --variant cpu for a CPU reference build"

# The Linux GPU archive is built on Ubuntu 24.04 (glibc 2.39).
if [ "$VARIANT" = "vulkan" ]; then
  LIBC_VERSION="$(getconf GNU_LIBC_VERSION 2>/dev/null || true)"
  case "$LIBC_VERSION" in
    'glibc '*) LIBC_VERSION="${LIBC_VERSION#glibc }" ;;
    *) err "the Vulkan archive requires GNU glibc 2.39+ (Ubuntu 24.04+); use a compatible host, build Vulkan from source for this host, or explicitly select --variant cpu" ;;
  esac
  LIBC_MAJOR="${LIBC_VERSION%%.*}"
  LIBC_MINOR="${LIBC_VERSION#*.}"; LIBC_MINOR="${LIBC_MINOR%%.*}"
  case "${LIBC_MAJOR}:${LIBC_MINOR}" in
    *[!0-9:]*|:*|*:) err "could not validate glibc version ${LIBC_VERSION}; the Vulkan archive requires GNU glibc 2.39+" ;;
  esac
  if [ "$LIBC_MAJOR" -lt 2 ] || { [ "$LIBC_MAJOR" -eq 2 ] && [ "$LIBC_MINOR" -lt 39 ]; }; then
    err "the Vulkan archive requires GNU glibc 2.39+ (Ubuntu 24.04+); this host has ${LIBC_VERSION} — upgrade the host, build Vulkan from source, or explicitly select --variant cpu"
  fi
  printf 'install.sh: Vulkan requires the system Vulkan loader and a compatible GPU driver\n' >&2
fi

if [ "$VARIANT" = "cuda" ]; then
  install_cuda_from_source
  exit 0
fi

# On macOS, prefer Homebrew when available unless an explicit install dir, version pin,
# or direct binary download is requested.
if [ "$VARIANT" = "cpu" ] && [ "$GOOS" = "darwin" ] && have brew && [ -z "${TRANTOR_INSTALL_DIR:-}" ] && [ -z "${TRANTOR_VERSION:-}" ] && [ "${TRANTOR_PREFER_DIRECT:-0}" != "1" ]; then
  if brew tap-info firstfoundation-labs/tap >/dev/null 2>&1; then
    printf 'install.sh: macOS detected with Homebrew available — attempting install via Homebrew\n' >&2
    if brew install firstfoundation-labs/tap/trantor 2>/dev/null || brew install trantor 2>/dev/null; then
      printf 'install.sh: Homebrew install OK\n' >&2
      exit 0
    fi
    printf 'install.sh: Homebrew install failed; proceeding with direct binary download\n' >&2
  else
    printf 'install.sh: skipping Homebrew (tap %s is not installed); using the direct release archive\n' "$PUBLISH_REPO" >&2
  fi
fi

# --- resolve version -----------------------------------------------------------
VERSION="${TRANTOR_VERSION:-}"
if [ -z "$VERSION" ]; then
  # Latest release tag, without pulling in jq.
  VERSION="$(fetch_stdout "${API}/releases/latest" \
    | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"v\{0,1\}\([^"]*\)".*/\1/p' \
    | head -n1)"
  [ -n "$VERSION" ] || err "could not resolve the latest release tag from ${API}/releases/latest"
fi
VERSION="${VERSION#v}"
TAG="v${VERSION}"
if [ "$VARIANT" = "metal" ]; then
  # Metal ships as its own CGO-built asset, separate from the pure-Go cpu archive.
  NAME="trantor_${VERSION}_darwin_arm64_metal"
elif [ "$VARIANT" = "vulkan" ]; then
  NAME="trantor_${VERSION}_linux_amd64_vulkan"
else
  NAME="trantor_${VERSION}_${GOOS}_${GOARCH}"
fi
ARCHIVE="${NAME}.tar.gz"

# --- download + verify ---------------------------------------------------------
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
printf 'install.sh: downloading %s (%s)\n' "$ARCHIVE" "$TAG" >&2
if ! fetch "${DL}/${TAG}/${ARCHIVE}" "${tmp}/${ARCHIVE}"; then
  if [ "$VARIANT" != "cpu" ]; then
    err "the GPU asset ${ARCHIVE} was not found for release ${TAG} — select a release carrying the ${VARIANT} asset, build the GPU backend from source, or explicitly select --variant cpu for a CPU reference build. See ${API}/releases"
  fi
  err "download failed — does release ${TAG} carry a ${GOOS}/${GOARCH} asset? See ${API}/releases"
fi

# Prefer the aggregate SHA256SUMS; fall back to the per-asset .sha256. `sha256sum`
# writes "<hash> *<name>" (a `*` binary-mode marker), so match the name as a field
# with any leading `*` stripped — a `grep " <name>$"` would miss the `*` form.
if fetch "${DL}/${TAG}/SHA256SUMS" "${tmp}/SHA256SUMS" 2>/dev/null; then
  want="$(awk -v a="$ARCHIVE" '{n=$2; sub(/^[*]/,"",n); if (n==a) {print $1; exit}}' "${tmp}/SHA256SUMS")"
else
  fetch "${DL}/${TAG}/${ARCHIVE}.sha256" "${tmp}/${ARCHIVE}.sha256" \
    || err "no checksum published for ${ARCHIVE} — refusing to install unverified"
  want="$(awk '{print $1}' "${tmp}/${ARCHIVE}.sha256" | head -n1)"
fi
[ -n "${want:-}" ] || err "no checksum entry for ${ARCHIVE}"

if have sha256sum; then got="$(sha256sum "${tmp}/${ARCHIVE}" | awk '{print $1}')"
elif have shasum; then got="$(shasum -a 256 "${tmp}/${ARCHIVE}" | awk '{print $1}')"
else err "need sha256sum or shasum to verify the download"; fi
[ "$want" = "$got" ] || err "checksum mismatch for ${ARCHIVE} (want ${want}, got ${got})"
printf 'install.sh: checksum OK\n' >&2

# --- extract + install ---------------------------------------------------------
tar -C "$tmp" -xzf "${tmp}/${ARCHIVE}"
[ -f "${tmp}/trantor" ] || err "archive did not contain the trantor binary"
chmod +x "${tmp}/trantor"
if [ "$VARIANT" = "vulkan" ]; then
  HAS_SPIRV=0
  for shader in "${tmp}/spirv/"*.spv; do
    if [ -s "$shader" ]; then HAS_SPIRV=1; break; fi
  done
  [ "$HAS_SPIRV" = 1 ] || err "Vulkan archive did not contain nonempty spirv/*.spv resources"
fi

pick_dest
if [ "$VARIANT" = "vulkan" ]; then
  mkdir -p "${DEST}/spirv"
  cp -R "${tmp}/spirv/." "${DEST}/spirv/"
fi
mv "${tmp}/trantor" "${DEST}/trantor"

# On macOS, clear quarantine attribute so Gatekeeper allows immediate one-touch execution.
if [ "$GOOS" = "darwin" ] && have xattr; then
  xattr -d com.apple.quarantine "${DEST}/trantor" 2>/dev/null || true
fi

"${DEST}/trantor" version || err "installed binary failed to run; Vulkan requires the system Vulkan loader and compatible GPU driver — see INSTALL.md"
printf 'install.sh: installed trantor %s to %s/trantor\n' "$VERSION" "$DEST" >&2
path_hint
