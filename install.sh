#!/bin/bash
set -Eeuo pipefail
trap 'echo "Installation failed on line $LINENO: $BASH_COMMAND" >&2' ERR

cd "$(dirname "${BASH_SOURCE[0]}")"
source ./environment.sh

[[ $(uname -sm) == 'Linux x86_64' ]] || { echo "Expected Linux x86_64" >&2; exit 1; }
for cmd in git python3 curl tar sha256sum cmake make c++; do
    command -v "$cmd" >/dev/null || { echo "Missing $cmd" >&2; exit 1; }
done

python3 -m venv py/venv
python=py/venv/bin/python
"$python" -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 13) else "Python 3.10-3.13 is requried")'
"$python" -m pip install -r py/requirements.txt
"$python" -m pip check

mkdir -p "$HOME/.local"
if [[ ! -e "$SPACK_ROOT" ]]; then
    git clone --depth 1 --branch releases/v1.2 https://github.com/spack/spack.git "$SPACK_ROOT"
fi
load_spack
if ! spack location -e thesis-sycl >/dev/null 2>&1; then
    spack env create thesis-sycl
fi
spack env activate thesis-sycl
if ! grep -Eq 'hipsycl|adaptivecpp' "$SPACK_ENV/spack.yaml"; then
    package=hipsycl
    if spack info adaptivecpp >/dev/null 2>&1; then
        package=adaptivecpp
    fi
    spack add cuda@12.8.0
    spack add "$package@24.10.0 +cuda ^cuda@12.8.0 ^llvm@18.1.8 +clang targets=x86,nvptx ~lldb"
fi
spack concretize
spack install -j "${JOBS:-8}"

if [[ ! -x "$JULIA_BIN" ]]; then
    [[ "$JULIA_BIN" == "$HOME/.local/julia-1.12.7/bin/julia" ]] || { echo "Missing $JULIA_BIN" >&2; exit 1; }
    archive=$(mktemp)
    trap 'rm -f "$archive"' EXIT
    curl -fL --retry 3 -o "$archive" https://julialang-s3.julialang.org/bin/linux/x64/1.12/julia-1.12.7-linux-x86_64.tar.gz
    echo "4e7e9e776634d24835250de67cde39b0d4af15bc432eb20697e6be6c28ea69e8  $archive" | sha256sum -c -
    tar -xzf "$archive" -C "$HOME/.local"
fi
env -u LD_LIBRARY_PATH "$JULIA_BIN" --project=julia -e '
    using Pkg
    Pkg.instantiate()
'

echo "Installation complete. Run bash cpp/compile.sh next."
