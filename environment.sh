# Sourced by install.sh, cpp/compile.sh and benchmark.sh.
SPACK_ROOT=${SPACK_ROOT:-"$HOME/.local/spack"}
JULIA_BIN=${JULIA_BIN:-"$HOME/.local/julia-1.12.7/bin/julia"}

load_spack() {
    local setup="$SPACK_ROOT/share/spack/setup-env.sh"
    [[ -f "$setup" ]] || { echo "Missing $setup. Run bash install.sh or set SPACK_ROOT." >&2; return 1; }
    set +u
    source "$setup"
    set -u
}

activate_toolchain() {
    load_spack
    spack env activate thesis-sycl
    CUDA_HOME="$(spack location -i cuda@12.8)"
    export CUDA_HOME CUDA_PATH="$CUDA_HOME"
    export PATH="$CUDA_HOME/bin:$PATH"
    export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
}
