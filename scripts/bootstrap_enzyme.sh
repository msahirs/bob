#!/usr/bin/env bash
set -euo pipefail

readonly REPOSITORY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
readonly LLVM_VERSION="21.1.8"
readonly ENZYME_REVISION="5525ebadc8fd0ca92b3ccfbe51317b0da950bc12"
readonly TOOLCHAIN_ROOT="${REPOSITORY_ROOT}/.toolchains"
readonly LLVM_PREFIX="${TOOLCHAIN_ROOT}/llvm-${LLVM_VERSION}"
readonly ENZYME_SOURCE="${TOOLCHAIN_ROOT}/enzyme-source-${ENZYME_REVISION}"
readonly ENZYME_BUILD="${TOOLCHAIN_ROOT}/enzyme-${ENZYME_REVISION:0:12}-llvm21-bootstrap-build"
readonly ENZYME_PLUGIN="${ENZYME_BUILD}/Enzyme/ClangEnzyme-21.so"

mkdir -p "${TOOLCHAIN_ROOT}"

if [[ -d "${LLVM_PREFIX}/conda-meta" ]]; then
  conda install --yes --prefix "${LLVM_PREFIX}" -c conda-forge --override-channels \
    "llvmdev=${LLVM_VERSION}" "clang=${LLVM_VERSION}" \
    "clangxx=${LLVM_VERSION}" "clangdev=${LLVM_VERSION}" cmake ninja
else
  conda create --yes --prefix "${LLVM_PREFIX}" -c conda-forge --override-channels \
    "llvmdev=${LLVM_VERSION}" "clang=${LLVM_VERSION}" \
    "clangxx=${LLVM_VERSION}" "clangdev=${LLVM_VERSION}" cmake ninja
fi

if [[ ! -d "${ENZYME_SOURCE}/.git" ]]; then
  git clone --filter=blob:none --no-checkout \
    https://github.com/EnzymeAD/Enzyme.git "${ENZYME_SOURCE}"
fi
git -C "${ENZYME_SOURCE}" fetch --depth 1 origin "${ENZYME_REVISION}"
git -C "${ENZYME_SOURCE}" checkout --detach "${ENZYME_REVISION}"

"${LLVM_PREFIX}/bin/cmake" \
  -S "${ENZYME_SOURCE}/enzyme" \
  -B "${ENZYME_BUILD}" \
  -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="${LLVM_PREFIX}/bin/clang" \
  -DCMAKE_CXX_COMPILER="${LLVM_PREFIX}/bin/clang++" \
  -DCMAKE_PREFIX_PATH="${LLVM_PREFIX}" \
  -DLLVM_DIR="${LLVM_PREFIX}/lib/cmake/llvm" \
  -DClang_DIR="${LLVM_PREFIX}/lib/cmake/clang" \
  -DENZYME_ENABLE_BENCHMARKS=OFF
"${LLVM_PREFIX}/bin/cmake" --build "${ENZYME_BUILD}" \
  --target LLVMEnzyme-21 ClangEnzyme-21 --parallel 8

LD_LIBRARY_PATH="${LLVM_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  "${LLVM_PREFIX}/bin/clang++" -O2 -fplugin="${ENZYME_PLUGIN}" \
  -x c++ - -o "${ENZYME_BUILD}/gradient_check" <<'CPP'
#include <cmath>
#include <cstdio>

extern "C" double __enzyme_autodiff(void *, ...);

__attribute__((noinline)) double objective(double x) {
  return x * x * x + 2.0 * x;
}

int main() {
  constexpr double x = 2.0;
  const double derivative =
      __enzyme_autodiff(reinterpret_cast<void *>(objective), x);
  const double expected = 3.0 * x * x + 2.0;
  const double error = std::abs(derivative - expected);
  std::printf("LLVM 21 / Enzyme derivative: %.17g (error %.3e)\n",
              derivative, error);
  return error <= 1.0e-12 ? 0 : 1;
}
CPP

LD_LIBRARY_PATH="${LLVM_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  "${ENZYME_BUILD}/gradient_check"

"${LLVM_PREFIX}/bin/clang++" --version | sed -n '1p'
git -C "${ENZYME_SOURCE}" rev-parse HEAD
printf 'Enzyme plugin: %s\n' "${ENZYME_PLUGIN}"
