#!/usr/bin/env bash
# Compile the C++20/MOSEK/OpenBLAS native catalog and SDP separation components.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
cpp="$src/cpp"
platform=${MOSEK_HOME:-/opt/mosek/11.2/tools/platform/linux64x86}
export MOSEKLM_LICENSE_FILE=${MOSEKLM_LICENSE_FILE:-/root/mosek/mosek.lic}
test -r "$MOSEKLM_LICENSE_FILE"
build=${TURAN_BUILD_DIR:-$src}
mkdir -p "$build"
flags=(-O3 -std=c++20 -fopenmp -I"$platform/h" -L"$platform/bin" "-Wl,-rpath,$platform/bin")
g++ "${flags[@]}" -mbmi2 -mpopcnt -fPIC -shared "$cpp/native.cpp" "$cpp/lpsdp/native_master.cpp" -lmosek64 -lopenblas -o "$build/native.so.new"
mv "$build/native.so.new" "$build/native.so"
g++ -O3 -std=c++20 -fopenmp -fPIC -shared "$cpp/check_catalog.cpp" -o "$build/check_catalog.so"
g++ -O3 -std=c++20 -mbmi2 "$cpp/catalog.cpp" -o "$build/catalog"
g++ "${flags[@]}" -DMOSEK "$cpp/lpsdp/lpsdp.cpp" -lmosek64 -lopenblas -o "$build/lpsdpM"
