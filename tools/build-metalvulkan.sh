#!/bin/sh
# Builds a third-party Vulkan driver for Metal, MetalVulkan, from its source, and puts the
# library in ./drivers so that ./run.sh tests it. Nothing is installed on the Mac.
#
#   tools/build-metalvulkan.sh
#
# What it does, all inside ./build/metalvulkan (delete that folder afterwards to get the space back):
#   1. takes github.com/metalsharp/MetalVulkan (AGPL-3.0) at ONE fixed revision;
#   2. deletes that repository's prebuilt files (its `artifacts` folder): none is used;
#   3. runs two of that repository's own scripts. They clone MoltenVK from Khronos at the
#      revision they name, apply that repository's patches (4.6 MB on MoltenVK, 2.9 MB on
#      SPIRV-Cross, which their patch takes from github.com/dttdrv/SPIRV-Cross), fetch
#      MoltenVK's other dependencies from Khronos, and build with Xcode.
# It runs other people's build scripts and compiles their code on this Mac. We read the
# scripts it calls; we did not read every line of the patches. Run it only if you accept that.
#
# Needs: Xcode 16 or later (the full app, for xcodebuild), git, python3, about 10 GB free.
# Takes: 20 to 40 minutes on a recent Mac (not measured).
set -eu
REV=664c3c0a736f9c45ba98dca8cfc9627ba40e9277
here=$(cd "$(dirname "$0")/.." && pwd)
work="$here/build/metalvulkan"
for tool in git python3 xcodebuild shasum lipo; do
    command -v "$tool" >/dev/null 2>&1 || { echo "missing: $tool"; exit 1; }
done
xcodebuild -version 2>/dev/null | head -1 || { echo "xcodebuild does not answer: the full Xcode app is needed, not only the command line tools"; exit 1; }
mkdir -p "$work"
cd "$work"
[ -d third/.git ] || git init -q third
cd third
git remote get-url origin >/dev/null 2>&1 || git remote add origin https://github.com/metalsharp/MetalVulkan
git fetch -q --depth 1 origin "$REV"
git checkout -q FETCH_HEAD
test "$(git rev-parse HEAD)" = "$REV"
rm -rf artifacts
echo "== MoltenVK's source, patched by their script"
scripts/fetch-sources.sh moltenvk
echo "== build (universal: arm64 and x86-64)"
scripts/build-moltenvk.sh --externals
lib="$work/third/artifacts/mvk-new/libMoltenVK.dylib"
[ -f "$lib" ] || { echo "no library was built"; exit 1; }
cp "$lib" "$here/drivers/libMoltenVK-metalvulkan.dylib"
# What the library was built from: it is AGPL-3.0 code, and whoever gets the library must be
# able to get this source.
{
    echo "libMoltenVK-metalvulkan.dylib, built $(date -u +%Y-%m-%dT%H:%MZ) by tools/build-metalvulkan.sh"
    echo "sha256 $(shasum -a 256 "$lib" | cut -d' ' -f1), architectures: $(lipo -archs "$lib")"
    echo "source: https://github.com/metalsharp/MetalVulkan at $REV (AGPL-3.0), its scripts/fetch-sources.sh and scripts/build-moltenvk.sh --externals"
    echo "MoltenVK: https://github.com/KhronosGroup/MoltenVK at $(git -C sources/MoltenVK rev-parse HEAD~1 2>/dev/null) plus patches/moltenvk/metalsharp-vkmt.diff"
    echo "SPIRV-Cross: $(git -C sources/MoltenVK/External/SPIRV-Cross remote get-url origin 2>/dev/null) at $(git -C sources/MoltenVK/External/SPIRV-Cross rev-parse HEAD~1 2>/dev/null) plus patches/spirv-cross/metalsharp.diff"
    echo "Xcode: $(xcodebuild -version | tr '\n' ' ')"
} > "$here/drivers/libMoltenVK-metalvulkan.source.txt"
cat "$here/drivers/libMoltenVK-metalvulkan.source.txt"
echo "Done. Now run: ./run.sh"
