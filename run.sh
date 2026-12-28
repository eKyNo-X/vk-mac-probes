#!/bin/sh
# vk-mac-probes: builds the probes, runs them one by one, writes out/report.txt.
#
#   ./run.sh          asks before starting
#   ./run.sh -y       does not ask
#
# No sudo, no network, nothing installed. It writes only inside ./out.
# Vulkan drivers to try go in ./drivers (see README.md), or in VKPROBE_DRIVERS
# as a colon-separated list of library files.
set -u
cd "$(dirname "$0")" || exit 1
here=$(pwd)
out="$here/out"
bin="$out/bin"
raw="$out/report.raw"
report="$out/report.txt"
system=$(uname -s)
machine=$(uname -m)

if [ "${1:-}" != "-y" ]; then
    cat <<'EOF'
This builds a few small test programs and runs them one after another.
It needs no password and no network, and writes only in the "out" folder.

Some tests push the graphics driver and the x86 translator on purpose.
The screen can freeze for a few seconds, and in the worst case you may have
to restart the Mac. Save your work first.

It takes a few minutes. Press Enter to start, or Ctrl-C to stop.
EOF
    read -r _
fi

rm -rf "$out"
mkdir -p "$bin" "$out/drivers"
: > "$raw"

say() { printf '%s\n' "$*" >> "$raw"; }
section() { say ""; say "== $*"; printf '%s\n' "-> $*"; }
sha256() { if command -v shasum >/dev/null 2>&1; then shasum -a 256 "$1" | cut -d' ' -f1; else sha256sum "$1" | cut -d' ' -f1; fi; }

if ! command -v cc >/dev/null 2>&1; then
    echo "No C compiler found. On a Mac, run:  xcode-select --install   then run this script again."
    exit 1
fi

# ---- machine ----
section "machine"
say "report_format: 1"
say "date: $(date -u +%Y-%m-%d)"
say "system: $system $(uname -r) $machine"
if [ "$system" = Darwin ]; then
    say "macos: $(sw_vers -productVersion 2>/dev/null) ($(sw_vers -buildVersion 2>/dev/null))"
    say "chip: $(sysctl -n machdep.cpu.brand_string 2>/dev/null)"
    say "memory_gib: $(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824 ))"
    say "cores: $(sysctl -n hw.ncpu 2>/dev/null) (performance $(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null))"
    say "page_size: $(sysctl -n hw.pagesize 2>/dev/null)"
    if /usr/bin/arch -x86_64 /usr/bin/true >/dev/null 2>&1; then say "rosetta: works"; else say "rosetta: NOT INSTALLED or not working"; fi
else
    say "chip: $(sed -n 's/^model name[^:]*: //p' /proc/cpuinfo 2>/dev/null | head -1)"
fi
say "compiler: $(cc --version 2>&1 | head -1)"
say "tar: $(tar --version 2>&1 | head -1)"

# ---- build: each program apart, so that one failure does not stop the rest ----
section "build"
build() { # name, then the compiler arguments
    name=$1; shift
    if cc "$@" -o "$bin/$name" > "$out/build.log" 2>&1; then
        say "build $name: ok"
    else
        say "build $name: BUILD-ERROR"
        sed -e 's/^/    /' "$out/build.log" | head -40 >> "$raw"
    fi
}
flags="-std=gnu11 -O2"
build watch $flags tools/watch.c
if [ "$system" = Darwin ]; then
    build cpuprobe $flags -arch x86_64 cpu/cpuprobe.c
    build macprobe $flags -arch x86_64 cpu/macprobe.c
    build macsys $flags -arch x86_64 cpu/macsys.c
    # The same program linked far from the low addresses, to see what that frees there.
    build macsys-high $flags -arch x86_64 -Wl,-image_base,0x600000000000 cpu/macsys.c
    for a in x86_64 arm64; do
        build "cpubench-$a" $flags -arch "$a" cpu/bench.c
        build "metalprobe-$a" -O2 -arch "$a" -fobjc-arc cpu/metalprobe.m -framework Metal -framework Foundation -framework CoreGraphics
        build "vkprobe-$a" $flags -arch "$a" -Ithird_party/vulkan vk/vkprobe.c
    done
    archs="arm64 x86_64"
else
    [ "$machine" = x86_64 ] && build cpuprobe $flags cpu/cpuprobe.c
    build macprobe $flags cpu/macprobe.c
    build macsys $flags cpu/macsys.c
    build "cpubench-$machine" $flags cpu/bench.c -lm
    build "vkprobe-$machine" $flags -Ithird_party/vulkan vk/vkprobe.c -ldl
    archs="$machine"
fi
rm -f "$out/build.log"

if [ ! -x "$bin/watch" ]; then
    say "the watchdog did not build: nothing was run"
    cp "$raw" "$report"
    echo "The build failed. Please send $report anyway."
    exit 1
fi

# run <seconds> <title> <program> [arguments]: one process, stopped when too long
# When run_with holds NAME=value, the program runs with that variable set.
run_with=""
run() {
    seconds=$1; title=$2; shift 2
    section "$title"
    if [ ! -x "$1" ]; then say "SKIP not built"; return; fi
    if [ -n "$run_with" ]; then
        "$bin/watch" "$seconds" env "$run_with" "$@" >> "$raw" 2>&1
    else
        "$bin/watch" "$seconds" "$@" >> "$raw" 2>&1
    fi
}

# ---- processor and memory ----
run 30 "cpu id" "$bin/cpuprobe" id
run 60 "cpu avx" "$bin/cpuprobe" avx
run 240 "cpu amd" "$bin/cpuprobe" amd
run 120 "cpu protect" "$bin/cpuprobe" protect
run 300 "cpu fault" "$bin/cpuprobe" fault
run 120 "mac mem" "$bin/macprobe" mem
run 180 "mac gs" "$bin/macprobe" gs
run 120 "sys wait" "$bin/macsys" wait
run 120 "sys thread" "$bin/macsys" thread
run 60 "sys event" "$bin/macsys" event
run 120 "sys region" "$bin/macsys" region
run 60 "sys address" "$bin/macsys" address
[ "$system" = Darwin ] && run 60 "sys address (linked high)" "$bin/macsys-high" address
run 120 "sys signal" "$bin/macsys" signal
run 120 "sys saved" "$bin/macsys" saved
for a in $archs; do
    run 120 "cpu bench ($a)" "$bin/cpubench-$a"
done

# ---- Metal, in both kinds of process ----
if [ "$system" = Darwin ]; then
    for a in x86_64 arm64; do
        for t in info nocopy nocopy-4k alias reserve bench long; do
            run 30 "metal $t ($a)" "$bin/metalprobe-$a" "$t"
        done
    done
fi

# ---- Vulkan drivers ----
# Archives dropped in ./drivers are unpacked into out/drivers; libraries are
# then looked for there, in ./drivers, and where the Vulkan SDK or Homebrew put them.
for archive in drivers/*.tar drivers/*.tar.* drivers/*.tgz drivers/*.zip; do
    [ -f "$archive" ] || continue
    section "archive $(basename "$archive")"
    say "sha256: $(sha256 "$archive")"
    dest="$out/drivers/$(basename "$archive" | sed 's/\.[a-z0-9]*$//; s/\.tar$//')"
    mkdir -p "$dest"
    case "$archive" in
        *.zip) unzip -q -o "$archive" -d "$dest" > "$out/unpack.log" 2>&1 ;;
        *) tar -xf "$archive" -C "$dest" > "$out/unpack.log" 2>&1 ;;
    esac || { say "unpack: FAILED"; sed -e 's/^/    /' "$out/unpack.log" | head -5 >> "$raw"; }
    rm -f "$out/unpack.log"
done

list="$out/drivers.list"
: > "$list"
{
    find drivers "$out/drivers" -type f \( -name 'libMoltenVK*.dylib' -o -name 'libvulkan_*.dylib' -o -name 'libvulkan_*.so' \) 2>/dev/null
    printf '%s\n' "${VKPROBE_DRIVERS:-}" | tr ':' '\n'
    if [ "$system" = Darwin ]; then
        for f in /usr/local/lib/libMoltenVK.dylib /usr/local/lib/libvulkan_*.dylib /opt/homebrew/lib/libMoltenVK.dylib /opt/homebrew/lib/libvulkan_*.dylib \
                 "$HOME"/VulkanSDK/*/macOS/lib/libMoltenVK.dylib "$HOME"/VulkanSDK/*/macOS/lib/libvulkan_*.dylib \
                 "${VULKAN_SDK:-/nonexistent}"/lib/libMoltenVK.dylib "${VULKAN_SDK:-/nonexistent}"/lib/libvulkan_*.dylib; do
            printf '%s\n' "$f"
        done
    fi
} | while IFS= read -r f; do
    [ -n "$f" ] && [ -f "$f" ] && printf '%s\n' "$f"
done | awk '!seen[$0]++' > "$list"

section "vulkan drivers found"
if [ ! -s "$list" ]; then say "none (see README.md: put driver libraries in the drivers folder)"; fi
n=0
while IFS= read -r lib; do
    n=$((n + 1))
    say "driver_$n: $lib"
    say "driver_$n sha256: $(sha256 "$lib")"
    if command -v lipo >/dev/null 2>&1; then say "driver_$n architectures: $(lipo -archs "$lib" 2>&1)"; fi
done < "$list"

tests="info sets sets-late heap-const heap-push heap-mixed heap-embedded heap-own heap-far bench-sets bench-heap"
n=0
while IFS= read -r lib; do
    n=$((n + 1))
    # A driver may need a switch to show all it has: each set of switches is tried apart.
    case "$(basename "$lib")" in
        *MoltenVK*) variants="plain MVK_CONFIG_ENABLE_EXPERIMENTAL_RAY_TRACING=1" ;;
        *kosmickrisp*) variants="plain KK_EMULATION=conformance" ;;
        *) variants="plain" ;;
    esac
    for a in $archs; do
        for v in $variants; do
            for t in $tests; do
                if [ "$v" = plain ]; then
                    run 60 "vulkan driver_$n $a $t" "$bin/vkprobe-$a" "$lib" "$t"
                else
                    run_with=$v
                    run 60 "vulkan driver_$n $a $t with $v" "$bin/vkprobe-$a" "$lib" "$t"
                    run_with=""
                fi
            done
        done
    done
done < "$list"
rm -f "$list"

# ---- the one file to send: no home folder, no user name in paths ----
if sed -e "s|$here|.|g" -e "s|${HOME:-/nonexistent-home}|~|g" -e 's|/Users/[^/ ]*|/Users/user|g' -e 's|/home/[^/ ]*|/home/user|g' "$raw" > "$report" && [ -s "$report" ]; then
    rm -f "$raw"
else
    echo "Could not write $report. The unfiltered results are in $raw: check them for your user name before sending."
    exit 1
fi

echo
echo "Done. The report is:  $report"
echo "It is plain text: open it and read it before you send it."
grep -c '' "$report" | sed 's/^/Lines: /'
me=${USER:-}
if [ ${#me} -ge 3 ] && grep -q -w -F "$me" "$report"; then
    echo "Note: your user name still shows on these lines. Remove it by hand before sending:"
    grep -n -w -F "$me" "$report" | cut -c1-120 | head -10
fi
grep -E 'RESULT|HANG|CRASH|BUILD-ERROR' "$report" | sed 's/^/  /' | head -60
