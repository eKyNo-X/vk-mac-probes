# vk-mac-probes

Small test programs for Apple Silicon Macs. They check two things:

- what the Vulkan drivers for macOS really support, and whether descriptor heaps (`VK_EXT_descriptor_heap`) give correct results;
- what an x86-64 program can rely on under Rosetta 2: AVX2, a few AMD-only instructions, page faults in the middle of a store, memory shared with the GPU.

Everything builds on your Mac from the source in this folder. One script runs it all and writes one text file.

## Before you start

- **Save your work.** Some tests stress the graphics driver and Rosetta on purpose. The screen can freeze for a few seconds. Worst case, you have to restart the Mac.
- You need the Xcode command line tools: `xcode-select --install`
- You need Rosetta 2. If the report says it is missing: `softwareupdate --install-rosetta`
- No password is asked. Nothing is installed. Nothing is sent anywhere. The script only writes in the `out` folder.

## Run it

```sh
./run.sh
```

It takes a few minutes, longer with several drivers. When it is done, open `out/report.txt`, read it, and send that one file back.

The report has your macOS version, chip, memory size, and the test results. It has no user name, no serial number and no file from your Mac. Paths are shortened (`~` instead of your home folder).

## Vulkan drivers (optional, but this is the useful part)

Without a driver, only the processor and Metal tests run. To test a driver, put its library, or the archive you downloaded, in the `drivers` folder, then run the script again. The script loads each library straight from its file, so nothing has to be installed.

| Driver | Where to get it | File |
|---|---|---|
| MoltenVK 1.4.2 | github.com/KhronosGroup/MoltenVK, release v1.4.2 | `MoltenVK-macos.tar` |
| MetalVulkan 14.0 | github.com/metalsharp/MetalVulkan, release v14.0 | `moltenvk-v14.0-universal.tar.zst` |
| KosmicKrisp | Mesa's driver; the Vulkan SDK for macOS (vulkan.lunarg.com) may ship it | not checked yet: copy its `.dylib` into `drivers` |

Any file named `libMoltenVK*.dylib` or `libvulkan_*.dylib` in `drivers` is tested. The script also looks in the usual places of the Vulkan SDK and Homebrew. The report lists the SHA-256 of every archive and library it used.

Two things can go wrong here:

- **macOS blocks the library** ("cannot be opened", "not verified"). Open System Settings, Privacy & Security, scroll down and click "Allow Anyway", then run the script again. Do not turn Gatekeeper off.
- **`.tar.zst` does not unpack.** The report then says `unpack: FAILED`. Unpack the archive yourself (for example with `zstd` from Homebrew) and put the unpacked folder in `drivers`.

## What the tests do

| Part | What it checks |
|---|---|
| `cpu id`, `cpu avx` | CPUID as an x86-64 program sees it; AVX2, FMA, BMI, F16C run and give the right result |
| `cpu amd` | `clzero`, `rdpru`, `monitorx`, `mwaitx`, `extrq`, `insertq`, `movntsd`: do they run, and if not, can a signal handler do the work and resume |
| `cpu fault` | a store that hits a read-only page (plain, AVX, masked, half-float, `rep movsb`): can the handler unprotect and resume. This is where a hang is expected on some systems |
| `cpu protect` | cost and grain of `mprotect` |
| `mac gs`, `mac mem` | moving the `gs` base and back; two addresses for the same pages; placing views of a memory object |
| `metal ...` | a Metal buffer laid over the program's own pages, with no copy, from an x86-64 and from an arm64 process |
| `vulkan ...` | extensions, features and limits of each driver; then 1027 descriptors used by one compute pass and one draw, through descriptor sets (control, also with update-after-bind) and through descriptor heaps (typed tables, one mixed table, a million-slot heap), each result compared with values computed on the CPU |

Each test runs in its own process and is stopped after a time limit, so a hang shows up as `HANG` in the report and the rest still runs.

## For developers

- `vk/vkprobe.c`, `cpu/cpuprobe.c` and `tools/watch.c` build and pass on Linux (the Vulkan part against Mesa's lavapipe, clean under the Khronos validation layer).
- `cpu/macprobe.c` and `cpu/metalprobe.m` are Mac-only.
- The shaders are in `shaders/tables.hlsl`; the SPIR-V is checked in (`shaders/spv.h`, rebuilt by `shaders/build.sh` with DirectXShaderCompiler).
- On Linux: `VKPROBE_DRIVERS=/path/to/libvulkan_lvp.so VKPROBE_REQUIRE_CPU=1 ./run.sh -y`. The script never looks for drivers by itself on Linux.

## License

MIT, see `LICENSE`. The Vulkan headers in `third_party/vulkan` are from Khronos (Apache-2.0 OR MIT).
