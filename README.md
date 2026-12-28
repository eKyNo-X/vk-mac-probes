# vk-mac-probes

Small test programs for Apple Silicon Macs. They check two things:

- what the Vulkan drivers for macOS really support, and whether descriptor heaps (`VK_EXT_descriptor_heap`) give correct results;
- what an x86-64 program can rely on under Rosetta 2: AVX2, a few AMD-only instructions, page faults in the middle of a store, and what Metal costs from a translated program.

Everything builds on your Mac from the source in this folder. One script runs it all and writes one text file.

## Before you start

- **Save your work.** Some tests stress the graphics driver and Rosetta on purpose. The screen can freeze for a few seconds. Worst case, you have to restart the Mac.
- You need the Xcode command line tools: `xcode-select --install`
- You need Rosetta 2. If the report says it is missing: `softwareupdate --install-rosetta`
- No password is asked. Nothing is installed. Nothing is sent anywhere. The script only writes in the `out` folder; a graphics driver may keep a shader cache of its own in your Library folder.

## Run it

```sh
./run.sh
```

It takes a few minutes, longer with several drivers. When it is done, open `out/report.txt`, read it, and send that one file back.

While it runs, the script writes one line to `out/progress.txt` as each test starts. If your Mac freezes and you have to restart it, send that file instead: its last line names the test that was running.

Do not run `./run.sh --risky` unless we ask you to. It adds the Metal tests that lay a buffer over the program's own memory. One of them froze a hosted Mac for good, twice, so none of them is in the normal run; with that option your Mac may have to be restarted.

The report has your macOS version, chip, memory size, and the test results. It has no user name, no serial number and no file from your Mac. Paths are shortened (`~` instead of your home folder).

## Vulkan drivers (optional, but this is the useful part)

Without a driver, only the processor and Metal tests run. To test a driver, put its library, or the archive you downloaded, in the `drivers` folder, then run the script again. The script loads each library straight from its file, so nothing has to be installed.

| Driver | Where to get it | File |
|---|---|---|
| MoltenVK 1.4.2 | github.com/KhronosGroup/MoltenVK, release v1.4.2 | `MoltenVK-macos.tar` |
| KosmicKrisp | ships in the Vulkan SDK for macOS (vulkan.lunarg.com); needs macOS 26 | `libvulkan_kosmickrisp.dylib`: found by itself if the SDK is in `~/VulkanSDK`, else copy it into `drivers` |

Any file named `libMoltenVK*.dylib` or `libvulkan_*.dylib` in `drivers` is tested. The script also looks in the usual places of the Vulkan SDK and Homebrew. The report lists the SHA-256 of every archive and library it used.

To check a download before you use it, compare its SHA-256 with the one GitHub shows on the release page:

```sh
shasum -a 256 drivers/MoltenVK-macos.tar
```

| File | SHA-256 |
|---|---|
| `MoltenVK-macos.tar` (v1.4.2) | `f95765a6229cb7b915990a2890ce12ebe36a730b021545d3d52ae69ce4c4024e` |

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
| `sys ...` | what a runtime needs from macOS in an x86-64 process: sleeping on a word, listing and stopping threads, kernel queues, asking what is mapped, free address ranges above 4 GiB, signals and page faults taken while `gs` is the program's own; what a signal handler is told of each kind of fault, and whether the registers it changes are the live ones when it returns |
| `metal ...` | what the Metal device reports, a compute pass on a buffer of its own, and what small draws and passes cost, from an x86-64 and from an arm64 process. The tests that lay a buffer over the program's own memory are not in the normal run (see `--risky` above) |
| `vulkan ...` | extensions, features and limits of each driver; then 1027 descriptors used by one compute pass and one draw, through descriptor sets (control, also with update-after-bind) and through descriptor heaps (typed tables, one mixed table, a sampler embedded in the pipeline, a null descriptor, small per-pass sets picked by a pushed index, a million-slot heap), each result compared with values computed on the CPU |

The `bench` parts time things instead of checking them: 8000 small draws and 1000 small compute passes through each Vulkan driver and through Metal directly, the build of one long shader both ways, and a few CPU loops built for x86-64 and for arm64. They tell what a driver or Rosetta adds.

Each test runs in its own process and is stopped after a time limit, so a hang shows up as `HANG` in the report and the rest still runs.

## For developers

- `vk/vkprobe.c`, `cpu/cpuprobe.c` and `tools/watch.c` build and pass on Linux (the Vulkan part against Mesa's lavapipe, clean under the Khronos validation layer).
- `cpu/macprobe.c`, `cpu/macsys.c` and `cpu/metalprobe.m` are Mac-only.
- The shaders are in `shaders/tables.hlsl`; the SPIR-V is checked in (`shaders/spv.h`, rebuilt by `shaders/build.sh` with DirectXShaderCompiler).
- On Linux: `VKPROBE_DRIVERS=/path/to/libvulkan_lvp.so VKPROBE_REQUIRE_CPU=1 ./run.sh -y`. The script never looks for drivers by itself on Linux.

## License

MIT, see `LICENSE`. The Vulkan headers in `third_party/vulkan` are from Khronos (Apache-2.0 OR MIT).
