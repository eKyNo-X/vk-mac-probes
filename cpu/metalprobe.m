/* metalprobe: can the graphics processor work straight on memory the program
 * mapped itself, with no copy? Built twice by run.sh: for x86-64 (so under
 * Rosetta 2) and for arm64.
 *
 *   metalprobe info       the device and its limits
 *   metalprobe nocopy     a buffer laid over our own pages: the processor
 *                         writes, a compute pass adds one, the processor reads
 *   metalprobe nocopy-4k  the same from an address that is a multiple of
 *                         4 KiB only, as an x86-64 program would give
 *   metalprobe alias      the buffer laid over a second address of the same pages
 *   metalprobe reserve    how long wrapping 1, 4 and 16 GiB of untouched memory takes
 *
 * One line per case: "CASE metal.name: OK|WRONG|INFO|SKIP details".
 * One case per run: run.sh starts each in its own process.
 *
 * NOTE: written on Linux and never compiled there. Until the first build on a
 * Mac, expect compile errors here; nothing else depends on this file.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>

#define PAGE 16384u
#define WORDS 16384u /* 64 KiB of 32-bit words */

static const char *arch(void) {
#if defined(__x86_64__)
    return "x86_64";
#elif defined(__aarch64__)
    return "arm64";
#else
    return "other";
#endif
}

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1000.0 + (double)t.tv_nsec / 1e6;
}

static id<MTLDevice> open_device(const char *name) {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (device == nil) {
        printf("CASE metal.%s: SKIP no Metal device (%s)\n", name, arch());
        exit(0);
    }
    return device;
}

static NSString *const kSource =
    @"#include <metal_stdlib>\n"
    @"using namespace metal;\n"
    @"kernel void add_one(device uint *data [[buffer(0)]], uint id [[thread_position_in_grid]]) {\n"
    @"    data[id] += 1;\n"
    @"}\n";

/* Adds one to each of the first WORDS words of the buffer. Returns nil, or what failed. */
static NSString *add_one(id<MTLDevice> device, id<MTLBuffer> buffer) {
    NSError *error = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:kSource options:nil error:&error];
    if (library == nil) return [NSString stringWithFormat:@"shader did not compile: %@", error.localizedDescription];
    id<MTLFunction> function = [library newFunctionWithName:@"add_one"];
    if (function == nil) return @"no function add_one";
    id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:function error:&error];
    if (pipeline == nil) return [NSString stringWithFormat:@"no pipeline: %@", error.localizedDescription];
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    id<MTLComputeCommandEncoder> pass = [commands computeCommandEncoder];
    [pass setComputePipelineState:pipeline];
    [pass setBuffer:buffer offset:0 atIndex:0];
    [pass dispatchThreadgroups:MTLSizeMake(WORDS / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [pass endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    if (commands.error != nil) return [NSString stringWithFormat:@"commands failed: %@", commands.error.localizedDescription];
    return nil;
}

/* Our pages, at an address that is a multiple of 16 KiB. */
static uint32_t *own_pages(size_t bytes) {
    uint8_t *raw = mmap(NULL, bytes + PAGE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (raw == MAP_FAILED) return NULL;
    return (uint32_t *)(((uintptr_t)raw + PAGE - 1) & ~(uintptr_t)(PAGE - 1));
}

/* Lays a buffer over `words` (seen by the processor at `check`, the same
 * pages), then: processor writes, pass adds one, processor reads, twice. */
static void round_trip(const char *name, id<MTLDevice> device, uint32_t *words, uint32_t *check, size_t bytes) {
    id<MTLBuffer> buffer = [device newBufferWithBytesNoCopy:words length:bytes options:MTLResourceStorageModeShared deallocator:nil];
    if (buffer == nil) {
        printf("CASE metal.%s: INFO the device refused the buffer (address %% 16384 = %lu, length %zu) (%s)\n", name,
            (unsigned long)((uintptr_t)words % PAGE), bytes, arch());
        return;
    }
    int same_address = buffer.contents == (void *)words;
    int right = 1;
    for (int round = 0; round < 2 && right; round++) {
        for (uint32_t i = 0; i < WORDS; i++) check[i] = i * (round + 3);
        NSString *failed = add_one(device, buffer);
        if (failed != nil) {
            printf("CASE metal.%s: WRONG %s (%s)\n", name, failed.UTF8String, arch());
            return;
        }
        for (uint32_t i = 0; i < WORDS; i++) right &= check[i] == i * (round + 3) + 1;
    }
    printf("CASE metal.%s: %s buffer accepted, contents %s our address, the pass %s our pages with no copy (%s)\n", name,
        right ? "OK" : "WRONG", same_address ? "is" : "is not", right ? "read and wrote" : "did not read or write", arch());
}

static void case_info(void) {
    id<MTLDevice> device = open_device("info");
    int translated = -1;
    size_t size = sizeof translated;
    if (sysctlbyname("sysctl.proc_translated", &translated, &size, NULL, 0) != 0) translated = -1;
    printf("CASE metal.info: INFO %s, process %s, translated %d\n", device.name.UTF8String, arch(), translated);
    printf("metal unified_memory: %d\n", (int)device.hasUnifiedMemory);
    printf("metal max_buffer_length_mib: %llu\n", (unsigned long long)(device.maxBufferLength >> 20));
    printf("metal recommended_working_set_mib: %llu\n", (unsigned long long)(device.recommendedMaxWorkingSetSize >> 20));
    printf("metal argument_buffers_tier: %ld\n", (long)device.argumentBuffersSupport);
    printf("metal ray_tracing: %d\n", (int)device.supportsRaytracing);
    /* Families by number, so that an older kit still builds this: Apple7..Apple10, Metal3, Metal4. */
    static const int families[] = { 1007, 1008, 1009, 1010, 5001, 5002 };
    for (size_t i = 0; i < sizeof families / sizeof families[0]; i++)
        printf("metal family_%d: %d\n", families[i], (int)[device supportsFamily:(MTLGPUFamily)families[i]]);
    printf("metal metal4_command_queue: %d\n", (int)[device respondsToSelector:NSSelectorFromString(@"newMTL4CommandQueue")]);
    printf("metal page_size: getpagesize %d, vm_page_size %lu\n", getpagesize(), (unsigned long)vm_page_size);
}

static void case_nocopy(void) {
    id<MTLDevice> device = open_device("nocopy");
    uint32_t *words = own_pages(WORDS * 4);
    if (words == NULL) { printf("CASE metal.nocopy: SKIP no memory\n"); return; }
    round_trip("nocopy", device, words, words, WORDS * 4);
}

static void case_nocopy_4k(void) {
    id<MTLDevice> device = open_device("nocopy-4k");
    uint32_t *words = own_pages(WORDS * 4 + 2 * PAGE);
    if (words == NULL) { printf("CASE metal.nocopy-4k: SKIP no memory\n"); return; }
    uint32_t *shifted = (uint32_t *)((uint8_t *)words + 4096);
    round_trip("nocopy-4k", device, shifted, shifted, WORDS * 4);
}

static void case_alias(void) {
    id<MTLDevice> device = open_device("alias");
    mach_vm_address_t first = 0, second = 0;
    kern_return_t kr = mach_vm_allocate(mach_task_self(), &first, WORDS * 4, VM_FLAGS_ANYWHERE);
    if (kr != KERN_SUCCESS) { printf("CASE metal.alias: SKIP mach_vm_allocate returned %d\n", kr); return; }
    vm_prot_t cur = 0, max = 0;
    kr = mach_vm_remap(mach_task_self(), &second, WORDS * 4, 0, VM_FLAGS_ANYWHERE, mach_task_self(), first, FALSE, &cur, &max, VM_INHERIT_NONE);
    if (kr != KERN_SUCCESS) { printf("CASE metal.alias: SKIP mach_vm_remap returned %d\n", kr); return; }
    /* The buffer sees the second address; the processor reads and writes the first. */
    round_trip("alias", device, (uint32_t *)(uintptr_t)second, (uint32_t *)(uintptr_t)first, WORDS * 4);
}

static void case_reserve(void) {
    id<MTLDevice> device = open_device("reserve");
    printf("CASE metal.reserve: INFO");
    static const unsigned gib[] = { 1, 4, 16 };
    for (size_t i = 0; i < sizeof gib / sizeof gib[0]; i++) {
        mach_vm_size_t bytes = (mach_vm_size_t)gib[i] << 30;
        mach_vm_address_t at = 0;
        if (mach_vm_allocate(mach_task_self(), &at, bytes, VM_FLAGS_ANYWHERE) != KERN_SUCCESS) { printf(" %u GiB: not reserved;", gib[i]); continue; }
        double t = now_ms();
        id<MTLBuffer> buffer = [device newBufferWithBytesNoCopy:(void *)(uintptr_t)at length:(NSUInteger)bytes options:MTLResourceStorageModeShared deallocator:nil];
        t = now_ms() - t;
        printf(" %u GiB: %s in %.2f ms;", gib[i], buffer != nil ? "wrapped" : "refused", t);
        buffer = nil;
        mach_vm_deallocate(mach_task_self(), at, bytes);
    }
    printf(" (%s)\n", arch());
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    @autoreleasepool {
        const char *which = argc > 1 ? argv[1] : "";
        if (strcmp(which, "info") == 0) case_info();
        else if (strcmp(which, "nocopy") == 0) case_nocopy();
        else if (strcmp(which, "nocopy-4k") == 0) case_nocopy_4k();
        else if (strcmp(which, "alias") == 0) case_alias();
        else if (strcmp(which, "reserve") == 0) case_reserve();
        else { fprintf(stderr, "usage: metalprobe info|nocopy|nocopy-4k|alias|reserve\n"); return 2; }
    }
    return 0;
}
