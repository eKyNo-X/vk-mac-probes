/* metalprobe: can the graphics processor work straight on memory the program
 * mapped itself, with no copy? Built twice by run.sh: for x86-64 (so under
 * Rosetta 2) and for arm64.
 *
 *   metalprobe info       the device and its limits
 *   metalprobe shared     the control: a buffer the device makes itself, shared
 *                         with the processor, through the same pass
 *   metalprobe nocopy-repeat, nocopy-touched, nocopy-touched-4k
 *                         more of the same; not run unless asked: the run that
 *                         first had them froze a hosted Mac (run.sh --risky)
 *   metalprobe nocopy     a buffer laid over our own pages: the processor
 *                         writes, a compute pass adds one, the processor reads
 *   metalprobe nocopy-4k  the same from an address that is a multiple of
 *                         4 KiB only, as an x86-64 program would give
 *   metalprobe alias      the buffer laid over a second address of the same pages
 *   metalprobe reserve    how long wrapping 1, 4 and 16 GiB of untouched memory takes
 *   metalprobe bench      8000 small draws and 1000 small compute passes, timed, as vkprobe's benches
 *   metalprobe long       the build of one long compute program, timed, as vkprobe's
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

/* For the cases that are not run unless asked (below): each step said, and on
 * disk, before it is taken. */
static int saying_steps;
static void step(const char *name, const char *what) {
    if (!saying_steps) return;
    printf("STEP metal.%s: %s\n", name, what);
    fflush(stdout);
    fsync(fileno(stdout));
}

/* Lays a buffer over `words` (seen by the processor at `check`, the same
 * pages), then: processor writes, pass adds one, processor reads, twice. */
static void round_trip(const char *name, id<MTLDevice> device, uint32_t *words, uint32_t *check, size_t bytes) {
    step(name, "laying the buffer over the pages");
    id<MTLBuffer> buffer = [device newBufferWithBytesNoCopy:words length:bytes options:MTLResourceStorageModeShared deallocator:nil];
    step(name, "the buffer is made");
    if (buffer == nil) {
        printf("CASE metal.%s: INFO the device refused the buffer (address %% 16384 = %lu, length %zu) (%s)\n", name,
            (unsigned long)((uintptr_t)words % PAGE), bytes, arch());
        return;
    }
    int same_address = buffer.contents == (void *)words;
    int right = 1;
    /* After a pass, a word is one more than we wrote (the pass saw our write and we
     * see its own), or as we wrote it (we do not see what the pass wrote, or it
     * wrote nothing), or something else (the pass worked from older contents). */
    uint32_t plus_one[2] = { 0, 0 }, unchanged[2] = { 0, 0 }, other[2] = { 0, 0 };
    char pieces[WORDS / 1024 + 1]; /* one mark for each 4 KiB of the buffer, first pass */
    memset(pieces, 0, sizeof pieces);
    for (int round = 0; round < 2; round++) {
        step(name, round == 0 ? "the processor writes, first pass" : "the processor writes, second pass");
        for (uint32_t i = 0; i < WORDS; i++) check[i] = i * (round + 3);
        step(name, "the pass runs");
        NSString *failed = add_one(device, buffer);
        step(name, "the pass is done, the processor reads");
        if (failed != nil) {
            printf("CASE metal.%s: WRONG %s (%s)\n", name, failed.UTF8String, arch());
            return;
        }
        for (uint32_t i = 0; i < WORDS; i++) {
            if (round == 0 && i % 1024 == 0) pieces[i / 1024] = check[i] == i * 3 + 1 ? '1' : '0';
            if (check[i] == i * (round + 3) + 1) plus_one[round]++;
            else if (check[i] == i * (round + 3)) unchanged[round]++;
            else other[round]++;
        }
        right &= plus_one[round] == WORDS;
    }
    printf("CASE metal.%s: %s buffer accepted, contents %s our address, the pass %s our pages with no copy (%s)", name,
        right ? "OK" : "WRONG", same_address ? "is" : "is not", right ? "read and wrote" : "did not read or write", arch());
    if (!right) printf("; of %u words, first pass: %u one more, %u as written, %u other; second pass: %u, %u, %u; by 4 KiB piece (1 shared): %s; address %% 16384 = %lu",
        (unsigned)WORDS, plus_one[0], unchanged[0], other[0], plus_one[1], unchanged[1], other[1], pieces, (unsigned long)((uintptr_t)words % PAGE));
    printf("\n");
}

/* The control of the cases above: a buffer the device makes itself, shared with the
 * processor. If this one fails too, the fault is not in laying a buffer over our pages. */
static void case_shared(void) {
    id<MTLDevice> device = open_device("shared");
    id<MTLBuffer> buffer = [device newBufferWithLength:WORDS * 4 options:MTLResourceStorageModeShared];
    if (buffer == nil) { printf("CASE metal.shared: INFO the device refused the buffer (%s)\n", arch()); return; }
    uint32_t *words = buffer.contents;
    uint32_t right = 0;
    for (uint32_t i = 0; i < WORDS; i++) words[i] = i * 5;
    NSString *failed = add_one(device, buffer);
    if (failed != nil) { printf("CASE metal.shared: WRONG %s (%s)\n", failed.UTF8String, arch()); return; }
    for (uint32_t i = 0; i < WORDS; i++) right += words[i] == i * 5 + 1;
    printf("CASE metal.shared: %s a buffer of the device's own, shared: %u of %u words one more after the pass (%s)\n",
        right == WORDS ? "OK" : "WRONG", right, (unsigned)WORDS, arch());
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

/* ---- the cases below are not run unless asked (run.sh --risky) ----
 * The run that first had them froze a hosted Mac for good: the whole machine,
 * not this program. Which of them did it is not known. Each says every step
 * it is about to take and has the line on disk before taking it, so that the
 * report of a frozen machine names the step. */

/* The plain case again, three times, each on pages of its own: on a hosted Mac
 * one run shared every page and another a few only, from the same kind of address. */
static void case_nocopy_repeat(void) {
    saying_steps = 1;
    id<MTLDevice> device = open_device("nocopy-repeat");
    for (int i = 0; i < 3; i++) {
        step("nocopy-repeat", i == 0 ? "first of three" : i == 1 ? "second of three" : "third of three");
        uint32_t *words = own_pages(WORDS * 4);
        if (words == NULL) { printf("CASE metal.nocopy-repeat: SKIP no memory\n"); return; }
        round_trip("nocopy-repeat", device, words, words, WORDS * 4);
    }
}

/* Over pages the processor has already written: memory a program has been using
 * is what a runtime lays buffers over, not fresh pages. At an address that is a
 * multiple of 16 KiB, or (`shifted`) 4 KiB past one. */
static void case_nocopy_touched(int shifted) {
    saying_steps = 1;
    const char *name = shifted ? "nocopy-touched-4k" : "nocopy-touched";
    id<MTLDevice> device = open_device(name);
    uint32_t *words = own_pages(WORDS * 4 + 2 * PAGE);
    if (words == NULL) { printf("CASE metal.%s: SKIP no memory\n", name); return; }
    step(name, "writing the pages");
    memset(words, 0x5a, WORDS * 4 + 2 * PAGE);
    uint32_t *at = shifted ? (uint32_t *)((uint8_t *)words + 4096) : words;
    round_trip(name, device, at, at, WORDS * 4);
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

/* ---- benches: the same frame's worth of small draws and small compute
 * passes as vkprobe's, given to Metal with nothing in between ---- */

#define BENCH_DRAWS 8000u
#define BENCH_PASSES 1000u
#define BENCH_ROUNDS 5

static NSString *const kBenchSource =
    @"#include <metal_stdlib>\n"
    @"using namespace metal;\n"
    @"struct Corner { float4 position [[position]]; };\n"
    @"vertex Corner bench_vertex(uint v [[vertex_id]]) {\n"
    @"    Corner c;\n"
    @"    c.position = float4(float((v << 1) & 2) * 2.0 - 1.0, float(v & 2) * 2.0 - 1.0, 0.0, 1.0);\n"
    @"    return c;\n"
    @"}\n"
    @"fragment float4 bench_fragment(Corner in [[stage_in]], constant uint &number [[buffer(0)]], constant uint &table [[buffer(1)]]) {\n"
    @"    return float4(float((number + table) & 255u) / 255.0, 0.0, 0.0, 1.0);\n"
    @"}\n"
    @"kernel void bench_pass(device uint *data [[buffer(0)]], constant uint &number [[buffer(1)]], constant uint &which [[buffer(2)]],\n"
    @"                       uint id [[thread_position_in_grid]]) {\n"
    @"    data[(number & 15u) * 64u + id] += which;\n"
    @"}\n";

/* Processor time of the whole process, every thread, as vkprobe counts it. */
static double cpu_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t);
    return (double)t.tv_sec * 1000.0 + (double)t.tv_nsec / 1e6;
}
static double cpu_spent[BENCH_ROUNDS];

static void bench_say(const char *what, unsigned count, const double *recorded, const double *ran) {
    double r = recorded[0], g = ran[0], total = recorded[0] + ran[0], cpu = cpu_spent[0];
    for (int i = 1; i < BENCH_ROUNDS; i++) {
        if (recorded[i] < r) r = recorded[i];
        if (ran[i] < g) g = ran[i];
        if (recorded[i] + ran[i] < total) total = recorded[i] + ran[i];
        if (cpu_spent[i] < cpu) cpu = cpu_spent[i];
    }
    printf("bench metal %s (%s): %u, best of %d rounds: recorded in %.3f ms, submitted and finished in %.3f ms, both %.3f ms (%.3f us each), processor time of the process %.3f ms\n",
        what, arch(), count, BENCH_ROUNDS, r, g, total, total * 1000.0 / count, cpu);
}

static void case_bench(void) {
    id<MTLDevice> device = open_device("bench");
    NSError *error = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:kBenchSource options:nil error:&error];
    if (library == nil) { printf("CASE metal.bench: WRONG shaders did not compile: %s\n", error.localizedDescription.UTF8String); return; }
    MTLRenderPipelineDescriptor *described = [[MTLRenderPipelineDescriptor alloc] init];
    described.vertexFunction = [library newFunctionWithName:@"bench_vertex"];
    described.fragmentFunction = [library newFunctionWithName:@"bench_fragment"];
    described.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    id<MTLRenderPipelineState> draws = [device newRenderPipelineStateWithDescriptor:described error:&error];
    id<MTLComputePipelineState> passes = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"bench_pass"] error:&error];
    if (draws == nil || passes == nil) { printf("CASE metal.bench: WRONG no pipeline: %s\n", error.localizedDescription.UTF8String); return; }
    MTLTextureDescriptor *picture = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:64 mipmapped:NO];
    picture.usage = MTLTextureUsageRenderTarget;
    picture.storageMode = MTLStorageModePrivate;
    id<MTLTexture> target = [device newTextureWithDescriptor:picture];
    id<MTLBuffer> data = [device newBufferWithLength:16 * 64 * 4 options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> queue = [device newCommandQueue];
    if (target == nil || data == nil || queue == nil) { printf("CASE metal.bench: WRONG no target, buffer or queue\n"); return; }
    double recorded[BENCH_ROUNDS], ran[BENCH_ROUNDS];

    for (int round = 0; round < BENCH_ROUNDS; round++) {
        @autoreleasepool {
            id<MTLCommandBuffer> commands = [queue commandBuffer];
            MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
            pass.colorAttachments[0].texture = target;
            pass.colorAttachments[0].loadAction = MTLLoadActionClear;
            pass.colorAttachments[0].storeAction = MTLStoreActionStore;
            double t = now_ms(), c0 = cpu_ms();
            id<MTLRenderCommandEncoder> encoder = [commands renderCommandEncoderWithDescriptor:pass];
            [encoder setRenderPipelineState:draws];
            [encoder setViewport:(MTLViewport){ 0, 0, 8, 8, 0, 1 }];
            uint32_t table = 8;
            for (uint32_t d = 0; d < BENCH_DRAWS; d++) {
                [encoder setFragmentBytes:&d length:4 atIndex:0];
                [encoder setFragmentBytes:&table length:4 atIndex:1];
                [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            }
            [encoder endEncoding];
            recorded[round] = now_ms() - t;
            t = now_ms();
            [commands commit];
            [commands waitUntilCompleted];
            ran[round] = now_ms() - t;
            cpu_spent[round] = cpu_ms() - c0;
            if (commands.error != nil) { printf("CASE metal.bench: WRONG draws failed: %s\n", commands.error.localizedDescription.UTF8String); return; }
        }
    }
    bench_say("draws", BENCH_DRAWS, recorded, ran);
    for (int round = 0; round < BENCH_ROUNDS; round++) {
        @autoreleasepool {
            id<MTLCommandBuffer> commands = [queue commandBuffer];
            double t = now_ms(), c0 = cpu_ms();
            id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
            [encoder setComputePipelineState:passes];
            [encoder setBuffer:data offset:0 atIndex:0];
            for (uint32_t k = 0; k < BENCH_PASSES; k++) {
                uint32_t number = k % 16, which = (number * 7 + 2) % 16;
                [encoder setBytes:&number length:4 atIndex:1];
                [encoder setBytes:&which length:4 atIndex:2];
                [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            [encoder endEncoding];
            recorded[round] = now_ms() - t;
            t = now_ms();
            [commands commit];
            [commands waitUntilCompleted];
            ran[round] = now_ms() - t;
            cpu_spent[round] = cpu_ms() - c0;
            if (commands.error != nil) { printf("CASE metal.bench: WRONG passes failed: %s\n", commands.error.localizedDescription.UTF8String); return; }
        }
    }
    bench_say("passes", BENCH_PASSES, recorded, ran);
    printf("CASE metal.bench: OK both benches ran (%s)\n", arch());
}

/* The long program of vkprobe (shaders/tables.hlsl, cs_big), written in Metal's own
 * language: what Metal alone takes to build it, and whether it computes the same. */
#define LONG_STEPS 512u

static void case_long(void) {
    id<MTLDevice> device = open_device("long");
    NSMutableString *source = [NSMutableString stringWithString:
        @"#include <metal_stdlib>\n"
        @"using namespace metal;\n"
        @"kernel void long_program(device uint *result [[buffer(0)]], const device uint *words [[buffer(1)]], constant uint &salt [[buffer(2)]],\n"
        @"                         uint id [[thread_position_in_grid]]) {\n"
        @"    uint a = id, b = salt;\n"];
    for (unsigned k = 0; k < LONG_STEPS; k++)
        [source appendFormat:@"    a = a * 1664525u + 1013904223u + %uu; b ^= (a >> 7) + words[(a >> 3) & 3]; if (b & 1) a += b; else a ^= b << 1;\n", k];
    [source appendString:@"    result[id] = a ^ b;\n}\n"];

    NSError *error = nil;
    double t = now_ms();
    id<MTLLibrary> library = [device newLibraryWithSource:source options:nil error:&error];
    double library_ms = now_ms() - t;
    if (library == nil) { printf("CASE metal.long: WRONG did not compile: %s\n", error.localizedDescription.UTF8String); return; }
    t = now_ms();
    id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"long_program"] error:&error];
    double pipeline_ms = now_ms() - t;
    if (pipeline == nil) { printf("CASE metal.long: WRONG no pipeline: %s\n", error.localizedDescription.UTF8String); return; }

    const uint32_t words[4] = { 0x9e3779b9u, 0x7f4a7c15u, 0x85ebca6bu, 0xc2b2ae35u }, salt = 0x5eed1234u;
    id<MTLBuffer> result = [device newBufferWithLength:64 * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> given = [device newBufferWithBytes:words length:sizeof words options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:result offset:0 atIndex:0];
    [encoder setBuffer:given offset:0 atIndex:1];
    [encoder setBytes:&salt length:4 atIndex:2];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [encoder endEncoding];
    t = now_ms();
    [commands commit];
    [commands waitUntilCompleted];
    double run_ms = now_ms() - t;
    if (commands.error != nil) { printf("CASE metal.long: WRONG the run failed: %s\n", commands.error.localizedDescription.UTF8String); return; }

    unsigned wrong = 0;
    const uint32_t *got = result.contents;
    for (uint32_t i = 0; i < 64; i++) {
        uint32_t a = i, b = salt;
        for (uint32_t k = 0; k < LONG_STEPS; k++) {
            a = a * 1664525u + 1013904223u + k;
            b ^= (a >> 7) + words[(a >> 3) & 3];
            if (b & 1) a += b; else a ^= b << 1;
        }
        wrong += got[i] != (a ^ b);
    }
    printf("CASE metal.long: %s %u of 64 words right; source to library %.2f ms, library to pipeline %.2f ms, first run %.2f ms (%s)\n",
        wrong ? "WRONG" : "OK", 64 - wrong, library_ms, pipeline_ms, run_ms, arch());
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    @autoreleasepool {
        const char *which = argc > 1 ? argv[1] : "";
        if (strcmp(which, "info") == 0) case_info();
        else if (strcmp(which, "shared") == 0) case_shared();
        else if (strcmp(which, "nocopy") == 0) case_nocopy();
        else if (strcmp(which, "nocopy-repeat") == 0) case_nocopy_repeat();
        else if (strcmp(which, "nocopy-touched") == 0) case_nocopy_touched(0);
        else if (strcmp(which, "nocopy-touched-4k") == 0) case_nocopy_touched(1);
        else if (strcmp(which, "nocopy-4k") == 0) case_nocopy_4k();
        else if (strcmp(which, "alias") == 0) case_alias();
        else if (strcmp(which, "reserve") == 0) case_reserve();
        else if (strcmp(which, "bench") == 0) case_bench();
        else if (strcmp(which, "long") == 0) case_long();
        else { fprintf(stderr, "usage: metalprobe info|shared|nocopy|nocopy-4k|alias|reserve|bench|long, or one of nocopy-repeat|nocopy-touched|nocopy-touched-4k (see run.sh --risky)\n"); return 2; }
    }
    return 0;
}
