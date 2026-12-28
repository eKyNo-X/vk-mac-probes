/* vkprobe: what one Vulkan driver offers, and whether its descriptor heaps
 * (VK_EXT_descriptor_heap) give the right answer.
 *
 *   vkprobe <library> info        list the device, its extensions, features and limits
 *   vkprobe <library> sets        control: 1025 descriptors through descriptor sets
 *   vkprobe <library> sets-late   the same, sets written after they are bound (update after bind)
 *   vkprobe <library> heap-const  the same through heaps, tables at constant offsets
 *   vkprobe <library> heap-push   the same, table indices pushed with the draw data
 *   vkprobe <library> heap-far    as heap-push, tables at the end of a million-slot heap
 *   vkprobe <library> heap-mixed  as heap-push, images and buffers in one table of same-size slots
 *   vkprobe <library> heap-embedded  as heap-push, the sampler given with the pipeline, one null descriptor
 *   vkprobe <library> heap-own    sixteen passes, each told by a pushed index which small set is its own
 *   vkprobe <library> bench-sets  times 8000 small draws, 1000 small passes and the build of one long program, with sets
 *   vkprobe <library> bench-sets-late  the same with sets that may be written after they are bound: where the plain
 *                                 limits are too small for the test (MoltenVK on some devices), these often are not
 *   vkprobe <library> bench-heap  the same with heaps
 *
 * <library> is a driver (libvulkan_lvp.so, libMoltenVK.dylib, ...) or a Vulkan
 * loader. The probe opens that one file and nothing else, so it reaches no
 * other driver of the machine.
 *
 * Each test runs one compute pass and one draw, off screen, and compares every
 * word and every pixel with values computed here on the processor.
 * The last line is "RESULT <test> PASS|FAIL|SKIP ...".
 *
 * Environment: VKPROBE_DEVICE=n picks the n-th device (default 0).
 *              VKPROBE_REQUIRE_CPU=1 refuses anything but a software device.
 */
#define VK_NO_PROTOTYPES
#include "vulkan/vulkan_core.h"

#include <dlfcn.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../shaders/spv.h"
#include "features_gen.h"

#define NBUF 768   /* read-only buffer descriptors */
#define NIMG 256   /* image descriptors */
#define CELLS 1024 /* words the compute pass writes */
#define SIDE 64    /* side of the picture */
#define WORD_STRIDE 256u
#define SALT 0x5eed1234u
#define FAR_SLOTS 1000000u

/* ---- functions taken from the library ---- */

#define GLOBAL_FUNCS(X) X(CreateInstance) X(EnumerateInstanceExtensionProperties)
#define INSTANCE_FUNCS(X) \
    X(EnumeratePhysicalDevices) X(GetPhysicalDeviceProperties) X(GetPhysicalDeviceProperties2) \
    X(GetPhysicalDeviceFeatures2) X(GetPhysicalDeviceMemoryProperties) \
    X(GetPhysicalDeviceQueueFamilyProperties) X(EnumerateDeviceExtensionProperties) \
    X(CreateDevice) X(GetDeviceProcAddr)
#define DEVICE_FUNCS(X) \
    X(GetDeviceQueue) X(CreateBuffer) X(GetBufferMemoryRequirements) X(AllocateMemory) \
    X(BindBufferMemory) X(MapMemory) X(GetBufferDeviceAddress) X(CreateImage) \
    X(GetImageMemoryRequirements) X(BindImageMemory) X(CreateImageView) X(CreateSampler) \
    X(CreateShaderModule) X(CreateComputePipelines) X(CreateGraphicsPipelines) \
    X(CreateDescriptorSetLayout) X(CreatePipelineLayout) X(CreateDescriptorPool) \
    X(AllocateDescriptorSets) X(UpdateDescriptorSets) X(CreateCommandPool) \
    X(AllocateCommandBuffers) X(BeginCommandBuffer) X(EndCommandBuffer) X(CmdBindPipeline) \
    X(CmdBindDescriptorSets) X(CmdPushConstants) X(CmdDispatch) X(CmdDraw) \
    X(CmdBeginRendering) X(CmdEndRendering) X(CmdPipelineBarrier) X(CmdCopyBufferToImage) \
    X(CmdCopyImageToBuffer) X(QueueSubmit) X(QueueWaitIdle) X(DeviceWaitIdle)
#define HEAP_FUNCS(X) \
    X(WriteResourceDescriptorsEXT) X(WriteSamplerDescriptorsEXT) X(CmdBindResourceHeapEXT) \
    X(CmdBindSamplerHeapEXT) X(CmdPushDataEXT)

#define DECLARE(name) static PFN_vk##name vk##name;
GLOBAL_FUNCS(DECLARE) INSTANCE_FUNCS(DECLARE) DEVICE_FUNCS(DECLARE) HEAP_FUNCS(DECLARE)
static PFN_vkEnumerateInstanceVersion vkEnumerateInstanceVersion;

typedef PFN_vkVoidFunction (VKAPI_PTR *get_proc)(VkInstance, const char *);

static const char *test_name = "?";

static void finish(const char *verdict, const char *fmt, ...) {
    va_list ap;
    printf("RESULT %s %s ", test_name, verdict);
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
    printf("\n");
    fflush(stdout);
    exit(strcmp(verdict, "FAIL") == 0 ? 1 : 0);
}

#define CHECK(call) do { VkResult r_ = (call); if (r_ != VK_SUCCESS) finish("FAIL", "%s returned %d (line %d)", #call, (int)r_, __LINE__); } while (0)

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1000.0 + (double)t.tv_nsec / 1e6;
}

static uint32_t hash32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}
static uint32_t word_at(uint32_t buffer, uint32_t k) { return hash32(buffer * 4 + k + 0x1000u); }
static uint32_t texel_at(uint32_t image, uint32_t x, uint32_t y) { return hash32(image * 16 + y * 4 + x + 0x9000u); }

static uint64_t align_up(uint64_t v, uint64_t a) { return a ? (v + a - 1) / a * a : v; }

/* ---- device ---- */

static VkInstance instance;
static VkPhysicalDevice gpu;
static VkDevice device;
static VkQueue queue;
static uint32_t queue_family;
static VkCommandPool pool;
static VkPhysicalDeviceProperties gpu_props;
static VkPhysicalDeviceMemoryProperties memory_props;
static VkExtensionProperties *extensions;
static uint32_t extension_count;
static uint32_t api; /* what the device and we both speak */

static int has_extension(const char *name) {
    for (uint32_t i = 0; i < extension_count; i++)
        if (strcmp(extensions[i].extensionName, name) == 0) return 1;
    return 0;
}

static int by_name(const void *a, const void *b) {
    return strcmp(((const VkExtensionProperties *)a)->extensionName, ((const VkExtensionProperties *)b)->extensionName);
}

static void open_instance(const char *path) {
    void *lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!lib) finish("SKIP", "cannot open the library: %s", dlerror());
    get_proc gipa = (get_proc)dlsym(lib, "vk_icdGetInstanceProcAddr");
    const char *how = "driver";
    if (gipa) {
        VkResult (VKAPI_PTR *negotiate)(uint32_t *) = (VkResult (VKAPI_PTR *)(uint32_t *))dlsym(lib, "vk_icdNegotiateLoaderICDInterfaceVersion");
        uint32_t version = 7;
        if (negotiate && negotiate(&version) != VK_SUCCESS) finish("SKIP", "the driver refused interface version 7");
        printf("icd_interface: %u\n", negotiate ? version : 0);
    } else {
        gipa = (get_proc)dlsym(lib, "vkGetInstanceProcAddr");
        how = "loader";
    }
    if (!gipa) finish("SKIP", "the library exports neither vk_icdGetInstanceProcAddr nor vkGetInstanceProcAddr");
    printf("opened_as: %s\n", how);

#define LOAD_GLOBAL(name) vk##name = (PFN_vk##name)gipa(NULL, "vk" #name);
    GLOBAL_FUNCS(LOAD_GLOBAL)
    vkEnumerateInstanceVersion = (PFN_vkEnumerateInstanceVersion)gipa(NULL, "vkEnumerateInstanceVersion");
    if (!vkCreateInstance) finish("SKIP", "no vkCreateInstance");
    uint32_t instance_version = VK_API_VERSION_1_0;
    if (vkEnumerateInstanceVersion) vkEnumerateInstanceVersion(&instance_version);
    printf("instance_version: %u.%u.%u\n", VK_API_VERSION_MAJOR(instance_version), VK_API_VERSION_MINOR(instance_version), VK_API_VERSION_PATCH(instance_version));

    /* A loader hides the non-conformant drivers unless asked. */
    const char *wanted[1];
    uint32_t wanted_count = 0, n = 0;
    VkInstanceCreateFlags flags = 0;
    if (vkEnumerateInstanceExtensionProperties && vkEnumerateInstanceExtensionProperties(NULL, &n, NULL) == VK_SUCCESS && n) {
        VkExtensionProperties *list = calloc(n, sizeof *list);
        vkEnumerateInstanceExtensionProperties(NULL, &n, list);
        qsort(list, n, sizeof *list, by_name);
        for (uint32_t i = 0; i < n; i++) {
            if (strcmp(test_name, "info") == 0) printf("instance_extension: %s %u\n", list[i].extensionName, list[i].specVersion);
            if (strcmp(list[i].extensionName, "VK_KHR_portability_enumeration") == 0) {
                wanted[wanted_count++] = "VK_KHR_portability_enumeration";
                flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
            }
        }
        free(list);
    }
    VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "vkprobe", .pEngineName = "vkprobe",
        .apiVersion = instance_version < VK_API_VERSION_1_4 ? instance_version : VK_API_VERSION_1_4 };
    VkInstanceCreateInfo info = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .flags = flags, .pApplicationInfo = &app,
        .enabledExtensionCount = wanted_count, .ppEnabledExtensionNames = wanted };
    VkResult r = vkCreateInstance(&info, NULL, &instance);
    if (r != VK_SUCCESS) finish("SKIP", "vkCreateInstance returned %d", (int)r);
#define LOAD_INSTANCE(name) vk##name = (PFN_vk##name)gipa(instance, "vk" #name); if (!vk##name) finish("SKIP", "the library has no vk" #name);
    INSTANCE_FUNCS(LOAD_INSTANCE)

    uint32_t count = 0;
    vkEnumeratePhysicalDevices(instance, &count, NULL);
    if (!count) finish("SKIP", "no device");
    VkPhysicalDevice *all = calloc(count, sizeof *all);
    vkEnumeratePhysicalDevices(instance, &count, all);
    uint32_t pick = getenv("VKPROBE_DEVICE") ? (uint32_t)atoi(getenv("VKPROBE_DEVICE")) : 0;
    for (uint32_t i = 0; i < count; i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(all[i], &p);
        printf("device_%u: %s (type %d)%s\n", i, p.deviceName, (int)p.deviceType, i == pick ? " <- used" : "");
    }
    if (pick >= count) finish("SKIP", "no device %u", pick);
    gpu = all[pick];
    vkGetPhysicalDeviceProperties(gpu, &gpu_props);
    if (getenv("VKPROBE_REQUIRE_CPU") && gpu_props.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU)
        finish("SKIP", "VKPROBE_REQUIRE_CPU is set and this device is not a software one");
    vkGetPhysicalDeviceMemoryProperties(gpu, &memory_props);
    api = gpu_props.apiVersion < app.apiVersion ? gpu_props.apiVersion : app.apiVersion;

    vkEnumerateDeviceExtensionProperties(gpu, NULL, &extension_count, NULL);
    extensions = calloc(extension_count ? extension_count : 1, sizeof *extensions);
    vkEnumerateDeviceExtensionProperties(gpu, NULL, &extension_count, extensions);
    qsort(extensions, extension_count, sizeof *extensions, by_name);
}

/* A structure of the registry's feature table: type, next, then only VkBool32. */
struct any_features { VkStructureType sType; void *pNext; VkBool32 bits[128]; };

static int offered(const char *from) {
    char copy[512];
    snprintf(copy, sizeof copy, "%s", from);
    for (char *tok = strtok(copy, " "); tok; tok = strtok(NULL, " ")) {
        if (tok[0] == '@') {
            unsigned major = 1, minor = 0;
            sscanf(tok + 1, "%u.%u", &major, &minor);
            if (api >= VK_MAKE_API_VERSION(0, major, minor, 0)) return 1;
        } else if (has_extension(tok)) {
            return 1;
        }
    }
    return 0;
}

static void query(void *chained) {
    VkPhysicalDeviceFeatures2 f = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = chained };
    vkGetPhysicalDeviceFeatures2(gpu, &f);
}

static VkPhysicalDeviceDescriptorHeapPropertiesEXT heap_props;

static void print_info(void) {
    printf("device_name: %s\n", gpu_props.deviceName);
    printf("device_type: %d\n", (int)gpu_props.deviceType);
    printf("vendor_id: 0x%04x\n", gpu_props.vendorID);
    printf("device_api: %u.%u.%u\n", VK_API_VERSION_MAJOR(gpu_props.apiVersion), VK_API_VERSION_MINOR(gpu_props.apiVersion), VK_API_VERSION_PATCH(gpu_props.apiVersion));
    if (api >= VK_API_VERSION_1_2) {
        VkPhysicalDeviceVulkan12Properties p12 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES };
        VkPhysicalDeviceVulkan11Properties p11 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES, .pNext = &p12 };
        VkPhysicalDeviceProperties2 p = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &p11 };
        vkGetPhysicalDeviceProperties2(gpu, &p);
        printf("driver_name: %s\n", p12.driverName);
        printf("driver_info: %s\n", p12.driverInfo);
        printf("driver_id: %d\n", (int)p12.driverID);
        printf("conformance: %u.%u.%u.%u\n", p12.conformanceVersion.major, p12.conformanceVersion.minor, p12.conformanceVersion.subminor, p12.conformanceVersion.patch);
        printf("subgroup_size: %u\n", p11.subgroupSize);
        printf("subgroup_stages: 0x%x\n", p11.subgroupSupportedStages);
        printf("subgroup_operations: 0x%x\n", p11.subgroupSupportedOperations);
        printf("max_update_after_bind_descriptors_in_all_pools: %u\n", p12.maxUpdateAfterBindDescriptorsInAllPools);
        printf("max_per_stage_update_after_bind_resources: %u\n", p12.maxPerStageUpdateAfterBindResources);
    }
    if (has_extension("VK_EXT_subgroup_size_control") || api >= VK_API_VERSION_1_3) {
        VkPhysicalDeviceSubgroupSizeControlProperties s = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES };
        VkPhysicalDeviceProperties2 p = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &s };
        vkGetPhysicalDeviceProperties2(gpu, &p);
        printf("subgroup_size_range: %u..%u\n", s.minSubgroupSize, s.maxSubgroupSize);
    }
    const VkPhysicalDeviceLimits *l = &gpu_props.limits;
    printf("limit max_image_dimension_2d: %u\n", l->maxImageDimension2D);
    printf("limit max_memory_allocation_count: %u\n", l->maxMemoryAllocationCount);
    printf("limit max_sampler_allocation_count: %u\n", l->maxSamplerAllocationCount);
    printf("limit max_bound_descriptor_sets: %u\n", l->maxBoundDescriptorSets);
    printf("limit max_per_stage_samplers: %u\n", l->maxPerStageDescriptorSamplers);
    printf("limit max_per_stage_uniform_buffers: %u\n", l->maxPerStageDescriptorUniformBuffers);
    printf("limit max_per_stage_storage_buffers: %u\n", l->maxPerStageDescriptorStorageBuffers);
    printf("limit max_per_stage_sampled_images: %u\n", l->maxPerStageDescriptorSampledImages);
    printf("limit max_per_stage_storage_images: %u\n", l->maxPerStageDescriptorStorageImages);
    printf("limit max_per_stage_resources: %u\n", l->maxPerStageResources);
    printf("limit max_push_constants_size: %u\n", l->maxPushConstantsSize);
    printf("limit max_compute_work_group_invocations: %u\n", l->maxComputeWorkGroupInvocations);
    printf("limit max_color_attachments: %u\n", l->maxColorAttachments);
    printf("limit min_storage_buffer_offset_alignment: %llu\n", (unsigned long long)l->minStorageBufferOffsetAlignment);
    printf("limit min_uniform_buffer_offset_alignment: %llu\n", (unsigned long long)l->minUniformBufferOffsetAlignment);
    printf("limit buffer_image_granularity: %llu\n", (unsigned long long)l->bufferImageGranularity);
    printf("limit sparse_address_space_size: %llu\n", (unsigned long long)l->sparseAddressSpaceSize);
    for (uint32_t i = 0; i < memory_props.memoryHeapCount; i++)
        printf("memory_heap_%u: %llu MiB flags 0x%x\n", i, (unsigned long long)(memory_props.memoryHeaps[i].size >> 20), memory_props.memoryHeaps[i].flags);
    for (uint32_t i = 0; i < memory_props.memoryTypeCount; i++)
        printf("memory_type_%u: heap %u flags 0x%x\n", i, memory_props.memoryTypes[i].heapIndex, memory_props.memoryTypes[i].propertyFlags);

    if (has_extension("VK_EXT_descriptor_heap")) {
        const VkPhysicalDeviceDescriptorHeapPropertiesEXT *h = &heap_props;
        printf("heap sampler_heap_alignment: %llu\n", (unsigned long long)h->samplerHeapAlignment);
        printf("heap resource_heap_alignment: %llu\n", (unsigned long long)h->resourceHeapAlignment);
        printf("heap max_sampler_heap_size: %llu\n", (unsigned long long)h->maxSamplerHeapSize);
        printf("heap max_resource_heap_size: %llu\n", (unsigned long long)h->maxResourceHeapSize);
        printf("heap min_sampler_heap_reserved_range: %llu\n", (unsigned long long)h->minSamplerHeapReservedRange);
        printf("heap min_sampler_heap_reserved_range_with_embedded: %llu\n", (unsigned long long)h->minSamplerHeapReservedRangeWithEmbedded);
        printf("heap min_resource_heap_reserved_range: %llu\n", (unsigned long long)h->minResourceHeapReservedRange);
        printf("heap sampler_descriptor_size: %llu align %llu\n", (unsigned long long)h->samplerDescriptorSize, (unsigned long long)h->samplerDescriptorAlignment);
        printf("heap image_descriptor_size: %llu align %llu\n", (unsigned long long)h->imageDescriptorSize, (unsigned long long)h->imageDescriptorAlignment);
        printf("heap buffer_descriptor_size: %llu align %llu\n", (unsigned long long)h->bufferDescriptorSize, (unsigned long long)h->bufferDescriptorAlignment);
        printf("heap max_push_data_size: %llu\n", (unsigned long long)h->maxPushDataSize);
        printf("heap max_embedded_samplers: %u\n", h->maxDescriptorHeapEmbeddedSamplers);
        printf("heap sparse_heaps: %u protected_heaps: %u\n", h->sparseDescriptorHeaps, h->protectedDescriptorHeaps);
    }

    for (uint32_t i = 0; i < extension_count; i++)
        printf("extension: %s %u\n", extensions[i].extensionName, extensions[i].specVersion);

    VkPhysicalDeviceFeatures2 base = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
    vkGetPhysicalDeviceFeatures2(gpu, &base);
    printf("features VkPhysicalDeviceFeatures:");
    for (size_t i = 0; i < sizeof base.features / sizeof(VkBool32); i++) printf("%u", ((const VkBool32 *)&base.features)[i] ? 1 : 0);
    printf("\n");
    for (size_t i = 0; i < sizeof feature_table / sizeof feature_table[0]; i++) {
        const struct feature_table *t = &feature_table[i];
        if (!offered(t->from)) continue;
        struct any_features f;
        memset(&f, 0, sizeof f);
        f.sType = (VkStructureType)t->stype;
        query(&f);
        printf("features %s:", t->name);
        char names[2048];
        snprintf(names, sizeof names, "%s", t->members);
        uint32_t k = 0;
        for (char *tok = strtok(names, " "); tok; tok = strtok(NULL, " "), k++) printf(" %s=%u", tok, f.bits[k] ? 1 : 0);
        printf("\n");
    }
}

static VkPhysicalDeviceFeatures2 enabled;
static VkPhysicalDeviceVulkan11Features enabled11;
static VkPhysicalDeviceVulkan12Features enabled12;
static VkPhysicalDeviceVulkan13Features enabled13;
static VkPhysicalDeviceVulkan14Features enabled14;
static VkPhysicalDeviceMaintenance5Features enabled_m5;
static VkPhysicalDeviceDescriptorHeapFeaturesEXT enabled_heap;
static VkPhysicalDeviceRobustness2FeaturesKHR enabled_robust;
static int heap_ready;

static void read_heap_properties(void) {
    if (!has_extension("VK_EXT_descriptor_heap")) return;
    heap_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_PROPERTIES_EXT;
    VkPhysicalDeviceProperties2 p = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &heap_props };
    vkGetPhysicalDeviceProperties2(gpu, &p);
}

static void open_device(int want_heap) {
    if (api < VK_API_VERSION_1_3) finish("SKIP", "the device speaks Vulkan %u.%u, the tests need 1.3", VK_API_VERSION_MAJOR(api), VK_API_VERSION_MINOR(api));
    const char *names[8];
    uint32_t count = 0;
    void **tail = &enabled.pNext;
    enabled.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
#define CHAIN(s, type) do { (s).sType = (type); *tail = &(s); tail = &(s).pNext; } while (0)
    CHAIN(enabled11, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES);
    CHAIN(enabled12, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES);
    CHAIN(enabled13, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES);
    if (api >= VK_API_VERSION_1_4) {
        CHAIN(enabled14, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES);
    } else if (has_extension("VK_KHR_maintenance5")) {
        CHAIN(enabled_m5, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES);
        names[count++] = "VK_KHR_maintenance5";
    }
    if (has_extension("VK_KHR_portability_subset")) names[count++] = "VK_KHR_portability_subset";
    if (want_heap) {
        if (!has_extension("VK_EXT_descriptor_heap")) finish("SKIP", "the driver does not offer VK_EXT_descriptor_heap");
        if (api < VK_API_VERSION_1_4 && !has_extension("VK_KHR_maintenance5")) finish("SKIP", "descriptor heaps without Vulkan 1.4 or VK_KHR_maintenance5");
        CHAIN(enabled_heap, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES_EXT);
        names[count++] = "VK_EXT_descriptor_heap";
    }
    const char *robust = has_extension("VK_KHR_robustness2") ? "VK_KHR_robustness2" : has_extension("VK_EXT_robustness2") ? "VK_EXT_robustness2" : NULL;
    if (want_heap && robust) {
        CHAIN(enabled_robust, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_KHR);
        names[count++] = robust;
    }
    vkGetPhysicalDeviceFeatures2(gpu, &enabled);
    enabled_robust.robustBufferAccess2 = VK_FALSE;
    enabled_robust.robustImageAccess2 = VK_FALSE;
    /* Everything the device offers stays on, except what needs more care than a probe gives. */
    enabled.features.robustBufferAccess = VK_FALSE;
    enabled11.protectedMemory = VK_FALSE;
    enabled12.bufferDeviceAddressCaptureReplay = VK_FALSE;
    enabled_heap.descriptorHeapCaptureReplay = VK_FALSE;
    if (want_heap && !enabled_heap.descriptorHeap) finish("SKIP", "VK_EXT_descriptor_heap is listed but its feature is off");
    if (!enabled12.bufferDeviceAddress) finish("SKIP", "no bufferDeviceAddress");
    if (!enabled13.dynamicRendering) finish("SKIP", "no dynamicRendering");
    if (!enabled12.runtimeDescriptorArray || !enabled12.shaderSampledImageArrayNonUniformIndexing || !enabled12.shaderStorageBufferArrayNonUniformIndexing)
        finish("SKIP", "no runtime descriptor arrays with non-uniform indexing (runtime %u, images %u, buffers %u)",
            enabled12.runtimeDescriptorArray, enabled12.shaderSampledImageArrayNonUniformIndexing, enabled12.shaderStorageBufferArrayNonUniformIndexing);

    uint32_t families = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &families, NULL);
    VkQueueFamilyProperties *family = calloc(families ? families : 1, sizeof *family);
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &families, family);
    queue_family = UINT32_MAX;
    for (uint32_t i = 0; i < families; i++)
        if ((family[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && (family[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) { queue_family = i; break; }
    if (queue_family == UINT32_MAX) finish("SKIP", "no queue that both draws and computes");

    float priority = 1.0f;
    VkDeviceQueueCreateInfo q = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = queue_family, .queueCount = 1, .pQueuePriorities = &priority };
    VkDeviceCreateInfo info = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &enabled, .queueCreateInfoCount = 1, .pQueueCreateInfos = &q,
        .enabledExtensionCount = count, .ppEnabledExtensionNames = names };
    CHECK(vkCreateDevice(gpu, &info, NULL, &device));
#define LOAD_DEVICE(name) vk##name = (PFN_vk##name)vkGetDeviceProcAddr(device, "vk" #name); if (!vk##name) finish("FAIL", "the device has no vk" #name);
    DEVICE_FUNCS(LOAD_DEVICE)
    if (want_heap) { HEAP_FUNCS(LOAD_DEVICE) heap_ready = 1; }
    vkGetDeviceQueue(device, queue_family, 0, &queue);
    VkCommandPoolCreateInfo cp = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = queue_family };
    CHECK(vkCreateCommandPool(device, &cp, NULL, &pool));
}

/* ---- memory, buffers, images ---- */

static uint32_t memory_type(uint32_t allowed, VkMemoryPropertyFlags want) {
    for (uint32_t i = 0; i < memory_props.memoryTypeCount; i++)
        if ((allowed & (1u << i)) && (memory_props.memoryTypes[i].propertyFlags & want) == want) return i;
    finish("FAIL", "no memory type with flags 0x%x among 0x%x", want, allowed);
    return 0;
}

struct buffer { VkBuffer handle; VkDeviceMemory memory; void *host; VkDeviceAddress address; VkDeviceSize size; };

static struct buffer make_buffer(VkDeviceSize size, VkBufferUsageFlags usage) {
    struct buffer b = { .size = size };
    VkBufferCreateInfo info = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size, .usage = usage, .sharingMode = VK_SHARING_MODE_EXCLUSIVE };
    CHECK(vkCreateBuffer(device, &info, NULL, &b.handle));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device, b.handle, &req);
    VkMemoryAllocateFlagsInfo flags = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT };
    VkMemoryAllocateInfo alloc = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size,
        .pNext = (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) ? &flags : NULL,
        .memoryTypeIndex = memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) };
    CHECK(vkAllocateMemory(device, &alloc, NULL, &b.memory));
    CHECK(vkBindBufferMemory(device, b.handle, b.memory, 0));
    CHECK(vkMapMemory(device, b.memory, 0, VK_WHOLE_SIZE, 0, &b.host));
    if (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) {
        VkBufferDeviceAddressInfo a = { .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = b.handle };
        b.address = vkGetBufferDeviceAddress(device, &a);
    }
    return b;
}

static VkCommandBuffer begin(void) {
    VkCommandBuffer cb;
    VkCommandBufferAllocateInfo a = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    CHECK(vkAllocateCommandBuffers(device, &a, &cb));
    VkCommandBufferBeginInfo b = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    CHECK(vkBeginCommandBuffer(cb, &b));
    return cb;
}

static double run(VkCommandBuffer cb) {
    CHECK(vkEndCommandBuffer(cb));
    VkSubmitInfo s = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb };
    double t = now_ms();
    CHECK(vkQueueSubmit(queue, 1, &s, VK_NULL_HANDLE));
    CHECK(vkQueueWaitIdle(queue));
    return now_ms() - t;
}

static const VkImageSubresourceRange whole = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };

static VkImageMemoryBarrier barrier(VkImage image, VkImageLayout from, VkImageLayout to, VkAccessFlags before, VkAccessFlags after) {
    VkImageMemoryBarrier b = { .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .srcAccessMask = before, .dstAccessMask = after, .oldLayout = from, .newLayout = to,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = image, .subresourceRange = whole };
    return b;
}

static VkImage picture[NIMG];
static VkImageViewCreateInfo picture_view[NIMG];
static VkImage target;
static VkImageView target_view;
static struct buffer words, result, readback;

static VkImage make_image(uint32_t side, VkImageUsageFlags usage, VkDeviceMemory memory, VkDeviceSize offset, VkMemoryRequirements *req) {
    VkImage image;
    VkImageCreateInfo info = { .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = VK_FORMAT_R8G8B8A8_UNORM,
        .extent = { side, side, 1 }, .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage, .sharingMode = VK_SHARING_MODE_EXCLUSIVE, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED };
    CHECK(vkCreateImage(device, &info, NULL, &image));
    if (req) vkGetImageMemoryRequirements(device, image, req);
    if (memory) CHECK(vkBindImageMemory(device, image, memory, offset));
    return image;
}

static VkImageViewCreateInfo view_of(VkImage image) {
    VkImageViewCreateInfo v = { .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = image, .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = VK_FORMAT_R8G8B8A8_UNORM, .subresourceRange = whole };
    return v;
}

static void make_resources(void) {
    if (gpu_props.limits.minStorageBufferOffsetAlignment > WORD_STRIDE)
        finish("SKIP", "storage buffer offsets need an alignment of %llu", (unsigned long long)gpu_props.limits.minStorageBufferOffsetAlignment);
    words = make_buffer(NBUF * WORD_STRIDE, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
    memset(words.host, 0xee, NBUF * WORD_STRIDE);
    for (uint32_t b = 0; b < NBUF; b++)
        for (uint32_t k = 0; k < 4; k++) {
            uint32_t w = word_at(b, k);
            memcpy((char *)words.host + b * WORD_STRIDE + k * 4, &w, 4);
        }
    result = make_buffer(CELLS * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
    memset(result.host, 0xcd, CELLS * 4);
    readback = make_buffer(SIDE * SIDE * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    memset(readback.host, 0xcd, SIDE * SIDE * 4);

    /* The small images share one block of memory. */
    VkMemoryRequirements req;
    picture[0] = make_image(4, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_NULL_HANDLE, 0, &req);
    VkDeviceSize step = align_up(req.size, req.alignment);
    VkMemoryAllocateInfo alloc = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = step * NIMG, .memoryTypeIndex = memory_type(req.memoryTypeBits, 0) };
    VkDeviceMemory memory;
    CHECK(vkAllocateMemory(device, &alloc, NULL, &memory));
    CHECK(vkBindImageMemory(device, picture[0], memory, 0));
    for (uint32_t i = 1; i < NIMG; i++) picture[i] = make_image(4, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, memory, step * i, NULL);
    for (uint32_t i = 0; i < NIMG; i++) picture_view[i] = view_of(picture[i]);

    struct buffer staging = make_buffer(NIMG * 64, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    for (uint32_t i = 0; i < NIMG; i++)
        for (uint32_t y = 0; y < 4; y++)
            for (uint32_t x = 0; x < 4; x++) {
                uint32_t t = texel_at(i, x, y);
                uint8_t bytes[4] = { (uint8_t)t, (uint8_t)(t >> 8), (uint8_t)(t >> 16), (uint8_t)(t >> 24) };
                memcpy((char *)staging.host + i * 64 + (y * 4 + x) * 4, bytes, 4);
            }

    VkMemoryRequirements treq;
    target = make_image(SIDE, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_NULL_HANDLE, 0, &treq);
    VkMemoryAllocateInfo talloc = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = treq.size, .memoryTypeIndex = memory_type(treq.memoryTypeBits, 0) };
    VkDeviceMemory tmemory;
    CHECK(vkAllocateMemory(device, &talloc, NULL, &tmemory));
    CHECK(vkBindImageMemory(device, target, tmemory, 0));
    VkImageViewCreateInfo tv = view_of(target);
    CHECK(vkCreateImageView(device, &tv, NULL, &target_view));

    VkCommandBuffer cb = begin();
    static VkImageMemoryBarrier b[NIMG];
    for (uint32_t i = 0; i < NIMG; i++) b[i] = barrier(picture[i], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, NIMG, b);
    for (uint32_t i = 0; i < NIMG; i++) {
        VkBufferImageCopy c = { .bufferOffset = i * 64, .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, .imageExtent = { 4, 4, 1 } };
        vkCmdCopyBufferToImage(cb, staging.handle, picture[i], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
    }
    for (uint32_t i = 0; i < NIMG; i++) b[i] = barrier(picture[i], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, NULL, 0, NULL, NIMG, b);
    run(cb);
}

static const VkSamplerCreateInfo sampler_info[2] = {
    { .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_NEAREST, .minFilter = VK_FILTER_NEAREST, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .maxLod = VK_LOD_CLAMP_NONE },
    { .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_NEAREST, .minFilter = VK_FILTER_NEAREST, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT, .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT, .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
      .maxLod = VK_LOD_CLAMP_NONE },
};

/* ---- what the shaders must write ---- */

static int all_clamp;                      /* both samplers are the clamping one */
static uint32_t null_picture = UINT32_MAX; /* this image's descriptor is a null one: it reads zeros */
static uint32_t shown_texel(uint32_t image, uint32_t x, uint32_t y) { return image == null_picture ? 0 : texel_at(image, x, y); }
#define OWN_PASSES 16u
static uint32_t own_slot(uint32_t pass) { return (pass * 7 + 2) % OWN_PASSES; }
static uint32_t own_picture(uint32_t slot) { return (slot * 13 + 5) % NIMG; }
static uint32_t own_words(uint32_t slot) { return (slot * 29 + 7) % NBUF; }

static int check_compute(void) {
    uint32_t wrong = 0, first = UINT32_MAX;
    for (uint32_t i = 0; i < CELLS; i++) {
        uint32_t want = (i * 2654435761u) ^ word_at(i % NBUF, i & 3) ^ (shown_texel((i * 7 + 3) % NIMG, i & 3, (i >> 2) & 3) * 31u) ^ SALT;
        uint32_t got;
        memcpy(&got, (char *)result.host + i * 4, 4);
        if (got != want) { wrong++; if (first == UINT32_MAX) first = i; }
    }
    if (wrong) {
        uint32_t got;
        memcpy(&got, (char *)result.host + first * 4, 4);
        printf("compute: %u of %u words wrong, first at %u (got 0x%08x)\n", wrong, CELLS, first, got);
    } else {
        printf("compute: %u of %u words right\n", CELLS, CELLS);
    }
    return wrong == 0;
}

static int check_own(void) {
    uint32_t wrong = 0, first = UINT32_MAX;
    for (uint32_t i = 0; i < OWN_PASSES * 64; i++) {
        uint32_t slot = own_slot(i / 64);
        uint32_t want = (i * 2654435761u) ^ word_at(own_words(slot), i & 3) ^ (texel_at(own_picture(slot), i & 3, (i >> 2) & 3) * 31u) ^ SALT;
        uint32_t got;
        memcpy(&got, (char *)result.host + i * 4, 4);
        if (got != want) { wrong++; if (first == UINT32_MAX) first = i; }
    }
    if (wrong) printf("passes: %u of %u words wrong, first at %u (pass %u)\n", wrong, OWN_PASSES * 64, first, first / 64);
    else printf("passes: %u of %u words right, %u passes each with its own set\n", OWN_PASSES * 64, OWN_PASSES * 64, OWN_PASSES);
    return wrong == 0;
}

#define BIG_STEPS 512u
static int check_big(void) {
    uint32_t wrong = 0, buffer = own_words(own_slot(0));
    for (uint32_t i = 0; i < 64; i++) {
        uint32_t a = i, b = SALT, got;
        for (uint32_t k = 0; k < BIG_STEPS; k++) {
            a = a * 1664525u + 1013904223u + k;
            b ^= (a >> 7) + word_at(buffer, (a >> 3) & 3);
            if (b & 1) a += b; else a ^= b << 1;
        }
        memcpy(&got, (char *)result.host + i * 4, 4);
        wrong += got != (a ^ b);
    }
    printf("long_program: %u of 64 words right\n", 64 - wrong);
    return wrong == 0;
}

static int check_draw(void) {
    uint32_t wrong = 0, first = UINT32_MAX, worst = 0, sum = 2166136261u;
    const uint8_t *got = readback.host;
    for (uint32_t y = 0; y < SIDE; y++)
        for (uint32_t x = 0; x < SIDE; x++) {
            uint32_t cell = x + y * SIDE, image = (cell * 5 + 1) % NIMG;
            uint32_t tx = (x & 1) ? ((((x >> 1) & 1) && !all_clamp) ? 0 : 3) : (y & 3);
            uint32_t t = shown_texel(image, tx, (x >> 2) & 3);
            int bad = 0;
            for (uint32_t c = 0; c < 4; c++) {
                uint32_t g = got[cell * 4 + c], w = (t >> (8 * c)) & 255, d = g > w ? g - w : w - g;
                if (d > worst) worst = d;
                if (d) bad = 1;
                sum = (sum ^ g) * 16777619u;
            }
            if (bad) { wrong++; if (first == UINT32_MAX) first = cell; }
        }
    printf("draw: %u of %u pixels right, largest difference %u of 255, picture sum 0x%08x\n", SIDE * SIDE - wrong, SIDE * SIDE, worst, sum);
    if (wrong) printf("draw: first wrong pixel at x %u y %u\n", first % SIDE, first / SIDE);
    return wrong == 0;
}

/* ---- pipelines ---- */

static VkShaderModule module_of(const uint32_t *code, size_t bytes) {
    VkShaderModule m;
    VkShaderModuleCreateInfo info = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = bytes, .pCode = code };
    CHECK(vkCreateShaderModule(device, &info, NULL, &m));
    return m;
}

struct mappings { VkShaderDescriptorSetAndBindingMappingInfoEXT compute, pixel; };

static VkPipeline compute_pipeline, draw_pipeline;

/* The benches: a frame's worth of small draws and small compute passes, to
 * time what the driver adds to each, and one long program to time its build. */
#define BENCH_DRAWS 8000u
#define BENCH_PASSES 1000u
#define BENCH_ROUNDS 5
static int benching;
static VkPipeline bench_draw_pipeline; /* as the draw pipeline, on 8 by 8 pixels */

/* Processor time of the whole process, every thread: a driver may only note
 * the commands when they are recorded and do its work at submission, on
 * threads of its own. Compare the totals, not the parts. */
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
    printf("bench %s: %u, best of %d rounds: recorded in %.3f ms, submitted and finished in %.3f ms, both %.3f ms (%.3f us each), processor time of the process %.3f ms\n",
        what, count, BENCH_ROUNDS, r, g, total, total * 1000.0 / count, cpu);
}
static const uint32_t *pixel_code = spv_pixel;
static size_t pixel_bytes = sizeof spv_pixel;
static const char *pixel_entry = "ps_main";

/* `layout` and `maps` exclude each other: sets, or heaps. */
static void make_pipelines(VkPipelineLayout layout, const struct mappings *maps) {
    VkPipelineCreateFlags2CreateInfo heap_flag = { .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO, .flags = VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT };
    double t = now_ms();
    VkComputePipelineCreateInfo c = { .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .pNext = maps ? &heap_flag : NULL, .layout = layout,
        .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .pNext = maps ? &maps->compute : NULL, .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                   .module = module_of(spv_compute, sizeof spv_compute), .pName = "cs_main" } };
    CHECK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &c, NULL, &compute_pipeline));
    printf("compute_pipeline_ms: %.2f\n", now_ms() - t);

    t = now_ms();
    VkPipelineShaderStageCreateInfo stages[2] = {
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = module_of(spv_vertex, sizeof spv_vertex), .pName = "vs_main" },
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .pNext = maps ? &maps->pixel : NULL, .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
          .module = module_of(pixel_code, pixel_bytes), .pName = pixel_entry } };
    VkPipelineVertexInputStateCreateInfo vertex = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
    VkPipelineInputAssemblyStateCreateInfo assembly = { .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST };
    VkViewport viewport = { 0, 0, SIDE, SIDE, 0, 1 };
    VkRect2D scissor = { { 0, 0 }, { SIDE, SIDE } };
    VkPipelineViewportStateCreateInfo view = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .pViewports = &viewport, .scissorCount = 1, .pScissors = &scissor };
    VkPipelineRasterizationStateCreateInfo raster = { .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE, .lineWidth = 1.0f };
    VkPipelineMultisampleStateCreateInfo samples = { .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT };
    VkPipelineColorBlendAttachmentState attachment = { .colorWriteMask = 15 };
    VkPipelineColorBlendStateCreateInfo blend = { .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1, .pAttachments = &attachment };
    VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
    VkPipelineRenderingCreateInfo rendering = { .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, .pNext = maps ? &heap_flag : NULL, .colorAttachmentCount = 1, .pColorAttachmentFormats = &format };
    VkGraphicsPipelineCreateInfo g = { .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &rendering, .stageCount = 2, .pStages = stages,
        .pVertexInputState = &vertex, .pInputAssemblyState = &assembly, .pViewportState = &view, .pRasterizationState = &raster,
        .pMultisampleState = &samples, .pColorBlendState = &blend, .layout = layout };
    CHECK(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &g, NULL, &draw_pipeline));
    printf("draw_pipeline_ms: %.2f\n", now_ms() - t);
    if (benching) {
        viewport.width = viewport.height = 8;
        scissor.extent.width = scissor.extent.height = 8;
        CHECK(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &g, NULL, &bench_draw_pipeline));
    }
}

/* A compute pipeline of `layout` (sets) or of `maps` (heaps); says how long the driver took. */
static VkPipeline compute_of(const char *what, const uint32_t *code, size_t bytes, const char *entry, VkPipelineLayout layout, const VkShaderDescriptorSetAndBindingMappingInfoEXT *maps) {
    VkPipelineCreateFlags2CreateInfo heap_flag = { .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO, .flags = VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT };
    VkComputePipelineCreateInfo c = { .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .pNext = maps ? &heap_flag : NULL, .layout = layout,
        .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .pNext = maps, .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                   .module = module_of(code, bytes), .pName = entry } };
    VkPipeline made;
    double t = now_ms();
    CHECK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &c, NULL, &made));
    printf("%s_pipeline_ms: %.2f\n", what, now_ms() - t);
    return made;
}

/* Opens the pass the bench draws go to; vkCmdEndRendering closes it. */
static void bench_pass(VkCommandBuffer cb) {
    VkImageMemoryBarrier to_draw = barrier(target, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0, NULL, 0, NULL, 1, &to_draw);
    VkRenderingAttachmentInfo color = { .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = target_view, .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE };
    VkRenderingInfo info = { .sType = VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = { { 0, 0 }, { SIDE, SIDE } }, .layerCount = 1, .colorAttachmentCount = 1, .pColorAttachments = &color };
    vkCmdBeginRendering(cb, &info);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, bench_draw_pipeline);
}

static void record_draw(VkCommandBuffer cb) {
    VkImageMemoryBarrier to_draw = barrier(target, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0, NULL, 0, NULL, 1, &to_draw);
    VkRenderingAttachmentInfo color = { .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = target_view, .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE, .clearValue = { .color = { .float32 = { 1.0f, 0.0f, 1.0f, 0.0f } } } };
    VkRenderingInfo info = { .sType = VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = { { 0, 0 }, { SIDE, SIDE } }, .layerCount = 1, .colorAttachmentCount = 1, .pColorAttachments = &color };
    vkCmdBeginRendering(cb, &info);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, draw_pipeline);
    vkCmdDraw(cb, 3, 1, 0, 0);
    vkCmdEndRendering(cb);
    VkImageMemoryBarrier to_copy = barrier(target, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &to_copy);
    VkBufferImageCopy c = { .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, .imageExtent = { SIDE, SIDE, 1 } };
    vkCmdCopyImageToBuffer(cb, target, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback.handle, 1, &c);
}

/* ---- the control: descriptor sets ---- */

/* `late`: the sets may be written after they are bound (update after bind),
 * which has limits of its own, often far larger. */
static void test_sets(int late) {
    const VkPhysicalDeviceLimits *l = &gpu_props.limits;
    const uint32_t set_count = benching ? 5 : 4; /* the benches add the small set of a pass */
    if (l->maxBoundDescriptorSets < set_count) finish("SKIP", "only %u descriptor sets at once", l->maxBoundDescriptorSets);
    if (late) {
        VkPhysicalDeviceVulkan12Properties p12 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES };
        VkPhysicalDeviceProperties2 p = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &p12 };
        vkGetPhysicalDeviceProperties2(gpu, &p);
        if (!enabled12.descriptorBindingStorageBufferUpdateAfterBind || !enabled12.descriptorBindingSampledImageUpdateAfterBind || !enabled12.descriptorBindingPartiallyBound)
            finish("SKIP", "no update after bind (buffers %u, images %u, partially bound %u)", enabled12.descriptorBindingStorageBufferUpdateAfterBind,
                enabled12.descriptorBindingSampledImageUpdateAfterBind, enabled12.descriptorBindingPartiallyBound);
        if (p12.maxPerStageDescriptorUpdateAfterBindStorageBuffers < NBUF + 1 || p12.maxPerStageDescriptorUpdateAfterBindSampledImages < NIMG || p12.maxPerStageDescriptorUpdateAfterBindSamplers < 2)
            finish("SKIP", "update-after-bind limits too small (storage buffers %u, sampled images %u, samplers %u)", p12.maxPerStageDescriptorUpdateAfterBindStorageBuffers,
                p12.maxPerStageDescriptorUpdateAfterBindSampledImages, p12.maxPerStageDescriptorUpdateAfterBindSamplers);
    } else if (l->maxPerStageDescriptorStorageBuffers < NBUF + 1 || l->maxPerStageDescriptorSampledImages < NIMG) {
        finish("SKIP", "limits too small (storage buffers %u, sampled images %u)", l->maxPerStageDescriptorStorageBuffers, l->maxPerStageDescriptorSampledImages);
    }
    make_resources();

    const VkDescriptorSetLayoutBinding bindings[4] = {
        { 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NBUF, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, NIMG, VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
        { 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 0, VK_DESCRIPTOR_TYPE_SAMPLER, 2, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
    };
    VkDescriptorSetLayout layouts[5];
    for (int i = 0; i < 4; i++) {
        VkDescriptorBindingFlags binding_flags = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT | VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
        VkDescriptorSetLayoutBindingFlagsCreateInfo flags = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO, .bindingCount = 1, .pBindingFlags = &binding_flags };
        VkDescriptorSetLayoutCreateInfo info = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .pNext = late ? &flags : NULL,
            .flags = late ? VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT : 0, .bindingCount = 1, .pBindings = &bindings[i] };
        CHECK(vkCreateDescriptorSetLayout(device, &info, NULL, &layouts[i]));
    }
    const VkDescriptorSetLayoutBinding own_bindings[2] = {
        { 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL } };
    VkDescriptorSetLayoutCreateInfo own_layout = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 2, .pBindings = own_bindings };
    if (benching) CHECK(vkCreateDescriptorSetLayout(device, &own_layout, NULL, &layouts[4]));
    VkPushConstantRange range = { VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16 };
    VkPipelineLayoutCreateInfo pl = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = set_count, .pSetLayouts = layouts, .pushConstantRangeCount = 1, .pPushConstantRanges = &range };
    VkPipelineLayout layout;
    CHECK(vkCreatePipelineLayout(device, &pl, NULL, &layout));

    const VkDescriptorPoolSize sizes[3] = { { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NBUF + 2 }, { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, NIMG + 1 }, { VK_DESCRIPTOR_TYPE_SAMPLER, 2 } };
    VkDescriptorPoolCreateInfo dp = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .flags = late ? VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT : 0,
        .maxSets = 5, .poolSizeCount = 3, .pPoolSizes = sizes };
    VkDescriptorPool dpool;
    CHECK(vkCreateDescriptorPool(device, &dp, NULL, &dpool));
    VkDescriptorSet sets[5];
    VkDescriptorSetAllocateInfo da = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dpool, .descriptorSetCount = set_count, .pSetLayouts = layouts };
    CHECK(vkAllocateDescriptorSets(device, &da, sets));

    static VkDescriptorBufferInfo word_info[NBUF];
    static VkDescriptorImageInfo picture_info[NIMG];
    for (uint32_t b = 0; b < NBUF; b++) word_info[b] = (VkDescriptorBufferInfo){ words.handle, b * WORD_STRIDE, 16 };
    for (uint32_t i = 0; i < NIMG; i++) {
        picture_info[i] = (VkDescriptorImageInfo){ .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        CHECK(vkCreateImageView(device, &picture_view[i], NULL, &picture_info[i].imageView));
    }
    VkDescriptorBufferInfo result_info = { result.handle, 0, CELLS * 4 };
    VkDescriptorImageInfo samplers[2] = { { 0 }, { 0 } };
    for (int i = 0; i < 2; i++) CHECK(vkCreateSampler(device, &sampler_info[i], NULL, &samplers[i].sampler));
    const VkWriteDescriptorSet writes[4] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = sets[0], .descriptorCount = NBUF, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = word_info },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = sets[1], .descriptorCount = NIMG, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = picture_info },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = sets[2], .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &result_info },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = sets[3], .descriptorCount = 2, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER, .pImageInfo = samplers },
    };
    double t = now_ms();
    if (!late) {
        vkUpdateDescriptorSets(device, 4, writes, 0, NULL);
        printf("write_descriptors_ms: %.3f\n", now_ms() - t);
    }

    make_pipelines(layout, NULL);
    const uint32_t counts[4] = { NBUF, NIMG, SALT, 0 };

    VkCommandBuffer cb = begin();
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, compute_pipeline);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 4, sets, 0, NULL);
    vkCmdPushConstants(cb, layout, range.stageFlags, 0, 16, counts);
    vkCmdDispatch(cb, CELLS / 64, 1, 1);
    if (late) {
        /* Recorded and bound, not yet run: this is the late write. */
        t = now_ms();
        vkUpdateDescriptorSets(device, 4, writes, 0, NULL);
        printf("write_descriptors_ms: %.3f\n", now_ms() - t);
    }
    printf("compute_ms: %.2f\n", run(cb));
    int ok = check_compute();

    cb = begin();
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 4, sets, 0, NULL);
    vkCmdPushConstants(cb, layout, range.stageFlags, 0, 16, counts);
    record_draw(cb);
    printf("draw_ms: %.2f\n", run(cb));
    ok &= check_draw();
    if (benching) {
        /* The small set of a pass: the image and the buffer of pass 0. */
        const VkWriteDescriptorSet own_writes[2] = {
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = sets[4], .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &picture_info[own_picture(own_slot(0))] },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = sets[4], .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &word_info[own_words(own_slot(0))] } };
        vkUpdateDescriptorSets(device, 2, own_writes, 0, NULL);
        VkPipeline own_pipeline = compute_of("pass", spv_own, sizeof spv_own, "cs_own", layout, NULL);
        VkPipeline big_pipeline = compute_of("long_program", spv_big, sizeof spv_big, "cs_big", layout, NULL);
        double recorded[BENCH_ROUNDS], ran[BENCH_ROUNDS];

        cb = begin();
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, big_pipeline);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 5, sets, 0, NULL);
        vkCmdPushConstants(cb, layout, range.stageFlags, 0, 16, counts);
        vkCmdDispatch(cb, 1, 1, 1);
        printf("long_program_first_run_ms: %.2f\n", run(cb));
        ok &= check_big();

        /* Each draw is told its number and has one set bound again; each pass likewise. */
        for (int round = 0; round < BENCH_ROUNDS; round++) {
            cb = begin();
            double t0 = now_ms(), c0 = cpu_ms();
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 4, sets, 0, NULL);
            vkCmdPushConstants(cb, layout, range.stageFlags, 0, 16, counts);
            bench_pass(cb);
            for (uint32_t d = 0; d < BENCH_DRAWS; d++) {
                vkCmdPushConstants(cb, layout, range.stageFlags, 12, 4, &d);
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 1, 1, &sets[1], 0, NULL);
                vkCmdDraw(cb, 3, 1, 0, 0);
            }
            vkCmdEndRendering(cb);
            recorded[round] = now_ms() - t0;
            ran[round] = run(cb);
            cpu_spent[round] = cpu_ms() - c0;
        }
        bench_say("draws", BENCH_DRAWS, recorded, ran);
        for (int round = 0; round < BENCH_ROUNDS; round++) {
            cb = begin();
            double t0 = now_ms(), c0 = cpu_ms();
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, own_pipeline);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 5, sets, 0, NULL);
            vkCmdPushConstants(cb, layout, range.stageFlags, 0, 16, counts);
            for (uint32_t k = 0; k < BENCH_PASSES; k++) {
                uint32_t pass = k % OWN_PASSES;
                vkCmdPushConstants(cb, layout, range.stageFlags, 12, 4, &pass);
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 4, 1, &sets[4], 0, NULL);
                vkCmdDispatch(cb, 1, 1, 1);
            }
            recorded[round] = now_ms() - t0;
            ran[round] = run(cb);
            cpu_spent[round] = cpu_ms() - c0;
        }
        bench_say("passes", BENCH_PASSES, recorded, ran);
        finish(ok ? "PASS" : "FAIL", "benches through descriptor sets");
    }
    finish(ok ? "PASS" : "FAIL", "%u descriptors through descriptor sets%s", NBUF + NIMG + 1 + 2, late ? ", written after they were bound" : "");
}

/* ---- descriptor heaps ---- */

enum heap_mode { HEAP_CONST, HEAP_PUSH, HEAP_FAR, HEAP_MIXED, HEAP_EMBEDDED, HEAP_OWN, HEAP_BENCH };

static VkDescriptorSetAndBindingMappingEXT constant_mapping(uint32_t set, uint32_t offset, uint32_t stride) {
    VkDescriptorSetAndBindingMappingEXT m = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT, .descriptorSet = set, .firstBinding = 0, .bindingCount = 1,
        .resourceMask = VK_SPIRV_RESOURCE_TYPE_ALL_EXT, .source = VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_CONSTANT_OFFSET_EXT };
    m.sourceData.constantOffset.heapOffset = offset;
    m.sourceData.constantOffset.heapArrayStride = stride;
    return m;
}

/* The table starts at the element whose number is read at `push_offset` of the pushed data. */
static VkDescriptorSetAndBindingMappingEXT pushed_mapping(uint32_t set, uint32_t push_offset, uint32_t stride) {
    VkDescriptorSetAndBindingMappingEXT m = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT, .descriptorSet = set, .firstBinding = 0, .bindingCount = 1,
        .resourceMask = VK_SPIRV_RESOURCE_TYPE_ALL_EXT, .source = VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_PUSH_INDEX_EXT };
    m.sourceData.pushIndex.heapOffset = 0;
    m.sourceData.pushIndex.pushOffset = push_offset;
    m.sourceData.pushIndex.heapIndexStride = stride;
    m.sourceData.pushIndex.heapArrayStride = stride;
    return m;
}

static void test_heap(enum heap_mode mode) {
    const VkPhysicalDeviceDescriptorHeapPropertiesEXT *h = &heap_props;
    uint64_t image_size = h->imageDescriptorSize, buffer_size = h->bufferDescriptorSize, sampler_size = h->samplerDescriptorSize;
    if (!image_size || !buffer_size || !sampler_size) finish("FAIL", "a descriptor size is zero");
    /* VKPROBE_PUSH_BYTES: how many bytes are pushed (32 unless given). The
     * four table indices are its last 16 bytes, wherever that is. */
    uint32_t push_bytes = getenv("VKPROBE_PUSH_BYTES") ? (uint32_t)atoi(getenv("VKPROBE_PUSH_BYTES")) : 32;
    if (push_bytes < 32 || push_bytes > 1024 || push_bytes % 4) finish("SKIP", "VKPROBE_PUSH_BYTES must be a multiple of 4 from 32 to 1024");
    if (h->maxPushDataSize < push_bytes) finish("SKIP", "pushed data limited to %llu bytes, %u asked", (unsigned long long)h->maxPushDataSize, push_bytes);
    make_resources();

    /* To test the probe itself on a driver whose own values are trivial:
     * a larger heap alignment and reserved range than it asks for. */
    uint64_t forced_align = getenv("VKPROBE_FORCE_ALIGN") ? strtoull(getenv("VKPROBE_FORCE_ALIGN"), NULL, 0) : 0;
    uint64_t forced_reserve = getenv("VKPROBE_FORCE_RESERVE") ? strtoull(getenv("VKPROBE_FORCE_RESERVE"), NULL, 0) : 0;
    uint64_t most = h->maxResourceHeapSize; /* VKPROBE_FORCE_MAX_HEAP: as if the driver took no larger heap */
    if (getenv("VKPROBE_FORCE_MAX_HEAP") && strtoull(getenv("VKPROBE_FORCE_MAX_HEAP"), NULL, 0) < most) most = strtoull(getenv("VKPROBE_FORCE_MAX_HEAP"), NULL, 0);

    /* Resource heap: [gap][tables][result][reserved]. In the far mode the
     * gap makes the heap as large as a million buffer descriptors, or as
     * large as the driver allows.
     * Typed tables: [images][buffers], each at its own descriptor size.
     * Mixed table: slots of one size, buffer b in slot 2b and image i in
     * slot 2i+1, as a heap whose slots hold any type. */
    uint64_t slot = buffer_size > image_size ? buffer_size : image_size;
    uint64_t used = mode == HEAP_MIXED ? (2 * NBUF + 1) * slot : align_up(NIMG * image_size, buffer_size) + (NBUF + 1) * buffer_size;
    uint64_t reserved = align_up(h->minResourceHeapReservedRange > forced_reserve ? h->minResourceHeapReservedRange : forced_reserve, slot);
    /* The small sets of the passes of heap-own: [image][buffer], one after the other, ahead of the tables. */
    uint64_t own_buffer_at = align_up(image_size, buffer_size), own_stride = align_up(own_buffer_at + buffer_size, slot), at_own = 8 * slot;
    uint64_t gap = at_own + OWN_PASSES * own_stride;
    if (mode == HEAP_FAR) {
        uint64_t total = (uint64_t)FAR_SLOTS * buffer_size;
        if (total > most) total = most / slot * slot;
        if (total < gap + used + reserved) finish("SKIP", "the largest heap (%llu bytes) is too small", (unsigned long long)most);
        gap = (total - used - reserved) / slot * slot;
    }
    uint64_t at_images, at_buffers, at_result, image_step, buffer_step;
    if (mode == HEAP_MIXED) {
        at_buffers = gap; at_images = gap + slot; image_step = buffer_step = 2 * slot; at_result = gap + 2 * NBUF * slot;
    } else {
        at_images = gap; image_step = image_size;
        at_buffers = align_up(at_images + NIMG * image_size, buffer_size); buffer_step = buffer_size;
        at_result = at_buffers + NBUF * buffer_size;
    }
    uint64_t at_reserved = align_up(at_result + buffer_size, slot), heap_size = at_reserved + reserved;
    if (heap_size > most) finish("SKIP", "the heap needs %llu bytes, the driver allows %llu", (unsigned long long)heap_size, (unsigned long long)most);
    if (at_result + buffer_size > UINT32_MAX) finish("SKIP", "offsets past 4 GiB");
    printf("resource_heap_bytes: %llu (images at %llu, buffers at %llu, reserved %llu at %llu)\n", (unsigned long long)heap_size,
        (unsigned long long)at_images, (unsigned long long)at_buffers, (unsigned long long)reserved, (unsigned long long)at_reserved);

    uint64_t heap_align = h->resourceHeapAlignment > forced_align ? h->resourceHeapAlignment : forced_align ? forced_align : 1;
    struct buffer heap = make_buffer(heap_size + heap_align, VK_BUFFER_USAGE_DESCRIPTOR_HEAP_BIT_EXT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
    uint64_t shift = align_up(heap.address, heap_align) - heap.address;
    char *heap_host = (char *)heap.host + shift;

    /* Sampler heap: three unused slots, the two samplers, then the reserved range. */
    uint64_t at_samplers = 3 * sampler_size, sampler_least = mode == HEAP_EMBEDDED ? h->minSamplerHeapReservedRangeWithEmbedded : h->minSamplerHeapReservedRange;
    uint64_t sampler_reserved = align_up(sampler_least > forced_reserve ? sampler_least : forced_reserve, sampler_size);
    uint64_t at_sampler_reserved = at_samplers + 2 * sampler_size, sampler_heap_size = at_sampler_reserved + sampler_reserved;
    if (sampler_heap_size > h->maxSamplerHeapSize) finish("SKIP", "the sampler heap needs %llu bytes, the driver allows %llu", (unsigned long long)sampler_heap_size, (unsigned long long)h->maxSamplerHeapSize);
    uint64_t sampler_align = h->samplerHeapAlignment > forced_align ? h->samplerHeapAlignment : forced_align ? forced_align : 1;
    struct buffer sampler_heap = make_buffer(sampler_heap_size + sampler_align, VK_BUFFER_USAGE_DESCRIPTOR_HEAP_BIT_EXT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
    uint64_t sampler_shift = align_up(sampler_heap.address, sampler_align) - sampler_heap.address;
    char *sampler_host = (char *)sampler_heap.host + sampler_shift;

    /* All 1025 resource descriptors in one call, the samplers in another. */
    static VkImageDescriptorInfoEXT image_info[NIMG];
    static VkDeviceAddressRangeEXT ranges[NBUF + 1];
    static VkResourceDescriptorInfoEXT infos[NIMG + NBUF + 1];
    static VkHostAddressRangeEXT where[NIMG + NBUF + 1];
    for (uint32_t i = 0; i < NIMG; i++) {
        image_info[i] = (VkImageDescriptorInfoEXT){ .sType = VK_STRUCTURE_TYPE_IMAGE_DESCRIPTOR_INFO_EXT, .pView = &picture_view[i], .layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        infos[i] = (VkResourceDescriptorInfoEXT){ .sType = VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT, .type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .data = { .pImage = &image_info[i] } };
        where[i] = (VkHostAddressRangeEXT){ heap_host + at_images + i * image_step, image_size };
    }
    for (uint32_t b = 0; b <= NBUF; b++) {
        ranges[b] = b < NBUF ? (VkDeviceAddressRangeEXT){ words.address + b * WORD_STRIDE, 16 } : (VkDeviceAddressRangeEXT){ result.address, CELLS * 4 };
        infos[NIMG + b] = (VkResourceDescriptorInfoEXT){ .sType = VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT, .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .data = { .pAddressRange = &ranges[b] } };
        where[NIMG + b] = (VkHostAddressRangeEXT){ (b < NBUF ? heap_host + at_buffers + b * buffer_step : heap_host + at_result), buffer_size };
    }
    if (mode == HEAP_EMBEDDED && enabled_robust.nullDescriptor) {
        null_picture = NIMG - 1;
        infos[null_picture].data.pImage = NULL;
    }
    printf("null_descriptor: %s\n", null_picture != UINT32_MAX ? "one image written as null" : mode == HEAP_EMBEDDED ? "not offered" : "not tried");
    /* To test the probe itself: 1 swaps two descriptors (some answers must
     * then be wrong), 2 breaks a rule a validation layer must report. */
    int broken = getenv("VKPROBE_BREAK") ? atoi(getenv("VKPROBE_BREAK")) : 0;
    if (broken == 1) { void *swap = where[NIMG].address; where[NIMG].address = where[NIMG + 1].address; where[NIMG + 1].address = swap; }
    double t = now_ms();
    CHECK(vkWriteResourceDescriptorsEXT(device, NIMG + NBUF + 1, infos, where));
    VkHostAddressRangeEXT sampler_where[2] = { { sampler_host + at_samplers, sampler_size }, { sampler_host + at_samplers + sampler_size, sampler_size } };
    CHECK(vkWriteSamplerDescriptorsEXT(device, 2, sampler_info, sampler_where));
    if (mode == HEAP_OWN || mode == HEAP_BENCH) {
        static VkResourceDescriptorInfoEXT own[2 * OWN_PASSES];
        static VkHostAddressRangeEXT own_where[2 * OWN_PASSES];
        for (uint32_t q = 0; q < OWN_PASSES; q++) {
            own[2 * q] = infos[own_picture(q)];
            own_where[2 * q] = (VkHostAddressRangeEXT){ heap_host + at_own + q * own_stride, image_size };
            own[2 * q + 1] = infos[NIMG + own_words(q)];
            own_where[2 * q + 1] = (VkHostAddressRangeEXT){ heap_host + at_own + q * own_stride + own_buffer_at, buffer_size };
        }
        CHECK(vkWriteResourceDescriptorsEXT(device, 2 * OWN_PASSES, own, own_where));
    }
    printf("write_descriptors_ms: %.3f\n", now_ms() - t);

    /* Pushed data: the shader's 16 bytes first; the last 16 bytes are the
     * table indices (the passes' sets, buffers, images, samplers).
     * The mixed table has one index: both arrays start from it, one slot apart. */
    static uint32_t pushed[256];
    const uint32_t own_at = push_bytes - 16, buffers_at = push_bytes - 12, images_at = push_bytes - 8, samplers_at = push_bytes - 4;
    for (uint32_t w = 0; w < push_bytes / 4; w++) pushed[w] = 0xabab0000u + w;
    pushed[0] = NBUF; pushed[1] = NIMG; pushed[2] = SALT; pushed[3] = 0;
    pushed[own_at / 4] = 0;
    pushed[buffers_at / 4] = (uint32_t)(at_buffers / buffer_size);
    pushed[images_at / 4] = (uint32_t)(at_images / image_size);
    pushed[samplers_at / 4] = (uint32_t)(at_samplers / sampler_size);
    VkDescriptorSetAndBindingMappingEXT compute_maps[3], pixel_maps[2];
    if (mode == HEAP_CONST) {
        compute_maps[0] = constant_mapping(0, (uint32_t)at_buffers, (uint32_t)buffer_size);
        compute_maps[1] = constant_mapping(1, (uint32_t)at_images, (uint32_t)image_size);
        pixel_maps[1] = constant_mapping(3, (uint32_t)at_samplers, (uint32_t)sampler_size);
    } else if (mode == HEAP_MIXED) {
        pushed[buffers_at / 4] = (uint32_t)(at_buffers / slot);
        compute_maps[0] = pushed_mapping(0, buffers_at, (uint32_t)slot);
        compute_maps[0].sourceData.pushIndex.heapArrayStride = (uint32_t)(2 * slot);
        compute_maps[1] = compute_maps[0];
        compute_maps[1].descriptorSet = 1;
        compute_maps[1].sourceData.pushIndex.heapOffset = (uint32_t)slot;
        pixel_maps[1] = pushed_mapping(3, samplers_at, (uint32_t)sampler_size);
    } else {
        compute_maps[0] = pushed_mapping(0, buffers_at, (uint32_t)buffer_size);
        compute_maps[1] = pushed_mapping(1, images_at, (uint32_t)image_size);
        pixel_maps[1] = pushed_mapping(3, samplers_at, (uint32_t)sampler_size);
    }
    if (mode == HEAP_EMBEDDED) {
        /* The sampler is part of the pipeline: no sampler descriptor is read.
         * Only a sampler that is not an array may be given so. */
        pixel_code = spv_pixel_fixed; pixel_bytes = sizeof spv_pixel_fixed; pixel_entry = "ps_fixed";
        pixel_maps[1] = constant_mapping(5, 0, (uint32_t)sampler_size);
        pixel_maps[1].sourceData.constantOffset.pEmbeddedSampler = &sampler_info[0];
        all_clamp = 1;
    }
    pixel_maps[0] = compute_maps[1];
    compute_maps[2] = constant_mapping(2, (uint32_t)at_result, (uint32_t)buffer_size);
    struct mappings maps = {
        { .sType = VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT, .mappingCount = 3, .pMappings = compute_maps },
        { .sType = VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT, .mappingCount = 2, .pMappings = pixel_maps } };
    make_pipelines(VK_NULL_HANDLE, &maps);

    VkBindHeapInfoEXT bind = { .sType = VK_STRUCTURE_TYPE_BIND_HEAP_INFO_EXT, .heapRange = { heap.address + shift, heap_size }, .reservedRangeOffset = at_reserved, .reservedRangeSize = reserved };
    VkBindHeapInfoEXT bind_samplers = { .sType = VK_STRUCTURE_TYPE_BIND_HEAP_INFO_EXT, .heapRange = { sampler_heap.address + sampler_shift, sampler_heap_size },
        .reservedRangeOffset = at_sampler_reserved, .reservedRangeSize = sampler_reserved };
    VkPushDataInfoEXT push = { .sType = VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT, .offset = 0, .data = { pushed, push_bytes } };
    printf("pushed_bytes: %u\n", push_bytes);
    if (broken == 2) bind.reservedRangeOffset = heap_size + 4096;

    /* The small set of a pass: [image][buffer] at the slot whose number is pushed. */
    VkDescriptorSetAndBindingMappingEXT own_maps[3];
    own_maps[0] = pushed_mapping(4, own_at, (uint32_t)own_stride);
    own_maps[0].sourceData.pushIndex.heapOffset = (uint32_t)at_own;
    own_maps[0].sourceData.pushIndex.heapArrayStride = (uint32_t)image_size;
    own_maps[1] = pushed_mapping(4, own_at, (uint32_t)own_stride);
    own_maps[1].firstBinding = 1;
    own_maps[1].sourceData.pushIndex.heapOffset = (uint32_t)(at_own + own_buffer_at);
    own_maps[1].sourceData.pushIndex.heapArrayStride = (uint32_t)buffer_size;
    own_maps[2] = compute_maps[2];
    VkShaderDescriptorSetAndBindingMappingInfoEXT own_info = { .sType = VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT, .mappingCount = 3, .pMappings = own_maps };

    if (mode == HEAP_BENCH) {
        VkPipeline own_pipeline = compute_of("pass", spv_own, sizeof spv_own, "cs_own", VK_NULL_HANDLE, &own_info);
        VkShaderDescriptorSetAndBindingMappingInfoEXT big_info = { .sType = VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT, .mappingCount = 2, .pMappings = &own_maps[1] };
        VkPipeline big_pipeline = compute_of("long_program", spv_big, sizeof spv_big, "cs_big", VK_NULL_HANDLE, &big_info);
        double recorded[BENCH_ROUNDS], ran[BENCH_ROUNDS];
        pushed[own_at / 4] = own_slot(0);

        VkCommandBuffer cb = begin();
        vkCmdBindSamplerHeapEXT(cb, &bind_samplers);
        vkCmdBindResourceHeapEXT(cb, &bind);
        vkCmdPushDataEXT(cb, &push);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, big_pipeline);
        vkCmdDispatch(cb, 1, 1, 1);
        printf("long_program_first_run_ms: %.2f\n", run(cb));
        int ok = check_big();

        /* Each draw is told its number and its table by two pushes of 4 bytes; each pass likewise. */
        for (int round = 0; round < BENCH_ROUNDS; round++) {
            cb = begin();
            double t0 = now_ms(), c0 = cpu_ms();
            vkCmdBindSamplerHeapEXT(cb, &bind_samplers);
            vkCmdBindResourceHeapEXT(cb, &bind);
            vkCmdPushDataEXT(cb, &push);
            bench_pass(cb);
            for (uint32_t d = 0; d < BENCH_DRAWS; d++) {
                VkPushDataInfoEXT number = { .sType = VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT, .offset = 12, .data = { &d, 4 } };
                VkPushDataInfoEXT table = { .sType = VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT, .offset = images_at, .data = { &pushed[images_at / 4], 4 } };
                vkCmdPushDataEXT(cb, &number);
                vkCmdPushDataEXT(cb, &table);
                vkCmdDraw(cb, 3, 1, 0, 0);
            }
            vkCmdEndRendering(cb);
            recorded[round] = now_ms() - t0;
            ran[round] = run(cb);
            cpu_spent[round] = cpu_ms() - c0;
        }
        bench_say("draws", BENCH_DRAWS, recorded, ran);
        for (int round = 0; round < BENCH_ROUNDS; round++) {
            cb = begin();
            double t0 = now_ms(), c0 = cpu_ms();
            vkCmdBindSamplerHeapEXT(cb, &bind_samplers);
            vkCmdBindResourceHeapEXT(cb, &bind);
            vkCmdPushDataEXT(cb, &push);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, own_pipeline);
            for (uint32_t k = 0; k < BENCH_PASSES; k++) {
                uint32_t pass = k % OWN_PASSES, slot_of_pass = own_slot(pass);
                VkPushDataInfoEXT number = { .sType = VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT, .offset = 12, .data = { &pass, 4 } };
                VkPushDataInfoEXT which = { .sType = VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT, .offset = own_at, .data = { &slot_of_pass, 4 } };
                vkCmdPushDataEXT(cb, &number);
                vkCmdPushDataEXT(cb, &which);
                vkCmdDispatch(cb, 1, 1, 1);
            }
            recorded[round] = now_ms() - t0;
            ran[round] = run(cb);
            cpu_spent[round] = cpu_ms() - c0;
        }
        bench_say("passes", BENCH_PASSES, recorded, ran);
        finish(ok ? "PASS" : "FAIL", "benches through heaps");
    }

    if (mode == HEAP_OWN) {
        /* Sixteen passes of one pipeline. Each is told its number and which set is its own
         * by two small pushes; the heaps and the rest of the pushed data stay as they are. */
        VkPipeline own_pipeline = compute_of("pass", spv_own, sizeof spv_own, "cs_own", VK_NULL_HANDLE, &own_info);
        VkCommandBuffer cb = begin();
        vkCmdBindSamplerHeapEXT(cb, &bind_samplers);
        vkCmdBindResourceHeapEXT(cb, &bind);
        vkCmdPushDataEXT(cb, &push);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, own_pipeline);
        for (uint32_t k = 0; k < OWN_PASSES; k++) {
            uint32_t pass = (k * 5 + 3) % OWN_PASSES, slot_of_pass = own_slot(pass);
            VkPushDataInfoEXT number = { .sType = VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT, .offset = 12, .data = { &pass, 4 } };
            VkPushDataInfoEXT which = { .sType = VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT, .offset = own_at, .data = { &slot_of_pass, 4 } };
            vkCmdPushDataEXT(cb, &number);
            vkCmdPushDataEXT(cb, &which);
            vkCmdDispatch(cb, 1, 1, 1);
        }
        printf("passes_ms: %.2f\n", run(cb));
        finish(check_own() ? "PASS" : "FAIL", "%u passes through heaps, each told its own set of two descriptors by a pushed index", OWN_PASSES);
    }

    VkCommandBuffer cb = begin();
    vkCmdBindSamplerHeapEXT(cb, &bind_samplers);
    vkCmdBindResourceHeapEXT(cb, &bind);
    vkCmdPushDataEXT(cb, &push);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, compute_pipeline);
    vkCmdDispatch(cb, CELLS / 64, 1, 1);
    printf("compute_ms: %.2f\n", run(cb));
    int ok = check_compute();

    cb = begin();
    vkCmdBindSamplerHeapEXT(cb, &bind_samplers);
    vkCmdBindResourceHeapEXT(cb, &bind);
    vkCmdPushDataEXT(cb, &push);
    record_draw(cb);
    printf("draw_ms: %.2f\n", run(cb));
    ok &= check_draw();
    finish(ok ? "PASS" : "FAIL", "%u descriptors through heaps, %s", NBUF + NIMG + 1 + 2,
        mode == HEAP_CONST ? "tables at constant offsets" : mode == HEAP_PUSH ? "table indices pushed" :
        mode == HEAP_FAR ? "table indices pushed, tables at the end of a large heap" : mode == HEAP_MIXED ? "one table of mixed types, its index pushed" :
        "table indices pushed, the sampler embedded in the pipeline");
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (argc != 3) {
        fprintf(stderr, "usage: vkprobe <library> info|sets|sets-late|heap-const|heap-push|heap-far|heap-mixed|heap-embedded|heap-own|bench-sets|bench-sets-late|bench-heap\n");
        return 2;
    }
    test_name = argv[2];
    printf("test: %s\n", test_name);
    open_instance(argv[1]);
    read_heap_properties();
    if (strcmp(test_name, "info") == 0) {
        print_info();
        finish("PASS", "%u extensions", extension_count);
    }
    printf("device_name: %s\n", gpu_props.deviceName);
    if (strcmp(test_name, "sets") == 0) { open_device(0); test_sets(0); }
    if (strcmp(test_name, "sets-late") == 0) { open_device(0); test_sets(1); }
    if (strcmp(test_name, "heap-const") == 0) { open_device(1); test_heap(HEAP_CONST); }
    if (strcmp(test_name, "heap-push") == 0) { open_device(1); test_heap(HEAP_PUSH); }
    if (strcmp(test_name, "heap-far") == 0) { open_device(1); test_heap(HEAP_FAR); }
    if (strcmp(test_name, "heap-mixed") == 0) { open_device(1); test_heap(HEAP_MIXED); }
    if (strcmp(test_name, "heap-embedded") == 0) { open_device(1); test_heap(HEAP_EMBEDDED); }
    if (strcmp(test_name, "heap-own") == 0) { open_device(1); test_heap(HEAP_OWN); }
    if (strcmp(test_name, "bench-sets") == 0) { benching = 1; open_device(0); test_sets(0); }
    if (strcmp(test_name, "bench-sets-late") == 0) { benching = 1; open_device(0); test_sets(1); }
    if (strcmp(test_name, "bench-heap") == 0) { benching = 1; open_device(1); test_heap(HEAP_BENCH); }
    fprintf(stderr, "unknown test %s\n", test_name);
    return 2;
}
