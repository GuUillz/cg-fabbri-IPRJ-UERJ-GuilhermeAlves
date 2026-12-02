// hello-specs.cpp — recupera métricas de hardware usando apenas Vulkan.
//
// Para cada VkPhysicalDevice (GPUs e, via llvmpipe, a própria CPU):
//   * lê propriedades estáticas: nome, tipo, driver, heaps de memória,
//     largura de subgroup (SIMD), nº de SMs (VK_NV_shader_sm_builtins);
//   * MEDE com compute shaders:
//       - clock do shader   (VK_KHR_shader_clock + timestamp queries)
//       - throughput FP32   (kernel de FMAs)
//       - largura de banda  (vkCmdCopyBuffer entre buffers device-local)
//   * DERIVA: ALUs FP32 ~= GFLOPS / (2 * GHz) e unidades SIMD ~= ALUs / largura SIMD.
//
// O que o Vulkan NÃO expõe (potência em watts, clock/tipo da VRAM, largura do
// barramento, nº de núcleos da CPU) é impresso como "não exposto pelo Vulkan".

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#ifndef SHADER_DIR
#define SHADER_DIR "."
#endif
#ifndef BENCH_SECONDS
#define BENCH_SECONDS 0.25
#endif
#ifndef COPY_MIB
#define COPY_MIB 256
#endif

#define VK_CHECK(x)                                                              \
    do {                                                                         \
        VkResult r_ = (x);                                                       \
        if (r_ != VK_SUCCESS) {                                                  \
            std::fprintf(stderr, "Erro Vulkan %d em %s:%d: %s\n", (int)r_,      \
                         __FILE__, __LINE__, #x);                                \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

// ---------------------------------------------------------------------------
// Utilidades
// ---------------------------------------------------------------------------
static std::vector<uint32_t> loadSpv(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::fprintf(stderr, "Não foi possível abrir %s\n", path.c_str());
        std::exit(1);
    }
    size_t n = (size_t)f.tellg();
    std::vector<uint32_t> code(n / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(code.data()), (std::streamsize)n);
    return code;
}

static bool hasExt(const std::vector<VkExtensionProperties>& exts, const char* name) {
    for (auto& e : exts)
        if (std::strcmp(e.extensionName, name) == 0) return true;
    return false;
}

static const char* typeName(VkPhysicalDeviceType t) {
    switch (t) {
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return "GPU integrada";
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:   return "GPU dedicada";
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:    return "GPU virtual";
        case VK_PHYSICAL_DEVICE_TYPE_CPU:            return "CPU (implementação Vulkan em software)";
        default:                                     return "outro";
    }
}

static std::string gib(VkDeviceSize b) {
    char s[64];
    std::snprintf(s, sizeof s, "%.2f GiB", (double)b / (1024.0 * 1024.0 * 1024.0));
    return s;
}

// ---------------------------------------------------------------------------
// Contexto por dispositivo
// ---------------------------------------------------------------------------
struct Buffer {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr;
};

struct Ctx {
    VkPhysicalDevice phys{};
    VkDevice dev{};
    VkQueue queue{};
    uint32_t qfi = 0;
    VkCommandPool pool{};
    VkCommandBuffer cmd{};
    VkFence fence{};
    VkQueryPool qpool{};
    VkPhysicalDeviceMemoryProperties memProps{};
    double tsPeriodNs = 1.0;
    uint64_t tsMask = ~0ull;

    uint32_t findMem(uint32_t bits, VkMemoryPropertyFlags want) const {
        for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i)
            if ((bits & (1u << i)) && (memProps.memoryTypes[i].propertyFlags & want) == want)
                return i;
        return UINT32_MAX;
    }

    bool makeBuffer(Buffer& b, VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags props) {
        b.size = size;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = size;
        bi.usage = usage;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(dev, &bi, nullptr, &b.buf) != VK_SUCCESS) return false;
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(dev, b.buf, &req);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = findMem(req.memoryTypeBits, props);
        if (ai.memoryTypeIndex == UINT32_MAX ||
            vkAllocateMemory(dev, &ai, nullptr, &b.mem) != VK_SUCCESS) {
            vkDestroyBuffer(dev, b.buf, nullptr);
            b.buf = VK_NULL_HANDLE;
            return false;
        }
        VK_CHECK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
        if (props & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
            VK_CHECK(vkMapMemory(dev, b.mem, 0, VK_WHOLE_SIZE, 0, &b.mapped));
        return true;
    }

    void freeBuffer(Buffer& b) {
        if (b.mapped) vkUnmapMemory(dev, b.mem);
        if (b.buf) vkDestroyBuffer(dev, b.buf, nullptr);
        if (b.mem) vkFreeMemory(dev, b.mem, nullptr);
        b = Buffer{};
    }

    void begin() {
        VK_CHECK(vkResetCommandBuffer(cmd, 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        vkCmdResetQueryPool(cmd, qpool, 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
    }

    // Termina, submete, espera e devolve o tempo de GPU em segundos.
    double endAndTime() {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
        VK_CHECK(vkEndCommandBuffer(cmd));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        VK_CHECK(vkResetFences(dev, 1, &fence));
        VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
        VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        uint64_t ts[2];
        VK_CHECK(vkGetQueryPoolResults(dev, qpool, 0, 2, sizeof ts, ts, sizeof(uint64_t),
                                       VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        uint64_t dt = (ts[1] - ts[0]) & tsMask;
        return (double)dt * tsPeriodNs * 1e-9;
    }
};

// Pipeline de compute com o kernel de FMA.
struct FmaPipeline {
    VkShaderModule mod{};
    VkPipeline pipe{};
};

struct Kernel {
    VkDescriptorSetLayout dsl{};
    VkPipelineLayout layout{};
    VkDescriptorPool dpool{};
    VkDescriptorSet set{};
    FmaPipeline plain, clock, realtime;
    bool hasClock = false;
    bool hasRealtime = false;
    uint32_t localSize = 256;
};

struct PushConsts {
    uint32_t iters;
    float a;
    float b;
};

static FmaPipeline makePipeline(Ctx& c, Kernel& k, const char* spvName) {
    FmaPipeline p;
    auto code = loadSpv(std::string(SHADER_DIR) + "/" + spvName);
    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mi.codeSize = code.size() * 4;
    mi.pCode = code.data();
    VK_CHECK(vkCreateShaderModule(c.dev, &mi, nullptr, &p.mod));

    VkSpecializationMapEntry me{0, 0, sizeof(uint32_t)};
    VkSpecializationInfo spec{1, &me, sizeof(uint32_t), &k.localSize};

    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = p.mod;
    ci.stage.pName = "main";
    ci.stage.pSpecializationInfo = &spec;
    ci.layout = k.layout;
    VK_CHECK(vkCreateComputePipelines(c.dev, VK_NULL_HANDLE, 1, &ci, nullptr, &p.pipe));
    return p;
}

// Executa o kernel e devolve o tempo em segundos.
static double runFma(Ctx& c, Kernel& k, const FmaPipeline& p, uint32_t groups, uint32_t iters) {
    PushConsts pc{iters, 0.9999f, 0.0001f};
    c.begin();
    vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
    vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, k.layout, 0, 1, &k.set, 0, nullptr);
    vkCmdPushConstants(c.cmd, k.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(c.cmd, groups, 1, 1);
    return c.endAndTime();
}

// Ajusta o nº de iterações para a execução durar ~BENCH_SECONDS.
static uint32_t calibrate(Ctx& c, Kernel& k, const FmaPipeline& p, uint32_t groups, uint32_t iters) {
    for (int round = 0; round < 6; ++round) {
        double t = runFma(c, k, p, groups, iters);
        if (t >= BENCH_SECONDS * 0.8) break;
        double scale = (t > 1e-6) ? (BENCH_SECONDS / t) : 16.0;
        scale = std::min(scale, 64.0);
        uint64_t next = (uint64_t)((double)iters * scale) + 1;
        iters = (uint32_t)std::min<uint64_t>(next, 1u << 24);
        if (iters == (1u << 24)) break;
    }
    return iters;
}

// ---------------------------------------------------------------------------
// Relatório por dispositivo
// ---------------------------------------------------------------------------
static void reportDevice(VkPhysicalDevice phys, int index) {
    // ---------- Propriedades estáticas ----------
    uint32_t extCount = 0;
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &extCount, nullptr);
    std::vector<VkExtensionProperties> exts(extCount);
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &extCount, exts.data());

    const bool extSM = hasExt(exts, VK_NV_SHADER_SM_BUILTINS_EXTENSION_NAME);
    const bool extBudget = hasExt(exts, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    const bool extClock = hasExt(exts, VK_KHR_SHADER_CLOCK_EXTENSION_NAME);

    VkPhysicalDeviceShaderSMBuiltinsPropertiesNV smProps{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_PROPERTIES_NV};
    VkPhysicalDeviceVulkan13Properties p13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
    VkPhysicalDeviceVulkan12Properties p12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
    VkPhysicalDeviceVulkan11Properties p11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES};
    VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    props.pNext = &p11;
    p11.pNext = &p12;
    p12.pNext = &p13;
    if (extSM) p13.pNext = &smProps;
    vkGetPhysicalDeviceProperties2(phys, &props);
    const VkPhysicalDeviceProperties& P = props.properties;

    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 mp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
    if (extBudget) mp2.pNext = &budget;
    vkGetPhysicalDeviceMemoryProperties2(phys, &mp2);
    const VkPhysicalDeviceMemoryProperties& M = mp2.memoryProperties;

    VkPhysicalDeviceShaderClockFeaturesKHR clockFeat{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR};
    VkPhysicalDeviceFeatures2 feats{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    if (extClock) feats.pNext = &clockFeat;
    vkGetPhysicalDeviceFeatures2(phys, &feats);
    const bool canClock = extClock && clockFeat.shaderSubgroupClock;
    const bool canRealtime = canClock && clockFeat.shaderDeviceClock;

    const bool isCPU = P.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
    const bool unified = P.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;

    std::printf("\n==================================================================\n");
    std::printf(" Dispositivo %d: %s\n", index, P.deviceName);
    std::printf("==================================================================\n");
    std::printf("  Tipo ............................ %s\n", typeName(P.deviceType));
    std::printf("  Vendor / Device ID .............. 0x%04x / 0x%04x\n", P.vendorID, P.deviceID);
    std::printf("  Driver .......................... %s (%s)\n", p12.driverName, p12.driverInfo);
    std::printf("  Vulkan API ...................... %u.%u.%u\n", VK_API_VERSION_MAJOR(P.apiVersion),
                VK_API_VERSION_MINOR(P.apiVersion), VK_API_VERSION_PATCH(P.apiVersion));

    // ---------- Memória ----------
    std::printf("\n  [Memória]%s\n", unified ? "  (compartilhada com a RAM do sistema)" : "  (VRAM dedicada)");
    VkDeviceSize localTotal = 0;
    for (uint32_t h = 0; h < M.memoryHeapCount; ++h) {
        bool local = M.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;
        if (local) localTotal += M.memoryHeaps[h].size;
        std::printf("  Heap %u .......................... %s %s", h, gib(M.memoryHeaps[h].size).c_str(),
                    local ? "[DEVICE_LOCAL]" : "[host]");
        if (extBudget)
            std::printf("  (orçamento livre p/ o app: %s)", gib(budget.heapBudget[h]).c_str());
        std::printf("\n");
    }
    std::printf("  %s ...................... %s\n", unified ? "RAM    " : "VRAM   ", gib(localTotal).c_str());

    // ---------- SIMD / núcleos (estático) ----------
    std::printf("\n  [Unidades de execução — propriedades do driver]\n");
    std::printf("  Subgroup (largura lógica) ....... %u lanes\n", p11.subgroupSize);
    std::printf("  Subgroup min / max .............. %u / %u lanes\n", p13.minSubgroupSize, p13.maxSubgroupSize);
    const uint32_t simdLanes = p13.minSubgroupSize ? p13.minSubgroupSize : p11.subgroupSize;
    std::printf("  Largura da unidade SIMD (FP32) .. %u lanes = %u bits\n", simdLanes, simdLanes * 32);
    if (extSM) {
        std::printf("  Streaming Multiprocessors (SMs) . %u\n", smProps.shaderSMCount);
        std::printf("  Warps residentes por SM ......... %u\n", smProps.shaderWarpsPerSM);
    } else {
        std::printf("  Nº de núcleos/compute units ..... não exposto pelo Vulkan neste driver\n");
    }

    // ---------- Cria o dispositivo lógico ----------
    Ctx c;
    c.phys = phys;
    c.memProps = M;
    c.tsPeriodNs = P.limits.timestampPeriod;

    uint32_t qfCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qfCount, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qfCount);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qfCount, qfs.data());
    c.qfi = UINT32_MAX;
    for (uint32_t i = 0; i < qfCount; ++i)
        if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qfs[i].timestampValidBits > 0) {
            c.qfi = i;
            break;
        }
    if (c.qfi == UINT32_MAX) {
        std::printf("\n  (sem fila de compute com timestamps — medições ignoradas)\n");
        return;
    }
    uint32_t vb = qfs[c.qfi].timestampValidBits;
    c.tsMask = (vb >= 64) ? ~0ull : ((1ull << vb) - 1);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qi.queueFamilyIndex = c.qfi;
    qi.queueCount = 1;
    qi.pQueuePriorities = &prio;

    std::vector<const char*> devExts;
    VkPhysicalDeviceShaderClockFeaturesKHR clockEnable{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR};
    VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    di.queueCreateInfoCount = 1;
    di.pQueueCreateInfos = &qi;
    if (canClock) {
        devExts.push_back(VK_KHR_SHADER_CLOCK_EXTENSION_NAME);
        clockEnable.shaderSubgroupClock = VK_TRUE;
        clockEnable.shaderDeviceClock = canRealtime ? VK_TRUE : VK_FALSE;
        di.pNext = &clockEnable;
    }
    di.enabledExtensionCount = (uint32_t)devExts.size();
    di.ppEnabledExtensionNames = devExts.data();
    VK_CHECK(vkCreateDevice(phys, &di, nullptr, &c.dev));
    vkGetDeviceQueue(c.dev, c.qfi, 0, &c.queue);

    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpi.queueFamilyIndex = c.qfi;
    VK_CHECK(vkCreateCommandPool(c.dev, &cpi, nullptr, &c.pool));
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = c.pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    VK_CHECK(vkAllocateCommandBuffers(c.dev, &cai, &c.cmd));
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VK_CHECK(vkCreateFence(c.dev, &fi, nullptr, &c.fence));
    VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpi.queryCount = 2;
    VK_CHECK(vkCreateQueryPool(c.dev, &qpi, nullptr, &c.qpool));

    // ---------- Kernel de FMA ----------
    Kernel k;
    k.localSize = std::min<uint32_t>({256u, P.limits.maxComputeWorkGroupSize[0],
                                      P.limits.maxComputeWorkGroupInvocations});
    const uint32_t groups = isCPU ? 512u : 8192u;
    // Entradas de clock: 64 workgroups x (pior caso) 1 subgroup por invocação, 32 bytes cada.
    const uint32_t clkEntries = 64u * k.localSize;

    Buffer outBuf, clkBuf;
    if (!c.makeBuffer(outBuf, (VkDeviceSize)groups * k.localSize * sizeof(float),
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) ||
        !c.makeBuffer(clkBuf, (VkDeviceSize)clkEntries * 32, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
        std::fprintf(stderr, "  falha ao alocar buffers\n");
        std::exit(1);
    }

    VkDescriptorSetLayoutBinding binds[2]{};
    for (uint32_t i = 0; i < 2; ++i) {
        binds[i].binding = i;
        binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dli.bindingCount = 2;
    dli.pBindings = binds;
    VK_CHECK(vkCreateDescriptorSetLayout(c.dev, &dli, nullptr, &k.dsl));
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConsts)};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &k.dsl;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pcr;
    VK_CHECK(vkCreatePipelineLayout(c.dev, &pli, nullptr, &k.layout));
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = 1;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &ps;
    VK_CHECK(vkCreateDescriptorPool(c.dev, &dpi, nullptr, &k.dpool));
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = k.dpool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &k.dsl;
    VK_CHECK(vkAllocateDescriptorSets(c.dev, &dsai, &k.set));
    VkDescriptorBufferInfo dbi[2] = {{outBuf.buf, 0, VK_WHOLE_SIZE}, {clkBuf.buf, 0, VK_WHOLE_SIZE}};
    VkWriteDescriptorSet w[2]{};
    for (uint32_t i = 0; i < 2; ++i) {
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = k.set;
        w[i].dstBinding = i;
        w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[i].pBufferInfo = &dbi[i];
    }
    vkUpdateDescriptorSets(c.dev, 2, w, 0, nullptr);

    k.plain = makePipeline(c, k, "fma.spv");
    k.hasClock = canClock && !isCPU;
    k.hasRealtime = canRealtime && !isCPU;
    if (k.hasClock) k.clock = makePipeline(c, k, "fma_clock.spv");
    if (k.hasRealtime) k.realtime = makePipeline(c, k, "fma_realtime.spv");

    std::printf("\n  [Medições com compute shaders]\n");

    // ---------- 1) Throughput FP32 (carga total) ----------
    uint32_t it = calibrate(c, k, k.plain, groups, 64);
    double bestT = 1e30;
    for (int r = 0; r < 3; ++r) bestT = std::min(bestT, runFma(c, k, k.plain, groups, it));
    const double flops = (double)groups * k.localSize * it * 32.0 /*FMAs*/ * 2.0 /*FLOP/FMA*/;
    const double gflops = flops / bestT * 1e-9;

    // ---------- 2) Clock do shader ----------
    double ghz = 0.0;
    const char* clockMethod = "";
    if (k.hasRealtime) {
        // Carga total: cada subgroup registra ciclos e tempo real -> ciclos/ns.
        std::memset(clkBuf.mapped, 0, clkBuf.size);
        runFma(c, k, k.realtime, groups, it);
        auto* e = static_cast<const uint32_t*>(clkBuf.mapped);
        std::vector<double> f;
        for (uint32_t s = 0; s < clkEntries; ++s) {
            const uint32_t* q = e + s * 8;
            uint64_t c0 = q[0] | ((uint64_t)q[1] << 32), c1 = q[2] | ((uint64_t)q[3] << 32);
            uint64_t r0 = q[4] | ((uint64_t)q[5] << 32), r1 = q[6] | ((uint64_t)q[7] << 32);
            if (c1 > c0 && r1 > r0) f.push_back((double)(c1 - c0) / ((double)(r1 - r0) * c.tsPeriodNs));
        }
        if (!f.empty()) {
            std::nth_element(f.begin(), f.begin() + f.size() / 2, f.end());
            double med = f[f.size() / 2];
            if (med > 0.05 && med < 6.0) {
                ghz = med;
                clockMethod = "sob carga total, ciclos / relógio de tempo real";
            }
        }
    }
    if (ghz == 0.0 && k.hasClock) {
        // Um único workgroup: ciclos do shader / tempo do timestamp.
        uint32_t itc = calibrate(c, k, k.clock, 1, 4096);
        for (int r = 0; r < 3; ++r) {
            std::memset(clkBuf.mapped, 0, clkBuf.size);
            double t = runFma(c, k, k.clock, 1, itc);
            auto* e = static_cast<const uint32_t*>(clkBuf.mapped);
            uint64_t maxCycles = 0;
            for (uint32_t s = 0; s < k.localSize; ++s) {
                uint64_t c0 = e[s * 4 + 0] | ((uint64_t)e[s * 4 + 1] << 32);
                uint64_t c1 = e[s * 4 + 2] | ((uint64_t)e[s * 4 + 3] << 32);
                if (c1 > c0) maxCycles = std::max(maxCycles, c1 - c0);
            }
            if (t > 0) ghz = std::max(ghz, (double)maxCycles / t * 1e-9);
        }
        clockMethod = "1 workgroup, ciclos / timestamps";
    }

    if (ghz > 0)
        std::printf("  Clock do shader (medido) ........ %.3f GHz  (%s)\n", ghz, clockMethod);
    else if (isCPU)
        std::printf("  Clock ........................... não mensurável: o contador de ciclos do llvmpipe\n"
                    "                                    não reflete o clock real dos núcleos\n");
    else
        std::printf("  Clock do shader ................. VK_KHR_shader_clock indisponível\n");

    std::printf("  Throughput FP32 (FMA, medido) ... %.1f GFLOPS (%.2f TFLOPS)\n", gflops, gflops / 1000.0);

    if (ghz > 0) {
        const double alus = gflops / (2.0 * ghz);
        std::printf("  ALUs FP32 (GFLOPS / 2 / GHz) .... ~%.0f\n", alus);
        std::printf("  Unidades SIMD (ALUs / %u lanes) .. ~%.0f\n", simdLanes, alus / simdLanes);
        if (extSM && smProps.shaderSMCount)
            std::printf("  ALUs FP32 por SM ................ ~%.0f\n", alus / smProps.shaderSMCount);
    } else if (isCPU) {
        std::printf("  ALUs FP32 por GHz de clock ...... ~%.0f  (ALUs = GFLOPS / 2 / clock)\n", gflops / 2.0);
    }

    // ---------- 3) Largura de banda da memória ----------
    {
        VkDeviceSize sz = (VkDeviceSize)COPY_MIB * 1024 * 1024;
        sz = std::min<VkDeviceSize>(sz, localTotal / 8);
        Buffer src, dst;
        bool ok = c.makeBuffer(src, sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                               VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
                  c.makeBuffer(dst, sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (ok) {
            const int reps = 8;
            auto copyRun = [&](int n) {
                c.begin();
                vkCmdFillBuffer(c.cmd, src.buf, 0, VK_WHOLE_SIZE, 0x3f800000u);
                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                vkCmdPipelineBarrier(c.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                                     1, &mb, 0, nullptr, 0, nullptr);
                vkCmdResetQueryPool(c.cmd, c.qpool, 0, 2);
                vkCmdWriteTimestamp(c.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, c.qpool, 0);
                VkBufferCopy region{0, 0, sz};
                for (int i = 0; i < n; ++i) {
                    vkCmdCopyBuffer(c.cmd, src.buf, dst.buf, 1, &region);
                    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    mb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    vkCmdPipelineBarrier(c.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         0, 1, &mb, 0, nullptr, 0, nullptr);
                }
                return c.endAndTime();
            };
            copyRun(1);  // aquecimento
            double t = 1e30;
            for (int r = 0; r < 3; ++r) t = std::min(t, copyRun(reps));
            double gbps = 2.0 * (double)sz * reps / t * 1e-9;  // leitura + escrita
            std::printf("  Largura de banda (cópia, medida)  %.1f GB/s  (leitura+escrita, buffers de %llu MiB)\n",
                        gbps, (unsigned long long)(sz >> 20));
        } else {
            std::printf("  Largura de banda ................ não foi possível alocar buffers\n");
        }
        c.freeBuffer(src);
        c.freeBuffer(dst);
    }

    // ---------- O que o Vulkan não informa ----------
    std::printf("\n  [Não exposto pelo Vulkan]\n");
    std::printf("  Potência máxima (W), clock/tipo da %s, largura do barramento%s\n",
                unified ? "RAM" : "VRAM", isCPU ? ", nº de núcleos/threads da CPU" : "");

    // ---------- Limpeza ----------
    vkDeviceWaitIdle(c.dev);
    vkDestroyPipeline(c.dev, k.plain.pipe, nullptr);
    vkDestroyShaderModule(c.dev, k.plain.mod, nullptr);
    if (k.hasClock) {
        vkDestroyPipeline(c.dev, k.clock.pipe, nullptr);
        vkDestroyShaderModule(c.dev, k.clock.mod, nullptr);
    }
    if (k.hasRealtime) {
        vkDestroyPipeline(c.dev, k.realtime.pipe, nullptr);
        vkDestroyShaderModule(c.dev, k.realtime.mod, nullptr);
    }
    vkDestroyDescriptorPool(c.dev, k.dpool, nullptr);
    vkDestroyPipelineLayout(c.dev, k.layout, nullptr);
    vkDestroyDescriptorSetLayout(c.dev, k.dsl, nullptr);
    c.freeBuffer(outBuf);
    c.freeBuffer(clkBuf);
    vkDestroyQueryPool(c.dev, c.qpool, nullptr);
    vkDestroyFence(c.dev, c.fence, nullptr);
    vkDestroyCommandPool(c.dev, c.pool, nullptr);
    vkDestroyDevice(c.dev, nullptr);
}

int main() {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "hello-specs";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ii{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ii.pApplicationInfo = &app;
    VkInstance inst;
    VK_CHECK(vkCreateInstance(&ii, nullptr, &inst));

    uint32_t n = 0;
    vkEnumeratePhysicalDevices(inst, &n, nullptr);
    std::vector<VkPhysicalDevice> devs(n);
    vkEnumeratePhysicalDevices(inst, &n, devs.data());
    std::printf("hello-specs: %u dispositivo(s) Vulkan encontrado(s)\n", n);

    for (uint32_t i = 0; i < n; ++i) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(devs[i], &p);
        if (p.apiVersion < VK_API_VERSION_1_3) {
            std::printf("\nDispositivo %u (%s): requer Vulkan 1.3 — ignorado\n", i, p.deviceName);
            continue;
        }
        reportDevice(devs[i], (int)i);
    }

    vkDestroyInstance(inst, nullptr);
    return 0;
}
