// hello-triangle.cpp — triângulo colorido em Vulkan com 70% de opacidade
// (alpha = 0.7) + letra "G" em wireframe (só contorno, sem preenchimento)
// num plano mais ao fundo (z = kLetterZ), ATRÁS do triângulo (z = 0).
//
// A cena é 3D: câmera fixa em perspectiva a distância 3 do plano do
// triângulo. Como o G está mais longe, ele aparece levemente menor
// (perspectiva). No hello-nurbs, a mesma câmera pode ser girada e a diferença
// de profundidade fica evidente (paralaxe).
//
// Janela: GLFW  (Fedora: sudo dnf install glfw-devel)
//
// Ordem de desenho em cada quadro:
//   1) "G"        -> pipeline LINE_STRIP, opaco (alpha = 1)
//   2) triângulo  -> pipeline TRIANGLE_LIST, blending alpha, alpha = 0.7,
//                    desenhado por cima
// Como o G é desenhado primeiro (e está mais longe), ele fica atrás; como o
// triângulo é só 70% opaco, o G continua visível através dele.
//
// Shaders (GLSL), já compilados para SPIR-V com `glslc -mfmt=num` e embutidos
// abaixo para o programa não depender de arquivos externos:
//
//   // shader.vert
//   #version 450
//   layout(location = 0) in vec3 inPos;
//   layout(location = 1) in vec4 inColor;
//   layout(push_constant) uniform PC { mat4 mvp; } pc;
//   layout(location = 0) out vec4 vColor;
//   void main() {
//       gl_Position = pc.mvp * vec4(inPos, 1.0);
//       vColor = inColor;
//   }
//
//   // shader.frag
//   #version 450
//   layout(location = 0) in vec4 vColor;
//   layout(location = 0) out vec4 outColor;
//   void main() { outColor = vColor; }

#define GLFW_INCLUDE_VULKAN
#include <GLFW/glfw3.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define VK_CHECK(x)                                                              \
    do {                                                                         \
        VkResult r_ = (x);                                                       \
        if (r_ != VK_SUCCESS) {                                                  \
            std::fprintf(stderr, "Erro Vulkan %d em %s:%d: %s\n", (int)r_,      \
                         __FILE__, __LINE__, #x);                                \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

static const uint32_t kVertSpv[] = {
    0x07230203,0x00010000,0x000d000b,0x00000027,
    0x00000000,0x00020011,0x00000001,0x0006000b,
    0x00000001,0x4c534c47,0x6474732e,0x3035342e,
    0x00000000,0x0003000e,0x00000000,0x00000001,
    0x0009000f,0x00000000,0x00000004,0x6e69616d,
    0x00000000,0x0000000d,0x00000019,0x00000023,
    0x00000025,0x00030003,0x00000002,0x000001c2,
    0x000a0004,0x475f4c47,0x4c474f4f,0x70635f45,
    0x74735f70,0x5f656c79,0x656e696c,0x7269645f,
    0x69746365,0x00006576,0x00080004,0x475f4c47,
    0x4c474f4f,0x6e695f45,0x64756c63,0x69645f65,
    0x74636572,0x00657669,0x00040005,0x00000004,
    0x6e69616d,0x00000000,0x00060005,0x0000000b,
    0x505f6c67,0x65567265,0x78657472,0x00000000,
    0x00060006,0x0000000b,0x00000000,0x505f6c67,
    0x7469736f,0x006e6f69,0x00070006,0x0000000b,
    0x00000001,0x505f6c67,0x746e696f,0x657a6953,
    0x00000000,0x00070006,0x0000000b,0x00000002,
    0x435f6c67,0x4470696c,0x61747369,0x0065636e,
    0x00070006,0x0000000b,0x00000003,0x435f6c67,
    0x446c6c75,0x61747369,0x0065636e,0x00030005,
    0x0000000d,0x00000000,0x00030005,0x00000011,
    0x00004350,0x00040006,0x00000011,0x00000000,
    0x0070766d,0x00030005,0x00000013,0x00006370,
    0x00040005,0x00000019,0x6f506e69,0x00000073,
    0x00040005,0x00000023,0x6c6f4376,0x0000726f,
    0x00040005,0x00000025,0x6f436e69,0x00726f6c,
    0x00030047,0x0000000b,0x00000002,0x00050048,
    0x0000000b,0x00000000,0x0000000b,0x00000000,
    0x00050048,0x0000000b,0x00000001,0x0000000b,
    0x00000001,0x00050048,0x0000000b,0x00000002,
    0x0000000b,0x00000003,0x00050048,0x0000000b,
    0x00000003,0x0000000b,0x00000004,0x00030047,
    0x00000011,0x00000002,0x00040048,0x00000011,
    0x00000000,0x00000005,0x00050048,0x00000011,
    0x00000000,0x00000007,0x00000010,0x00050048,
    0x00000011,0x00000000,0x00000023,0x00000000,
    0x00040047,0x00000019,0x0000001e,0x00000000,
    0x00040047,0x00000023,0x0000001e,0x00000000,
    0x00040047,0x00000025,0x0000001e,0x00000001,
    0x00020013,0x00000002,0x00030021,0x00000003,
    0x00000002,0x00030016,0x00000006,0x00000020,
    0x00040017,0x00000007,0x00000006,0x00000004,
    0x00040015,0x00000008,0x00000020,0x00000000,
    0x0004002b,0x00000008,0x00000009,0x00000001,
    0x0004001c,0x0000000a,0x00000006,0x00000009,
    0x0006001e,0x0000000b,0x00000007,0x00000006,
    0x0000000a,0x0000000a,0x00040020,0x0000000c,
    0x00000003,0x0000000b,0x0004003b,0x0000000c,
    0x0000000d,0x00000003,0x00040015,0x0000000e,
    0x00000020,0x00000001,0x0004002b,0x0000000e,
    0x0000000f,0x00000000,0x00040018,0x00000010,
    0x00000007,0x00000004,0x0003001e,0x00000011,
    0x00000010,0x00040020,0x00000012,0x00000009,
    0x00000011,0x0004003b,0x00000012,0x00000013,
    0x00000009,0x00040020,0x00000014,0x00000009,
    0x00000010,0x00040017,0x00000017,0x00000006,
    0x00000003,0x00040020,0x00000018,0x00000001,
    0x00000017,0x0004003b,0x00000018,0x00000019,
    0x00000001,0x0004002b,0x00000006,0x0000001b,
    0x3f800000,0x00040020,0x00000021,0x00000003,
    0x00000007,0x0004003b,0x00000021,0x00000023,
    0x00000003,0x00040020,0x00000024,0x00000001,
    0x00000007,0x0004003b,0x00000024,0x00000025,
    0x00000001,0x00050036,0x00000002,0x00000004,
    0x00000000,0x00000003,0x000200f8,0x00000005,
    0x00050041,0x00000014,0x00000015,0x00000013,
    0x0000000f,0x0004003d,0x00000010,0x00000016,
    0x00000015,0x0004003d,0x00000017,0x0000001a,
    0x00000019,0x00050051,0x00000006,0x0000001c,
    0x0000001a,0x00000000,0x00050051,0x00000006,
    0x0000001d,0x0000001a,0x00000001,0x00050051,
    0x00000006,0x0000001e,0x0000001a,0x00000002,
    0x00070050,0x00000007,0x0000001f,0x0000001c,
    0x0000001d,0x0000001e,0x0000001b,0x00050091,
    0x00000007,0x00000020,0x00000016,0x0000001f,
    0x00050041,0x00000021,0x00000022,0x0000000d,
    0x0000000f,0x0003003e,0x00000022,0x00000020,
    0x0004003d,0x00000007,0x00000026,0x00000025,
    0x0003003e,0x00000023,0x00000026,0x000100fd,
    0x00010038
};
static const uint32_t kFragSpv[] = {
    0x07230203,0x00010000,0x000d000b,0x0000000d,
    0x00000000,0x00020011,0x00000001,0x0006000b,
    0x00000001,0x4c534c47,0x6474732e,0x3035342e,
    0x00000000,0x0003000e,0x00000000,0x00000001,
    0x0007000f,0x00000004,0x00000004,0x6e69616d,
    0x00000000,0x00000009,0x0000000b,0x00030010,
    0x00000004,0x00000007,0x00030003,0x00000002,
    0x000001c2,0x000a0004,0x475f4c47,0x4c474f4f,
    0x70635f45,0x74735f70,0x5f656c79,0x656e696c,
    0x7269645f,0x69746365,0x00006576,0x00080004,
    0x475f4c47,0x4c474f4f,0x6e695f45,0x64756c63,
    0x69645f65,0x74636572,0x00657669,0x00040005,
    0x00000004,0x6e69616d,0x00000000,0x00050005,
    0x00000009,0x4374756f,0x726f6c6f,0x00000000,
    0x00040005,0x0000000b,0x6c6f4376,0x0000726f,
    0x00040047,0x00000009,0x0000001e,0x00000000,
    0x00040047,0x0000000b,0x0000001e,0x00000000,
    0x00020013,0x00000002,0x00030021,0x00000003,
    0x00000002,0x00030016,0x00000006,0x00000020,
    0x00040017,0x00000007,0x00000006,0x00000004,
    0x00040020,0x00000008,0x00000003,0x00000007,
    0x0004003b,0x00000008,0x00000009,0x00000003,
    0x00040020,0x0000000a,0x00000001,0x00000007,
    0x0004003b,0x0000000a,0x0000000b,0x00000001,
    0x00050036,0x00000002,0x00000004,0x00000000,
    0x00000003,0x000200f8,0x00000005,0x0004003d,
    0x00000007,0x0000000c,0x0000000b,0x0003003e,
    0x00000009,0x0000000c,0x000100fd,0x00010038
};

// ---------------------------------------------------------------------------
// Geometria
// ---------------------------------------------------------------------------
struct Vertex {
    float pos[3];
    float color[4];
};

// Profundidade do plano da letra. O triângulo está em z = 0 e a câmera olha
// para +z, então z maior = mais ao fundo.
static const float kLetterZ = 0.6f;

// Contorno de um "G" em bloco como uma única polilinha fechada (LINE_STRIP).
// Coordenadas em espaço "matemático" (y para cima); no fim invertemos y porque
// no Vulkan o eixo y do clip space aponta para baixo.
// `size` escala a letra (1 = raio externo 0.85) e (cx, cy) é o centro dela já
// em coordenadas Vulkan.
static std::vector<Vertex> buildG(float alpha, float size, float cx, float cy) {
    const float PI = 3.14159265358979f;
    const float R = 0.85f;    // raio externo
    const float r = 0.58f;    // raio interno
    const float a0 = 40.0f * PI / 180.0f;  // abertura do G (canto superior direito)
    const float a1 = 2.0f * PI;            // arco termina no lado direito
    const float barH = 0.16f;              // altura da barra horizontal
    const float barX = 0.02f;              // até onde a barra entra para o centro
    const int N = 64;                      // segmentos de cada arco

    std::vector<std::pair<float, float>> p;
    // arco externo: a0 -> 360° (sentido anti-horário, passando por cima/esquerda/baixo)
    for (int i = 0; i <= N; ++i) {
        float t = a0 + (a1 - a0) * (float)i / N;
        p.push_back({R * std::cos(t), R * std::sin(t)});
    }
    // barra do G
    p.push_back({R, barH});
    p.push_back({barX, barH});
    p.push_back({barX, 0.0f});
    // arco interno: 360° -> a0 (volta)
    for (int i = 0; i <= N; ++i) {
        float t = a1 - (a1 - a0) * (float)i / N;
        p.push_back({r * std::cos(t), r * std::sin(t)});
    }
    p.push_back(p.front());  // fecha o contorno

    std::vector<Vertex> v;
    for (auto& q : p)
        v.push_back({{cx + size * q.first, cy - size * q.second, kLetterZ}, {1.0f, 1.0f, 1.0f, alpha}});
    return v;
}

// ---------------------------------------------------------------------------
// Estado da aplicação
// ---------------------------------------------------------------------------
static const int kFramesInFlight = 2;

struct App {
    GLFWwindow* window = nullptr;
    bool resized = false;

    VkInstance instance = VK_NULL_HANDLE;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VkPhysicalDevice gpu = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    uint32_t queueFamily = 0;
    VkQueue queue = VK_NULL_HANDLE;
    bool wideLines = false;

    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkExtent2D extent{};
    std::vector<VkImage> images;
    std::vector<VkImageView> views;
    std::vector<VkSemaphore> renderDone;  // um por imagem do swapchain

    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeTri = VK_NULL_HANDLE;
    VkPipeline pipeG = VK_NULL_HANDLE;

    VkBuffer vbuf = VK_NULL_HANDLE;
    VkDeviceMemory vmem = VK_NULL_HANDLE;
    uint32_t gFirst = 0, gCount = 0, triFirst = 0, triCount = 0;

    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd[kFramesInFlight]{};
    VkSemaphore imageReady[kFramesInFlight]{};
    VkFence inFlight[kFramesInFlight]{};
};

// ---------------------------------------------------------------------------
// Instância, superfície e dispositivo
// ---------------------------------------------------------------------------
static void createInstance(App& a) {
    uint32_t n = 0;
    const char** ext = glfwGetRequiredInstanceExtensions(&n);
    if (!ext) {
        std::fprintf(stderr, "GLFW: Vulkan não suportado nesta plataforma\n");
        std::exit(1);
    }
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.pApplicationName = "hello-triangle";
    ai.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pApplicationInfo = &ai;
    ci.enabledExtensionCount = n;
    ci.ppEnabledExtensionNames = ext;
    VK_CHECK(vkCreateInstance(&ci, nullptr, &a.instance));
    VK_CHECK(glfwCreateWindowSurface(a.instance, a.window, nullptr, &a.surface));
}

static void pickDevice(App& a) {
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(a.instance, &n, nullptr);
    std::vector<VkPhysicalDevice> gpus(n);
    vkEnumeratePhysicalDevices(a.instance, &n, gpus.data());

    int bestScore = -1;
    for (VkPhysicalDevice g : gpus) {
        uint32_t ne = 0;
        vkEnumerateDeviceExtensionProperties(g, nullptr, &ne, nullptr);
        std::vector<VkExtensionProperties> exts(ne);
        vkEnumerateDeviceExtensionProperties(g, nullptr, &ne, exts.data());
        bool hasSwap = std::any_of(exts.begin(), exts.end(), [](auto& e) {
            return std::strcmp(e.extensionName, VK_KHR_SWAPCHAIN_EXTENSION_NAME) == 0;
        });
        if (!hasSwap) continue;

        uint32_t nq = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(g, &nq, nullptr);
        std::vector<VkQueueFamilyProperties> qf(nq);
        vkGetPhysicalDeviceQueueFamilyProperties(g, &nq, qf.data());
        for (uint32_t i = 0; i < nq; ++i) {
            VkBool32 present = VK_FALSE;
            vkGetPhysicalDeviceSurfaceSupportKHR(g, i, a.surface, &present);
            if ((qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && present) {
                VkPhysicalDeviceProperties p;
                vkGetPhysicalDeviceProperties(g, &p);
                int score = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU   ? 3
                          : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 2
                                                                                   : 1;
                if (score > bestScore) {
                    bestScore = score;
                    a.gpu = g;
                    a.queueFamily = i;
                }
                break;
            }
        }
    }
    if (!a.gpu) {
        std::fprintf(stderr, "Nenhuma GPU com gráficos + apresentação encontrada\n");
        std::exit(1);
    }
    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(a.gpu, &p);
    std::printf("GPU: %s\n", p.deviceName);
}

static void createDevice(App& a) {
    VkPhysicalDeviceFeatures supported;
    vkGetPhysicalDeviceFeatures(a.gpu, &supported);
    a.wideLines = supported.wideLines == VK_TRUE;

    VkPhysicalDeviceFeatures enabled{};
    enabled.wideLines = supported.wideLines;  // linhas mais grossas no G, se houver

    // Vulkan 1.3: dynamic rendering + synchronization2 (dispensa render pass/framebuffers)
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    f13.dynamicRendering = VK_TRUE;
    f13.synchronization2 = VK_TRUE;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = a.queueFamily;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    const char* exts[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f13;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 1;
    dci.ppEnabledExtensionNames = exts;
    dci.pEnabledFeatures = &enabled;
    VK_CHECK(vkCreateDevice(a.gpu, &dci, nullptr, &a.device));
    vkGetDeviceQueue(a.device, a.queueFamily, 0, &a.queue);
}

// ---------------------------------------------------------------------------
// Swapchain
// ---------------------------------------------------------------------------
static void destroySwapchain(App& a) {
    for (VkSemaphore s : a.renderDone) vkDestroySemaphore(a.device, s, nullptr);
    for (VkImageView v : a.views) vkDestroyImageView(a.device, v, nullptr);
    a.renderDone.clear();
    a.views.clear();
    vkDestroySwapchainKHR(a.device, a.swapchain, nullptr);
    a.swapchain = VK_NULL_HANDLE;
}

static void createSwapchain(App& a) {
    VkSurfaceCapabilitiesKHR caps;
    VK_CHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(a.gpu, a.surface, &caps));

    uint32_t nf = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(a.gpu, a.surface, &nf, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(nf);
    vkGetPhysicalDeviceSurfaceFormatsKHR(a.gpu, a.surface, &nf, formats.data());
    VkSurfaceFormatKHR fmt = formats[0];
    for (auto& f : formats)
        if ((f.format == VK_FORMAT_B8G8R8A8_SRGB || f.format == VK_FORMAT_R8G8B8A8_SRGB) &&
            f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            fmt = f;
            break;
        }
    a.format = fmt.format;

    if (caps.currentExtent.width != UINT32_MAX) {
        a.extent = caps.currentExtent;
    } else {
        int w, h;
        glfwGetFramebufferSize(a.window, &w, &h);
        a.extent.width = std::clamp((uint32_t)w, caps.minImageExtent.width, caps.maxImageExtent.width);
        a.extent.height = std::clamp((uint32_t)h, caps.minImageExtent.height, caps.maxImageExtent.height);
    }

    uint32_t count = caps.minImageCount + 1;
    if (caps.maxImageCount > 0 && count > caps.maxImageCount) count = caps.maxImageCount;

    VkSwapchainCreateInfoKHR sci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    sci.surface = a.surface;
    sci.minImageCount = count;
    sci.imageFormat = fmt.format;
    sci.imageColorSpace = fmt.colorSpace;
    sci.imageExtent = a.extent;
    sci.imageArrayLayers = 1;
    sci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    sci.preTransform = caps.currentTransform;
    sci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sci.presentMode = VK_PRESENT_MODE_FIFO_KHR;  // sempre disponível (vsync)
    sci.clipped = VK_TRUE;
    VK_CHECK(vkCreateSwapchainKHR(a.device, &sci, nullptr, &a.swapchain));

    uint32_t ni = 0;
    vkGetSwapchainImagesKHR(a.device, a.swapchain, &ni, nullptr);
    a.images.resize(ni);
    vkGetSwapchainImagesKHR(a.device, a.swapchain, &ni, a.images.data());

    a.views.resize(ni);
    a.renderDone.resize(ni);
    for (uint32_t i = 0; i < ni; ++i) {
        VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vci.image = a.images[i];
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vci.format = a.format;
        vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VK_CHECK(vkCreateImageView(a.device, &vci, nullptr, &a.views[i]));

        VkSemaphoreCreateInfo sci2{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VK_CHECK(vkCreateSemaphore(a.device, &sci2, nullptr, &a.renderDone[i]));
    }
}

static void recreateSwapchain(App& a) {
    int w = 0, h = 0;
    glfwGetFramebufferSize(a.window, &w, &h);
    while (w == 0 || h == 0) {  // janela minimizada
        glfwWaitEvents();
        glfwGetFramebufferSize(a.window, &w, &h);
    }
    vkDeviceWaitIdle(a.device);
    destroySwapchain(a);
    createSwapchain(a);
}

// ---------------------------------------------------------------------------
// Pipelines
// ---------------------------------------------------------------------------
static VkShaderModule makeModule(VkDevice d, const uint32_t* code, size_t bytes) {
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = bytes;
    ci.pCode = code;
    VkShaderModule m;
    VK_CHECK(vkCreateShaderModule(d, &ci, nullptr, &m));
    return m;
}

static VkPipeline makePipeline(App& a, VkShaderModule vs, VkShaderModule fs,
                               VkPrimitiveTopology topo, bool withLineWidth) {
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs;
    stages[1].pName = "main";

    VkVertexInputBindingDescription bind{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attrs[2] = {
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, pos)},
        {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(Vertex, color)},
    };
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vi.vertexBindingDescriptionCount = 1;
    vi.pVertexBindingDescriptions = &bind;
    vi.vertexAttributeDescriptionCount = 2;
    vi.pVertexAttributeDescriptions = attrs;

    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = topo;

    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = 1;
    vp.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_CLOCKWISE;
    rs.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    // Blending alpha clássico: cor = src * a + dst * (1 - a).
    // O triângulo usa a = 0.7 -> 70% opaco. O G usa a = 1 (opaco).
    VkPipelineColorBlendAttachmentState blend{};
    blend.blendEnable = VK_TRUE;
    blend.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    blend.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    blend.colorBlendOp = VK_BLEND_OP_ADD;
    blend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    blend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
    blend.alphaBlendOp = VK_BLEND_OP_ADD;
    blend.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                           VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 1;
    cb.pAttachments = &blend;

    std::vector<VkDynamicState> dyn = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    if (withLineWidth) dyn.push_back(VK_DYNAMIC_STATE_LINE_WIDTH);
    VkPipelineDynamicStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    ds.dynamicStateCount = (uint32_t)dyn.size();
    ds.pDynamicStates = dyn.data();

    VkPipelineRenderingCreateInfo rci{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    rci.colorAttachmentCount = 1;
    rci.pColorAttachmentFormats = &a.format;

    VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pci.pNext = &rci;
    pci.stageCount = 2;
    pci.pStages = stages;
    pci.pVertexInputState = &vi;
    pci.pInputAssemblyState = &ia;
    pci.pViewportState = &vp;
    pci.pRasterizationState = &rs;
    pci.pMultisampleState = &ms;
    pci.pColorBlendState = &cb;
    pci.pDynamicState = &ds;
    pci.layout = a.layout;

    VkPipeline p;
    VK_CHECK(vkCreateGraphicsPipelines(a.device, VK_NULL_HANDLE, 1, &pci, nullptr, &p));
    return p;
}

static void createPipelines(App& a) {
    VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(float) * 16};
    VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    lci.pushConstantRangeCount = 1;
    lci.pPushConstantRanges = &pcr;
    VK_CHECK(vkCreatePipelineLayout(a.device, &lci, nullptr, &a.layout));

    VkShaderModule vs = makeModule(a.device, kVertSpv, sizeof(kVertSpv));
    VkShaderModule fs = makeModule(a.device, kFragSpv, sizeof(kFragSpv));
    a.pipeTri = makePipeline(a, vs, fs, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, false);
    a.pipeG = makePipeline(a, vs, fs, VK_PRIMITIVE_TOPOLOGY_LINE_STRIP, true);  // wireframe
    vkDestroyShaderModule(a.device, vs, nullptr);
    vkDestroyShaderModule(a.device, fs, nullptr);
}

// ---------------------------------------------------------------------------
// Vertex buffer (host-visible: simples e suficiente para poucos vértices)
// ---------------------------------------------------------------------------
static void createVertexBuffer(App& a) {
    // G opaco e menor que o triângulo: raio externo ~0.30, centrado no
    // incentro do triângulo (0, ~0.14), então a letra cabe inteira dentro dele.
    std::vector<Vertex> verts = buildG(1.0f, 0.35f, 0.0f, 0.14f);
    a.gFirst = 0;
    a.gCount = (uint32_t)verts.size();

    a.triFirst = (uint32_t)verts.size();
    verts.push_back({{0.0f, -0.6f, 0.0f}, {1.0f, 0.0f, 0.0f, 0.7f}});   // topo (vermelho)
    verts.push_back({{0.6f, 0.5f, 0.0f}, {0.0f, 1.0f, 0.0f, 0.7f}});    // dir. (verde)
    verts.push_back({{-0.6f, 0.5f, 0.0f}, {0.0f, 0.0f, 1.0f, 0.7f}});   // esq. (azul)
    a.triCount = 3;

    VkDeviceSize size = sizeof(Vertex) * verts.size();
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size;
    bci.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(a.device, &bci, nullptr, &a.vbuf));

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(a.device, a.vbuf, &req);
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(a.gpu, &mp);
    const VkMemoryPropertyFlags want =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t type = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((req.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) {
            type = i;
            break;
        }
    if (type == UINT32_MAX) {
        std::fprintf(stderr, "Sem memória host-visible para o vertex buffer\n");
        std::exit(1);
    }
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = type;
    VK_CHECK(vkAllocateMemory(a.device, &mai, nullptr, &a.vmem));
    VK_CHECK(vkBindBufferMemory(a.device, a.vbuf, a.vmem, 0));

    void* dst;
    VK_CHECK(vkMapMemory(a.device, a.vmem, 0, size, 0, &dst));
    std::memcpy(dst, verts.data(), (size_t)size);
    vkUnmapMemory(a.device, a.vmem);
}

// ---------------------------------------------------------------------------
// Comandos e sincronização
// ---------------------------------------------------------------------------
static void createCommandsAndSync(App& a) {
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = a.queueFamily;
    VK_CHECK(vkCreateCommandPool(a.device, &pci, nullptr, &a.pool));

    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = a.pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = kFramesInFlight;
    VK_CHECK(vkAllocateCommandBuffers(a.device, &cai, a.cmd));

    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    for (int i = 0; i < kFramesInFlight; ++i) {
        VK_CHECK(vkCreateSemaphore(a.device, &sci, nullptr, &a.imageReady[i]));
        VK_CHECK(vkCreateFence(a.device, &fci, nullptr, &a.inFlight[i]));
    }
}

static void imageBarrier(VkCommandBuffer cb, VkImage img, VkImageLayout from, VkImageLayout to,
                         VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                         VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) {
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = srcStage;
    b.srcAccessMask = srcAccess;
    b.dstStageMask = dstStage;
    b.dstAccessMask = dstAccess;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.imageMemoryBarrierCount = 1;
    di.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cb, &di);
}

static void record(App& a, VkCommandBuffer cb, uint32_t imageIndex) {
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cb, &bi));

    imageBarrier(cb, a.images[imageIndex], VK_IMAGE_LAYOUT_UNDEFINED,
                 VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                 VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
                 VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                 VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

    VkRenderingAttachmentInfo color{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    color.imageView = a.views[imageIndex];
    color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    color.clearValue.color = {{0.02f, 0.02f, 0.05f, 1.0f}};

    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, a.extent};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &color;
    vkCmdBeginRendering(cb, &ri);

    VkViewport vp{0.0f, 0.0f, (float)a.extent.width, (float)a.extent.height, 0.0f, 1.0f};
    VkRect2D sc{{0, 0}, a.extent};
    vkCmdSetViewport(cb, 0, 1, &vp);
    vkCmdSetScissor(cb, 0, 1, &sc);

    // Câmera fixa em perspectiva: olho em z = -D olhando para +z, então
    // z_olho = z + D. Em z = 0 (triângulo) a escala é a mesma de antes; o G em
    // z = kLetterZ fica mais longe. A razão de aspecto evita distorção.
    // Matriz em column-major (layout do mat4 do GLSL): m[col * 4 + row].
    const float D = 3.0f, zn = 0.1f, zf = 10.0f;
    float w = (float)a.extent.width, h = (float)a.extent.height;
    float ax = D * (w > h ? h / w : 1.0f), ay = D * (h > w ? w / h : 1.0f);
    float A = zf / (zf - zn), B = -zf * zn / (zf - zn);  // profundidade em [0, 1]
    float mvp[16] = {ax, 0, 0, 0,       // coluna x
                     0,  ay, 0, 0,      // coluna y
                     0,  0,  A, 1,      // coluna z
                     0,  0,  A * D + B, D};
    vkCmdPushConstants(cb, a.layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(mvp), mvp);

    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(cb, 0, 1, &a.vbuf, &off);

    // 1) G em wireframe, no plano de trás (desenhado primeiro), opaco
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, a.pipeG);
    vkCmdSetLineWidth(cb, a.wideLines ? 3.0f : 1.0f);
    vkCmdDraw(cb, a.gCount, 1, a.gFirst, 0);

    // 2) Triângulo, na frente, 70% opaco (alpha = 0.7 nos vértices)
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, a.pipeTri);
    vkCmdDraw(cb, a.triCount, 1, a.triFirst, 0);

    vkCmdEndRendering(cb);

    imageBarrier(cb, a.images[imageIndex], VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                 VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                 VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                 VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                 VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 0);

    VK_CHECK(vkEndCommandBuffer(cb));
}

static void drawFrame(App& a, int frame) {
    vkWaitForFences(a.device, 1, &a.inFlight[frame], VK_TRUE, UINT64_MAX);

    uint32_t idx;
    VkResult r = vkAcquireNextImageKHR(a.device, a.swapchain, UINT64_MAX,
                                       a.imageReady[frame], VK_NULL_HANDLE, &idx);
    if (r == VK_ERROR_OUT_OF_DATE_KHR) {
        recreateSwapchain(a);
        return;
    }
    if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) VK_CHECK(r);

    vkResetFences(a.device, 1, &a.inFlight[frame]);
    vkResetCommandBuffer(a.cmd[frame], 0);
    record(a, a.cmd[frame], idx);

    VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.waitSemaphoreCount = 1;
    si.pWaitSemaphores = &a.imageReady[frame];
    si.pWaitDstStageMask = &waitStage;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &a.cmd[frame];
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &a.renderDone[idx];
    VK_CHECK(vkQueueSubmit(a.queue, 1, &si, a.inFlight[frame]));

    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &a.renderDone[idx];
    pi.swapchainCount = 1;
    pi.pSwapchains = &a.swapchain;
    pi.pImageIndices = &idx;
    r = vkQueuePresentKHR(a.queue, &pi);
    if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR || a.resized) {
        a.resized = false;
        recreateSwapchain(a);
    } else if (r != VK_SUCCESS) {
        VK_CHECK(r);
    }
}

// ---------------------------------------------------------------------------
int main() {
    if (!glfwInit()) {
        std::fprintf(stderr, "Falha ao iniciar GLFW\n");
        return 1;
    }
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);  // sem OpenGL: usaremos Vulkan

    App a;
    a.window = glfwCreateWindow(800, 600, "hello-triangle (Vulkan)", nullptr, nullptr);
    glfwSetWindowUserPointer(a.window, &a);
    glfwSetFramebufferSizeCallback(a.window, [](GLFWwindow* w, int, int) {
        static_cast<App*>(glfwGetWindowUserPointer(w))->resized = true;
    });

    createInstance(a);
    pickDevice(a);
    createDevice(a);
    createSwapchain(a);
    createPipelines(a);
    createVertexBuffer(a);
    createCommandsAndSync(a);

    int frame = 0;
    while (!glfwWindowShouldClose(a.window)) {
        glfwPollEvents();
        drawFrame(a, frame);
        frame = (frame + 1) % kFramesInFlight;
    }
    vkDeviceWaitIdle(a.device);

    for (int i = 0; i < kFramesInFlight; ++i) {
        vkDestroySemaphore(a.device, a.imageReady[i], nullptr);
        vkDestroyFence(a.device, a.inFlight[i], nullptr);
    }
    vkDestroyCommandPool(a.device, a.pool, nullptr);
    vkDestroyBuffer(a.device, a.vbuf, nullptr);
    vkFreeMemory(a.device, a.vmem, nullptr);
    vkDestroyPipeline(a.device, a.pipeTri, nullptr);
    vkDestroyPipeline(a.device, a.pipeG, nullptr);
    vkDestroyPipelineLayout(a.device, a.layout, nullptr);
    destroySwapchain(a);
    vkDestroyDevice(a.device, nullptr);
    vkDestroySurfaceKHR(a.instance, a.surface, nullptr);
    vkDestroyInstance(a.instance, nullptr);
    glfwDestroyWindow(a.window);
    glfwTerminate();
    return 0;
}
