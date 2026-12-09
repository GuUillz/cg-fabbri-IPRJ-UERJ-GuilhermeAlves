// hello-occlusion2.cpp — começou como cópia do hello-occlusion1.cpp, mas agora
// USA Z-BUFFER (buffer de profundidade D32_SFLOAT), tanto para desenhar a cena
// quanto para classificar o vértice "A" (o vértice do meio, a ponta de baixo,
// da letra V). Na tela aparece se A está:
//     - DENTRO da projeção do triângulo e NA FRENTE dele,
//     - DENTRO da projeção do triângulo e ATRÁS dele, ou
//     - FORA da projeção do triângulo.
//
//   Desenho com Z-buffer (substitui a ordenação "do fundo para a frente" do
//   hello-occlusion1):
//     - letras (opacas): teste de profundidade LESS + escrita no Z-buffer;
//     - triângulo (70% opaco): teste de profundidade, SEM escrita (padrão para
//       objetos transparentes, desenhados depois dos opacos). Se o triângulo
//       estiver atrás das letras, o Z-buffer descarta os fragmentos dele onde
//       há letra; se estiver na frente, ele se mistura por cima.
//     - texto: sem teste de profundidade (sobreposição 2D).
//
//   Classificação de A pelo Z-buffer (nenhum teste geométrico na CPU):
//     1) depois da cena, uma 2ª passada limpa o Z-buffer para 1.0 e
//        rasteriza SÓ o triângulo, apenas em profundidade (sem cor);
//     2) o valor de profundidade do pixel onde A cai é copiado para um buffer
//        visível pela CPU (vkCmdCopyImageToBuffer, 1 pixel);
//     3) quando a GPU termina aquele quadro (fence), a CPU compara:
//          z_buffer == 1.0      -> o triângulo não cobre o pixel de A -> FORA
//          z(A) <  z_buffer     -> A está mais perto da câmera      -> NA FRENTE
//          z(A) >= z_buffer     -> A está mais longe                -> ATRÁS
//        onde z(A) é a profundidade de A em NDC (z_clip / w_clip), a mesma
//        grandeza que a GPU grava no Z-buffer.
//     Como a leitura só fica pronta quando a GPU termina o quadro, o texto
//     mostra o resultado com ~2 quadros de atraso (kFramesInFlight).
//
//   O texto usa uma fonte vetorial mínima feita aqui mesmo (cada letra é um
//   punhado de segmentos de reta numa grade 4x6), desenhada com um pipeline
//   LINE_LIST em coordenadas de tela (pixels) — sem textura nem biblioteca.
//
//   Um marcador em cruz é desenhado em A com a cor do estado:
//     amarelo = na frente, magenta = atrás, cinza = fora.
//
// O resto (do hello-nurbs):
//
//   * letras "G" e "V" lado a lado, num PLANO MAIS AO FUNDO (z = kLetterZ)
//     que o do triângulo (z = 0, 70% opaco). Ao girar a câmera, a diferença
//     de profundidade aparece como paralaxe entre os dois planos.
//
//   * as letras são CURVAS NURBS e não mais polilinhas fixas:
//       - G: B-spline cúbica (grau 3) fechada e uniforme: curva suave (C2)
//         em toda parte, sem trechos retos nem quinas. O polígono de controle
//         segue o contorno do G; pontos repetidos nos cantos da barra mantêm
//         a letra legível.
//       - V: 3 vértices (os topos e a ponta de baixo), com os braços CURVOS:
//         B-spline de grau 2 com 5 pontos de controle e nó duplo na ponta,
//         para a curva passar exatamente por ela.
//
//   * RENDERIZAÇÃO ADAPTATIVA: a cada quadro cada curva é retesselada por
//     subdivisão recursiva no ESPAÇO DE TELA. Um intervalo [ta, tb] é aceito
//     como segmento de reta quando os pontos C em 1/4, 1/2 e 3/4 do
//     intervalo, projetados na tela, estão a menos de `tol` pixels da corda.
//     Assim:
//        - trechos pouco curvos geram poucos segmentos;
//        - curvas ganham mais segmentos quanto maior o zoom;
//        - spans totalmente fora da tela (o casco convexo dos pontos de
//          controle projetados não toca a viewport) não são refinados.
//
//   * INTERAÇÃO:
//        botão esquerdo + arrastar : girar (3D, em torno de X e Y)
//        botão direito  + arrastar : mover (pan)
//        roda do mouse             : zoom (centrado no cursor)
//        [  /  ]                   : diminui / aumenta a tolerância (px)
//        C                         : mostra/esconde o polígono de controle
//        R                         : reseta a vista
//        Esc / Q                   : sair
//     O título da janela mostra quantos segmentos foram gerados no quadro.
//
// Janela: GLFW  (Fedora: sudo dnf install glfw-devel)
//
// Shaders (GLSL), compilados com `glslc -mfmt=num` e embutidos abaixo:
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
#include <string>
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
// Geometria básica
// ---------------------------------------------------------------------------
struct Vertex {
    float pos[3];
    float color[4];
};

// Profundidade do plano das letras. O triângulo está em z = 0 e a câmera olha
// para +z, então z maior = mais ao fundo.
static const float kLetterZ = 0.6f;

struct Vec2 {
    float x, y;
};

// Matriz 4x4 em column-major (layout do mat4 do GLSL): m[col * 4 + row].
struct Mat4 {
    float m[16];
};

// ---------------------------------------------------------------------------
// NURBS
// ---------------------------------------------------------------------------
// Ponto de controle em coordenadas homogêneas: (w*x, w*y, w).
struct CtrlPt {
    float x, y, w;
};

struct Nurbs {
    int degree = 2;
    float z = kLetterZ;        // curva plana, no plano z = const
    std::vector<CtrlPt> cps;   // n + 1 pontos de controle (homogêneos)
    std::vector<float> knots;  // n + degree + 2 nós
};

// Avalia o span k (knots[k] <= t < knots[k+1]) pelo algoritmo de de Boor,
// em coordenadas homogêneas, e projeta de volta (divide por w).
static Vec2 evalSpan(const Nurbs& c, int k, float t) {
    const int p = c.degree;
    CtrlPt d[8];
    for (int j = 0; j <= p; ++j) d[j] = c.cps[j + k - p];
    for (int r = 1; r <= p; ++r)
        for (int j = p; j >= r; --j) {
            float t0 = c.knots[j + k - p], t1 = c.knots[j + 1 + k - r];
            float al = (t - t0) / (t1 - t0);
            d[j].x = (1 - al) * d[j - 1].x + al * d[j].x;
            d[j].y = (1 - al) * d[j - 1].y + al * d[j].y;
            d[j].w = (1 - al) * d[j - 1].w + al * d[j].w;
        }
    return {d[p].x / d[p].w, d[p].y / d[p].w};
}

// Monta uma curva NURBS de grau 2 fechada, peça por peça (cada peça = 1 span
// de Bézier racional quadrática). As peças se encontram em nós duplos, o que
// permite cantos vivos (C0) entre retas e arcos.
//
// As peças são descritas em coordenadas "matemáticas" (y para cima, letra de
// altura ~1.7 centrada na origem) e transformadas para o lugar final:
// X = cx + s*x, Y = cy - s*y (y do Vulkan aponta para baixo). NURBS são
// invariantes por transformações afins, então basta transformar os pontos de
// controle.
struct CurveBuilder {
    float s, cx, cy;
    Nurbs curve;
    int pieces = 0;

    CurveBuilder(float s_, float cx_, float cy_) : s(s_), cx(cx_), cy(cy_) {}

    void addCp(float x, float y, float w) {
        float X = cx + s * x, Y = cy - s * y;
        curve.cps.push_back({X * w, Y * w, w});
    }
    void start(float x, float y) { addCp(x, y, 1.0f); }

    // Peça reta até (x, y): ponto de controle do meio no ponto médio, peso 1.
    void lineTo(float x0, float y0, float x, float y) {
        addCp(0.5f * (x0 + x), 0.5f * (y0 + y), 1.0f);
        addCp(x, y, 1.0f);
        ++pieces;
    }

    // Arco de círculo exato (centro na origem) de a0 até a1, |a1 - a0| <= 90°.
    // Ponto do meio na bissetriz, a distância R / cos(Δ/2), com peso cos(Δ/2).
    void arcTo(float R, float a0, float a1) {
        float h = 0.5f * (a1 - a0), w = std::cos(h), am = 0.5f * (a0 + a1);
        addCp(R / w * std::cos(am), R / w * std::sin(am), w);
        addCp(R * std::cos(a1), R * std::sin(a1), 1.0f);
        ++pieces;
    }
    // Arco maior: quebra em `n` arcos iguais.
    void arcsTo(float R, float a0, float a1, int n) {
        for (int i = 0; i < n; ++i)
            arcTo(R, a0 + (a1 - a0) * i / n, a0 + (a1 - a0) * (i + 1) / n);
    }

    // Vetor de nós [0,0,0, 1,1, 2,2, ..., k,k,k] para k peças.
    Nurbs finish() {
        curve.knots.assign(3, 0.0f);
        for (int i = 1; i < pieces; ++i) {
            curve.knots.push_back((float)i);
            curve.knots.push_back((float)i);
        }
        for (int i = 0; i < 3; ++i) curve.knots.push_back((float)pieces);
        return curve;
    }
};

// "G" curvo: B-spline CÚBICA (grau 3) FECHADA e uniforme. O polígono de
// controle segue o contorno do G (arco externo, barra, arco interno), mas a
// curva cúbica é C2 em toda parte: não há trechos retos nem quinas — todos os
// cantos viram curvas suaves. Pontos de controle repetidos (2x) puxam a curva
// para perto do canto da barra, mantendo a letra legível.
static Nurbs buildG(float size, float cx, float cy) {
    const float PI = 3.14159265358979f;
    const float R = 0.95f, r = 0.55f;      // raios do polígono de controle
    const float a0 = 40.0f * PI / 180.0f;  // abertura do G
    const float barH = 0.20f, barX = 0.05f;

    std::vector<Vec2> poly;
    const int N = 8;                       // pontos de controle por arco
    for (int i = 0; i <= N; ++i) {         // arco externo: 40° -> 360°
        float t = a0 + (2 * PI - a0) * i / N;
        poly.push_back({R * std::cos(t), R * std::sin(t)});
    }
    poly.push_back({R, barH});             // barra (cantos duplicados)
    poly.push_back({R, barH});
    poly.push_back({barX, barH});
    poly.push_back({barX, barH});
    poly.push_back({barX, 0});
    poly.push_back({barX, 0});
    for (int i = 0; i <= N; ++i) {         // arco interno: 360° -> 40°
        float t = 2 * PI - (2 * PI - a0) * i / N;
        poly.push_back({r * std::cos(t), r * std::sin(t)});
    }

    // B-spline fechada (periódica): repete os 3 primeiros pontos no fim e usa
    // nós uniformes 0, 1, 2, ...; o domínio útil é [knots[3], knots[n+1]].
    Nurbs g;
    g.degree = 3;
    const int m = (int)poly.size();
    for (int i = 0; i < m + 3; ++i) {
        const Vec2& q = poly[i % m];
        g.cps.push_back({cx + size * q.x, cy - size * q.y, 1.0f});
    }
    const int nk = (int)g.cps.size() + 3 + 1;
    for (int i = 0; i < nk; ++i) g.knots.push_back((float)i);
    return g;
}

// "V" com apenas 3 VÉRTICES (os dois topos e a ponta "A"), agora com os
// braços CURVOS: B-spline de grau 2 com 5 pontos de controle
//   [topo esq., curvatura esq., A, curvatura dir., topo dir.]
// e nós [0,0,0, 1,1, 2,2,2]. O nó duplo faz a curva passar exatamente por A
// (a ponta continua sendo um vértice), e os pontos de curvatura entortam cada
// braço numa curva suave em vez de uma reta.
static const int kVIndexA = 2;  // índice de A nos pontos de controle do V

static Nurbs buildV(float size, float cx, float cy) {
    const Vec2 p[5] = {{-0.75f, 0.85f}, {-0.62f, -0.12f}, {0.0f, -0.85f},
                       {0.62f, -0.12f}, {0.75f, 0.85f}};
    Nurbs v;
    v.degree = 2;
    for (const Vec2& q : p) v.cps.push_back({cx + size * q.x, cy - size * q.y, 1.0f});
    v.knots = {0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 2.0f, 2.0f, 2.0f};
    return v;
}

// ---------------------------------------------------------------------------
// Tesselação adaptativa em espaço de tela
// ---------------------------------------------------------------------------
struct Screen {
    Mat4 mvp;
    float W, H;
    float z = 0;  // plano da curva sendo tesselada
    // Projeta um ponto (x, y, z) para pixels.
    Vec2 operator()(Vec2 p) const {
        const float* m = mvp.m;
        float x = m[0] * p.x + m[4] * p.y + m[8] * z + m[12];
        float y = m[1] * p.x + m[5] * p.y + m[9] * z + m[13];
        float w = m[3] * p.x + m[7] * p.y + m[11] * z + m[15];
        return {(x / w * 0.5f + 0.5f) * W, (y / w * 0.5f + 0.5f) * H};
    }
};

static float distToSegment(Vec2 p, Vec2 a, Vec2 b) {
    float dx = b.x - a.x, dy = b.y - a.y;
    float L2 = dx * dx + dy * dy;
    float t = L2 > 0 ? std::clamp(((p.x - a.x) * dx + (p.y - a.y) * dy) / L2, 0.0f, 1.0f) : 0.0f;
    float ex = a.x + t * dx - p.x, ey = a.y + t * dy - p.y;
    return std::sqrt(ex * ex + ey * ey);
}

static void subdivide(const Nurbs& c, int k, const Screen& S, float tol, float ta, float tb,
                      Vec2 Pa, Vec2 Pb, int depth, std::vector<Vec2>& out) {
    float tm = 0.5f * (ta + tb);
    Vec2 Pm = evalSpan(c, k, tm);
    // Testa 1/4, 1/2 e 3/4 do intervalo: numa cúbica com inflexão o ponto do
    // meio pode cair na corda mesmo com a curva longe dela.
    Vec2 sa = S(Pa), sb = S(Pb);
    float err = distToSegment(S(Pm), sa, sb);
    err = std::max(err, distToSegment(S(evalSpan(c, k, 0.5f * (ta + tm))), sa, sb));
    err = std::max(err, distToSegment(S(evalSpan(c, k, 0.5f * (tm + tb))), sa, sb));
    if (depth >= 14 || err <= tol) {
        out.push_back(Pb);
        return;
    }
    subdivide(c, k, S, tol, ta, tm, Pa, Pm, depth + 1, out);
    subdivide(c, k, S, tol, tm, tb, Pm, Pb, depth + 1, out);
}

// O span inteiro está fora da tela? (a curva fica dentro do casco convexo dos
// seus pontos de controle, pois os pesos são positivos)
static bool spanOffscreen(const Nurbs& c, int k, const Screen& S) {
    bool left = true, right = true, top = true, bottom = true;
    for (int j = k - c.degree; j <= k; ++j) {
        Vec2 q = S({c.cps[j].x / c.cps[j].w, c.cps[j].y / c.cps[j].w});
        left &= q.x < 0;
        right &= q.x > S.W;
        top &= q.y < 0;
        bottom &= q.y > S.H;
    }
    return left || right || top || bottom;
}

// Gera a polilinha (LINE_STRIP) de uma curva inteira.
static void tessellate(const Nurbs& c, const Screen& S, float tol, std::vector<Vec2>& out) {
    const int p = c.degree;
    const int n = (int)c.cps.size() - 1;
    out.push_back(evalSpan(c, p, c.knots[p]));
    for (int k = p; k <= n; ++k) {
        float ta = c.knots[k], tb = c.knots[k + 1];
        if (tb <= ta) continue;  // span vazio (nó repetido)
        Vec2 Pa = out.back();
        // fim do span: avaliado em tb (vale para qualquer vetor de nós,
        // inclusive B-splines uniformes que não interpolam os pontos de controle)
        Vec2 Pb = evalSpan(c, k, tb);
        if (spanOffscreen(c, k, S))
            out.push_back(Pb);
        else
            subdivide(c, k, S, tol, ta, tb, Pa, Pb, 0, out);
    }
}

// ---------------------------------------------------------------------------
// Estado da aplicação
// ---------------------------------------------------------------------------
static const int kFramesInFlight = 2;
static const uint32_t kMaxVerts = 1u << 18;

struct Range {
    uint32_t first, count;
    float lineWidth;
};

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
    VkPipeline pipeG = VK_NULL_HANDLE;  // LINE_STRIP (curvas e polígono de controle)
    VkPipeline pipeText = VK_NULL_HANDLE;  // LINE_LIST (texto na tela)
    VkPipeline pipePanel = VK_NULL_HANDLE;     // fundo do texto, sem teste de profundidade
    VkPipeline pipeTriDepth = VK_NULL_HANDLE;  // triângulo só em profundidade (consulta)

    // Z-buffer (recriado junto com o swapchain)
    VkFormat depthFormat = VK_FORMAT_D32_SFLOAT;
    VkImage depthImage = VK_NULL_HANDLE;
    VkDeviceMemory depthMem = VK_NULL_HANDLE;
    VkImageView depthView = VK_NULL_HANDLE;

    // Leitura de 1 pixel do Z-buffer por quadro em voo
    VkBuffer readBuf[kFramesInFlight]{};
    VkDeviceMemory readMem[kFramesInFlight]{};
    float* readMapped[kFramesInFlight]{};
    struct Query {
        bool pending = false;  // há uma leitura enviada neste slot?
        int32_t px = 0, py = 0;
        float depthA = 0;      // profundidade de A (NDC) naquele quadro
    } query[kFramesInFlight];

    // Um vertex buffer por quadro em voo: a geometria é refeita todo quadro.
    VkBuffer vbuf[kFramesInFlight]{};
    VkDeviceMemory vmem[kFramesInFlight]{};
    Vertex* vmapped[kFramesInFlight]{};
    std::vector<Range> lines;  // o que desenhar com pipeG neste quadro
    Range tri{};
    Range panel{};  // fundo do texto (TRIANGLE_LIST, pixels)
    Range text{};   // texto (LINE_LIST, pixels)

    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd[kFramesInFlight]{};
    VkSemaphore imageReady[kFramesInFlight]{};
    VkFence inFlight[kFramesInFlight]{};

    // Cena
    std::vector<Nurbs> letters;

    // Interação
    float yaw = 0, pitch = 0, zoom = 1, panX = 0, panY = 0;
    float tol = 0.5f;  // tolerância da tesselação, em pixels
    bool showCtrl = false;
    bool rotating = false, panning = false;
    double lastX = 0, lastY = 0;
    uint32_t segments = 0;
    std::string title;

    // Teste de oclusão do vértice A
    float A[3] = {0, 0, 0};   // posição de A no espaço do modelo
    int stateA = 2;           // OcclusionState (começa como "fora")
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
static uint32_t findMemoryType(App& a, uint32_t bits, VkMemoryPropertyFlags want) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(a.gpu, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
    std::fprintf(stderr, "Tipo de memória não encontrado\n");
    std::exit(1);
}

// Z-buffer do tamanho da janela. TRANSFER_SRC permite copiar um pixel dele.
static void createDepth(App& a) {
    VkFormatProperties fp;
    vkGetPhysicalDeviceFormatProperties(a.gpu, a.depthFormat, &fp);
    const VkFormatFeatureFlags need =
        VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_FORMAT_FEATURE_TRANSFER_SRC_BIT;
    if ((fp.optimalTilingFeatures & need) != need) {
        std::fprintf(stderr, "D32_SFLOAT sem suporte a depth attachment + cópia\n");
        std::exit(1);
    }
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = a.depthFormat;
    ici.extent = {a.extent.width, a.extent.height, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VK_CHECK(vkCreateImage(a.device, &ici, nullptr, &a.depthImage));

    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(a.device, a.depthImage, &req);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = findMemoryType(a, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VK_CHECK(vkAllocateMemory(a.device, &mai, nullptr, &a.depthMem));
    VK_CHECK(vkBindImageMemory(a.device, a.depthImage, a.depthMem, 0));

    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = a.depthImage;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = a.depthFormat;
    vci.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    VK_CHECK(vkCreateImageView(a.device, &vci, nullptr, &a.depthView));
}

static void destroyDepth(App& a) {
    vkDestroyImageView(a.device, a.depthView, nullptr);
    vkDestroyImage(a.device, a.depthImage, nullptr);
    vkFreeMemory(a.device, a.depthMem, nullptr);
    a.depthView = VK_NULL_HANDLE;
    a.depthImage = VK_NULL_HANDLE;
    a.depthMem = VK_NULL_HANDLE;
}

static void destroySwapchain(App& a) {
    destroyDepth(a);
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
    createDepth(a);
    // leituras pendentes referem-se ao tamanho antigo: descarta
    for (auto& q : a.query) q.pending = false;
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

struct DepthMode {
    bool test, write, color;  // teste de profundidade, escrita no Z-buffer, escrita de cor
};

static VkPipeline makePipeline(App& a, VkShaderModule vs, VkShaderModule fs,
                               VkPrimitiveTopology topo, bool withLineWidth, DepthMode dm) {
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
    blend.colorWriteMask = dm.color ? (VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                       VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT)
                                    : 0;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 1;
    cb.pAttachments = &blend;

    std::vector<VkDynamicState> dyn = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    if (withLineWidth) dyn.push_back(VK_DYNAMIC_STATE_LINE_WIDTH);
    VkPipelineDynamicStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    ds.dynamicStateCount = (uint32_t)dyn.size();
    ds.pDynamicStates = dyn.data();

    // Z-buffer: menor profundidade = mais perto da câmera.
    VkPipelineDepthStencilStateCreateInfo dss{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    dss.depthTestEnable = dm.test ? VK_TRUE : VK_FALSE;
    dss.depthWriteEnable = dm.write ? VK_TRUE : VK_FALSE;
    dss.depthCompareOp = VK_COMPARE_OP_LESS;

    VkPipelineRenderingCreateInfo rci{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    rci.colorAttachmentCount = 1;
    rci.pColorAttachmentFormats = &a.format;
    rci.depthAttachmentFormat = a.depthFormat;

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
    pci.pDepthStencilState = &dss;
    pci.pDynamicState = &ds;
    pci.layout = a.layout;

    VkPipeline p;
    VK_CHECK(vkCreateGraphicsPipelines(a.device, VK_NULL_HANDLE, 1, &pci, nullptr, &p));
    return p;
}

static void createPipelines(App& a) {
    VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(Mat4)};
    VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    lci.pushConstantRangeCount = 1;
    lci.pPushConstantRanges = &pcr;
    VK_CHECK(vkCreatePipelineLayout(a.device, &lci, nullptr, &a.layout));

    VkShaderModule vs = makeModule(a.device, kVertSpv, sizeof(kVertSpv));
    VkShaderModule fs = makeModule(a.device, kFragSpv, sizeof(kFragSpv));
    const auto TRI = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    // letras opacas: testam e escrevem profundidade
    a.pipeG = makePipeline(a, vs, fs, VK_PRIMITIVE_TOPOLOGY_LINE_STRIP, true, {true, true, true});
    // triângulo transparente: testa, mas não escreve profundidade
    a.pipeTri = makePipeline(a, vs, fs, TRI, false, {true, false, true});
    // sobreposição 2D: sem profundidade
    a.pipeText = makePipeline(a, vs, fs, VK_PRIMITIVE_TOPOLOGY_LINE_LIST, true, {false, false, true});
    a.pipePanel = makePipeline(a, vs, fs, TRI, false, {false, false, true});
    // consulta: triângulo só no Z-buffer, sem cor
    a.pipeTriDepth = makePipeline(a, vs, fs, TRI, false, {true, true, false});
    vkDestroyShaderModule(a.device, vs, nullptr);
    vkDestroyShaderModule(a.device, fs, nullptr);
}


// ---------------------------------------------------------------------------
// Vertex buffers (host-visible, mapeados permanentemente, um por quadro)
// ---------------------------------------------------------------------------
// Buffers host-visible de 4 bytes onde a GPU copia a profundidade do pixel de A.
static void createReadbackBuffers(App& a) {
    for (int f = 0; f < kFramesInFlight; ++f) {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = sizeof(float);
        bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_CHECK(vkCreateBuffer(a.device, &bci, nullptr, &a.readBuf[f]));
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(a.device, a.readBuf[f], &req);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = findMemoryType(a, req.memoryTypeBits,
                                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VK_CHECK(vkAllocateMemory(a.device, &mai, nullptr, &a.readMem[f]));
        VK_CHECK(vkBindBufferMemory(a.device, a.readBuf[f], a.readMem[f], 0));
        VK_CHECK(vkMapMemory(a.device, a.readMem[f], 0, sizeof(float), 0, (void**)&a.readMapped[f]));
    }
}

static void createVertexBuffers(App& a) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(a.gpu, &mp);
    const VkMemoryPropertyFlags want =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkDeviceSize size = sizeof(Vertex) * kMaxVerts;

    for (int f = 0; f < kFramesInFlight; ++f) {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = size;
        bci.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_CHECK(vkCreateBuffer(a.device, &bci, nullptr, &a.vbuf[f]));

        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(a.device, a.vbuf[f], &req);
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
        VK_CHECK(vkAllocateMemory(a.device, &mai, nullptr, &a.vmem[f]));
        VK_CHECK(vkBindBufferMemory(a.device, a.vbuf[f], a.vmem[f], 0));
        VK_CHECK(vkMapMemory(a.device, a.vmem[f], 0, size, 0, (void**)&a.vmapped[f]));
    }
}

// ---------------------------------------------------------------------------
// Câmera: MVP = pan * projeção perspectiva * translação * rotação
// ---------------------------------------------------------------------------
// A câmera fica a distância 3 olhando a cena (raio <= 1), então z_olho fica
// sempre em [2, 4]: o zoom é feito estreitando o campo de visão, sem nunca
// atravessar o plano near. Com zoom = 1 e sem rotação, o resultado é idêntico
// ao do hello-triangle.
// Triângulo da cena (plano z = 0).
static const float kTriPos[3][3] = {{0.0f, -0.6f, 0.0f}, {0.6f, 0.5f, 0.0f}, {-0.6f, 0.5f, 0.0f}};

static Mat4 computeMVP(const App& a) {
    const float D = 3.0f, zn = 0.1f, zf = 10.0f;
    float cy = std::cos(a.yaw), sy = std::sin(a.yaw);
    float cp = std::cos(a.pitch), sp = std::sin(a.pitch);
    // R = Rx(pitch) * Ry(yaw)
    float R[3][3] = {{cy, 0, sy}, {sp * sy, cp, -sp * cy}, {-cp * sy, sp, cp * cy}};

    float w = (float)a.extent.width, h = (float)a.extent.height;
    float f = D * a.zoom;
    float ax = f * (w > h ? h / w : 1.0f);
    float ay = f * (h > w ? w / h : 1.0f);
    float A = zf / (zf - zn), B = -zf * zn / (zf - zn);  // profundidade em [0, 1]

    float row[4][4];
    for (int c = 0; c < 3; ++c) {
        row[3][c] = R[2][c];  // w_clip = z_olho
        row[0][c] = ax * R[0][c] + a.panX * row[3][c];
        row[1][c] = ay * R[1][c] + a.panY * row[3][c];
        row[2][c] = A * row[3][c];
    }
    row[3][3] = D;
    row[0][3] = a.panX * D;
    row[1][3] = a.panY * D;
    row[2][3] = A * D + B;

    Mat4 M;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) M.m[c * 4 + r] = row[r][c];
    return M;
}

// ---------------------------------------------------------------------------
// Classificação do vértice A pelo Z-buffer
// ---------------------------------------------------------------------------
enum OcclusionState { kInsideFront = 0, kInsideBehind = 1, kOutside = 2 };

// Calcula o pixel onde A cai e a profundidade de A (NDC, a mesma que a GPU
// grava no Z-buffer). Retorna false se A estiver fora da janela.
static bool projectA(const App& a, const Mat4& M, int32_t& px, int32_t& py, float& depth) {
    const float* m = M.m;
    const float* p = a.A;
    float x = m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12];
    float y = m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13];
    float z = m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14];
    float w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15];
    if (w <= 0) return false;
    float fx = (x / w * 0.5f + 0.5f) * a.extent.width;   // mesma conta da viewport
    float fy = (y / w * 0.5f + 0.5f) * a.extent.height;
    px = (int32_t)std::floor(fx);
    py = (int32_t)std::floor(fy);
    depth = z / w;
    return px >= 0 && py >= 0 && px < (int32_t)a.extent.width && py < (int32_t)a.extent.height;
}

// Interpreta a profundidade lida do Z-buffer (só o triângulo foi rasterizado).
static int classifyFromDepth(float zbuf, float depthA) {
    if (zbuf >= 1.0f) return kOutside;  // nada do triângulo nesse pixel
    return depthA < zbuf ? kInsideFront : kInsideBehind;
}

// ---------------------------------------------------------------------------
// Fonte vetorial mínima (só os caracteres das mensagens)
// ---------------------------------------------------------------------------
// Cada glifo é uma lista de polilinhas numa grade de 4 (largura) x 6 (altura
// das maiúsculas), com y para baixo. Acentos ficam acima (y < 0) e a cedilha
// abaixo (y > 6). Uma polilinha termina com o marcador {-99, -99}.
struct GPt {
    float x, y;
};
static const GPt END = {-99, -99};

static const std::vector<GPt>& glyph(char32_t ch) {
    static const std::vector<GPt> empty;
    static const std::vector<GPt> A = {{0, 6}, {0, 2}, {2, 0}, {4, 2}, {4, 6}, END, {0, 3.5f}, {4, 3.5f}, END};
    static const std::vector<GPt> C = {{4, 1}, {3, 0}, {1, 0}, {0, 1}, {0, 5}, {1, 6}, {3, 6}, {4, 5}, END};
    static const std::vector<GPt> D = {{0, 0}, {0, 6}, {2.5f, 6}, {4, 4.5f}, {4, 1.5f}, {2.5f, 0}, {0, 0}, END};
    static const std::vector<GPt> E = {{4, 0}, {0, 0}, {0, 6}, {4, 6}, END, {0, 3}, {3, 3}, END};
    static const std::vector<GPt> F = {{4, 0}, {0, 0}, {0, 6}, END, {0, 3}, {3, 3}, END};
    static const std::vector<GPt> G = {{4, 1}, {3, 0}, {1, 0}, {0, 1}, {0, 5}, {1, 6}, {3, 6}, {4, 5}, {4, 3}, {2, 3}, END};
    static const std::vector<GPt> I = {{1, 0}, {3, 0}, END, {2, 0}, {2, 6}, END, {1, 6}, {3, 6}, END};
    static const std::vector<GPt> J = {{4, 0}, {4, 5}, {3, 6}, {1, 6}, {0, 5}, END};
    static const std::vector<GPt> L = {{0, 0}, {0, 6}, {4, 6}, END};
    static const std::vector<GPt> N = {{0, 6}, {0, 0}, {4, 6}, {4, 0}, END};
    static const std::vector<GPt> O = {{1, 0}, {3, 0}, {4, 1}, {4, 5}, {3, 6}, {1, 6}, {0, 5}, {0, 1}, {1, 0}, END};
    static const std::vector<GPt> P = {{0, 6}, {0, 0}, {3, 0}, {4, 1}, {4, 2}, {3, 3}, {0, 3}, END};
    static const std::vector<GPt> Rr = {{0, 6}, {0, 0}, {3, 0}, {4, 1}, {4, 2}, {3, 3}, {0, 3}, END, {2, 3}, {4, 6}, END};
    static const std::vector<GPt> S = {{4, 1}, {3, 0}, {1, 0}, {0, 1}, {0, 2}, {1, 3}, {3, 3}, {4, 4}, {4, 5}, {3, 6}, {1, 6}, {0, 5}, END};
    static const std::vector<GPt> T = {{0, 0}, {4, 0}, END, {2, 0}, {2, 6}, END};
    static const std::vector<GPt> U = {{0, 0}, {0, 5}, {1, 6}, {3, 6}, {4, 5}, {4, 0}, END};
    static const std::vector<GPt> comma = {{2, 5}, {2, 6}, {1, 7.5f}, END};
    // acentos / cedilha (somados ao glifo base)
    static const std::vector<GPt> acute = {{1.5f, -1}, {3, -2.5f}, END};
    static const std::vector<GPt> tilde = {{0.5f, -1.5f}, {1.5f, -2.3f}, {2.5f, -1.5f}, {3.5f, -2.3f}, END};
    static const std::vector<GPt> circ = {{1, -1}, {2, -2.2f}, {3, -1}, END};
    static const std::vector<GPt> cedil = {{2, 6}, {2, 7}, {1, 7.8f}, END};
    auto join = [](const std::vector<GPt>& a, const std::vector<GPt>& b) {
        std::vector<GPt> r = a;
        r.insert(r.end(), b.begin(), b.end());
        return r;
    };
    static const std::vector<GPt> Aacute = join(A, acute), Acirc = join(A, circ),
                                   Atilde = join(A, tilde), Ccedil = join(C, cedil);
    switch (ch) {
        case 'A': return A;
        case 'C': return C;
        case 'D': return D;
        case 'E': return E;
        case 'F': return F;
        case 'G': return G;
        case 'I': return I;
        case 'J': return J;
        case 'L': return L;
        case 'N': return N;
        case 'O': return O;
        case 'P': return P;
        case 'R': return Rr;
        case 'S': return S;
        case 'T': return T;
        case 'U': return U;
        case ',': return comma;
        case U'\u00C1': return Aacute;  // Á
        case U'\u00C2': return Acirc;   // Â
        case U'\u00C3': return Atilde;  // Ã
        case U'\u00C7': return Ccedil;  // Ç
        default: return empty;          // espaço (e qualquer outro caractere)
    }
}

// Decodifica UTF-8 (1 e 2 bytes bastam para as mensagens).
static std::u32string decodeUtf8(const char* s) {
    std::u32string out;
    for (const unsigned char* p = (const unsigned char*)s; *p;) {
        if (*p < 0x80) {
            out.push_back(*p++);
        } else if ((*p & 0xE0) == 0xC0 && p[1]) {
            out.push_back(((p[0] & 0x1F) << 6) | (p[1] & 0x3F));
            p += 2;
        } else {
            ++p;
        }
    }
    return out;
}

static const float kGlyphAdvance = 6.0f;  // largura da célula (4 do glifo + 2 de espaço)

// Gera os segmentos (pares de pontos, LINE_LIST) do texto em pixels.
static void layoutText(const std::u32string& txt, float x0, float y0, float unit,
                       std::vector<Vec2>& segs) {
    float x = x0;
    for (char32_t ch : txt) {
        const std::vector<GPt>& g = glyph(ch);
        for (size_t i = 0; i + 1 < g.size(); ++i) {
            if (g[i].x == END.x || g[i + 1].x == END.x) continue;
            segs.push_back({x + unit * g[i].x, y0 + unit * g[i].y});
            segs.push_back({x + unit * g[i + 1].x, y0 + unit * g[i + 1].y});
        }
        x += unit * kGlyphAdvance;
    }
}

static const char* screenMessage(int s) {
    switch (s) {
        case kInsideFront: return "A ESTÁ DENTRO DA PROJEÇÃO DO TRIÂNGULO, NA FRENTE";
        case kInsideBehind: return "A ESTÁ DENTRO DA PROJEÇÃO DO TRIÂNGULO, ATRÁS";
        default: return "A ESTÁ FORA DA PROJEÇÃO DO TRIÂNGULO";
    }
}

// Refaz toda a geometria do quadro (tesselação adaptativa das letras).
static void buildFrameGeometry(App& a, int frame, const Mat4& mvp) {
    Screen S{mvp, (float)a.extent.width, (float)a.extent.height};
    std::vector<Vertex> v;
    a.lines.clear();
    a.segments = 0;

    auto pushStrip = [&](const std::vector<Vec2>& pts, float z, const float col[4], float width) {
        Range r{(uint32_t)v.size(), (uint32_t)pts.size(), width};
        for (const Vec2& p : pts) v.push_back({{p.x, p.y, z}, {col[0], col[1], col[2], col[3]}});
        a.lines.push_back(r);
    };

    const float white[4] = {1.0f, 1.0f, 1.0f, 1.0f};      // letras opacas
    const float ctrlCol[4] = {1.0f, 0.75f, 0.1f, 0.6f};   // polígono de controle
    std::vector<Vec2> pts;
    for (const Nurbs& c : a.letters) {
        pts.clear();
        S.z = c.z;
        tessellate(c, S, a.tol, pts);
        a.segments += (uint32_t)pts.size() - 1;
        pushStrip(pts, c.z, white, a.wideLines ? 3.0f : 1.0f);

        if (a.showCtrl) {
            pts.clear();
            for (const CtrlPt& q : c.cps) pts.push_back({q.x / q.w, q.y / q.w});
            pushStrip(pts, c.z, ctrlCol, 1.0f);
        }
    }

    // Marcador em cruz no vértice A, colorido conforme o estado de oclusão.
    {
        static const float colors[3][4] = {{1.0f, 0.9f, 0.1f, 1.0f},    // na frente
                                           {1.0f, 0.2f, 0.9f, 1.0f},    // atrás
                                           {0.5f, 0.5f, 0.5f, 1.0f}};   // fora
        const float* col = colors[a.stateA < 0 ? 2 : a.stateA];
        const float m = 0.03f;
        pushStrip({{a.A[0] - m, a.A[1] - m}, {a.A[0] + m, a.A[1] + m}}, a.A[2], col, 2.0f);
        pushStrip({{a.A[0] - m, a.A[1] + m}, {a.A[0] + m, a.A[1] - m}}, a.A[2], col, 2.0f);
    }

    // Triângulo 70% opaco (alpha = 0.7), no plano z = 0 (na frente das letras).
    a.tri = {(uint32_t)v.size(), 3, 1.0f};
    const float triCol[3][4] = {{1.0f, 0.0f, 0.0f, 0.7f},   // topo (vermelho)
                                {0.0f, 1.0f, 0.0f, 0.7f},   // dir. (verde)
                                {0.0f, 0.0f, 1.0f, 0.7f}};  // esq. (azul)
    for (int i = 0; i < 3; ++i)
        v.push_back({{kTriPos[i][0], kTriPos[i][1], kTriPos[i][2]},
                     {triCol[i][0], triCol[i][1], triCol[i][2], triCol[i][3]}});

    // Texto na tela (em pixels): mensagem do estado de A, no canto superior
    // esquerdo, na mesma cor do marcador, sobre um painel escuro.
    {
        static const float colors[3][4] = {{1.0f, 0.9f, 0.1f, 1.0f},    // na frente
                                           {1.0f, 0.4f, 0.95f, 1.0f},   // atrás
                                           {0.8f, 0.8f, 0.8f, 1.0f}};   // fora
        const float* col = colors[a.stateA < 0 ? 2 : a.stateA];
        std::u32string msg = decodeUtf8(screenMessage(a.stateA));
        const float margin = 16.0f, pad = 10.0f;
        float W = (float)a.extent.width;
        // tamanho da letra: até 3 px por unidade da grade, encolhendo se não couber
        float unit = std::min(3.0f, (W - 2 * margin - 2 * pad) / (msg.size() * kGlyphAdvance));
        unit = std::max(unit, 0.5f);
        float x0 = margin + pad, y0 = margin + pad + 2.5f * unit;  // espaço p/ acentos

        float px0 = margin, py0 = margin;
        float px1 = x0 + unit * (kGlyphAdvance * msg.size() - 2) + pad;
        float py1 = y0 + 8.0f * unit + pad;  // inclui cedilha / vírgula
        const float bg[4] = {0.0f, 0.0f, 0.0f, 0.6f};
        Vec2 quad[6] = {{px0, py0}, {px1, py0}, {px1, py1}, {px0, py0}, {px1, py1}, {px0, py1}};
        a.panel = {(uint32_t)v.size(), 6, 1.0f};
        for (const Vec2& q : quad) v.push_back({{q.x, q.y, 0.0f}, {bg[0], bg[1], bg[2], bg[3]}});

        std::vector<Vec2> segs;
        layoutText(msg, x0, y0, unit, segs);
        a.text = {(uint32_t)v.size(), (uint32_t)segs.size(), a.wideLines ? 2.0f : 1.0f};
        for (const Vec2& q : segs) v.push_back({{q.x, q.y, 0.0f}, {col[0], col[1], col[2], col[3]}});
    }

    if (v.size() > kMaxVerts) {  // não deve acontecer (profundidade limitada)
        std::fprintf(stderr, "Geometria excede o vertex buffer\n");
        std::exit(1);
    }
    std::memcpy(a.vmapped[frame], v.data(), v.size() * sizeof(Vertex));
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

static void depthBarrier(VkCommandBuffer cb, VkImage img, VkImageLayout from, VkImageLayout to,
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
    b.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.imageMemoryBarrierCount = 1;
    di.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cb, &di);
}

static void record(App& a, VkCommandBuffer cb, uint32_t imageIndex, int frame, const Mat4& mvp) {
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cb, &bi));

    const VkPipelineStageFlags2 FRAG_TESTS = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                                             VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
    const VkAccessFlags2 DEPTH_RW = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

    imageBarrier(cb, a.images[imageIndex], VK_IMAGE_LAYOUT_UNDEFINED,
                 VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                 VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
                 VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                 VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
    // O Z-buffer é compartilhado entre quadros: espera o uso anterior (testes
    // de profundidade e a cópia do pixel) antes de reutilizá-lo.
    depthBarrier(cb, a.depthImage, VK_IMAGE_LAYOUT_UNDEFINED,
                 VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                 FRAG_TESTS | VK_PIPELINE_STAGE_2_COPY_BIT,
                 VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT,
                 FRAG_TESTS, DEPTH_RW);

    VkViewport vp{0.0f, 0.0f, (float)a.extent.width, (float)a.extent.height, 0.0f, 1.0f};
    VkRect2D sc{{0, 0}, a.extent};
    VkDeviceSize off = 0;

    // ---------------- Passada 1: cena com Z-buffer ----------------
    VkRenderingAttachmentInfo color{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    color.imageView = a.views[imageIndex];
    color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    color.clearValue.color = {{0.02f, 0.02f, 0.05f, 1.0f}};

    VkRenderingAttachmentInfo depth{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    depth.imageView = a.depthView;
    depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
    depth.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    depth.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;  // a passada 2 limpa de novo
    depth.clearValue.depthStencil = {1.0f, 0};

    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, a.extent};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &color;
    ri.pDepthAttachment = &depth;
    vkCmdBeginRendering(cb, &ri);

    vkCmdSetViewport(cb, 0, 1, &vp);
    vkCmdSetScissor(cb, 0, 1, &sc);
    vkCmdPushConstants(cb, a.layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(Mat4), mvp.m);
    vkCmdBindVertexBuffers(cb, 0, 1, &a.vbuf[frame], &off);

    // Opacos primeiro (letras + marcador), escrevendo no Z-buffer...
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, a.pipeG);
    for (const Range& r : a.lines) {
        vkCmdSetLineWidth(cb, r.lineWidth);
        vkCmdDraw(cb, r.count, 1, r.first, 0);
    }
    // ...depois o triângulo transparente, testado contra o Z-buffer. Não
    // importa de que lado está a câmera: quem decide é a profundidade.
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, a.pipeTri);
    vkCmdDraw(cb, a.tri.count, 1, a.tri.first, 0);

    // Sobreposição 2D (texto), sem profundidade, em coordenadas de pixel:
    // x_ndc = 2x/W - 1, y_ndc = 2y/H - 1 (o y do Vulkan já aponta para baixo).
    Mat4 ortho{};
    ortho.m[0] = 2.0f / a.extent.width;
    ortho.m[5] = 2.0f / a.extent.height;
    ortho.m[12] = -1.0f;
    ortho.m[13] = -1.0f;
    ortho.m[15] = 1.0f;
    vkCmdPushConstants(cb, a.layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(Mat4), ortho.m);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, a.pipePanel);
    vkCmdDraw(cb, a.panel.count, 1, a.panel.first, 0);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, a.pipeText);
    vkCmdSetLineWidth(cb, a.text.lineWidth);
    vkCmdDraw(cb, a.text.count, 1, a.text.first, 0);

    vkCmdEndRendering(cb);

    // ---------------- Passada 2: consulta de oclusão de A ----------------
    const App::Query& q = a.query[frame];
    if (q.pending) {
        // A passada 1 precisa terminar de usar cor e profundidade antes.
        imageBarrier(cb, a.images[imageIndex], VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        depthBarrier(cb, a.depthImage, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                     VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, FRAG_TESTS,
                     VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, FRAG_TESTS, DEPTH_RW);

        // Z-buffer limpo (1.0) + só o triângulo, só profundidade (cor intacta).
        color.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        vkCmdBeginRendering(cb, &ri);
        vkCmdSetViewport(cb, 0, 1, &vp);
        vkCmdSetScissor(cb, 0, 1, &sc);
        vkCmdPushConstants(cb, a.layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(Mat4), mvp.m);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, a.pipeTriDepth);
        vkCmdDraw(cb, a.tri.count, 1, a.tri.first, 0);
        vkCmdEndRendering(cb);

        // Copia o pixel de A do Z-buffer para o buffer da CPU.
        depthBarrier(cb, a.depthImage, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                     VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, FRAG_TESTS,
                     VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT,
                     VK_ACCESS_2_TRANSFER_READ_BIT);
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
        region.imageOffset = {q.px, q.py, 0};
        region.imageExtent = {1, 1, 1};
        vkCmdCopyImageToBuffer(cb, a.depthImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               a.readBuf[frame], 1, &region);

        // Torna a escrita visível para a CPU (lida após o fence).
        VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        mb.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
        mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.memoryBarrierCount = 1;
        di.pMemoryBarriers = &mb;
        vkCmdPipelineBarrier2(cb, &di);
    }

    imageBarrier(cb, a.images[imageIndex], VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                 VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                 VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                 VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                 VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 0);

    VK_CHECK(vkEndCommandBuffer(cb));
}

static void drawFrame(App& a, int frame) {
    vkWaitForFences(a.device, 1, &a.inFlight[frame], VK_TRUE, UINT64_MAX);

    // A GPU terminou o quadro que usou este slot: lê o pixel do Z-buffer que
    // ele copiou e classifica A (resultado de kFramesInFlight quadros atrás).
    App::Query& q = a.query[frame];
    if (q.pending) {
        a.stateA = classifyFromDepth(*a.readMapped[frame], q.depthA);
        q.pending = false;
    }

    uint32_t idx;
    VkResult r = vkAcquireNextImageKHR(a.device, a.swapchain, UINT64_MAX,
                                       a.imageReady[frame], VK_NULL_HANDLE, &idx);
    if (r == VK_ERROR_OUT_OF_DATE_KHR) {
        recreateSwapchain(a);
        return;
    }
    if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) VK_CHECK(r);

    // O fence garante que a GPU já não lê o vertex buffer deste quadro.
    Mat4 mvp = computeMVP(a);

    // Agenda a consulta deste quadro: pixel de A e profundidade de A.
    // Se A estiver fora da janela, não há pixel a consultar -> FORA.
    if (projectA(a, mvp, q.px, q.py, q.depthA))
        q.pending = true;
    else
        a.stateA = kOutside;

    buildFrameGeometry(a, frame, mvp);

    vkResetFences(a.device, 1, &a.inFlight[frame]);
    vkResetCommandBuffer(a.cmd[frame], 0);
    record(a, a.cmd[frame], idx, frame, mvp);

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

    static const char* shortName[3] = {"dentro, na frente", "dentro, atrás", "fora"};
    char buf[200];
    std::snprintf(buf, sizeof(buf),
                  "hello-occlusion2 (Z-buffer) | A: %s | segmentos: %u | zoom: %.2fx%s",
                  shortName[a.stateA], a.segments, a.zoom, a.showCtrl ? " | controle" : "");
    if (a.title != buf) {
        a.title = buf;
        glfwSetWindowTitle(a.window, buf);
    }
}

// ---------------------------------------------------------------------------
// Entrada (mouse e teclado)
// ---------------------------------------------------------------------------
static App* appOf(GLFWwindow* w) { return static_cast<App*>(glfwGetWindowUserPointer(w)); }

static void onMouseButton(GLFWwindow* w, int button, int action, int) {
    App& a = *appOf(w);
    bool down = action == GLFW_PRESS;
    if (button == GLFW_MOUSE_BUTTON_LEFT) a.rotating = down;
    if (button == GLFW_MOUSE_BUTTON_RIGHT || button == GLFW_MOUSE_BUTTON_MIDDLE) a.panning = down;
    glfwGetCursorPos(w, &a.lastX, &a.lastY);
}

static void onCursor(GLFWwindow* w, double x, double y) {
    App& a = *appOf(w);
    float dx = (float)(x - a.lastX), dy = (float)(y - a.lastY);
    a.lastX = x;
    a.lastY = y;
    if (a.rotating) {
        a.yaw -= dx * 0.008f;
        a.pitch += dy * 0.008f;
    }
    if (a.panning && a.extent.width && a.extent.height) {
        a.panX += 2.0f * dx / a.extent.width;
        a.panY += 2.0f * dy / a.extent.height;
    }
}

// Zoom centrado no cursor: o ponto sob o mouse continua sob o mouse.
// Em NDC: x = zoom * base + pan  =>  pan' = c - (zoom'/zoom) * (c - pan).
static void onScroll(GLFWwindow* w, double, double yoff) {
    App& a = *appOf(w);
    float z1 = std::clamp(a.zoom * std::pow(1.15f, (float)yoff), 0.2f, 2000.0f);
    double x, y;
    glfwGetCursorPos(w, &x, &y);
    int ww, wh;
    glfwGetWindowSize(w, &ww, &wh);
    if (ww > 0 && wh > 0) {
        float cx = 2.0f * (float)x / ww - 1.0f, cy = 2.0f * (float)y / wh - 1.0f;
        float k = z1 / a.zoom;
        a.panX = cx - k * (cx - a.panX);
        a.panY = cy - k * (cy - a.panY);
    }
    a.zoom = z1;
}

static void onKey(GLFWwindow* w, int key, int, int action, int) {
    if (action != GLFW_PRESS && action != GLFW_REPEAT) return;
    App& a = *appOf(w);
    switch (key) {
        case GLFW_KEY_ESCAPE:
        case GLFW_KEY_Q: glfwSetWindowShouldClose(w, GLFW_TRUE); break;
        case GLFW_KEY_C: a.showCtrl = !a.showCtrl; break;
        case GLFW_KEY_R: a.yaw = a.pitch = a.panX = a.panY = 0; a.zoom = 1; break;
        case GLFW_KEY_LEFT_BRACKET: a.tol = std::max(a.tol * 0.5f, 0.05f); break;
        case GLFW_KEY_RIGHT_BRACKET: a.tol = std::min(a.tol * 2.0f, 64.0f); break;
        default: break;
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
    a.window = glfwCreateWindow(800, 600, "hello-occlusion2 (Vulkan, Z-buffer)", nullptr, nullptr);
    glfwSetWindowUserPointer(a.window, &a);
    glfwSetFramebufferSizeCallback(a.window, [](GLFWwindow* w, int, int) {
        appOf(w)->resized = true;
    });
    glfwSetMouseButtonCallback(a.window, onMouseButton);
    glfwSetCursorPosCallback(a.window, onCursor);
    glfwSetScrollCallback(a.window, onScroll);
    glfwSetKeyCallback(a.window, onKey);

    // G e V lado a lado, deslocados para a direita (fora do centro da cena).
    // kLetterDx é o deslocamento horizontal aplicado às duas letras.
    const float kLetterDx = 0.35f;
    a.letters.push_back(buildG(0.2f, -0.19f + kLetterDx, 0.30f));
    a.letters.push_back(buildV(0.2f, 0.19f + kLetterDx, 0.30f));

    // Vértice "A" = a ponta de baixo do V (ponto de controle kVIndexA, por
    // onde a curva passa por causa do nó duplo).
    {
        const CtrlPt& q = a.letters[1].cps[kVIndexA];
        a.A[0] = q.x / q.w;
        a.A[1] = q.y / q.w;
        a.A[2] = a.letters[1].z;
    }

    createInstance(a);
    pickDevice(a);
    createDevice(a);
    createSwapchain(a);
    createPipelines(a);
    createVertexBuffers(a);
    createReadbackBuffers(a);
    createCommandsAndSync(a);

    std::printf("Controles: arrastar (esq.) = girar | arrastar (dir.) = mover | roda = zoom\n"
                "           [ ] = tolerância | C = polígono de controle | R = resetar | Esc = sair\n");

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
        vkDestroyBuffer(a.device, a.vbuf[i], nullptr);
        vkFreeMemory(a.device, a.vmem[i], nullptr);  // libera também o mapeamento
        vkDestroyBuffer(a.device, a.readBuf[i], nullptr);
        vkFreeMemory(a.device, a.readMem[i], nullptr);
    }
    vkDestroyCommandPool(a.device, a.pool, nullptr);
    vkDestroyPipeline(a.device, a.pipeTri, nullptr);
    vkDestroyPipeline(a.device, a.pipeG, nullptr);
    vkDestroyPipeline(a.device, a.pipeText, nullptr);
    vkDestroyPipeline(a.device, a.pipePanel, nullptr);
    vkDestroyPipeline(a.device, a.pipeTriDepth, nullptr);
    vkDestroyPipelineLayout(a.device, a.layout, nullptr);
    destroySwapchain(a);
    vkDestroyDevice(a.device, nullptr);
    vkDestroySurfaceKHR(a.instance, a.surface, nullptr);
    vkDestroyInstance(a.instance, nullptr);
    glfwDestroyWindow(a.window);
    glfwTerminate();
    return 0;
}
