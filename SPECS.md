# Especificações de Hardware

**Máquina:** Alienware m16 R2 — Fedora 43 (Linux 7.3.6)

Os valores foram coletados com `lscpu`, `nvidia-smi`, `udevadm` (dados SMBIOS da RAM) e sysfs. A microarquitetura (largura SIMD, número de FMAs por núcleo, SMs) vem das especificações públicas da Intel e da NVIDIA.

---

## 1. CPU — Intel Core Ultra 9 185H (Meteor Lake)

| Item | Valor |
|---|---|
| Modelo | Intel Core Ultra 9 185H |
| Núcleos / Threads | **16 núcleos / 22 threads** |
| Tipos de núcleo | 6 P-cores (Redwood Cove, com HT) + 8 E-cores (Crestmont) + 2 LP E-cores (Crestmont, no SoC) |
| Clock máximo (turbo) | P-core: **5,1 GHz** (2 núcleos) / 4,8 GHz (os outros 4) · E-core: 3,8 GHz · LP E-core: 2,5 GHz |
| Clock base | P-core 2,3 GHz · E-core 1,8 GHz · LP E-core 1,0 GHz |
| Clock mínimo | 0,4 GHz |
| Cache | L1d 544 KiB · L1i 896 KiB · L2 18 MiB · L3 24 MiB |
| Extensões SIMD | SSE4.2, AVX, **AVX2 (256 bits)**, FMA3, AVX-VNNI (**sem AVX-512**) |
| Potência | Base 45 W · Turbo máximo (Intel) **115 W** · limites RAPL configurados pela Alienware: PL1 115 W / PL2 125 W / PL4 217 W (pico) |

### Unidades SIMD de ponto flutuante (FP32)

| Tipo de núcleo | Qtd | Unidades FMA por núcleo | Largura da unidade | Lanes FP32 por núcleo | Total de lanes FP32 |
|---|---|---|---|---|---|
| P-core (Redwood Cove) | 6 | 2 | 256 bits (8 × FP32) | 16 | 96 |
| E-core (Crestmont) | 8 | 2 | 128 bits (4 × FP32) | 8 | 64 |
| LP E-core (Crestmont) | 2 | 2 | 128 bits (4 × FP32) | 8 | 16 |
| **Total** | **16** | **32 unidades SIMD** (12 de 256 bits + 20 de 128 bits) | | | **176 ALUs FP32** |

> Nos E-cores, uma instrução AVX2 de 256 bits é executada em duas metades de 128 bits.

**Pico teórico FP32** (FMA = 2 FLOPs, cada núcleo no seu turbo máximo):
- P-cores: 2×32×5,1 + 4×32×4,8 ≈ 941 GFLOPS
- E-cores: 8×16×3,8 ≈ 486 GFLOPS
- LP E-cores: 2×16×2,5 = 80 GFLOPS
- **Total ≈ 1,5 TFLOPS** (é teórico: com todos os núcleos ativos o clock real fica bem abaixo do turbo máximo)

---

## 2. Memória (RAM)

| Item | Valor |
|---|---|
| Capacidade | **32 GB** (2 × 16 GB) — ~30 GiB visíveis ao sistema |
| Tipo | **DDR5** SO-DIMM (part number AI1V56WCSV1-B1CS) |
| Velocidade | **5600 MT/s** (configurada a 5600 MT/s) |
| Canais | Dual-channel (2 × 64 bits) |
| Largura de banda teórica | 5600 MT/s × 16 bytes = **89,6 GB/s** |
| Swap | 8 GB (zram) |

---

## 3. GPU dedicada — NVIDIA GeForce RTX 4070 Laptop GPU

| Item | Valor |
|---|---|
| Modelo | GeForce RTX 4070 Laptop GPU (chip AD106, arquitetura Ada Lovelace) |
| VRAM | **8 GB GDDR6** (8188 MiB) |
| Velocidade da VRAM | 8001 MHz → **16 Gbps** efetivos por pino |
| Barramento | 128 bits |
| Largura de banda da VRAM | 16 Gbps × 128 / 8 = **256 GB/s** |
| Clock da GPU | Boost oficial até ~2175 MHz (depende do TGP) · máximo informado pelo driver: 3105 MHz |
| Streaming Multiprocessors (SMs) | **36** |
| Unidades SIMD (partições de SM, 32 lanes cada = 1 warp) | 36 × 4 = **144** |
| **ALUs FP32 (CUDA cores)** | 36 × 128 = **4608** |
| ALUs FP64 | 36 × 2 = 72 (taxa 1/64 da FP32) |
| Tensor Cores / RT Cores | 144 (4ª geração) / 36 (3ª geração) |
| Potência | Padrão **80 W** · máximo **140 W** (TGP de 115 W + 25 W de Dynamic Boost) |

**Pico teórico FP32:** 4608 × 2 × 2,175 GHz ≈ **20 TFLOPS**

---

## 4. GPU integrada — Intel Arc Graphics (Meteor Lake)

| Item | Valor |
|---|---|
| Modelo | Intel Arc Graphics (Xe-LPG, 8 Xe-cores) |
| Memória | **Compartilhada** com a RAM (DDR5-5600, até ~31 GB endereçáveis, 89,6 GB/s) |
| Clock máximo | **2,35 GHz** |
| Unidades SIMD (Vector Engines) | 8 Xe-cores × 16 = **128 XVEs** de 256 bits (8 × FP32) |
| **ALUs FP32** | 128 × 8 = **1024** |
| Potência | Dentro do pacote da CPU (não tem limite próprio) |

**Pico teórico FP32:** 1024 × 2 × 2,35 GHz ≈ **4,8 TFLOPS**

---

## Resumo comparativo

| | CPU (Core Ultra 9 185H) | iGPU (Intel Arc) | dGPU (RTX 4070 Laptop) |
|---|---|---|---|
| Núcleos | 16 (22 threads) | 8 Xe-cores | 36 SMs |
| Unidades SIMD | 32 (12 × 256 bits + 20 × 128 bits) | 128 (256 bits) | 144 (32 lanes) |
| ALUs FP32 | 176 | 1024 | 4608 |
| Clock máximo | 5,1 GHz | 2,35 GHz | ~2,2 GHz (boost) |
| Memória | 32 GB DDR5-5600 | compartilhada | 8 GB GDDR6 16 Gbps |
| Largura de banda | 89,6 GB/s | 89,6 GB/s | 256 GB/s |
| Potência máxima | 115 W (PL2 125 W) | (dentro da CPU) | 140 W |
| Pico FP32 teórico | ~1,5 TFLOPS | ~4,8 TFLOPS | ~20 TFLOPS |
