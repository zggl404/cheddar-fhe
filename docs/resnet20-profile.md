# Cheddar ResNet20 Performance Report

Main Graph latency uses a separate unprofiled run from stem to FC, with all streams synchronized at the boundaries. Each group excludes one warmup image. Kernel Sum counts every kernel duration in full, including concurrent kernels. Category % uses the category subtotal. Total % uses Kernel Sum.

## Config 1 · 38 Boot

### 1. Performance Overview

| Metric | Value |
|---|---:|
| **Main Graph Latency (ms/image)** | **1068.836** |
| Main Graph Median (ms/image) | 1068.198 |
| GPU | NVIDIA GeForce RTX 4080 SUPER |
| Kernel Sum (ms/image) | 1110.568 |
| Kernel Calls/image | 79,339 |
| Model | ResNet20 |
| Configuration | Config 1 |
| Ring Dimension | 65536 |
| Scale (bits) | 40 |
| Q / P (limbs) | 41 / 11 |
| CtS / EvalMod / StC | 4 / 8 / 3 |
| Boot Output Level | 8 |
| Boot Count/image | 38 |
| Encoding Mode | Pre-encoded |
| Measured Images | 5 |

### 2. Kernel Category Breakdown

| Category | Time (ms/image) | Percentage | Calls/image |
|---|---:|---:|---:|
| NTT | 345.700 | 31.13% | 53,084 |
| BConv | 106.469 | 9.59% | 13,195 |
| IP | 188.315 | 16.96% | 3,025 |
| Elem-Op | 134.416 | 12.10% | 7,562 |
| Fused | 306.518 | 27.60% | 268 |
| Other | 29.149 | 2.62% | 2,205 |
| **Kernel Sum** | **1110.568** | **100%** | **79,339** |

### 3. Operation Classification

| Category | Kernel | Description |
|---|---|---|
| NTT | INTTPhase1 | Inverse NTT, stage 1 |
| NTT | INTTPhase2 | Inverse NTT, stage 2 including fused scaling |
| NTT | NTTPhase1 | Forward NTT, stage 1 |
| NTT | NTTPhase2 | Forward NTT, stage 2 |
| NTT | NTTPhase2ForModDown | Forward NTT with ModDown correction |
| BConv | ModSwitchMatrixMult | Basis conversion and modular reduction |
| IP | BSFusedKernel | Baby-step key inner product |
| IP | CPAccum | Evaluation key multiply-accumulate |
| Elem-Op | AddConst | Add a constant |
| Elem-Op | CPAccum | Plaintext or constant multiply-accumulate |
| Elem-Op | CPAccumAdd | Multiply-accumulate with addition |
| Elem-Op | GSFusedKernel | Giant-step multiply-accumulate |
| Elem-Op | Sum | Element-wise addition |
| Elem-Op | Tensor | Ciphertext tensor product |
| Fused | BSGSFusedKernel | Key inner product and plaintext multiply-accumulate |
| Other | ModUpToMax2 | Modulus extension from two limbs |
| Other | Permute | Automorphism |
| Other | PermuteAccumAdd | Permute, accumulate and add |

### 4. Detailed Operation Breakdown

#### 4.1 NTT

| Kernel | Time (ms/image) | Category % | Total % |
|---|---:|---:|---:|
| NTTPhase1 | 89.880 | 26.00% | 8.09% |
| INTTPhase1 | 67.607 | 19.56% | 6.09% |
| INTTPhase2 | 67.397 | 19.50% | 6.07% |
| NTTPhase2 | 65.365 | 18.91% | 5.89% |
| NTTPhase2ForModDown | 55.450 | 16.04% | 4.99% |
| **Total** | **345.700** | **100%** | **31.13%** |

#### 4.2 BConv

| Kernel | Operation | Time (ms/image) | Category % | Total % |
|---|---|---:|---:|---:|
| ModSwitchMatrixMult | modup | 61.571 | 57.83% | 5.54% |
| ModSwitchMatrixMult | moddown_rescale | 25.309 | 23.77% | 2.28% |
| ModSwitchMatrixMult | moddown | 16.892 | 15.87% | 1.52% |
| ModSwitchMatrixMult | other | 2.697 | 2.53% | 0.24% |
| **Total** | | **106.469** | **100%** | **9.59%** |

#### 4.3 IP

| Kernel | Operation | Time (ms/image) | Category % | Total % |
|---|---|---:|---:|---:|
| CPAccum | key_mult | 165.416 | 87.84% | 14.89% |
| BSFusedKernel | fused_baby | 20.506 | 10.89% | 1.85% |
| CPAccum | sparse_to_dense | 2.393 | 1.27% | 0.22% |
| **Total** | | **188.315** | **100%** | **16.96%** |

#### 4.4 Elem-Op

| Kernel | Time (ms/image) | Category % | Total % |
|---|---:|---:|---:|
| GSFusedKernel | 42.288 | 31.46% | 3.81% |
| Sum | 27.751 | 20.65% | 2.50% |
| CPAccum | 23.596 | 17.55% | 2.12% |
| CPAccumAdd | 21.428 | 15.94% | 1.93% |
| Tensor | 14.884 | 11.07% | 1.34% |
| AddConst | 4.470 | 3.33% | 0.40% |
| **Total** | **134.416** | **100%** | **12.10%** |

#### 4.5 Fused

| Kernel | Time (ms/image) | Category % | Total % |
|---|---:|---:|---:|
| BSGSFusedKernel | 306.518 | 100.00% | 27.60% |
| **Total** | **306.518** | **100%** | **27.60%** |

#### 4.6 Other

| Kernel | Time (ms/image) | Category % | Total % |
|---|---:|---:|---:|
| PermuteAccumAdd | 18.831 | 64.60% | 1.70% |
| Permute | 8.500 | 29.16% | 0.77% |
| ModUpToMax2 | 1.819 | 6.24% | 0.16% |
| **Total** | **29.149** | **100%** | **2.62%** |

## Config 2 · 19 Boot

### 1. Performance Overview

| Metric | Value |
|---|---:|
| **Main Graph Latency (ms/image)** | **1083.190** |
| Main Graph Median (ms/image) | 1083.948 |
| GPU | NVIDIA GeForce RTX 4080 SUPER |
| Kernel Sum (ms/image) | 1161.177 |
| Kernel Calls/image | 74,209 |
| Model | ResNet20 |
| Configuration | Config 2 |
| Ring Dimension | 65536 |
| Scale (bits) | 40 |
| Q / P (limbs) | 51 / 8 |
| CtS / EvalMod / StC | 4 / 8 / 3 |
| Boot Output Level | 16 |
| Boot Count/image | 19 |
| Encoding Mode | Pre-encoded |
| Measured Images | 5 |

### 2. Kernel Category Breakdown

| Category | Time (ms/image) | Percentage | Calls/image |
|---|---:|---:|---:|
| NTT | 376.564 | 32.43% | 51,184 |
| BConv | 105.217 | 9.06% | 12,758 |
| IP | 412.370 | 35.51% | 2,417 |
| Elem-Op | 176.260 | 15.18% | 6,194 |
| Fused | 71.823 | 6.19% | 59 |
| Other | 18.942 | 1.63% | 1,597 |
| **Kernel Sum** | **1161.177** | **100%** | **74,209** |

### 3. Operation Classification

| Category | Kernel | Description |
|---|---|---|
| NTT | INTTPhase1 | Inverse NTT, stage 1 |
| NTT | INTTPhase2 | Inverse NTT, stage 2 including fused scaling |
| NTT | NTTPhase1 | Forward NTT, stage 1 |
| NTT | NTTPhase2 | Forward NTT, stage 2 |
| NTT | NTTPhase2ForModDown | Forward NTT with ModDown correction |
| BConv | ModSwitchMatrixMult | Basis conversion and modular reduction |
| IP | BSFusedKernel | Baby-step key inner product |
| IP | CPAccum | Evaluation key multiply-accumulate |
| Elem-Op | AddConst | Add a constant |
| Elem-Op | CPAccum | Plaintext or constant multiply-accumulate |
| Elem-Op | CPAccumAdd | Multiply-accumulate with addition |
| Elem-Op | GSFusedKernel | Giant-step multiply-accumulate |
| Elem-Op | Sum | Element-wise addition |
| Elem-Op | Tensor | Ciphertext tensor product |
| Fused | BSGSFusedKernel | Key inner product and plaintext multiply-accumulate |
| Other | ModUpToMax2 | Modulus extension from two limbs |
| Other | Permute | Automorphism |
| Other | PermuteAccumAdd | Permute, accumulate and add |

### 4. Detailed Operation Breakdown

#### 4.1 NTT

| Kernel | Time (ms/image) | Category % | Total % |
|---|---:|---:|---:|
| NTTPhase1 | 110.317 | 29.30% | 9.50% |
| NTTPhase2 | 89.446 | 23.75% | 7.70% |
| INTTPhase1 | 64.364 | 17.09% | 5.54% |
| INTTPhase2 | 60.933 | 16.18% | 5.25% |
| NTTPhase2ForModDown | 51.505 | 13.68% | 4.44% |
| **Total** | **376.564** | **100%** | **32.43%** |

#### 4.2 BConv

| Kernel | Operation | Time (ms/image) | Category % | Total % |
|---|---|---:|---:|---:|
| ModSwitchMatrixMult | modup | 70.631 | 67.13% | 6.08% |
| ModSwitchMatrixMult | moddown_rescale | 17.933 | 17.04% | 1.54% |
| ModSwitchMatrixMult | moddown | 11.231 | 10.67% | 0.97% |
| ModSwitchMatrixMult | other | 5.423 | 5.15% | 0.47% |
| **Total** | | **105.217** | **100%** | **9.06%** |

#### 4.3 IP

| Kernel | Operation | Time (ms/image) | Category % | Total % |
|---|---|---:|---:|---:|
| BSFusedKernel | fused_baby | 214.559 | 52.03% | 18.48% |
| CPAccum | key_mult | 196.410 | 47.63% | 16.91% |
| CPAccum | sparse_to_dense | 1.401 | 0.34% | 0.12% |
| **Total** | | **412.370** | **100%** | **35.51%** |

#### 4.4 Elem-Op

| Kernel | Time (ms/image) | Category % | Total % |
|---|---:|---:|---:|
| GSFusedKernel | 87.981 | 49.92% | 7.58% |
| CPAccum | 24.568 | 13.94% | 2.12% |
| Sum | 24.298 | 13.79% | 2.09% |
| CPAccumAdd | 21.604 | 12.26% | 1.86% |
| Tensor | 14.301 | 8.11% | 1.23% |
| AddConst | 3.508 | 1.99% | 0.30% |
| **Total** | **176.260** | **100%** | **15.18%** |

#### 4.5 Fused

| Kernel | Time (ms/image) | Category % | Total % |
|---|---:|---:|---:|
| BSGSFusedKernel | 71.823 | 100.00% | 6.19% |
| **Total** | **71.823** | **100%** | **6.19%** |

#### 4.6 Other

| Kernel | Time (ms/image) | Category % | Total % |
|---|---:|---:|---:|
| PermuteAccumAdd | 12.633 | 66.69% | 1.09% |
| Permute | 5.204 | 27.47% | 0.45% |
| ModUpToMax2 | 1.105 | 5.83% | 0.10% |
| **Total** | **18.942** | **100%** | **1.63%** |

## Config 3 · 19 Boot

### 1. Performance Overview

| Metric | Value |
|---|---:|
| **Main Graph Latency (ms/image)** | **1122.994** |
| Main Graph Median (ms/image) | 1123.537 |
| GPU | NVIDIA GeForce RTX 4080 SUPER |
| Kernel Sum (ms/image) | 1214.314 |
| Kernel Calls/image | 76,793 |
| Model | ResNet20 |
| Configuration | Config 3 |
| Ring Dimension | 65536 |
| Scale (bits) | 40 |
| Q / P (limbs) | 51 / 7 |
| CtS / EvalMod / StC | 4 / 8 / 3 |
| Boot Output Level | 16 |
| Boot Count/image | 19 |
| Encoding Mode | Pre-encoded |
| Measured Images | 5 |

### 2. Kernel Category Breakdown

| Category | Time (ms/image) | Percentage | Calls/image |
|---|---:|---:|---:|
| NTT | 396.667 | 32.67% | 53,236 |
| BConv | 109.146 | 8.99% | 13,271 |
| IP | 460.147 | 37.89% | 2,436 |
| Elem-Op | 185.232 | 15.25% | 6,213 |
| Fused | 44.366 | 3.65% | 40 |
| Other | 18.757 | 1.54% | 1,597 |
| **Kernel Sum** | **1214.314** | **100%** | **76,793** |

### 3. Operation Classification

| Category | Kernel | Description |
|---|---|---|
| NTT | INTTPhase1 | Inverse NTT, stage 1 |
| NTT | INTTPhase2 | Inverse NTT, stage 2 including fused scaling |
| NTT | NTTPhase1 | Forward NTT, stage 1 |
| NTT | NTTPhase2 | Forward NTT, stage 2 |
| NTT | NTTPhase2ForModDown | Forward NTT with ModDown correction |
| BConv | ModSwitchMatrixMult | Basis conversion and modular reduction |
| IP | BSFusedKernel | Baby-step key inner product |
| IP | CPAccum | Evaluation key multiply-accumulate |
| Elem-Op | AddConst | Add a constant |
| Elem-Op | CPAccum | Plaintext or constant multiply-accumulate |
| Elem-Op | CPAccumAdd | Multiply-accumulate with addition |
| Elem-Op | GSFusedKernel | Giant-step multiply-accumulate |
| Elem-Op | Sum | Element-wise addition |
| Elem-Op | Tensor | Ciphertext tensor product |
| Fused | BSGSFusedKernel | Key inner product and plaintext multiply-accumulate |
| Other | ModUpToMax2 | Modulus extension from two limbs |
| Other | Permute | Automorphism |
| Other | PermuteAccumAdd | Permute, accumulate and add |

### 4. Detailed Operation Breakdown

#### 4.1 NTT

| Kernel | Time (ms/image) | Category % | Total % |
|---|---:|---:|---:|
| NTTPhase1 | 118.800 | 29.95% | 9.78% |
| NTTPhase2 | 99.295 | 25.03% | 8.18% |
| INTTPhase1 | 66.228 | 16.70% | 5.45% |
| INTTPhase2 | 60.775 | 15.32% | 5.00% |
| NTTPhase2ForModDown | 51.568 | 13.00% | 4.25% |
| **Total** | **396.667** | **100%** | **32.67%** |

#### 4.2 BConv

| Kernel | Operation | Time (ms/image) | Category % | Total % |
|---|---|---:|---:|---:|
| ModSwitchMatrixMult | modup | 76.321 | 69.93% | 6.29% |
| ModSwitchMatrixMult | moddown_rescale | 16.858 | 15.45% | 1.39% |
| ModSwitchMatrixMult | moddown | 10.563 | 9.68% | 0.87% |
| ModSwitchMatrixMult | other | 5.403 | 4.95% | 0.44% |
| **Total** | | **109.146** | **100%** | **8.99%** |

#### 4.3 IP

| Kernel | Operation | Time (ms/image) | Category % | Total % |
|---|---|---:|---:|---:|
| BSFusedKernel | fused_baby | 250.611 | 54.46% | 20.64% |
| CPAccum | key_mult | 208.152 | 45.24% | 17.14% |
| CPAccum | sparse_to_dense | 1.384 | 0.30% | 0.11% |
| **Total** | | **460.147** | **100%** | **37.89%** |

#### 4.4 Elem-Op

| Kernel | Time (ms/image) | Category % | Total % |
|---|---:|---:|---:|
| GSFusedKernel | 98.152 | 52.99% | 8.08% |
| CPAccum | 24.731 | 13.35% | 2.04% |
| Sum | 23.295 | 12.58% | 1.92% |
| CPAccumAdd | 21.350 | 11.53% | 1.76% |
| Tensor | 14.203 | 7.67% | 1.17% |
| AddConst | 3.501 | 1.89% | 0.29% |
| **Total** | **185.232** | **100%** | **15.25%** |

#### 4.5 Fused

| Kernel | Time (ms/image) | Category % | Total % |
|---|---:|---:|---:|
| BSGSFusedKernel | 44.366 | 100.00% | 3.65% |
| **Total** | **44.366** | **100%** | **3.65%** |

#### 4.6 Other

| Kernel | Time (ms/image) | Category % | Total % |
|---|---:|---:|---:|
| PermuteAccumAdd | 12.490 | 66.59% | 1.03% |
| Permute | 5.171 | 27.57% | 0.43% |
| ModUpToMax2 | 1.096 | 5.84% | 0.09% |
| **Total** | **18.757** | **100%** | **1.54%** |
