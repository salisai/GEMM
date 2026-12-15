# GEMM: from naive to cuBLAS (and beyond)

Write BF16 GEMM kernels for the H100 step by step, from a naive kernel up to cuBLAS, then try to beat it.

**Rules:** 
- one H100 SXM5
- `C = A @ B`, row-major
- BF16 in / FP32 accumulate / BF16 out
- sizes 4096³ and 8192³ tensors· 
- checked against FP32 `torch.matmul` (max rel. error < 1e-2)
- `do_bench(warmup=25, rep=100, median)`, 4 rounds, round 1 dropped, median of rounds 2-4
- main number = **% of cuBLAS**, timed in the same run.


---

## Kernel 0: `cublas`, the standard

**Idea:** this is the target to beat. `torch.matmul` on BF16 tensors calls cuBLAS, which picks a Hopper kernel tuned for each size.

**Code:** [kernels/cublas.py](kernels/cublas.py)
```python
gemm = lambda A, B: torch.matmul(A, B)
```

![progress](plots/cublas.png)


<!-- TABLES:cublas:START -->
| kernel | size | ms | TFLOPS | % of cuBLAS | max_rel_err |
|---|---:|---:|---:|---:|---:|
| `cublas` | 4096 | 0.1905 | 721.6 | 100.0% | 2.525e-03 |
| `cublas` | 8192 | 1.5967 | 688.6 | 100.0% | 2.426e-03 |

Here time is the median of many runs: all runs are sorted and the middle one is kept, so one unusually slow or fast run doesn't change the number. TFLOPS is calculated from it:

$$\text{FLOP/s} = \frac{2 · 4096³}{0.0001905\text{ s}} \approx 721,464,322,687,664\text{ FLOP/s}\approx 721.46\text{ TFLOPS}$$

max_rel_err (maximum relative error): the biggest mistake in the output, compared with a correct reference(in fp32, high precision). 2.5e-3 = 0.0025, which means the worst element is off by about 0.25%.

---

| timed | SM clock min / median (MHz) | power max (W) | temp max (°C) | throttle reasons |
|---|---:|---:|---:|---|
| `cublas 4096` | 1740 / 1830 | 331 | 47 | SwPowerCap |
| `cublas 8192` | 1455 / 1515 | 672 | 50 | SwPowerCap |

The H100 can boost to 1980 MHz, but it ran at a median of 1830 MHz at 4096 and only 1515 MHz at 8192.

**Nsight Compute: how busy** (% of peak)

| kernel | size | SM | Tensor pipe | Memory | DRAM | L2 hit | Occupancy | FLOP / DRAM byte |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cublas` | 4096 | 89.8 | 94.8 | 69.5 | 30.3 | 74.4 | 14.6 | 769 |
| `cublas` | 8192 | 93.2 | 97.0 | 94.4 | 29.8 | 72.1 | 14.8 | 792 |


**Nsight Compute: launch and stalls**

| kernel | size | GPU kernel name | time (µs) | SM clock (MHz) | regs/thread | smem/block (KB) | grid × block | top 3 stalls (warps per issued instr) |
|---|---:|---|---:|---:|---:|---:|---|---|
| `cublas` | 4096 | `nvjet_tst_256x128_64x4_1x2_h_bz_coopA_NNT` | 176.3 | 1606 | 168 | 208 | 132 × 384 | barrier 6.0, gmma 3.7, long_scoreboard 3.7 |
| `cublas` | 8192 | `nvjet_tst_320x128_64x3_1x2_h_bz_coopB_NNT` | 1390.0 | 1594 | 168 | 184 | 132 × 384 | gmma 4.8, long_scoreboard 2.7, mio_throttle 2.0 |

_ncu runs with `--clock-control none` (clock locking is not allowed on Modal), so ncu times are not the official times._
<!-- TABLES:cublas:END -->

**Why:**
- **Compute-bound.** The Tensor pipe is busy 95–97% of the time. The kernel does about 780 FLOP per DRAM byte, while the H100 only needs about 295 to be compute-bound. DRAM is only 30% busy.
- **Persistent kernel.** There are 132 blocks, one per SM, and each loops over many output tiles. Each block has 384 threads, which is 3 warpgroups: one loads data with TMA, and two compute with WGMMA. Each block fills about 200 KB of shared memory, so occupancy is low (15%). That is normal for this design.
- **Power limits the clock.** The SM clock drops from 1980 MHz to a median of 1830 MHz (4096) and 1515 MHz (8192), with `SwPowerCap`. This is why 8192 gets fewer TFLOPS than 4096: the kernel is the same kind, but the GPU runs slower.
- **Round 1 is the fastest round, not the slowest** (4096: 0.178 ms, then 0.184, 0.191, 0.193). Compile time and first-call costs are already excluded before round 1. What changes between rounds is that the GPU heats up and hits its power cap. Dropping round 1 therefore gives the **steady-state** speed. cuBLAS and each kernel are timed alternately, so % of cuBLAS stays fair.

---

## Kernel 1: `naive`

**Idea:** The simplest possible GEMM. Each thread computes one element of C: a loop over K that loads one value of A and one of B from global memory, converts both to float and does one FMA. There is no shared memory, no data reuse inside the kernel and no Tensor Cores. It is the starting point that every later kernel is measured against.

**Code:** [kernels/naive.cu](kernels/naive.cu). The kernel, launched with 32×32 thread blocks (`threadIdx.x` → column, so a warp reads 32 neighbouring B values and one broadcast A value):

```cpp
int row = blockIdx.y * blockDim.y + threadIdx.y;
int col = blockIdx.x * blockDim.x + threadIdx.x;
if(row < M && col < N){
    float sum = 0.0f;                                        // FP32 accumulate
    for (int k = 0; k < K; ++k){
        float a_value = __bfloat162float(A[row * K + k]);    // bf16 -> float
        float b_value = __bfloat162float(B[k * N + col]);
        sum += a_value * b_value;
    }
    C[row * N + col] = __float2bfloat16(alpha * sum);       // float -> bf16 once
}
```

![naive](plots/naive.png)

This time the cublas give different TFLOPs because of different machine usage on modal.com, which i am using. 

<!-- TABLES:naive:START -->
| kernel | size | ms | TFLOPS | % of cuBLAS | max_rel_err |
|---|---:|---:|---:|---:|---:|
| `naive` | 4096 | 29.9926 | 4.6 | 0.6% | 2.525e-03 |
| `naive` | 8192 | 235.3607 | 4.7 | 0.6% | 2.426e-03 |

**GPU while timing** (NVML, sampled every ~5 ms during the kept rounds)

| timed | SM clock min / median (MHz) | power max (W) | temp max (°C) | throttle reasons |
|---|---:|---:|---:|---|
| `naive 4096` | 1800 / 1965 | 517 | 39 | SwPowerCap |
| `naive 8192` | 1515 / 1980 | 509 | 42 | SwPowerCap |
**Nsight Compute: how busy** (% of peak)

| kernel | size | SM | Tensor pipe | Memory | DRAM | L2 hit | Occupancy | FLOP / DRAM byte |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `naive` | 4096 | 54.6 | 0.0 | 54.6 | 2.1 | 64.1 | 100.0 | 64 |
| `naive` | 8192 | 55.5 | 0.0 | 55.5 | 4.4 | 49.0 | 99.9 | 32 |

**Nsight Compute: launch and stalls**

| kernel | size | GPU kernel name | time (µs) | SM clock (MHz) | regs/thread | smem/block (KB) | grid × block | top 3 stalls (warps per issued instr) |
|---|---:|---|---:|---:|---:|---:|---|---|
| `naive` | 4096 | `naiveGEMM(const __nv_bfloat16 *, const __nv_bfloat16 *, _...` | 29903.8 | 1995 | 25 | 0 | 16384 × 1024 | long_scoreboard 17.2, not_selected 3.8, wait 2.2 |
| `naive` | 8192 | `naiveGEMM(const __nv_bfloat16 *, const __nv_bfloat16 *, _...` | 235180.2 | 1995 | 25 | 0 | 65536 × 1024 | long_scoreboard 16.8, not_selected 3.4, lg_throttle 2.5 |


_ncu runs with `--clock-control none` (clock locking is not allowed on Modal), so ncu times are not the official times._
<!-- TABLES:naive:END -->

--- 

4.6–4.7 TFLOPS, only **0.6% of cuBLAS** (about 166× slower), but correct (max_rel_err 2.5e-3).
- **No Tensor Cores:** Tensor pipe is **0%**. Every multiply is a plain FP32 FMA on the CUDA cores, whose peak is only about 67 TFLOPS, against 989 TFLOPS for BF16 Tensor Cores.
- **Starved by loads, not by DRAM:** DRAM is only **2–4%** busy, so HBM bandwidth is not the limit. The top stall is **long_scoreboard (~17 warps per issued instruction)**, which means warps sit waiting for their global loads to come back from L1/L2. Each FMA needs **two loads**, and the same A row and B column are re-read by thousands of threads through the cache (L2 hit 64% / 49%). That is why the Memory pipe is ~55% busy while the SM does very little math.
- **Occupancy 100% doesn't help:** there are plenty of warps (25 regs/thread, no shared memory), but all of them wait on the same kind of load, so more warps can't hide the latency.
- **Same speed at both sizes (4.6 vs 4.7 TFLOPS):** the kernel is limited by per-FMA load latency, which doesn't change with size. 8192 has a lower L2 hit rate (49%) and twice the DRAM traffic per FLOP (32 vs 64 FLOP/B), but DRAM is still nearly idle.
- The GPU was not the limit: the SM clock median was 1965–1980 MHz and power stayed around 510 W. Note that cuBLAS was ~5% faster in this run than in its own baseline run (761 vs 722 TFLOPS at 4096). That is normal run-to-run variance on a shared Modal GPU, and why cuBLAS is always timed in the same run.

---
**Why % of cuBLAS (and not raw TFLOPS):**

- **cuBLAS TFLOPS changes between runs:** 721.6 (baseline run) vs 761.2 (this run) at 4096. Each `modal run` can land on a different physical H100, with a different clock and power behaviour.
- **So cuBLAS is the yardstick:** it is timed in the same run, alternating with the kernel on the same GPU. It is 100% by definition, meaning "as fast as cuBLAS on this GPU, right now".

```
% of cuBLAS = kernel TFLOPS / cuBLAS TFLOPS   (both from the same run)
```

A faster card speeds up both, so the ratio stays almost the same:

| run | GPU | cuBLAS | naive | % of cuBLAS |
|---|---|---:|---:|---:|
| A (example) | slower card | 721 | 4.35 | 0.60% |
| B (this run) | faster card | 761 | 4.59 | 0.60% |

- **Steadier, not fixed:** a faster clock fully helps a compute-bound kernel like cuBLAS. A kernel that waits on loads, or draws less power and hits the power cap less, may gain less. So the % can still move by 1–2 points between cards.
- **Rule:** compare kernels by **% of cuBLAS from the same run**, never by raw TFLOPS from different runs.

---

## Kernel 2: `tiled`

**Code:** [kernels/tiled.cu](kernels/tiled.cu)

![tiled](plots/tiled.png)

<!-- TABLES:tiled:START -->
| kernel | size | ms | TFLOPS | % of cuBLAS | max_rel_err |
|---|---:|---:|---:|---:|---:|
| `tiled` | 4096 | 16.6413 | 8.3 | 1.1% | 2.525e-03 |
| `tiled` | 8192 | 131.1844 | 8.4 | 1.2% | 2.426e-03 |
| `cublas` | 4096 | 0.1855 | 741.0 | 100.0% | 2.525e-03 |
| `cublas` | 8192 | 1.5605 | 704.6 | 100.0% | 2.426e-03 |

**GPU while timing** (NVML, sampled every ~5 ms during the kept rounds)

| timed | SM clock min / median (MHz) | power max (W) | temp max (°C) | throttle reasons |
|---|---:|---:|---:|---|
| `tiled 4096` | 1710 / 1920 | 561 | 56 | SwPowerCap |
| `tiled 8192` | 1455 / 1980 | 556 | 60 | SwPowerCap |
| `cublas 4096` | 1710 / 1965 | 508 | 55 | SwPowerCap |
| `cublas 8192` | 1455 / 1980 | 543 | 60 | SwPowerCap |

**Nsight Compute: how busy** (% of peak)

| kernel | size | SM | Tensor pipe | Memory | DRAM | L2 hit | Occupancy | FLOP / DRAM byte |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `tiled` | 4096 | 74.7 | 1.6 | 95.2 | 8.1 | 77.3 | 99.4 | 31 |
| `tiled` | 8192 | 74.6 | 1.6 | 95.1 | 15.7 | 65.6 | 99.8 | 16 |
| `cublas` | 4096 | 90.1 | 94.7 | 69.7 | 30.4 | 73.3 | 14.6 | 768 |
| `cublas` | 8192 | 93.4 | 96.9 | 94.6 | 29.5 | 70.9 | 14.8 | 796 |

**Nsight Compute: launch and stalls**

| kernel | size | GPU kernel name | time (µs) | SM clock (MHz) | regs/thread | smem/block (KB) | grid × block | top 3 stalls (warps per issued instr) |
|---|---:|---|---:|---:|---:|---:|---|---|
| `tiled` | 4096 | `gemm_tiled(const __nv_bfloat16 *, const __nv_bfloat16 *, ...` | 16382.9 | 1995 | 32 | 2 | 65536 × 256 | mio_throttle 11.0, long_scoreboard 7.7, barrier 4.3 |
| `tiled` | 8192 | `gemm_tiled(const __nv_bfloat16 *, const __nv_bfloat16 *, ...` | 131247.3 | 1994 | 32 | 2 | 262144 × 256 | mio_throttle 10.0, long_scoreboard 9.1, barrier 4.8 |
| `cublas` | 4096 | `nvjet_tst_256x128_64x4_1x2_h_bz_coopA_NNT` | 175.6 | 1606 | 168 | 208 | 132 × 384 | barrier 6.0, long_scoreboard 3.8, gmma 3.7 |
| `cublas` | 8192 | `nvjet_tst_320x128_64x3_1x2_h_bz_coopB_NNT` | 1394.7 | 1585 | 168 | 184 | 132 × 384 | gmma 4.8, long_scoreboard 2.8, mio_throttle 2.0 |

<!-- TABLES:tiled:END -->

**Why:** _the bottleneck now, using the tables above._

