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

![progress](plots/progress.png)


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