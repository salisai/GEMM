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
- Nsight Compute runs with `--clock-control none` (clock locking is not allowed on Modal), so ncu times are not the official times.


---

## The standard, `cuBLAS`

**Idea:** this is the target to beat. `torch.matmul` on BF16 tensors calls cuBLAS, which picks a Hopper kernel tuned for each size.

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

**Nsight Compute: how busy** (% of peak)

| kernel | size | SM | Tensor pipe | Memory | DRAM | L2 hit | Occupancy | FLOP / DRAM byte |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cublas` | 4096 | 89.8 | 94.8 | 69.5 | 30.3 | 74.4 | 14.6 | 769 |
| `cublas` | 8192 | 93.2 | 97.0 | 94.4 | 29.8 | 72.1 | 14.8 | 792 |


**Nsight Compute: launch and stalls**

| kernel | size | time (µs) | SM clock (MHz) | regs/thread | smem/block (KB) | grid × block | top 3 stalls (warps per issued instr) |
|---|---:|---:|---:|---:|---:|---|---|
| `cublas` | 4096 | 176.3 | 1606 | 168 | 208 | 132 × 384 | barrier 6.0, gmma 3.7, long_scoreboard 3.7 |
| `cublas` | 8192 | 1390.0 | 1594 | 168 | 184 | 132 × 384 | gmma 4.8, long_scoreboard 2.7, mio_throttle 2.0 |
<!-- TABLES:cublas:END -->

**Why:**
- **Compute-bound.** The Tensor pipe is busy 95–97% of the time. The kernel does about 780 FLOP per DRAM byte, while the H100 only needs about 295 to be compute-bound. DRAM is only 30% busy.
- **Persistent kernel.** There are 132 blocks, one per SM, and each loops over many output tiles. Each block has 384 threads, which is 3 warpgroups: one loads data with TMA, and two compute with WGMMA. Each block fills about 200 KB of shared memory, so occupancy is low (15%). That is normal for this design.
- **Power limits the clock.** The SM clock drops from 1980 MHz to a median of 1830 MHz (4096) and 1515 MHz (8192), with `SwPowerCap`. This is why 8192 gets fewer TFLOPS than 4096: the kernel is the same kind, but the GPU runs slower.
- **Round 1 is the fastest round, not the slowest** (4096: 0.178 ms, then 0.184, 0.191, 0.193). Compile time and first-call costs are already excluded before round 1. What changes between rounds is that the GPU heats up and hits its power cap. Dropping round 1 therefore gives the **steady-state** speed. cuBLAS and each kernel are timed alternately, so % of cuBLAS stays fair.

---

## Kernel 1: `naive`

**Idea:** The simplest possible GEMM. Each thread computes one element of C: a loop over K that loads one value of A and one of B from global memory, converts both to float and does one FMA. There is no shared memory, no data reuse inside the kernel and no Tensor Cores. It is the starting point that every later kernel is measured against.

**Code:** [kernels/naive.cu](kernels/naive.cu). 

![naive](plots/naive.png)

This time the cublas give different TFLOPs because of different machine usage on modal.com, which i am using. 

<!-- TABLES:naive:START -->
| kernel | size | ms | TFLOPS | % of cuBLAS | max_rel_err |
|---|---:|---:|---:|---:|---:|
| `naive` | 4096 | 29.9926 | 4.6 | 0.6% | 2.525e-03 |
| `naive` | 8192 | 235.3607 | 4.7 | 0.6% | 2.426e-03 |

**Nsight Compute: how busy** (% of peak)

| kernel | size | SM | Tensor pipe | Memory | DRAM | L2 hit | Occupancy | FLOP / DRAM byte |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `naive` | 4096 | 54.6 | 0.0 | 54.6 | 2.1 | 64.1 | 100.0 | 64 |
| `naive` | 8192 | 55.5 | 0.0 | 55.5 | 4.4 | 49.0 | 99.9 | 32 |

**Nsight Compute: launch and stalls**

| kernel | size | time (µs) | SM clock (MHz) | regs/thread | smem/block (KB) | grid × block | top 3 stalls (warps per issued instr) |
|---|---:|---:|---:|---:|---:|---|---|
| `naive` | 4096 | 29903.8 | 1995 | 25 | 0 | 16384 × 1024 | long_scoreboard 17.2, not_selected 3.8, wait 2.2 |
| `naive` | 8192 | 235180.2 | 1995 | 25 | 0 | 65536 × 1024 | long_scoreboard 16.8, not_selected 3.4, lg_throttle 2.5 |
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

**Nsight Compute: how busy** (% of peak)

| kernel | size | SM | Tensor pipe | Memory | DRAM | L2 hit | Occupancy | FLOP / DRAM byte |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `tiled` | 4096 | 74.7 | 1.6 | 95.2 | 8.1 | 77.3 | 99.4 | 31 |
| `tiled` | 8192 | 74.6 | 1.6 | 95.1 | 15.7 | 65.6 | 99.8 | 16 |
| `cublas` | 4096 | 90.1 | 94.7 | 69.7 | 30.4 | 73.3 | 14.6 | 768 |
| `cublas` | 8192 | 93.4 | 96.9 | 94.6 | 29.5 | 70.9 | 14.8 | 796 |

**Nsight Compute: launch and stalls**

| kernel | size | time (µs) | SM clock (MHz) | regs/thread | smem/block (KB) | grid × block | top 3 stalls (warps per issued instr) |
|---|---:|---:|---:|---:|---:|---|---|
| `tiled` | 4096 | 16382.9 | 1995 | 32 | 2 | 65536 × 256 | mio_throttle 11.0, long_scoreboard 7.7, barrier 4.3 |
| `tiled` | 8192 | 131247.3 | 1994 | 32 | 2 | 262144 × 256 | mio_throttle 10.0, long_scoreboard 9.1, barrier 4.8 |
| `cublas` | 4096 | 175.6 | 1606 | 168 | 208 | 132 × 384 | barrier 6.0, long_scoreboard 3.8, gmma 3.7 |
| `cublas` | 8192 | 1394.7 | 1585 | 168 | 184 | 132 × 384 | gmma 4.8, long_scoreboard 2.8, mio_throttle 2.0 |

<!-- TABLES:tiled:END -->

**Why:** _the bottleneck now, using the tables above._

## Kernel 3: `Horizental Register Tiling`
Shared memory tiling optimizes data movement from global memory to shared memory. Register tiling further optimzizes data
movement from shared memory to registers and arithmetic units. 

In our previous kernel, the accumulator `sum` is already intended to reside in a register. Register tiling is not the introduction 
of registers into GEMM; it is the introduction of multiple register-held outputs per thread to increase data reuse. 

**Idea:** (2026-12-16) Same 16×16 shared-memory tiles as `tiled`, but each thread now computes **4 outputs in a row** (1×4, `COARSEN = 4`), so a block is only 4×16 = 64 threads. Each `tile_A` value read from shared memory is reused for 4 FMAs held in 4 register accumulators.

**Code:** [kernels/register_tiled.cu](kernels/register_tiled.cu)

![register_tiled](plots/register_tiled.png)

<!-- TABLES:register_tiled:START -->
| kernel | size | ms | TFLOPS | % of cuBLAS | max_rel_err |
|---|---:|---:|---:|---:|---:|
| `register_tiled` | 4096 | 23.4869 | 5.8 | 0.8% | 2.525e-03 |
| `register_tiled` | 8192 | 185.8444 | 5.9 | 0.8% | 2.426e-03 |
| `cublas` | 4096 | 0.1825 | 753.1 | 100.0% | 2.525e-03 |
| `cublas` | 8192 | 1.5065 | 729.9 | 100.0% | 2.426e-03 |

**Nsight Compute: how busy** (% of peak)

| kernel | size | SM | Tensor pipe | Memory | DRAM | L2 hit | Occupancy | FLOP / DRAM byte |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `register_tiled` | 4096 | 19.9 | 1.1 | 98.4 | 7.1 | 70.3 | 74.0 | 25 |
| `register_tiled` | 8192 | 19.9 | 1.1 | 98.7 | 11.2 | 59.0 | 74.8 | 16 |
| `cublas` | 4096 | 90.2 | 94.8 | 69.8 | 30.9 | 71.1 | 14.6 | 766 |
| `cublas` | 8192 | 93.7 | 97.0 | 94.9 | 30.2 | 70.1 | 14.8 | 796 |

**Nsight Compute: launch and stalls**

| kernel | size | time (µs) | SM clock (MHz) | regs/thread | smem/block (KB) | grid × block | top 3 stalls (warps per issued instr) |
|---|---:|---:|---:|---:|---:|---|---|
| `register_tiled` | 4096 | 23121.2 | 1995 | 40 | 2 | 65536 × 64 | mio_throttle 25.9, short_scoreboard 14.9, long_scoreboard 10.1 |
| `register_tiled` | 8192 | 184299.3 | 1995 | 40 | 2 | 262144 × 64 | mio_throttle 25.9, short_scoreboard 15.0, long_scoreboard 10.7 |
| `cublas` | 4096 | 173.4 | 1625 | 168 | 208 | 132 × 384 | barrier 6.0, long_scoreboard 3.7, gmma 3.7 |
| `cublas` | 8192 | 1363.0 | 1617 | 168 | 184 | 132 × 384 | gmma 4.8, long_scoreboard 2.7, mio_throttle 2.0 |
<!-- TABLES:register_tiled:END -->

**Re-run (slower than `tiled`, so run twice):** 23.48 ms / 185.71 ms, again 5.8 / 5.9 TFLOPS and 0.8% of cuBLAS, with the same ncu numbers. Files: [results/register_tiled_20261216-114150.csv](results/register_tiled_20261216-114150.csv), [plots/register_tiled_20261216-114150.png](plots/register_tiled_20261216-114150.png).

**Warm-up check (not a pipeline run, nothing recorded):** warm-up is already excluded (compile + correctness call first, `do_bench` warm-up=25, round 1 dropped). To be sure, both kernels ran in one job with **~3 s of warm-up each (~1200 calls)**, then 6 timing rounds at 4096: `tiled` **16.515 ms (8.32 TFLOPS)**, `register_tiled` **23.306 ms (5.90 TFLOPS)**, with every round within 0.1%. Same as the official numbers, so the slowdown is real and not warm-up.

**Why:** correct, but **~41% more time than `tiled`** (5.8 vs 8.3 TFLOPS, 0.8% vs 1.1% of cuBLAS).
- **The L1/shared-memory pipe is the bottleneck, not the math:** Memory is **98%** busy while SM is only **20%** busy (`tiled`: 95% / 75%). The top stalls are **mio_throttle 25.9** (`tiled`: 11.0) and **short_scoreboard 14.9**: warps wait for the shared-memory/LSU queue and for shared-memory reads to return.

Extra ncu counters for this day only, to explain the gap (4096, one call). The L1 unit serves both global loads and shared memory, and it processes them in *wavefronts/sectors*, one per cycle:

| 4096, per kernel call | `tiled` | `register_tiled` |
|---|---:|---:|
| instructions executed | 8.35 G | **4.78 G** (−43%) |
| shared-memory load instructions | 2.68 G | **0.67 G** (4× fewer) |
| shared-memory load wavefronts (bank conflicts) | 3.22 G (0.7 M) | 2.68 G (**269 M**) |
| shared-memory store wavefronts (bank conflicts) | 0.28 G (9 M) | 1.09 G (**818 M**) |
| global load requests → sectors (sectors/request) | 268 M → 0.54 G (2) | 268 M → **2.15 G (8)** |
| **total L1 work (shared wavefronts + global sectors)** | **4.04 G** | **5.92 G (1.47×)** |

- **Register tiling did its job:** 43% fewer instructions and 4× fewer shared-memory load instructions. The compiler turns the 4 `tile_B[k][tx*4 + 0..3]` reads into one 128-bit load.
- **But the L1 does more work, not less:** a 128-bit shared load costs 4 wavefronts (one per quarter-warp), so the 4× fewer load instructions still mean about the same number of shared-load wavefronts (2.68 G vs 3.22 G).
- **4-way bank conflicts on the shared stores:** a warp is 4 (tx) × 8 (ty) threads, and `tile_A[ty][tx*4+i]` / `tile_B[ty][tx*4+i]` put 4 threads on the same bank, so each store takes 4 wavefronts (**818 M** conflicts vs 9 M).
- **Global loads are scattered:** each warp load reads 4 values from each of 8 rows, 4 elements apart, so it touches **8 sectors instead of 2**, and the 4 loads (`i = 0..3`) touch the same sectors again. There are as many load instructions as in `tiled`, but **4× the sectors** (2.15 G vs 0.54 G).
- **Result:** total L1 work is **1.47×** that of `tiled`, and the time is **1.41×**. The kernel is limited by L1 wavefronts, so this extra work explains almost all of the slowdown.
- Smaller effects: 64-thread blocks drop occupancy from 99% to **74%**, so fewer warps hide the waits. There are still no Tensor Cores (1.1%), and DRAM (6–11%) is not the limit.

**Next:** cut the L1 work, not just the instructions. Load global memory with full-warp contiguous (vectorized) loads, so 32 threads read one long row segment. Lay out or pad the shared tiles so a warp's stores hit 32 different banks. Give each thread a bigger tile (8 outputs, or a 2D 8×8 register tile) inside a larger block tile (64×64+, 128–256 threads), so each shared-memory wavefront feeds many more FMAs.

## Kernel 4: `Vertical Register Tiling`

**Idea:** (2026-12-16) Same 16×16 tiles, 64 threads and 4 outputs per thread as `register_tiled`, but the **thread mapping is flipped**. The block is now 16 (tx) × 4 (ty), and each thread computes **4 rows × 1 column** (`register_tiled`: 1 row × 4 columns). Neighbouring threads (`tx`) now read neighbouring addresses, both in global memory and in shared memory. Each `tile_B[k][tx]` value read from shared memory feeds 4 FMAs.

**Code:** [kernels/register_tiled_coalesing.cu](kernels/register_tiled_coalesing.cu)


![register_tiled_coalesing](plots/register_tiled_coalesing.png)

<!-- TABLES:register_tiled_coalesing:START -->
| kernel | size | ms | TFLOPS | % of cuBLAS | max_rel_err |
|---|---:|---:|---:|---:|---:|
| `register_tiled_coalesing` | 4096 | 11.0953 | 12.4 | 1.7% | 2.525e-03 |
| `register_tiled_coalesing` | 8192 | 87.8580 | 12.5 | 1.8% | 2.426e-03 |
| `cublas` | 4096 | 0.1869 | 735.2 | 100.0% | 2.525e-03 |
| `cublas` | 8192 | 1.5529 | 708.1 | 100.0% | 2.426e-03 |

**Nsight Compute: how busy** (% of peak)

| kernel | size | SM | Tensor pipe | Memory | DRAM | L2 hit | Occupancy | FLOP / DRAM byte |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `register_tiled_coalesing` | 4096 | 56.0 | 1.2 | 95.9 | 8.1 | 79.9 | 61.8 | 46 |
| `register_tiled_coalesing` | 8192 | 56.1 | 1.2 | 96.1 | 24.1 | 58.3 | 62.3 | 16 |
| `cublas` | 4096 | 90.0 | 95.0 | 69.6 | 30.5 | 72.6 | 14.6 | 769 |
| `cublas` | 8192 | 93.2 | 97.0 | 94.4 | 30.5 | 70.6 | 14.8 | 786 |

**Nsight Compute: launch and stalls**

| kernel | size | time (µs) | SM clock (MHz) | regs/thread | smem/block (KB) | grid × block | top 3 stalls (warps per issued instr) |
|---|---:|---:|---:|---:|---:|---|---|
| `register_tiled_coalesing` | 4096 | 10922.1 | 1994 | 48 | 2 | 65536 × 64 | short_scoreboard 6.5, mio_throttle 4.3, long_scoreboard 4.1 |
| `register_tiled_coalesing` | 8192 | 87373.1 | 1991 | 48 | 2 | 262144 × 64 | short_scoreboard 6.4, long_scoreboard 5.4, mio_throttle 3.6 |
| `cublas` | 4096 | 174.6 | 1618 | 168 | 208 | 132 × 384 | barrier 6.0, gmma 3.7, long_scoreboard 3.7 |
| `cublas` | 8192 | 1367.4 | 1620 | 168 | 184 | 132 × 384 | gmma 4.8, long_scoreboard 2.7, mio_throttle 2.0 |
<!-- TABLES:register_tiled_coalesing:END -->

**Warm-up check (not a pipeline run, nothing recorded):** all three kernels ran in one job with ~3 s of warm-up each, then 6 timing rounds at 4096: `tiled` **16.514 ms (8.32 TFLOPS)**, `register_tiled` **23.300 ms (5.90)**, `register_tiled_coalesing` **11.006 ms (12.49)**, with every round within 0.1%. Same as the official numbers.

**Why:** the fastest kernel so far: **12.4 / 12.5 TFLOPS, 1.7–1.8% of cuBLAS**. That is **2.1×** faster than `register_tiled` and **1.5×** faster than `tiled`, with the same tile size, thread count and work per thread. Only the mapping changed.

Extra ncu counters (4096, one call), the same as for Kernel 3:

| 4096, per kernel call | `tiled` | `register_tiled` | `register_tiled_coalesing` |
|---|---:|---:|---:|
| instructions executed | 8.35 G | 4.78 G | 5.62 G |
| shared-memory load instructions | 2.68 G | 0.67 G | 1.07 G |
| shared-memory load wavefronts (bank conflicts) | 3.22 G (0.7 M) | 2.68 G (269 M) | **1.61 G (0.15 M)** |
| shared-memory store wavefronts (bank conflicts) | 0.28 G (9 M) | 1.09 G (818 M) | **0.54 G (275 M)** |
| global load requests → sectors (sectors/request) | 268 M → 0.54 G (2) | 268 M → 2.15 G (8) | **268 M → 0.54 G (2)** |
| **total L1 work (shared wavefronts + global sectors)** | **4.04 G** | **5.92 G** | **2.69 G** |
| time at 4096 (warm-up check) | 16.51 ms | 23.30 ms | **11.01 ms** |

- **Global loads are coalesced again:** a warp is 16 (tx) × 2 (ty) threads, and each load reads 16 neighbouring values from 2 rows, so it touches **2 sectors per request**, the same as `tiled` and 4× fewer than `register_tiled`.
- **Shared-memory loads are cheap:** `tile_B[k][tx]` gives 16 threads 16 different banks, and `tile_A[ty*4+r][k]` is the same address for all 16 `tx` threads (a broadcast). There are almost no load conflicts (0.15 M), and shared-load wavefronts drop to **1.61 G**, half of `tiled`.
- **One leftover: 2-way conflicts on the shared stores.** The 2 `ty` rows in a warp write rows `i` and `4+i` of the 16-float tile. Those rows are 64 floats apart, which is the same bank, so each store takes 2 wavefronts (275 M conflicts).
- **Time follows L1 work almost exactly:** L1 work is **0.67×** that of `tiled` and the time is **0.67×**. Against `register_tiled` it is 0.45× the work and 0.47× the time. This kernel is still limited by the L1/shared-memory pipe: Memory is **96%** busy.
- **The stalls show it:** mio_throttle falls from **25.9 to 4.3** and SM busy rises from **20% to 56%**. The top stall is now short_scoreboard (6.5), warps waiting for shared-memory reads to return.
- Not the limit: DRAM (8–24%) and Tensor Cores (still 1.2%, all FP32 FMA). Occupancy is 62% (48 regs/thread, 2-warp blocks).

**Next:** the kernel is still bound by L1/shared memory, so each shared-memory wavefront has to feed more FMAs. Use a 2D register tile per thread (for example 8×8 outputs: each thread loads 8 A + 8 B values per `k` for 64 FMAs) inside a larger block tile (64×64 or 128×128, 256 threads). Load global memory with vectorized loads. Pad the shared tiles (`[16][17]` style) to remove the 2-way store conflict.


## Kernel 5: `2d-register-tiling`

**Idea:** Same 16×16 block tile and 64 threads, but the block is now 8×8 and each thread computes a **2×2 patch** of C (Kernel 4: 4×1). For each `k`, a thread reads 2 values of A and 2 of B from shared memory and does 4 FMAs, so each value is used twice. All 64 threads share the tile loads (4 elements each). `As` is padded to `[16][17]`.

**Code:** [kernels/2d-register-tiling.cu](kernels/2d-register-tiling.cu)

![2d-register-tiling](plots/2d-register-tiling.png)

<!-- TABLES:2d-register-tiling:START -->
| kernel | size | ms | TFLOPS | % of cuBLAS | max_rel_err |
|---|---:|---:|---:|---:|---:|
| `2d-register-tiling` | 4096 | 11.1795 | 12.3 | 1.7% | 2.525e-03 |
| `2d-register-tiling` | 8192 | 89.6589 | 12.3 | 1.8% | 2.426e-03 |
| `cublas` | 4096 | 0.1923 | 714.6 | 100.0% | 2.525e-03 |
| `cublas` | 8192 | 1.6047 | 685.2 | 100.0% | 2.426e-03 |

**Nsight Compute: how busy** (% of peak)

| kernel | size | SM | Tensor pipe | Memory | DRAM | L2 hit | Occupancy | FLOP / DRAM byte |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `2d-register-tiling` | 4096 | 72.8 | 0.6 | 91.6 | 7.3 | 83.4 | 55.3 | 51 |
| `2d-register-tiling` | 8192 | 72.0 | 0.6 | 90.7 | 23.1 | 62.6 | 56.0 | 16 |
| `cublas` | 4096 | 90.1 | 94.9 | 69.7 | 30.4 | 72.5 | 14.6 | 767 |
| `cublas` | 8192 | 93.3 | 96.9 | 94.4 | 31.9 | 68.7 | 14.8 | 741 |

**Nsight Compute: launch and stalls**

| kernel | size | time (µs) | SM clock (MHz) | regs/thread | smem/block (KB) | grid × block | top 3 stalls (warps per issued instr) |
|---|---:|---:|---:|---:|---:|---|---|
| `2d-register-tiling` | 4096 | 11020.9 | 1994 | 54 | 2 | 65536 × 64 | not_selected 2.9, long_scoreboard 2.3, short_scoreboard 1.5 |
| `2d-register-tiling` | 8192 | 88966.3 | 1994 | 54 | 2 | 262144 × 64 | long_scoreboard 3.5, not_selected 2.5, short_scoreboard 1.5 |
| `cublas` | 4096 | 175.6 | 1607 | 168 | 208 | 132 × 384 | barrier 6.0, long_scoreboard 3.8, gmma 3.6 |
| `cublas` | 8192 | 1387.0 | 1596 | 168 | 184 | 132 × 384 | gmma 4.8, long_scoreboard 2.7, mio_throttle 2.0 |
<!-- TABLES:2d-register-tiling:END -->

**Why:** No faster than Kernel 4: 12.3 TFLOPS at both sizes (Kernel 4: 12.4 / 12.5), and % of cuBLAS is the same (1.7% / 1.8%). A 2×2 tile does 4 FMAs for 4 shared-memory loads. That is about the same as Kernel 4 (4 FMAs for 5 loads), and the 16×16 block tile is unchanged, so global/L2 traffic per FLOP is also unchanged (FLOP per DRAM byte 51 / 16, same as before).
- Still bound by L1/shared memory: Memory is at 91% of peak and SM at 72%. The top stalls are `long_scoreboard` (waiting on global loads, 2.3–3.5) and `short_scoreboard` (waiting on shared memory, 1.5).
- Not the limit: DRAM (7–23%) and Tensor Cores (0.6%, all FP32 FMA). Occupancy is 55% (54 regs/thread, 2-warp blocks).

**Next:** the thread tile has to get much bigger before register tiling pays off. Use 8×8 outputs per thread (16 shared loads feed 64 FMAs) inside a 64×64 or 128×128 block tile with 256 threads, so each global load is also reused more. Store A transposed in shared memory so a thread's 8 A values are contiguous (`float4` loads), and load global memory with 128-bit vector loads.

---

## Kernel 6: `2d-register-tiling-8x8`

**Code:** [kernels/2d-register-tiling-8x8.cu](kernels/2d-register-tiling-8x8.cu)

![2d-register-tiling-8x8](plots/2d-register-tiling-8x8.png)

<!-- TABLES:2d-register-tiling-8x8:START -->
| kernel | size | ms | TFLOPS | % of cuBLAS | max_rel_err |
|---|---:|---:|---:|---:|---:|
| `2d-register-tiling-8x8` | 4096 | 3.1050 | 44.3 | 6.0% | 2.525e-03 |
| `2d-register-tiling-8x8` | 8192 | 24.3191 | 45.2 | 6.4% | 2.426e-03 |
| `cublas` | 4096 | 0.1856 | 740.4 | 100.0% | 2.525e-03 |
| `cublas` | 8192 | 1.5562 | 706.5 | 100.0% | 2.426e-03 |

**Nsight Compute: how busy** (% of peak)

| kernel | size | SM | Tensor pipe | Memory | DRAM | L2 hit | Occupancy | FLOP / DRAM byte |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `2d-register-tiling-8x8` | 4096 | 74.5 | 0.0 | 63.9 | 2.0 | 87.2 | 24.2 | 683 |
| `2d-register-tiling-8x8` | 8192 | 75.5 | 0.0 | 64.7 | 6.5 | 60.2 | 24.8 | 210 |
| `cublas` | 4096 | 90.0 | 94.8 | 69.6 | 30.5 | 74.0 | 14.6 | 768 |
| `cublas` | 8192 | 93.5 | 96.9 | 94.7 | 29.9 | 71.7 | 14.8 | 796 |

**Nsight Compute: launch and stalls**

| kernel | size | time (µs) | SM clock (MHz) | regs/thread | smem/block (KB) | grid × block | top 3 stalls (warps per issued instr) |
|---|---:|---:|---:|---:|---:|---|---|
| `2d-register-tiling-8x8` | 4096 | 3054.1 | 1994 | 123 | 16 | 1024 × 256 | not_selected 2.0, selected 1.0, barrier 0.6 |
| `2d-register-tiling-8x8` | 8192 | 24102.3 | 1995 | 123 | 16 | 4096 × 256 | not_selected 2.2, selected 1.0, dispatch_stall 0.5 |
| `cublas` | 4096 | 175.0 | 1613 | 168 | 208 | 132 × 384 | barrier 6.0, long_scoreboard 3.9, gmma 3.5 |
| `cublas` | 8192 | 1375.3 | 1606 | 168 | 184 | 132 × 384 | gmma 4.8, long_scoreboard 2.7, mio_throttle 2.0 |
<!-- TABLES:2d-register-tiling-8x8:END -->

**Why:** **3.6× faster** than Kernel 5 (44.3 / 45.2 TFLOPS against 12.3), now 6.0% / 6.4% of cuBLAS. Shared memory is no longer the wall: Memory dropped from 91% to 64%, and the old `short_scoreboard` / `long_scoreboard` stalls are gone. The top stalls are now `not_selected` and `selected`. That means warps are ready and the scheduler is simply busy issuing instructions, so the kernel is compute (issue) bound.
- The FP32 ceiling: H100 FP32 FMA peak is about 67 TFLOPS (132 SMs × 128 lanes × 2 × ~1.98 GHz), so 45 TFLOPS is about 67% of it. FP32 CUDA cores cannot get much closer to cuBLAS (~720 TFLOPS), which runs on Tensor Cores (Tensor pipe 95–97% for cuBLAS, 0.0% here).
- Not the limit: DRAM (2–6.5%; FLOP per DRAM byte 683 / 210, up from 51 / 16). Occupancy is 24% (123 regs/thread × 256 threads → 2 blocks/SM), which is enough here because each warp has 64 independent FMAs.

**Next:** move the math to Tensor Cores. Use `mma.sync` (or WMMA) on BF16 tiles, with FP32 accumulate in registers, then on Hopper `wgmma` with TMA loads and a multi-stage shared-memory pipeline. More FP32 tuning (double buffering, bigger tiles) can only gain up to the ~67 TFLOPS FP32 ceiling.
