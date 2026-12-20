#include <torch/extension.h>
#include <cuda_bf16.h>

using bf16 = __nv_bfloat16;

// Block tile 128 x 128, K step 16, 256 threads (16 x 16), each thread computes 8 x 8 outputs.
constexpr int BM = 128, BN = 128, BK = 16;
constexpr int TM = 8, TN = 8;
constexpr int THREADS = (BM / TM) * (BN / TN);   // 256

// 8 bf16 (one 128-bit load) -> 8 floats
__device__ __forceinline__ void bf16x8_to_float(uint4 v, float* f) {
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 t = __bfloat1622float2(h[i]);
        f[2 * i] = t.x;
        f[2 * i + 1] = t.y;
    }
}

__global__ void __launch_bounds__(THREADS)
gemm_register_tiled_8x8(
    const bf16* __restrict__ A,
    const bf16* __restrict__ B,
    bf16* __restrict__ C,
    int M, int N, int K
){
    __shared__ __align__(16) float As[BK][BM];   // A tile stored TRANSPOSED: As[k][m]
    __shared__ __align__(16) float Bs[BK][BN];   // B tile as is:             Bs[k][n]

    const int tid = threadIdx.x;
    const int tx = tid % 16;   // column group
    const int ty = tid / 16;   // row group

    const int row0 = blockIdx.y * BM;
    const int col0 = blockIdx.x * BN;

    // global -> shared mapping: every thread loads one 128-bit chunk (8 bf16) of A and one of B per K step
    const int a_r = tid / 2,  a_c = (tid % 2) * 8;    // A tile 128 x 16: 2 chunks per row
    const int b_r = tid / 16, b_c = (tid % 16) * 8;   // B tile 16 x 128: 16 chunks per row

    const bf16* Ap = A + (size_t)(row0 + a_r) * K + a_c;
    const bf16* Bp = B + (size_t)b_r * N + col0 + b_c;

    // this thread's 8 rows are {ty*4 + 0..3} and {64 + ty*4 + 0..3}, same for columns with tx.
    // Splitting 4 + 4 keeps the float4 shared-memory reads of a warp contiguous (no bank conflicts).
    float acc[TM][TN] = {};
    float a[TM], b[TN];

    for (int k0 = 0; k0 < K; k0 += BK) {
        float f[8];

        // A: 8 consecutive k of one row -> one column of As (transpose)
        bf16x8_to_float(*reinterpret_cast<const uint4*>(Ap + k0), f);
        #pragma unroll
        for (int i = 0; i < 8; ++i) As[a_c + i][a_r] = f[i];

        // B: 8 consecutive n of one row -> same row of Bs
        bf16x8_to_float(*reinterpret_cast<const uint4*>(Bp + (size_t)k0 * N), f);
        *reinterpret_cast<float4*>(&Bs[b_r][b_c])     = make_float4(f[0], f[1], f[2], f[3]);
        *reinterpret_cast<float4*>(&Bs[b_r][b_c + 4]) = make_float4(f[4], f[5], f[6], f[7]);

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            // shared -> registers: 4 float4 loads = 8 A + 8 B values
            float4 a_lo = *reinterpret_cast<const float4*>(&As[k][ty * 4]);
            float4 a_hi = *reinterpret_cast<const float4*>(&As[k][64 + ty * 4]);
            float4 b_lo = *reinterpret_cast<const float4*>(&Bs[k][tx * 4]);
            float4 b_hi = *reinterpret_cast<const float4*>(&Bs[k][64 + tx * 4]);
            a[0] = a_lo.x; a[1] = a_lo.y; a[2] = a_lo.z; a[3] = a_lo.w;
            a[4] = a_hi.x; a[5] = a_hi.y; a[6] = a_hi.z; a[7] = a_hi.w;
            b[0] = b_lo.x; b[1] = b_lo.y; b[2] = b_lo.z; b[3] = b_lo.w;
            b[4] = b_hi.x; b[5] = b_hi.y; b[6] = b_hi.z; b[7] = b_hi.w;

            // registers: 64 FMAs
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] += a[i] * b[j];
        }

        __syncthreads();
    }

    // registers -> global: 4 bf16 (8 bytes) per store
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int row = row0 + (i < 4 ? ty * 4 + i : 64 + ty * 4 + (i - 4));
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int col = col0 + h * 64 + tx * 4;
            __nv_bfloat162 p0 = __floats2bfloat162_rn(acc[i][h * 4 + 0], acc[i][h * 4 + 1]);
            __nv_bfloat162 p1 = __floats2bfloat162_rn(acc[i][h * 4 + 2], acc[i][h * 4 + 3]);
            uint2 v;
            v.x = *reinterpret_cast<unsigned int*>(&p0);
            v.y = *reinterpret_cast<unsigned int*>(&p1);
            *reinterpret_cast<uint2*>(C + (size_t)row * N + col) = v;
        }
    }
}

// host wrapper called from Python: C = A @ B
torch::Tensor gemm(torch::Tensor A, torch::Tensor B){
    TORCH_CHECK(A.is_cuda() && B.is_cuda(), "A and B must be CUDA tensors");
    TORCH_CHECK(A.scalar_type() == torch::kBFloat16 && B.scalar_type() == torch::kBFloat16, "A and B must be bf16");
    TORCH_CHECK(A.is_contiguous() && B.is_contiguous(), "A and B must be row-major (contiguous)");
    TORCH_CHECK(A.size(1) == B.size(0), "inner dimensions must match");

    int M = A.size(0), K = A.size(1), N = B.size(1);
    // no bounds checks inside the kernel: sizes must be multiples of the tile (true for 4096 and 8192)
    TORCH_CHECK(M % BM == 0 && N % BN == 0 && K % BK == 0, "M, N must be multiples of 128 and K of 16");
    torch::Tensor C = torch::empty({M, N}, A.options());

    dim3 block(THREADS);
    dim3 grid(N / BN, M / BM);
    gemm_register_tiled_8x8<<<grid, block>>>(
        reinterpret_cast<const bf16*>(A.data_ptr<at::BFloat16>()),
        reinterpret_cast<const bf16*>(B.data_ptr<at::BFloat16>()),
        reinterpret_cast<bf16*>(C.data_ptr<at::BFloat16>()),
        M, N, K);
    return C;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("gemm", &gemm); }
