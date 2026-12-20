#include <torch/extension.h>
#include <cuda_bf16.h>

using bf16 = __nv_bfloat16;

constexpr int TILE = 16;
constexpr int SIDE = 8;

// write two horizontally adjacent outputs C[row][col], C[row][col+1] (bounds-checked)
__device__ __forceinline__ void store_pair(
    bf16* C, int64_t row, int64_t col, int64_t M, int64_t N,
    float v0, float v1, float alpha, float beta
){
    if (row >= M) return;
    bf16* p = C + row * N + col;
    if (col < N)
        p[0] = __float2bfloat16(alpha * v0 + (beta == 0.0f ? 0.0f : beta * __bfloat162float(p[0])));
    if (col + 1 < N)
        p[1] = __float2bfloat16(alpha * v1 + (beta == 0.0f ? 0.0f : beta * __bfloat162float(p[1])));
}

__global__ void gemm_register_tiled_2d(
    const bf16* A,
    const bf16* B,
    bf16* C,
    int64_t M, int64_t N, int64_t K,
    float alpha, float beta
){
    __shared__ float As[TILE][TILE + 1];
    __shared__ float Bs[TILE][TILE];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int tid = ty * SIDE + tx;

    int64_t row0 = int64_t(blockIdx.y) * TILE;
    int64_t col0 = int64_t(blockIdx.x) * TILE;

    int r = 2 * ty;
    int c = 2 * tx;

    float s00 = 0.0f;
    float s01 = 0.0f;
    float s10 = 0.0f;
    float s11 = 0.0f;

    for (int64_t base = 0; base < K; base += TILE) {

        // global memory -> Shared memory
        #pragma unroll
        for (int i = 0; i < 4; ++i) {

            int pos = tid + i * 64;

            int u = pos / TILE;
            int v = pos % TILE;

            int a_row = row0 + u;
            int a_col = base + v;

            if (a_row < M && a_col < K) {
                As[u][v] = __bfloat162float(A[a_row * K + a_col]);
            } else {
                As[u][v] = 0.0f;
            }

            // Load B from global memory into shared memory
            int b_row = base + u;
            int b_col = col0 + v;

            if (b_row < K && b_col < N) {
                Bs[u][v] = __bfloat162float(B[b_row * N + b_col]);
            } else {
                Bs[u][v] = 0.0f;
            }
        }

        __syncthreads();

        //shared memory -> registers
        #pragma unroll
        for (int k = 0; k < TILE; ++k) {

            float a0 = As[r][k];
            float a1 = As[r + 1][k];

            float b0 = Bs[k][c];
            float b1 = Bs[k][c + 1];

            //register computation

            s00 += a0 * b0;
            s01 += a0 * b1;
            s10 += a1 * b0;
            s11 += a1 * b1;
        }

        __syncthreads();
    }

    // STEP 4: Registers -> Global memory

    store_pair(C, row0 + r, col0 + c, M, N, s00, s01, alpha, beta);

    store_pair(C, row0 + r + 1, col0 + c, M, N, s10, s11, alpha, beta);
}

// host wrapper called from Python: C = A @ B (alpha = 1, beta = 0)
torch::Tensor gemm(torch::Tensor A, torch::Tensor B){
    TORCH_CHECK(A.is_cuda() && B.is_cuda(), "A and B must be CUDA tensors");
    TORCH_CHECK(A.scalar_type() == torch::kBFloat16 && B.scalar_type() == torch::kBFloat16, "A and B must be bf16");
    TORCH_CHECK(A.is_contiguous() && B.is_contiguous(), "A and B must be row-major (contiguous)");
    TORCH_CHECK(A.size(1) == B.size(0), "inner dimensions must match");

    int64_t M = A.size(0), K = A.size(1), N = B.size(1);
    torch::Tensor C = torch::empty({M, N}, A.options());

    dim3 block(SIDE, SIDE);   // 8 x 8 = 64 threads, each computes a 2 x 2 patch of a 16 x 16 C tile
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    gemm_register_tiled_2d<<<grid, block>>>(
        reinterpret_cast<const bf16*>(A.data_ptr<at::BFloat16>()),
        reinterpret_cast<const bf16*>(B.data_ptr<at::BFloat16>()),
        reinterpret_cast<bf16*>(C.data_ptr<at::BFloat16>()),
        M, N, K, 1.0f, 0.0f);
    return C;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("gemm", &gemm); }
