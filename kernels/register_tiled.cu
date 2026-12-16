#include <torch/extension.h>
#include <cuda_bf16.h>

constexpr int TILE_SIZE = 16;
constexpr int COARSEN = 4;

__global__ void gemm_register_tiled(
    const __nv_bfloat16* A,
    const __nv_bfloat16* B,
    __nv_bfloat16* C,
    int M, int N, int K,
    float alpha, float beta
){
    __shared__ float tile_A[TILE_SIZE][TILE_SIZE];
    __shared__ float tile_B[TILE_SIZE][TILE_SIZE];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int row = blockIdx.y * TILE_SIZE + ty;
    int col = blockIdx.x * TILE_SIZE + tx * COARSEN; // each thread owns COARSEN neighbouring columns, so its first one is tx * COARSEN

    //private register acccumulators
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    float sum3 = 0.0f;

    int num_tiles = (K + TILE_SIZE - 1) / TILE_SIZE;

    for (int t = 0; t < num_tiles; ++t){
        #pragma unroll
        for (int i=0; i<COARSEN; ++i){
            int local_col = tx * COARSEN + i;
            int a_col = t * TILE_SIZE + local_col;

            tile_A[ty][local_col] = (row < M && a_col < K) ? __bfloat162float(A[row * K + a_col]) : 0.0f;
        }

        int b_row = t * TILE_SIZE + ty;

        #pragma unroll
        for (int i = 0; i < COARSEN; ++i){
            int local_col = tx * COARSEN + i;
            int b_col = col + i;

            tile_B[ty][local_col] = (b_row < K && b_col < N) ? __bfloat162float(B[b_row * N + b_col]) : 0.0f;
        }

        __syncthreads(); // tiles fully loaded before anyone reads them

        #pragma unroll
        for (int k = 0; k < TILE_SIZE; ++k){
            float a = tile_A[ty][k];

            sum0 += a * tile_B[k][tx * COARSEN + 0];
            sum1 += a * tile_B[k][tx * COARSEN + 1];
            sum2 += a * tile_B[k][tx * COARSEN + 2];
            sum3 += a * tile_B[k][tx * COARSEN + 3];
        }

        __syncthreads(); // everyone done reading before the next tile overwrites smem
    }


    // write results to global memory
    if (row < M) {

        if (col + 0 < N) {
            int idx = row * N + col + 0;
            C[idx] = __float2bfloat16(alpha * sum0 +
                (beta == 0.0f ? 0.0f : beta * __bfloat162float(C[idx])));
        }

        if (col + 1 < N) {
            int idx = row * N + col + 1;
            C[idx] = __float2bfloat16(alpha * sum1 +
                (beta == 0.0f ? 0.0f : beta * __bfloat162float(C[idx])));
        }

        if (col + 2 < N) {
            int idx = row * N + col + 2;
            C[idx] = __float2bfloat16(alpha * sum2 +
                (beta == 0.0f ? 0.0f : beta * __bfloat162float(C[idx])));
        }

        if (col + 3 < N) {
            int idx = row * N + col + 3;
            C[idx] = __float2bfloat16(alpha * sum3 +
                (beta == 0.0f ? 0.0f : beta * __bfloat162float(C[idx])));
        }
    }
}

// host wrapper called from Python: C = A @ B (alpha = 1, beta = 0)
torch::Tensor gemm(torch::Tensor A, torch::Tensor B){
    TORCH_CHECK(A.is_cuda() && B.is_cuda(), "A and B must be CUDA tensors");
    TORCH_CHECK(A.scalar_type() == torch::kBFloat16 && B.scalar_type() == torch::kBFloat16, "A and B must be bf16");
    TORCH_CHECK(A.is_contiguous() && B.is_contiguous(), "A and B must be row-major (contiguous)");
    TORCH_CHECK(A.size(1) == B.size(0), "inner dimensions must match");

    int M = A.size(0), K = A.size(1), N = B.size(1);
    torch::Tensor C = torch::empty({M, N}, A.options());

    dim3 block(TILE_SIZE / COARSEN, TILE_SIZE);   // 4 x 16 = 64 threads, each computes 1 x 4 outputs of a 16 x 16 C tile
    dim3 grid((N + TILE_SIZE - 1) / TILE_SIZE, (M + TILE_SIZE - 1) / TILE_SIZE);
    gemm_register_tiled<<<grid, block>>>(
        reinterpret_cast<const __nv_bfloat16*>(A.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(B.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(C.data_ptr<at::BFloat16>()),
        M, N, K, 1.0f, 0.0f);
    return C;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("gemm", &gemm); }
