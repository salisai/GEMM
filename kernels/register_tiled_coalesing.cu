#include <torch/extension.h>
#include <cuda_bf16.h>

constexpr int TILE_SIZE = 16;
constexpr int COARSEN = 4;

__global__ void gemm_register_tiled_coalescing(
    const __nv_bfloat16* A,
    const __nv_bfloat16* B,
    __nv_bfloat16* C,
    int M, int N, int K, 
    float alpha, float beta
){
    __shared__ float tile_A[TILE_SIZE][TILE_SIZE]; 
    __shared__ float tile_B[TILE_SIZE][TILE_SIZE];

    int tx = threadIdx.x; // 0 to 15
    int ty = threadIdx.y; // 0 to 3

    //each thread owns four adjacent rows of one column
    int row_base = blockIdx.y * TILE_SIZE + ty * COARSEN; 
    int col = blockIdx.x * TILE_SIZE + tx; 

    // four register accumulators 
    float sum0 = 0.0f; 
    float sum1 = 0.0f; 
    float sum2 = 0.0f; 
    float sum3 = 0.0f; 

    int num_tiles = (K + TILE_SIZE - 1) / TILE_SIZE; 

    for (int t = 0; t < num_tiles; ++t){
        // Load A tile: four rows per thread
        #pragma unroll
        for (int i = 0; i < COARSEN; ++i) {

            int a_row = row_base + i;
            int a_col = t * TILE_SIZE + tx;

            if (a_row < M && a_col < K) {
                tile_A[ty * COARSEN + i][tx] = __bfloat162float(A[a_row * K + a_col]);
            } else {
                tile_A[ty * COARSEN + i][tx] = 0.0f;
            }
        }

        // Load B tile: four rows per thread
        #pragma unroll
        for (int i = 0; i < COARSEN; ++i) {

            int b_row = t * TILE_SIZE + ty * COARSEN + i;

            if (b_row < K && col < N) {
                tile_B[ty * COARSEN + i][tx] =
                    __bfloat162float(B[b_row * N + col]);
            } else {
                tile_B[ty * COARSEN + i][tx] = 0.0f;
            }
        }

        __syncthreads(); 

        // Compute four output elements
        #pragma unroll
        for (int k = 0; k < TILE_SIZE; ++k) {

            float b = tile_B[k][tx];//reuse

            sum0 += tile_A[ty * COARSEN + 0][k] * b;
            sum1 += tile_A[ty * COARSEN + 1][k] * b;
            sum2 += tile_A[ty * COARSEN + 2][k] * b;
            sum3 += tile_A[ty * COARSEN + 3][k] * b;
        }

        __syncthreads();
    }


    // Store four output elements
    if (col < N) {

        if (row_base + 0 < M) {
            C[(row_base + 0) * N + col] = __float2bfloat16(
                alpha * sum0 +
                (beta == 0.0f ? 0.0f : beta * __bfloat162float(C[(row_base + 0) * N + col])));
        }

        if (row_base + 1 < M) {
            C[(row_base + 1) * N + col] = __float2bfloat16(
                alpha * sum1 +
                (beta == 0.0f ? 0.0f : beta * __bfloat162float(C[(row_base + 1) * N + col])));
        }

        if (row_base + 2 < M) {
            C[(row_base + 2) * N + col] = __float2bfloat16(
                alpha * sum2 +
                (beta == 0.0f ? 0.0f : beta * __bfloat162float(C[(row_base + 2) * N + col])));
        }

        if (row_base + 3 < M) {
            C[(row_base + 3) * N + col] = __float2bfloat16(
                alpha * sum3 +
                (beta == 0.0f ? 0.0f : beta * __bfloat162float(C[(row_base + 3) * N + col])));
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

    dim3 block(TILE_SIZE, TILE_SIZE / COARSEN);   // 16 x 4 = 64 threads, each computes 4 x 1 outputs of a 16 x 16 C tile
    dim3 grid((N + TILE_SIZE - 1) / TILE_SIZE, (M + TILE_SIZE - 1) / TILE_SIZE);
    gemm_register_tiled_coalescing<<<grid, block>>>(
        reinterpret_cast<const __nv_bfloat16*>(A.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(B.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(C.data_ptr<at::BFloat16>()),
        M, N, K, 1.0f, 0.0f);
    return C;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("gemm", &gemm); }
