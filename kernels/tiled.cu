#include <torch/extension.h>
#include <cuda_bf16.h>

constexpr int TILE_SIZE = 16;

// C=α(A×B)+βC
__global__ void gemm_tiled(const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C, int M, int N, int K, float alpha, float beta){
    //shared memory tiles for one K-chunk of A and B per block
    __shared__ float tile_A[TILE_SIZE][TILE_SIZE];
    __shared__ float tile_B[TILE_SIZE][TILE_SIZE];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int row = blockIdx.y * TILE_SIZE + ty;
    int col = blockIdx.x * TILE_SIZE + tx;

    //private acucumulator, not shared with other threads
    float sum = 0.0f;

    int num_tiles = (K + TILE_SIZE - 1)/TILE_SIZE;

    for(int t = 0; t < num_tiles; ++t){
        int a_col = t * TILE_SIZE + tx;
        int b_row = t * TILE_SIZE + ty;

        //A tile, from HBM to SMEM
        if(row < M && a_col < K){
            tile_A[ty][tx] = __bfloat162float(A[row * K + a_col]);// K is the width, or common dimension
        } else {
            tile_A[ty][tx] = 0.0f;
        }

        //B tile, from HBM to SMEM
        if(col < N && b_row < K){
            tile_B[ty][tx] = __bfloat162float(B[b_row * N + col]);
        } else {
            tile_B[ty][tx] = 0.0f;
        }

        __syncthreads();//sync across the block

        for(int k = 0; k < TILE_SIZE; ++k){
            sum += tile_A[ty][k] * tile_B[k][tx];
        }

        __syncthreads();
    }


    // results back to gmem
    if(row < M && col < N){
        if(beta == 0.0f){
            C[row * N + col] = __float2bfloat16(alpha * sum);
        } else {
            C[row * N + col] = __float2bfloat16(alpha * sum + beta * __bfloat162float(C[row * N + col]));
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

    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid((N + TILE_SIZE - 1) / TILE_SIZE, (M + TILE_SIZE - 1) / TILE_SIZE);
    gemm_tiled<<<grid, block>>>(
        reinterpret_cast<const __nv_bfloat16*>(A.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(B.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(C.data_ptr<at::BFloat16>()),
        M, N, K, 1.0f, 0.0f);
    return C;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("gemm", &gemm); }
