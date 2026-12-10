#include <torch/extension.h>
#include <cuda_bf16.h>

// C=α(A×B)+βC
__global__ void naiveGEMM(const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C, int M, int N, int K, float alpha, float beta){
    //each thread computes one output element (row,col) of the matrix C 
    int row = blockIdx.y * blockDim.y + threadIdx.y; 
    int col = blockIdx.x * blockDim.x + threadIdx.x; 

    if(row < M && col < N){
        float sum = 0.0f; 

        for (int k = 0; k < K; ++k){
            float a_value = __bfloat162float(A[row * K + k]);
            float b_value = __bfloat162float(B[k * N + col]);
            sum += a_value * b_value; 
        }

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

    dim3 block(32, 32);
    dim3 grid((N + 31) / 32, (M + 31) / 32);
    naiveGEMM<<<grid, block>>>(
        reinterpret_cast<const __nv_bfloat16*>(A.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(B.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(C.data_ptr<at::BFloat16>()),
        M, N, K, 1.0f, 0.0f);
    return C;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("gemm", &gemm); }
