#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <torch/extension.h>

using namespace nvcuda; 

using bf16 = __nv_bfloat16;

__global__ void gemm_tensor_core1(
    const bf16* A, 
    const bf16* B, 
    bf16* C, 
    int M, 
    int N, 
    int K
) {
    //one warp compute one 16 x 16 output tile 
    int row = blockIdx.y * 16; 
    int col = blockIdx.x * 16; 

    //declare fragments '
    // wmma::fragment<> a_frag; 
    // wmma::fragment<> b_frag; 
    // wmma::fragment<> acc_frag; 

    wmma::fragment<
        wmma::matrix_a, 
        16, 16, 16, 
        bf16, 
        wmma::row_major 
    > a_frag; 

    wmma::fragment<
        wmma::matrix_b, 
        16, 16, 16, 
        bf16, 
        wmma::row_major 
    > b_frag;
    
    wmma::fragment<
        wmma::accumulator, 
        16, 16, 16, 
        float
    > acc_frag; 

    //initiate the accumulator 
    wmma::fill_fragment(acc_frag, 0.0f);

    //walk through K 
    for (int k = 0; k < K; k += 16){
        //load matrix a_frag from memory into the warp's fragment registers
        wmma::load_matrix_sync(
            a_frag,
            A + row * K + k,
            K
        );

        wmma::load_matrix_sync(
            b_frag,
            B + k * N + col,
            N
        );

        // perform the operation
        wmma::mma_sync(
            acc_frag, //dest
            a_frag,
            b_frag,
            acc_frag //prev acc result
        );
    }


    //store the fp32 accumulator 
    __shared__ __align__(32) float temp[16 * 16];

    wmma::store_matrix_sync(
        temp, //dest
        acc_frag, //source
        16, 
        wmma::mem_row_major
    );

    __syncwarp(); 

    //convert fp32 to bf16
    int lane = threadIdx.x; //pos of thread inside a warp

    // distribute 256 elements among 32 threads
    for (int i = lane; i < 256; i += 32){
        int r = i / 16; // row
        int c = i % 16; // col 

        C[(row + r) * N + col + c] = __float2bfloat16_rn(temp[i]);
    }
}

// host wrapper called from Python: C = A @ B
torch::Tensor gemm(torch::Tensor A, torch::Tensor B){
    TORCH_CHECK(A.is_cuda() && B.is_cuda(), "A and B must be CUDA tensors");
    TORCH_CHECK(A.scalar_type() == torch::kBFloat16 && B.scalar_type() == torch::kBFloat16, "A and B must be bf16");
    TORCH_CHECK(A.is_contiguous() && B.is_contiguous(), "A and B must be row-major (contiguous)");
    TORCH_CHECK(A.size(1) == B.size(0), "inner dimensions must match");

    int M = A.size(0), K = A.size(1), N = B.size(1);
    TORCH_CHECK(M % 16 == 0 && N % 16 == 0 && K % 16 == 0, "M, N and K must be multiples of 16");
    torch::Tensor C = torch::empty({M, N}, A.options());

    dim3 block(32);             // one warp computes one 16 x 16 C tile
    dim3 grid(N / 16, M / 16);  // x = tile column, y = tile row
    gemm_tensor_core1<<<grid, block>>>(
        reinterpret_cast<const bf16*>(A.data_ptr<at::BFloat16>()),
        reinterpret_cast<const bf16*>(B.data_ptr<at::BFloat16>()),
        reinterpret_cast<bf16*>(C.data_ptr<at::BFloat16>()),
        M, N, K);
    return C;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("gemm", &gemm); }
