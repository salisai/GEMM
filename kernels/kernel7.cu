constexpr int BM = 64; 
constexpr int BN = 64; 
constexpr int BK = 32; 

constexpr int TM = 4; 
constexpr int TN = 4; 

__global__ void gemm(
    const bf16* A,
    const bf16* B,
    bf16* C,
    int64_t M, int64_t N, int64_t K,
    float alpha, float beta
){
    __shared__ float As[2][BK][BM + 1];
    __shared__ float Bs[2][BK][BN];

    float acc[TM][TN] = {0.0f};

    float reg_A[TM];
    float reg_B[TN];

    float next_A[8];
    float next_B[8];

    
}