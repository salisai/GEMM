"""cuBLAS baseline through torch.matmul (BF16 in, FP32 accumulate, BF16 out)."""
import torch

gemm = lambda A, B: torch.matmul(A, B)
