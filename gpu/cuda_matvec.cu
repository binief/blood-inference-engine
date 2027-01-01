// Bood CUDA backend — REFERENCE KERNEL (untested: developed on a
// CPU-only sandbox; compile with nvcc on a machine with an NVIDIA GPU).
//
// Design mirrors the CPU path in ../src/quant.c so results match:
//   1. quantize_act kernel: float x -> int8 blocks of 32 + fp32 scales
//   2. matvec kernels: integer dot products (dp4a), per-block scales
//      applied in fp32 epilogue, block-per-row with shared reduction.
// Weights stay packed in VRAM (Q8_0: 34 B / 32 weights; Q4_0: 18 B).
// Next steps: warp-per-row kernels, fused RMSNorm/RoPE/attention, and
// a batched-prefill matmat — see README.md in this directory.

#include <cuda_runtime.h>
#include <stdint.h>

#define BLOCK_ELEMS 32

__device__ __forceinline__ float fp16_to_f32(uint16_t h) {
    // CUDA has no fp16->fp32 for uint16_t bit patterns older than CC 5.3
    // helpers; use the intrinsic when available.
#if __CUDA_ARCH__ >= 530
    return __half2float(reinterpret_cast<__half&>(h));
#else
    int sign = (h >> 15) & 1, exp = (h >> 10) & 0x1f, frac = h & 0x3ff;
    float v = (exp == 0) ? ldexpf((float)frac, -24)
              : ldexpf((float)(1024 + frac), exp - 25);
    return sign ? -v : v;
#endif
}

// x: (ncol) floats -> qx: (ncol) int8, scales: (ncol/32) floats
__global__ void quantize_act_kernel(const float *x, int8_t *qx, float *scales,
                                    int ncol) {
    int b = blockIdx.x;
    int tid = threadIdx.x; // one block (32 threads) per activation block
    float v = (b * BLOCK_ELEMS + tid < ncol) ? x[b * BLOCK_ELEMS + tid] : 0.0f;
    __shared__ float smax[32];
    smax[tid] = fabsf(v);
    __syncthreads();
    // block reduction for amax
    for (int stride = 16; stride > 0; stride >>= 1) {
        if (tid < stride) smax[tid] = fmaxf(smax[tid], smax[tid + stride]);
        __syncthreads();
    }
    float scale = smax[0] / 127.0f;
    if (scale == 0.0f) scale = 1.0f;
    if (tid == 0) scales[b] = scale;
    int q = (int)roundf(v / scale);
    q = max(-127, min(127, q));
    qx[b * BLOCK_ELEMS + tid] = (int8_t)q;
}

// One block per output row; threads stride over 32-weight blocks and
// accumulate an integer dot, then a shared-memory reduction.
__global__ void matvec_q8_0_kernel(const uint8_t *W, const int8_t *qx,
                                   const float *scales, float *y,
                                   int nrow, int ncol) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int nb = ncol / BLOCK_ELEMS;
    const uint8_t *wr = W + (size_t)row * nb * 34;
    int32_t acc = 0;
    float facc = 0.0f;
    for (int b = tid; b < nb; b += blockDim.x) {
        float dw = fp16_to_f32((uint16_t)(wr[b * 34] | (wr[b * 34 + 1] << 8)));
        const int8_t *qw = (const int8_t *)(wr + b * 34 + 2);
        const int8_t *xb = qx + b * 32;
        int32_t d = 0;
        // __dp4a: 4 int8 MACs per instruction (integer pipeline)
        #pragma unroll
        for (int i = 0; i < 32; i += 4) {
            d += __dp4a(*(const int32_t *)(qw + i), *(const int32_t *)(xb + i));
        }
        facc += dw * scales[b] * (float)d;
    }
    __shared__ float red[256];
    red[tid] = facc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) red[tid] += red[tid + stride];
        __syncthreads();
    }
    if (tid == 0) y[row] = red[0];
}

__global__ void matvec_q4_0_kernel(const uint8_t *W, const int8_t *qx,
                                   const float *scales, float *y,
                                   int nrow, int ncol) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int nb = ncol / BLOCK_ELEMS;
    const uint8_t *wr = W + (size_t)row * nb * 18;
    float facc = 0.0f;
    for (int b = tid; b < nb; b += blockDim.x) {
        float dw = fp16_to_f32((uint16_t)(wr[b * 18] | (wr[b * 18 + 1] << 8)));
        const uint8_t *qw = wr + b * 18 + 2;
        const int8_t *xb = qx + b * 32;
        int32_t d = 0;
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            d += ((int32_t)(qw[i] & 0x0f) - 8) * (int32_t)xb[i];
            d += ((int32_t)(qw[i] >> 4) - 8) * (int32_t)xb[i + 16];
        }
        facc += dw * scales[b] * (float)d;
    }
    __shared__ float red[256];
    red[tid] = facc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) red[tid] += red[tid + stride];
        __syncthreads();
    }
    if (tid == 0) y[row] = red[0];
}

// Host launchers (called from quant.c's GPU dispatch, see README.md).
extern "C" int bood_cuda_matvec_q8_0(const void *w_dev, const float *x_dev,
                                     float *y_dev, int nrow, int ncol,
                                     int8_t *qx_scratch, float *scales_scratch,
                                     cudaStream_t stream) {
    int nb = (ncol + 31) / 32;
    quantize_act_kernel<<<nb, 32, 0, stream>>>(x_dev, qx_scratch, scales_scratch, ncol);
    matvec_q8_0_kernel<<<nrow, 256, 0, stream>>>((const uint8_t *)w_dev, qx_scratch,
                                                 scales_scratch, y_dev, nrow, ncol);
    return (int)cudaGetLastError();
}

extern "C" int bood_cuda_matvec_q4_0(const void *w_dev, const float *x_dev,
                                     float *y_dev, int nrow, int ncol,
                                     int8_t *qx_scratch, float *scales_scratch,
                                     cudaStream_t stream) {
    int nb = (ncol + 31) / 32;
    quantize_act_kernel<<<nb, 32, 0, stream>>>(x_dev, qx_scratch, scales_scratch, ncol);
    matvec_q4_0_kernel<<<nrow, 256, 0, stream>>>((const uint8_t *)w_dev, qx_scratch,
                                                 scales_scratch, y_dev, nrow, ncol);
    return (int)cudaGetLastError();
}
