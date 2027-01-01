// Copyright (C) 2026 Weicong Zhang.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <cuda_runtime.h>
#include <stdint.h>

// Input is a tightly packed BGR image. Each warp loads adjacent bytes,
// then reads the three channels from its own tile and writes three adjacent
// spans of normalized floats. The table preserves the original FP32 rounding.
namespace {
constexpr int threads=256;
__global__ void normalize(const uint8_t* bgr, const float* table, float* out, int pixels) {
    __shared__ uint8_t tile[3*threads];
    int start=blockIdx.x*threads, lane=threadIdx.x, p=start+lane;
    #pragma unroll
    for(int c=0;c<3;++c) {
        int k=c*threads+lane;
        int j=3*start+k;
        if(j<3*pixels) tile[k]=bgr[j];
    }
    __syncthreads();
    if(p>=pixels) return;
    #pragma unroll
    for(int c=0;c<3;++c) out[c*pixels+p]=table[c*256+tile[3*lane+2-c]];
}
}
extern "C" int goldNormalizeBGR(const uint8_t* bgr, const float* table, float* out,
                                int pixels, cudaStream_t stream) {
    if(pixels<=0 || pixels>INT32_MAX/3) return cudaErrorInvalidValue;
    normalize<<<(pixels+threads-1)/threads,threads,0,stream>>>(bgr,table,out,pixels);
    return cudaGetLastError();
}
