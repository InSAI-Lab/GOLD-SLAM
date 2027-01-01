// Copyright (C) 2026 Weicong Zhang.
// SPDX-License-Identifier: GPL-3.0-or-later
#include "kernels.h"
#include "common/cuda.h"
#include <cuda_runtime.h>

namespace gold_batch {
using Key = unsigned long long;
template<bool mark>
__global__ void nearest(int n, int w, int h, int patch, const int2 *pixels, const float *depth,
                        const bool *eligible, Key *winners, bool *selected) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    int2 p=pixels[i];
    float d=depth[i];
    if (p.x<0 || p.x>=w || p.y<0 || p.y>=h || !(d>0.f) || !isfinite(d) ||
        (eligible && !eligible[i])) {
        if constexpr (mark) selected[i]=false;
        return;
    }
    const int cell=p.x/patch+(p.y/patch)*((w+patch-1)/patch);
    // Positive float bits are ordered by distance. Equal distances select
    // the first observation, irrespective of warp execution order.
    const Key key=(Key(__float_as_uint(d))<<32)|unsigned(i);
    if constexpr (mark) selected[i]=winners[cell]==key;
    else atomicMin(winners+cell,key);
}
void nearestGPU(int n, int w, int h, int patch, const int *pixels, const float *depth,
                const bool *eligible, void *scratch, bool *selected, cudaStream_t stream) {
    if (!n) return;
    auto cells=size_t((w+patch-1)/patch)*((h+patch-1)/patch);
    auto winners=static_cast<Key*>(scratch);
    requireCuda(cudaMemsetAsync(winners,0xff,cells*sizeof(Key),stream),"reset depth selection");
    auto pts=reinterpret_cast<const int2*>(pixels);
    nearest<false><<<(n+255)/256,256,0,stream>>>(n,w,h,patch,pts,depth,eligible,winners,selected);
    nearest<true><<<(n+255)/256,256,0,stream>>>(n,w,h,patch,pts,depth,eligible,winners,selected);
    requireCuda(cudaGetLastError(),"nearest per patch");
}

// One pass over the same 5x5 window previously built using 25 whole-image
// shifts. Longitude wraps, latitude stops at each pole.
__global__ void neighborhood(int w, int h, const float *depth, const bool *valid, float *stats) {
    int x=blockIdx.x*32+threadIdx.x, y=blockIdx.y*8+threadIdx.y;
    if (x>=w || y>=h) return;
    float lo=1.e8f, hi=0, count=0;
    for (int v=max(0,y-2);v<=min(h-1,y+2);++v) {
        #pragma unroll
        for (int dx=-2;dx<=2;++dx) {
            int u=x+dx;
            if (u<0) u+=w;
            if (u>=w) u-=w;
            int j=v*w+u;
            if (valid[j]) {
                lo=fminf(lo,depth[j]);
                hi=fmaxf(hi,depth[j]);
                count+=1;
            }
        }
    }
    int i=y*w+x;
    stats[i]=lo;
    stats[w*h+i]=hi;
    stats[2*w*h+i]=count;
}
void neighborhoodGPU(int w, int h, const float *depth, const bool *valid,
                     float *stats, cudaStream_t stream) {
    neighborhood<<<dim3((w+31)/32,(h+7)/8),dim3(32,8),0,stream>>>(w,h,depth,valid,stats);
    requireCuda(cudaGetLastError(),"free-space support");
}
} // namespace gold_batch
