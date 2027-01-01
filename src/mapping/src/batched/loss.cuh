// Copyright (C) 2026 Weicong Zhang.
// SPDX-License-Identifier: GPL-3.0-or-later
// Two separable filters differentiate the full 11x11 GOLD objective.
// Invalid samples are background; invalid window centres contribute no loss.
// Index longitude inside each view, never into an adjacent view of the batch.
constexpr int bw = 32, bh = 8, halo = 5;
__device__ __constant__ float gaussian[11] = {
    .001028380123898387f,.0075987582094967365f,.036000773310661316f,.10936068743467331f,
    .21300552785396576f,.26601171493530273f,.21300552785396576f,.10936068743467331f,
    .036000773310661316f,.0075987582094967365f,.001028380123898387f
};
__device__ float signum(float e) { return (e>0)-(e<0); }
__device__ float area(const Batch &b, int y) {
    return b.latitude ? fmaxf(0.f, cosf((float(y)/b.height-.5f)*pi)) : 1.f;
}
__device__ float target(const Batch &b, int v, int c, int i) {
    return b.view[v].rgb[c*b.pixels+i] * (1.f/255);
}

// First pass: E[p], E[t], E[p²], E[t²], E[pt] -> dL/d(E[p], E[p²], E[pt]).
// Second pass: transpose filter, pixel L1 and quotient rule for radial depth.
template<bool adjoint> __global__ void loss(Batch b) {
    if (b.failed()) return;
    constexpr int inputs = adjoint ? 3 : 2;
    constexpr int moments = adjoint ? 3 : 5;
    constexpr int rows = bh+2*halo, cols = bw+2*halo;
    __shared__ float samples[inputs][rows][cols];
    __shared__ float horizontal[moments][rows][bw];
    int tx = threadIdx.x, ty = threadIdx.y, v = blockIdx.z / 3, c = blockIdx.z % 3;
    int left = blockIdx.x*bw, top = blockIdx.y*bh;
    for (int j = ty; j < rows; j += bh)
        for (int k = tx; k < cols; k += bw) {
            int x = (left+k-halo+b.width)%b.width, y = top+j-halo;
            int i = y*b.width+x;
            bool inside = y >= 0 && y < b.height;
            if constexpr (adjoint) {
                float3 d = inside ? b.partials[blockIdx.z*b.pixels+i] : make_float3(0,0,0);
                samples[0][j][k] = d.x; samples[1][j][k] = d.y; samples[2][j][k] = d.z;
            } else {
                bool valid = inside && b.mask[i];
                float pad = inside ? b.background : 0;
                samples[0][j][k] = valid ? b.output[v*b.pixels+i].c[c] : pad;
                samples[1][j][k] = valid ? target(b,v,c,i) : pad;
            }
        }
    __syncthreads();
    for (int j = ty; j < rows; j += bh) {
        float s[moments] = {};
        #pragma unroll
        for (int k = 0; k < 11; ++k) {
            float w = gaussian[k], x = samples[0][j][tx+k], y = samples[1][j][tx+k];
            s[0] += w*x; s[1] += w*y;
            if constexpr (adjoint) s[2] += w*samples[2][j][tx+k];
            else { s[2] += w*x*x; s[3] += w*y*y; s[4] += w*x*y; }
        }
        for (int l = 0; l < moments; ++l) horizontal[l][j][tx] = s[l];
    }
    __syncthreads();
    int x = left+tx, y = top+ty;
    if (x >= b.width || y >= b.height) return;
    int i = y*b.width+x, pix = v*b.pixels+i;
    float s[moments] = {};
    #pragma unroll
    for (int j = 0; j < 11; ++j)
        for (int k = 0; k < moments; ++k) s[k] += gaussian[j]*horizontal[k][ty+j][tx];
    float w = b.mask[i] ? area(b,y) / b.views : 0.f;
    float rgbWeight = w*b.invValid/3;
    if constexpr (!adjoint) {
        float u = s[0], t = s[1];
        float A = 2*u*t+.0001f, B = 2*(s[4]-u*t)+.0009f;
        float C = u*u+t*t+.0001f, D = s[2]+s[3]-u*u-t*t+.0009f;
        float g = -b.dssim*rgbWeight/(C*D);
        b.partials[blockIdx.z*b.pixels+i] = make_float3(
            g*(2*t*(B-A)-2*u*A*B*(1/C-1/D)), -2*g*A*B/D, 2*g*A);
    } else {
        const float *p = b.output[pix].c;
        float *d = b.gradient[pix].c;
        float t = target(b,v,c,i);
        d[c] = b.mask[i] ? (1-b.dssim)*rgbWeight*signum(p[c]-t)+s[0]+s[1]*p[c]+s[2]*t : 0;
        if (!c) {
            float ref = b.view[v].depth[i];
            float inv = 1.f/fmaxf(1.e-6f,p[4]);
            float depth = p[3]*inv;
            d[3] = (ref > 0 && p[4] > 0) ?
                b.depthWeight*w*signum(depth-ref)*inv/max(b.status[4+v],1u) : 0;
            d[4] = -depth*d[3];
        }
    }
}
