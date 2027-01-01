// Copyright (C) 2026 Weicong Zhang.
// SPDX-License-Identifier: GPL-3.0-or-later
// GOLD-SLAM v2 adaptation of the Fast4DGS-SLAM ERP training path.
// Uses InstantGS by Jongyoon Kim and Jungdam Won (Apache-2.0).
// See third_party/instantgs for the original license and attribution.
// The integer pixel centres, radial depth quotient, masks, objective, SH3 and
// two frozen refinement phases follow GOLD-SLAM. See docs/configuration.md.
#include "kernels.h"
#include "common/launch_graph.h"
#include "common/radix_sort.h"
#include "rasterizer/tile_schedule.cuh"
#include <algorithm>
#include <stdexcept>

namespace gold_batch {
using uint = unsigned int;
constexpr float pi = 3.141592653589793f;
constexpr int group = 32, tileSize = 128;
constexpr int blocks(int n, int threads = 128) { return (n + threads - 1) / threads; }

struct Camera {
    vec3 row[3], t;
    __device__ explicit Camera(const float *m)
        : row{{m[0],m[4],m[8]}, {m[1],m[5],m[9]}, {m[2],m[6],m[10]}}, t(m[12],m[13],m[14]) {}
    __device__ vec3 rotate(vec3 v) const { return {dot(row[0],v),dot(row[1],v),dot(row[2],v)}; }
    __device__ vec3 back(vec3 v) const { return row[0]*v.x + row[1]*v.y + row[2]*v.z; }
};
struct Splat {
    float x, y, r, a, xx, xy, yy;
    vec3 rgb;
};
struct Grad {
    float x, y, r, a, xx, xy, yy, padding;
    vec3 rgb;
    float hits;
};
struct Pixel {
    float c[5]; // R, G, B, sum(w * radius), sum(w)
};
struct Batch : Step {
    int nx, ny, tiles, pixels;
    Splat *splat;
    Grad *grad;
    Pixel *output, *gradient, *prefix;
    float3 *partials;
    uint *order, *segmentTile, *bins;
    uint2 *ranges;
    uint64_t *keys, *sorted;
    void *scratch;
    __device__ bool failed() const { return status[1] != 0; }
    __host__ __device__ int segments() const { return tiles + (capacity+31)/32; }
    __device__ float coeff(int i, int k) const { return param[2].value[k*n+i]; }
};

__device__ float horizontalDelta(const Batch &b, float dx) {
    return dx - b.width * nearbyintf(dx/b.width);
}
__device__ vec3 read3(const Group &g, int i) {
    return reinterpret_cast<const vec3 *>(g.value)[i];
}

struct Projection {
    float x, y, r, rho, sp, opacity;
    vec3 east, south, unit, ju, jv, scales;
    vec4 raw, q;
    mat3 axes;
    __device__ bool evaluate(const Batch &b, int i, const Camera &cam) {
        vec3 p = cam.rotate(read3(b.param[0], i)) + cam.t;
        r = sqrtf(dot(p,p));
        if (!(r > .2f) || !isfinite(r)) return false;
        opacity = 1.f / (1.f + expf(-b.param[3].value[i]));
        if (!(opacity >= 1.f/255)) return false;
        unit = p * (1 / r);
        float horizontal = hypotf(p.x,p.z), lon = atan2f(p.x,p.z);
        rho = fmaxf(horizontal, 1.e-4f*r);
        sp = p.y/r;
        float sl, cl;
        sincosf(lon, &sl, &cl);
        east = vec3(cl, 0, -sl);
        south = vec3(-sl*sp, horizontal/r, -cl*sp);
        ju = east * (b.width / (2*pi*rho));
        jv = south * (b.height / (pi*r));
        x = b.width * (.5f + lon/(2*pi));
        y = b.height * (.5f + atan2f(p.y,horizontal)/pi);
        // A coarse sample covers source pixel centres 2u and 2u+1.
        if (b.coarse) { x-=.25f; y-=.25f; }
        raw = reinterpret_cast<const vec4 *>(b.param[5].value)[i];
        q = activateRotation(raw);
        axes = transpose(quatToRotation(q));
        scales = activateScale(read3(b.param[4],i));
        return true;
    }
    __device__ vec3 axis(const Camera &cam, int k) const { return cam.rotate(axes[k])*scales[k]; }
};

__global__ void clear(Batch b, uint *sortHead, uint words) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (!i) b.status[0] = 0;
    if (i < b.views) {
        b.status[4+i] = 0;
        b.status[4+maxViews+i] = 0;
    }
    if (i < words) sortHead[i] = 0;
    if (i < 2*tile_schedule::kBins + 1) b.bins[i] = 0;
    if (i < b.tiles) b.ranges[i] = make_uint2(0,0);
    if (i < b.segments()) b.segmentTile[i] = ~0u;
}

template <int Rest> __global__ void project(Batch b) {
    int i = blockIdx.x*blockDim.x + threadIdx.x, v = blockIdx.y;
    if (i >= b.n || b.failed()) return;
    int j = v*b.n + i;
    b.grad[j] = Grad{0,0,0,0,0,0,0,0,vec3(0),0};
    Camera cam(b.view[v].matrix);
    Projection p;
    if (!p.evaluate(b,i,cam)) return;
    float xx = .3f, xy = 0, yy = .3f;
    for (int k = 0; k < 3; ++k) {
        vec3 a = p.axis(cam,k);
        float u = dot(p.ju,a), w = dot(p.jv,a);
        xx += u*u;
        xy += u*w;
        yy += w*w;
    }
    Splat s;
    s.x = p.x; s.y = p.y; s.r = p.r; s.a = p.opacity;
    s.rgb = vec3(.5f) + SH_C0 * read3(b.param[1],i);
    ShDirection dir(cam.back(p.unit));
    #pragma unroll
    for (int k = 0; k < Rest; ++k) {
        float basis = shRestBasis(k,dir);
        for (int c = 0; c < 3; ++c)
            s.rgb[c] += basis * b.coeff(i,3*k+c);
    }
    for (int c = 0; c < 3; ++c) s.rgb[c] = fmaxf(s.rgb[c],0.f);
    float inv = 1.f/fmaxf(1.e-8f, xx*yy - xy*xy);
    s.xx = yy*inv; s.xy = -xy*inv; s.yy = xx*inv;
    b.splat[j] = s;
    // Split the longitude interval before tiling. Even polar footprints
    // covering the entire panorama visit any given tile at most once.
    // Integer-centred pixels. Allow a margin for rounding the paired
    // exponents to half before applying the alpha threshold.
    float cutoff = 2*logf(255*s.a)+.02f;
    float rx = fminf(b.width, sqrtf(cutoff*xx));
    float ry = fminf(b.height, sqrtf(cutoff*yy));
    int low = max(0, int(ceilf(p.y-ry))), high = min(b.height-1,int(floorf(p.y+ry)));
    int a = int(ceilf(p.x-rx)), z = int(floorf(p.x+rx));
    if (low>high || a>z) return;
    int y0=low/8, y1=high/8;
    if (a>=b.width) { a-=b.width; z-=b.width; }
    if (a < 0) { a += b.width; z += b.width; }
    int x0 = a/16;
    int cols = min(b.nx, (z >= b.width ? b.nx+(z-b.width)/16 : z/16)-x0+1);
    uint count = cols*(y1-y0+1);
    uint start = atomicAdd(b.status,count);
    if (start + count > b.capacity) return;
    for (int ty = y0; ty <= y1; ++ty)
        for (int c = 0; c < cols; ++c) {
            int tx = (x0+c) % b.nx;
            int tile = (v*b.ny+ty)*b.nx+tx;
            b.keys[start++] = (uint64_t(tile)<<48) | (uint64_t(__float_as_uint(p.r)>>8)<<24) | i;
        }
}

// On overflow suppress this and all subsequent updates in the submission.
// The host retries only the unfinished suffix after growing the workspace.
__global__ void validateCount(Batch b) {
    if (b.status[0] > b.capacity) {
        b.status[1] = b.index+1;
        b.status[2] = b.status[0];
        b.status[0] = 0;
    }
}
__global__ void ranges(Batch b) {
    uint i = blockIdx.x*blockDim.x + threadIdx.x, n = b.status[0];
    if (i >= n) return;
    uint t = b.sorted[i] >> 48;
    if (!i || (b.sorted[i-1] >> 48) != t) b.ranges[t].x = i;
    if (i+1 == n || (b.sorted[i+1] >> 48) != t) b.ranges[t].y = i+1;
}
template <typename T> __device__ float exponent(const T &s, float dx, float dy) {
    return -.5f * (dx*(s.xx*dx + s.xy*dy) + dy*(s.xy*dx + s.yy*dy));
}
__device__ int row(const Batch &b, int v, uint i) {
    return v*b.n + int(b.sorted[i] & 0xffffffu);
}
__device__ int pixelIndex(const Batch &b, int tile, int &x, int &y, int &v) {
    x = tile % b.nx * 16 + threadIdx.x % 16;
    y = tile / b.nx % b.ny * 8 + threadIdx.x / 16;
    v = tile / (b.nx*b.ny);
    return (v*b.height+y)*b.width+x;
}
__device__ float alpha(float a, float density) {
    float w = fminf(.99f, a*density);
    return w >= 1.f/255 ? w : 0.f;
}

// Long lists use two blocks. Each warp fetches 32 splats, then every
// pixel visits them in depth order and records a prefix for the adjoint.
__global__ void composite(Batch b) {
    if (b.failed()) return;
    int tile = b.order[blockIdx.x], x, y, v;
    int pix = pixelIndex(b,tile,x,y,v);
    uint2 r = b.ranges[tile];
    bool heavy = r.y-r.x > 128;
    if ((!heavy && blockIdx.y) || (heavy && threadIdx.x/64 != blockIdx.y)) return;
    struct Entry { float x, y, a, xx, xy, yy, f[5]; };
    __shared__ Entry entries[tileSize];
    int lane = threadIdx.x & 31;
    auto *segment = entries + threadIdx.x - lane;
    bool inside = x < b.width && y < b.height;
    bool valid = inside && b.mask[pix-v*b.pixels];
    Pixel out{};
    float tr = valid ? 1.f : 0.f;
    for (int first = r.x; first < r.y; first += group) {
        int count = min(group, int(r.y)-first);
        __syncwarp();
        if (lane < count) {
            Splat s = b.splat[row(b,v,first+lane)];
            segment[lane] = {s.x,s.y,s.a,s.xx,s.xy,s.yy,{s.rgb.x,s.rgb.y,s.rgb.z,s.r,1.f}};
        }
        int slot = tile + r.x/group + (first-r.x)/group;
        if (threadIdx.x == 0) b.segmentTile[slot] = tile;
        Pixel checkpoint=out;
        if (tr==0.f) checkpoint.c[4]=1.f; // No gradient after early termination.
        b.prefix[size_t(slot)*tileSize+threadIdx.x] = checkpoint;
        __syncwarp();
        for (int i = 0; i < count && tr >= 1.e-4f; i += 2) {
            float h[2];
            for (int k = 0; k < 2; ++k) {
                const auto &s = segment[min(i+k,count-1)];
                h[k] = exponent(s, horizontalDelta(b,x-s.x), y-s.y);
            }
            float2 density = __half22float2(h2exp(__floats2half2_rn(h[0],h[1])));
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                if (i+k >= count || tr < 1.e-4f) continue;
                const auto &s = segment[i+k];
                float a = alpha(s.a,k ? density.y : density.x);
                if (!a) continue;
                if (tr*(1-a)<1.e-4f) { tr=0.f; break; }
                #pragma unroll
                for (int c = 0; c < 5; ++c) out.c[c] += tr*a*s.f[c];
                tr *= 1-a;
            }
        }
    }
    // GOLD exports premultiplied RGB, with no residual background term.
    // The configured background is only used to fill masked SSIM samples.
    if (inside) b.output[pix] = out;
    bool depth = valid && out.c[4] > 0 && b.view[v].depth[pix-v*b.pixels] > 0;
    uint votes = __ballot_sync(0xffffffff, depth);
    if (!lane && votes) atomicAdd(b.status+4+v, __popc(votes));
}
#include "loss.cuh"

// Reduce 12 derivatives across the warp, leaving one per lane.
__device__ void accumulate(Batch b, int j, float *g) {
    int lane = threadIdx.x & 31;
#pragma unroll
    for (int k = 0; k < 12; ++k)
        g[k] += __shfl_xor_sync(0xffffffff, g[k], 16);
#pragma unroll
    for (int d = 8; d; d >>= 1) {
#pragma unroll
        for (int k = 0; k < d; ++k) {
            float keep = (lane & d) ? g[k + d] : g[k];
            float send = (lane & d) ? g[k] : g[k + d];
            g[k] = keep + __shfl_xor_sync(0xffffffff, send, d);
        }
    }
    if (lane >= 12 || g[0] == 0)
        return;
    static_assert(sizeof(Grad) == 12 * sizeof(float));
    float previous=atomicAdd(reinterpret_cast<float *>(b.grad + j) + lane, g[0]);
    // The first positive hit already marks visibility. Reuse that atomic
    // result instead of scanning the gradient buffer a second time.
    if (b.entropy>0 && lane==11 && previous==0.f)
        atomicAdd(b.status+4+maxViews+j/b.n,1u);
}
__global__ void backward(Batch b) {
    int slot = blockIdx.x;
    uint tile = b.segmentTile[slot];
    if (tile == ~0u || b.failed())
        return;
    uint2 r = b.ranges[tile];
    int first = r.x + (slot - tile - r.x / group) * group;
    int x, y, v;
    int pix = pixelIndex(b, tile, x, y, v);
    int end = min(first + group, int(r.y));
    bool valid = x < b.width && y < b.height && b.mask[pix - v * b.pixels];
    Pixel prefix = valid ? b.prefix[size_t(slot) * tileSize + threadIdx.x] : Pixel{};
    Pixel grad = valid ? b.gradient[pix] : Pixel{};
    Pixel out = valid ? b.output[pix] : Pixel{};
    float tr = valid ? 1 - prefix.c[4] : 0;
    for (int i = first; i < end; ++i) {
        if (!__any_sync(0xffffffff, tr >= 1.e-4f))
            break;
        int j = row(b, v, i);
        const Splat &s = b.splat[j];
        float dx = horizontalDelta(b, x - s.x), dy = y - s.y;
        float h = exponent(s, dx, dy);
        float density = __half2float(hexp(__float2half(h)));
        float a = tr >= 1.e-4f ? alpha(s.a, density) : 0;
        if (tr*(1-a)<1.e-4f) { tr=0.f; a=0.f; }
        if (!__any_sync(0xffffffff, a > 0))
            continue;
        float w = tr * a;
        float f[5] = {s.rgb.x, s.rgb.y, s.rgb.z, s.r, 1.f};
        float dAlpha = 0;
#pragma unroll
        for (int k = 0; k < 5; ++k) {
            prefix.c[k] += w * f[k];
            dAlpha += grad.c[k] * (tr * f[k] - (out.c[k] - prefix.c[k]) / (1 - a));
        }
        tr *= 1 - a;
        // Clipped and inactive lanes have zero alpha derivative. For very
        // elongated splats, cancellation in the projected conic can overflow
        // the half exponential. Do not form 0 * inf in the opacity gradient.
        const bool differentiable = a > 0.f && a < .99f;
        if (!differentiable) dAlpha = 0.f;
        float g[16] = {};
        float u = s.xx * dx + s.xy * dy, l = s.xy * dx + s.yy * dy, q = a * dAlpha;
        float gu = q * u, gv = q * l;
        g[0]=gu; g[1]=gv; g[2]=w*grad.c[3];
        g[3]=differentiable ? dAlpha*density : 0.f;
        g[4]=.5f*q*u*u; g[5]=.5f*q*u*l; g[6]=.5f*q*l*l;
        for (int k=0; k<3; ++k) g[8+k]=w*grad.c[k];
        g[11]=float(w>0);
        accumulate(b,j,g);
    }
}

template <int Rest>
__device__ void projectBackward(Batch b, int i, int v, const Grad &g, float *dp) {
    Projection p;
    Camera cam(b.view[v].matrix);
    if (!p.evaluate(b,i,cam)) return;
    vec3 dJu(0), dJv(0);
    mat3 dAxes;
    for (int k = 0; k < 3; ++k) {
        vec3 a = p.axis(cam, k);
        float u = dot(p.ju, a), w = dot(p.jv, a);
        float du = 2 * (g.xx * u + g.xy * w), dw = 2 * (g.yy * w + g.xy * u);
        dJu += du * a;
        dJv += dw * a;
        dp[3 + k] += du * u + dw * w;
        dAxes[k] = cam.back(du * p.ju + dw * p.jv) * p.scales[k];
    }
    vec3 dPoint;
    {
        // Differentiate both the moving tangent frame and its radial scale.
        vec3 horiz(-p.east.z, 0, p.east.x);
        float dLon =
            -dot(dJu, horiz) * b.width / (2 * pi * p.rho) - dot(dJv, p.east) * p.sp * b.height / (pi * p.r);
        float dLat = -dot(dJv, p.unit) * b.height / (pi * p.r);
        dPoint = g.x * p.ju + g.y * p.jv + (g.r - dot(dJv, p.jv) / p.r) * p.unit +
                      (dLon / p.rho) * p.east + (dLat / p.r) * p.south - (dot(dJu, p.ju) / p.rho) * horiz;
    }
    vec3 dx = cam.back(dPoint);
    vec3 colorGrad = g.rgb;
    for (int k = 0; k < 3; ++k) {
        if (b.splat[v * b.n + i].rgb[k] <= 0)
            colorGrad[k] = 0;
        dp[11 + k] += SH_C0 * colorGrad[k];
    }
    if constexpr (Rest > 0) {
        vec3 ray = cam.back(p.unit), dRay(0);
        ShDirection dir(ray);
        #pragma unroll
        for (int j = 0; j < Rest; ++j) {
            float basis = shRestBasis(j, dir), dBasis = 0;
            for (int k = 0; k < 3; ++k) {
                int a = 14 + 3 * j + k;
                dp[a] += basis * colorGrad[k];
                dBasis += b.coeff(i, a-14) * colorGrad[k];
            }
            dRay += shRestBasis<true>(j, dir) * dBasis;
        }
        dx += (dRay - ray * dot(dRay, ray)) * (1.f / p.r);
    }
    vec4 dq = quatToRotationBackward(p.q, dAxes);
    float parallel = p.q.x * dq.x + p.q.y * dq.y + p.q.z * dq.z + p.q.w * dq.w;
    float inv = rotationInverseNorm(rotationNormSquared(p.raw));
    float rot[4] = {(dq.x - p.q.x * parallel) * inv, (dq.y - p.q.y * parallel) * inv,
                    (dq.z - p.q.z * parallel) * inv, (dq.w - p.q.w * parallel) * inv};
    dp[10] += g.a * p.opacity * (1 - p.opacity);
    for (int k=0; k<4; ++k) dp[6+k] += rot[k];
    for (int k=0; k<3; ++k) dp[k] += dx[k];
}

// Match GOLD's sparse Adam, including its uncorrected moments. Sum across
// cameras before touching any parameter shared by those cameras.
__device__ void adam(const Group &g, int j, float d) {
    float m = .9f*g.first[j] + (1.f-.9f)*d;
    float v = .999f*g.second[j] + (1.f-.999f)*d*d;
    g.first[j] = m;
    g.second[j] = v;
    g.value[j] -= g.lr*m/(sqrtf(v)+g.eps);
}
template<int Rest> __global__ void update(Batch b) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (b.failed()) return;
    bool live = false;
    float dp[14+3*Rest] = {};
    if (i<b.n) for (int v=0; v<b.views; ++v) {
        const Grad &g=b.grad[v*b.n+i];
        if (g.hits>0) {
            live = true;
            projectBackward<Rest>(b,i,v,g,dp);
        }
    }
    unsigned visible = __ballot_sync(0xffffffff, live);
    if (!(threadIdx.x&31) && visible) atomicAdd(b.status+3,__popc(visible));
    if (!live) return;
    if (b.phase != Phase::Attributes)
        for (int k=0; k<3; ++k) adam(b.param[0],3*i+k,dp[k]);
    if (b.phase == Phase::Positions) return;
    for (int k=0; k<3; ++k) {
        adam(b.param[1],3*i+k,dp[11+k]);
        adam(b.param[4],3*i+k,dp[3+k]);
    }
    for (int k=0; k<4; ++k) adam(b.param[5],4*i+k,dp[6+k]);
    // Decouple entropy from both Adam moments: v stays a measure of
    // reconstruction evidence. Protect new points during their first KF.
    const auto& opacity=b.param[3];
    float raw=opacity.value[i];
    adam(opacity,i,dp[10]);
    if (b.entropy>0 && i<b.mature) {
        float o=1.f/(1.f+expf(-raw)), inverse=0;
        for (int v=0;v<b.views;++v)
            if (b.grad[v*b.n+i].hits>0)
                inverse+=1.f/max(1u,b.status[4+maxViews+v]);
        if (o>1.e-6f && o<1.f-1.e-6f) {
            float push=b.entropy*inverse*raw*o*(1.f-o)/b.views;
            float step=push/(sqrtf(opacity.second[i])+opacity.eps);
            opacity.value[i]+=opacity.lr*fminf(.5f,fmaxf(-.5f,step));
        }
    }
    #pragma unroll
    for (int k=0; k<3*Rest; ++k) adam(b.param[2],k*b.n+i,dp[14+k]);
}

#include "probes.cuh"

static Batch bind(Step s, void *storage, size_t &bytes) {
    if (s.views<1 || s.views>maxViews || s.width<6 || s.height<1 || s.degree<0 ||
        s.degree>3 || s.n<1 || s.n>0x1000000 || s.capacity<=0 || s.capacity>radix_sort::kMaxItems)
        throw std::invalid_argument("Invalid ERP batch shape or pair capacity");
    Batch b{};
    static_cast<Step&>(b)=s;
    if (s.coarse) {
        b.width/=2;
        b.height/=2;
    }
    b.nx=blocks(b.width,16);
    b.ny=blocks(b.height,8);
    if (size_t(b.nx)*b.ny*b.views>65536)
        throw std::invalid_argument("ERP batch exceeds 16-bit tile index");
    b.tiles=b.nx*b.ny*b.views;
    b.pixels=b.width*b.height;
    bytes=0;
    auto allocate=[&](auto *&p, size_t count){
        using Ptr = std::remove_reference_t<decltype(p)>;
        p = reinterpret_cast<Ptr>(reinterpret_cast<uintptr_t>(storage)+bytes);
        bytes += (sizeof(*p)*count+255)&~size_t(255);
    };
    if(s.coarse) {
        for(int v=0;v<s.views;++v) {
            uint8_t* rgb=nullptr;
            float* depth=nullptr;
            allocate(rgb,3*b.pixels);
            allocate(depth,b.pixels);
            b.view[v]={rgb,depth,s.view[v].matrix};
        }
    }
    allocate(b.splat,b.views*b.n);
    allocate(b.grad,b.views*b.n);
    allocate(b.output,b.views*b.pixels);
    allocate(b.gradient,b.views*b.pixels);
    allocate(b.partials,3*b.views*b.pixels);
    allocate(b.order,b.tiles);
    allocate(b.ranges,b.tiles);
    allocate(b.segmentTile,b.segments());
    allocate(b.bins,2*tile_schedule::kBins+1);
    allocate(b.sorted,b.capacity);
    // Sorting and compositing are ordered on the same stream. Only sorted
    // keys survive into compositing, so the two temporary key arrays and
    // radix scratch can share the segment checkpoint region.
    const size_t base=bytes;
    allocate(b.keys,2*b.capacity);
    b.scratch=reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(storage)+bytes);
    const size_t sortEnd=bytes+radix_sort::tempBytes(b.capacity,radix_sort::passes(0,64));
    bytes=base;
    allocate(b.prefix,size_t(b.segments())*tileSize);
    bytes=std::max(bytes,sortEnd);
    return b;
}
size_t workspaceBytes(Step s) {
    size_t bytes;
    bind(s,nullptr,bytes);
    return bytes;
}

// Scratch belongs to this batch only, never to the historical cache.
struct Downsample {
    View src[maxViews];
    uint8_t* rgb[maxViews];
    float* depth[maxViews];
};
__global__ void reduceObservations(Downsample a,int w,int h) {
    int i=blockIdx.x*blockDim.x+threadIdx.x, v=blockIdx.y;
    if (i>=w*h) return;
    int j=(i/w)*4*w+(i%w)*2;
    int rgb[3]={};
    float nearZ=INFINITY, farZ=0;
    for(int k=0;k<4;++k) {
        int pos=j+(k/2)*2*w+k%2;
        for(int c=0;c<3;++c) rgb[c]+=a.src[v].rgb[c*4*w*h+pos];
        float z=a.src[v].depth[pos];
        if(z>0 && isfinite(z)) {
            nearZ=fminf(nearZ,z);
            farZ=fmaxf(farZ,z);
        }
    }
    for(int c=0;c<3;++c) a.rgb[v][c*w*h+i]=(rgb[c]+2)/4;
    // An empty cell carries no depth. Keep an actual return, never a
    // fictitious mean of background, foreground and missing measurements.
    a.depth[v][i]=farZ>0 && farZ-nearZ<=fmaxf(.05f,.02f*nearZ) ? nearZ : 0.f;
}
void launch(Step s, void *storage, cudaStream_t stream) {
    size_t bytes;
    auto b=bind(s,storage,bytes);
    auto scratch=radix_sort::bindScratch(b.scratch,b.capacity,0,64);
    auto plan=radix_sort::clearPlan(scratch);
    static thread_local launch_graph::Graph graphs[3];
    auto& graph=graphs[s.coarse ? 2 : int(s.probes!=nullptr)];
    launch_graph::List list;
    if(s.coarse) {
        Downsample a{};
        for(int v=0;v<b.views;++v) {
            a.src[v]=s.view[v];
            a.rgb[v]=const_cast<uint8_t*>(b.view[v].rgb);
            a.depth[v]=const_cast<float*>(b.view[v].depth);
        }
        list.add(reduceObservations,dim3(blocks(b.pixels),b.views),128,0u,a,b.width,b.height);
    }
    constexpr int bins=tile_schedule::kBins;
    list.add(clear, blocks(std::max({b.segments(),int(plan.lookback_offset_words),2*bins+1})),
             128,0u,b,plan.base,plan.lookback_offset_words);
    auto forward=b.degree==3 ? project<15> : b.degree==2 ? project<8> : b.degree==1 ? project<3> : project<0>;
    auto optimize=b.degree==3 ? update<15> : b.degree==2 ? update<8> : b.degree==1 ? update<3> : update<0>;
    list.add(forward,dim3(blocks(b.n),b.views),128,0u,b);
    list.add(validateCount,1,1,0u,b);
    radix_sort::record(list,scratch,b.keys,b.sorted,b.keys+b.capacity,b.capacity,b.status,0,64);
    list.add(ranges,blocks(b.capacity,256),256,0u,b);
    tile_schedule::Targets<1> target{};
    target.order_out[0]=b.order;
    int grid=blocks(b.tiles);
    list.add(tile_schedule::histogramCUDA<1>,grid,128,0u,b.tiles,target,b.ranges,b.bins);
    list.add(tile_schedule::scatterCUDA<1>,grid,128,0u,b.tiles,target,b.ranges,b.bins,b.bins+bins,b.bins+2*bins);
    list.add(composite,dim3(b.tiles,2),128,0u,b);
    dim3 image(blocks(b.width,bw),blocks(b.height,bh),3*b.views);
    list.add(loss<false>,image,dim3(bw,bh),0u,b);
    list.add(loss<true>,image,dim3(bw,bh),0u,b);
    list.add(backward,b.segments(),128,0u,b);
    if (s.probes) list.add(probeEvidence,dim3(blocks(b.n),b.views),128,0u,b);
    list.add(optimize,blocks(b.n),128,0u,b);
    requireCuda(graph.launch(list,stream),"GOLD-SLAM v2 training");
}
} // namespace gold_batch
