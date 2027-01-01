// Copyright (C) 2026 Weicong Zhang.
// SPDX-License-Identifier: GPL-3.0-or-later
// Included inside gold_batch after the ERP projection and loss definitions.
// A vote references a position on the Gaussian, never a pixel in an old view.
constexpr unsigned sampledBit=1u<<27;
__device__ vec3 lattice(const Projection& p, const Camera& cam, int k) {
    return p.unit*p.r + p.axis(cam,0)*float(k%3-1)
                      + p.axis(cam,1)*float((k/3)%3-1)
                      + p.axis(cam,2)*float(k/9-1);
}
__device__ int probePixel(const Batch& b, vec3 q) {
    if (!(dot(q,q)>.04f) || !isfinite(dot(q,q))) return -1;
    int u=int(floorf((.5f+atan2f(q.x,q.z)/(2*pi))*b.width));
    int v=int(floorf((.5f+atan2f(q.y,hypotf(q.x,q.z))/pi)*b.height));
    u=u<0?u+b.width:(u>=b.width?u-b.width:u);
    if(v<0 || v>=b.height) return -1;
    int i=v*b.width+u;
    return b.mask[i]?i:-1;
}

// Reuse the existing L1+DSSIM image gradient. The proxy for texture here
// is local contrast on the lattice. No new rendering or depth prediction.
__global__ void probeEvidence(Batch b) {
    int i=blockIdx.x*blockDim.x+threadIdx.x, v=blockIdx.y;
    if (i>=b.n || b.failed() || !(b.grad[v*b.n+i].hits>0)) return;
    Camera cam(b.view[v].matrix);
    Projection p;
    if(!p.evaluate(b,i,cam) || p.opacity<.15f) return;
    float footprint=0;
    for(int k=0;k<3;++k) {
        vec3 a=p.axis(cam,k);
        footprint=fmaxf(footprint,hypotf(dot(p.ju,a),dot(p.jv,a)));
    }
    if(footprint<.7f) return;
    float sum=0, peak=0, lo=1, hi=0;
    int count=0, best=-1;
    #pragma unroll 1
    for(int k=0;k<27;++k) {
        vec3 q=lattice(p,cam,k);
        int j=probePixel(b,q);
        if(j<0) continue;
        int idx=v*b.pixels+j;
        const auto& pix=b.output[idx];
        float r=sqrtf(dot(q,q));
        if(pix.c[4]<.6f || fabsf(pix.c[3]/pix.c[4]-r)>.1f*r) continue;
        const auto& g=b.gradient[idx];
        float energy=0, error=0, lum=0;
        for(int c=0;c<3;++c) {
            float ref=target(b,v,c,j);
            energy+=fabsf(g.c[c]);
            error+=fabsf(pix.c[c]-ref);
            lum+=ref/3;
        }
        lo=fminf(lo,lum);
        hi=fmaxf(hi,lum);
        sum+=energy;
        ++count;
        if(error>.12f && energy>peak) { peak=energy; best=k; }
    }
    if(count<9) return;
    unsigned vote=sampledBit;
    if(best>=0 && hi-lo>.06f && peak*count>1.05f*sum) vote|=1u<<best;
    // Bits 0..26 store offsets. Bit 27 means sampled. Bits 28..30
    // count supporting views, even when they chose the same offset.
    atomicOr(b.probes+i,vote);
    if (b.minProbeViews>1 && vote!=sampledBit)
        atomicAdd(b.probes+i,1u<<28);
}

// Two radial z-buffers: tested parents and high-gradient offsets. Scatter
// a 3x3 neighbourhood for subpixel drift, wrapping only in longitude.
__global__ void probeZBuffer(Batch b, float* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=b.n || !b.probes[i]) return;
    Camera cam(b.view[0].matrix);
    Projection p;
    if(!p.evaluate(b,i,cam)) return;
    unsigned bits=b.probes[i];
    while(bits) {
        int k=__ffs(bits)-1;
        bits&=bits-1;
        vec3 q=lattice(p,cam,k==27?13:k);
        int j=probePixel(b,q);
        if(j<0) continue;
        float r=sqrtf(dot(q,q));
        for(int dy=-1;dy<=1;++dy) for(int dx=-1;dx<=1;++dx) {
            int u=(j%b.width+dx+b.width)%b.width, v=j/b.width+dy;
            if(v<0 || v>=b.height || !b.mask[v*b.width+u]) continue;
            // Atomic integer order equals radial float order at positive range.
            int z=(k==27?0:b.pixels)+v*b.width+u;
            atomicMin(reinterpret_cast<unsigned*>(out+z),__float_as_uint(r));
        }
    }
}
void reprojectProbes(Step s,float* out,cudaStream_t stream) {
    Batch b{};
    static_cast<Step&>(b)=s;
    b.pixels=s.width*s.height;
    probeZBuffer<<<blocks(b.n),128,0,stream>>>(b,out);
    requireCuda(cudaGetLastError(),"ERP probe reprojection");
}
