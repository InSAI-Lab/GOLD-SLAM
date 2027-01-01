// Copyright (C) 2026 Weicong Zhang.
// SPDX-License-Identifier: GPL-3.0-or-later
#include "trainer.h"
#include <c10/cuda/CUDAStream.h>
#include <cstdlib>
#include <chrono>
#include <c10/cuda/CUDAException.h>

namespace gold_batch {
int batchSize(int width, int height) {
    const char* requested=std::getenv("GOLD_BATCH_VIEWS");
    int batch=requested ? std::stoi(requested) : 0;
    TORCH_CHECK(0<=batch && batch<=maxViews,"GOLD_BATCH_VIEWS must be in [0,4]");
    if (width<6 || height<1) return 0;
    const int tiles=((width+15)/16)*((height+7)/8);
    return std::min(batch,65536/tiles);
}

Stats Trainer::train(SparseGaussianAdam& optimizer, Options opt, Phase phase,
                     const torch::Tensor& mask, const std::vector<int>& schedule,
                     const std::function<Input(int)>& fetch) {
    torch::NoGradGuard guard;
    TORCH_CHECK(mask.is_cuda() && mask.scalar_type()==torch::kBool && mask.dim()==2);
    TORCH_CHECK(opt.batch>=1 && opt.batch<=maxViews && opt.degree>=0 && opt.degree<=3);
    TORCH_CHECK(optimizer.param_groups().size()==6);
    Stats stats;
    if (schedule.empty()) return stats;
    Step s{};
    s.n=optimizer.param_groups()[0].params()[0].size(0);
    s.width=mask.size(1);
    s.height=mask.size(0);
    s.dssim=opt.dssim;
    s.depthWeight=opt.depthWeight;
    s.degree=opt.degree;
    s.phase=phase;
    s.background=opt.white ? 1.f : 0.f;
    s.latitude=opt.latitude;
    if (!valid_.defined()) {
        valid_=mask.contiguous();
        invValid_=1.f/std::max<int64_t>(1,valid_.sum().item<int64_t>());
        // At most 1 GiB of training images, even with long recordings.
        size_t slots=(size_t(1)<<30)/(size_t(7)*s.width*s.height+64);
        cache_.resize(std::max<size_t>(maxViews,std::min<size_t>(256,slots)));
    }
    TORCH_CHECK(mask.sizes()==valid_.sizes(),"Training mask changed size");
    s.invValid=invValid_;
    s.mask=valid_.data_ptr<bool>();
    probes_=torch::Tensor();
    if (opt.collectProbes)
        probes_=torch::zeros({s.n},mask.options().dtype(torch::kInt32));
    const int rest=3*((s.degree+1)*(s.degree+1)-1);
    const int widths[]={3,3,rest,1,3,4};
    torch::Tensor transposed[3], originals[3];
    for (int k=0; k<6; ++k) {
        auto& group=optimizer.param_groups()[k];
        auto& settings=static_cast<SparseGaussianAdamOptions&>(group.options());
        auto& x=group.params().at(0);
        TORCH_CHECK(x.is_contiguous() && x.device()==mask.device() &&
                    x.numel()==int64_t(s.n)*widths[k],"Invalid Gaussian group ",k);
        auto& state=optimizer.get_state()[x.unsafeGetTensorImpl()];
        if (!state.initialized)
            state={0,torch::zeros_like(x),torch::zeros_like(x),true};
        torch::Tensor buffers[]={x,state.exp_avg,state.exp_avg_sq};
        for (int j=0; j<3; ++j) {
            auto& t=buffers[j];
            TORCH_CHECK(t.is_contiguous() && t.device()==x.device() && t.sizes()==x.sizes());
            if (k==2 && rest>0 && (j==0 || phase!=Phase::Positions)) {
                originals[j]=t.view({s.n,rest});
                transposed[j]=originals[j].t().contiguous();
                t=transposed[j];
            }
        }
        s.param[k]={buffers[0].data_ptr<float>(),buffers[1].data_ptr<float>(),
                    buffers[2].data_ptr<float>(),float(settings.get_lr()),float(settings.get_eps())};
    }
    const auto stream=c10::cuda::getCurrentCUDAStream();
    auto status=torch::empty({4+2*maxViews},mask.options().dtype(torch::kInt32));
    s.status=reinterpret_cast<unsigned*>(status.data_ptr<int>());
    const int count=schedule.size();
    s.minProbeViews=opt.minProbeViews;
    s.mature=std::min(opt.mature,s.n);
    // Coarse batches only at the start of a long online schedule. Keep
    // the last full batch for probes and all incomplete batches at 1:1.
    int coarse=phase==Phase::Joint && s.width>=12 && !(s.width%2 || s.height%2)
        ? int((count/opt.batch)*opt.coarseFraction) : 0;
    if (coarse && !coarseMask_.defined()) {
        coarseMask_=valid_.view({s.height/2,2,s.width/2,2}).all(3).all(1).contiguous();
        auto validCount=coarseMask_.sum().item<int64_t>();
        coarseInvValid_=validCount ? 1.f/validCount : 0.f;
    }
    if (!coarseInvValid_) coarse=0;
    // A batch averages gradients and takes one Adam step. A configurable
    // gain compensates for fewer steps. Scale incomplete batches smoothly.
    const char* gainEnv=std::getenv("GOLD_BATCH_LR_SCALE");
    const float gain=gainEnv ? std::stof(gainEnv) : 1.f;
    TORCH_CHECK(std::isfinite(gain) && gain>0);
    auto original=s;
    int first=0;
    while (first<count) {
        s.views=std::min(opt.batch,count-first);
        s.capacity=capacity_;
        s.coarse=false;
        int64_t needed=workspaceBytes(s);
        if (first<coarse*opt.batch) {
            s.coarse=true;
            needed=std::max<int64_t>(needed,workspaceBytes(s));
        }
        if (!storage_.defined() || storage_.numel()<needed) {
            storage_=torch::Tensor();
            // Keep the large long-lived buffer separate from Torch's small
            // transient allocations. Free the previous block before growth.
            const int64_t bytes=needed+needed/16;
            const auto opts=mask.options().dtype(torch::kUInt8);
            void *memory=nullptr;
            auto code=cudaMalloc(&memory,bytes);
            if (code==cudaErrorMemoryAllocation) {
                // Torch can release cached segments and retry under pressure.
                cudaGetLastError();
                storage_=torch::empty({needed},opts);
            } else {
                C10_CUDA_CHECK(code);
                storage_=torch::from_blob(memory,{bytes},[](void *p){cudaFree(p);},opts);
            }
        }
        status.zero_();
        for (int start=first; start<count; start+=opt.batch) {
            s.views=std::min(opt.batch,count-start);
            s.index=start;
            s.coarse=start<coarse*opt.batch;
            s.mask=s.coarse ? coarseMask_.data_ptr<bool>() : original.mask;
            s.invValid=s.coarse ? coarseInvValid_ : original.invValid;
            s.entropy=phase==Phase::Joint && (start/opt.batch)%2==0 ? opt.entropy : 0.f;
            // Only one complete batch per keyframe, including on retry.
            int evidenceBatch=std::max(0,count/opt.batch-1)*opt.batch;
            s.probes=opt.collectProbes && start==evidenceBatch
                ? reinterpret_cast<unsigned*>(probes_.data_ptr<int>()) : nullptr;
            float scale=opt.batch==1 ? 1.f : 1.f+(gain-1.f)*(s.views-1)/(opt.batch-1);
            for (int k=0;k<6;++k) s.param[k].lr=original.param[k].lr*scale;
            // A hash collision may evict a view still in this same submission.
            Input active[maxViews];
            for (int v=0; v<s.views; ++v) {
                int id=schedule.at(start+v);
                TORCH_CHECK(id>=0);
                auto& slot=cache_[id%cache_.size()];
                if (slot.id!=id) {
                    auto a=fetch(id);
                    TORCH_CHECK(a.rgb.sizes()==torch::IntArrayRef({3,s.height,s.width}) &&
                                a.depth.sizes()==mask.sizes() && a.matrix.sizes()==torch::IntArrayRef({4,4}));
                    auto rgb=a.rgb.to(mask.device(),true).mul(255).round_().clamp_(0,255);
                    slot.data={rgb.to(torch::kUInt8).contiguous(),
                               a.depth.to(mask.device(),true).contiguous(),
                               a.matrix.to(mask.device(),true).contiguous()};
                    slot.id=id;
                }
                auto& a=active[v]=slot.data;
                s.view[v]={a.rgb.data_ptr<uint8_t>(),a.depth.data_ptr<float>(),a.matrix.data_ptr<float>()};
            }
            launch(s,storage_.data_ptr(),stream);
            // In latest mode, bound outstanding work to one batch. Mapping
            // publishes only the last fully committed pre-deadline snapshot.
            if (opt.deadlineNs) {
                C10_CUDA_CHECK(cudaStreamSynchronize(stream));
                auto now=std::chrono::steady_clock::now().time_since_epoch();
                if (std::chrono::duration_cast<std::chrono::nanoseconds>(now).count()>=opt.deadlineNs) {
                    stats.cancelled=true;
                    return stats;
                }
            }
        }
        // One small readback for the entire schedule. Overflow invalidates
        // the suffix on GPU before any of those updates can modify Adam.
        auto host=status.cpu();
        auto result=reinterpret_cast<const unsigned*>(host.data_ptr<int>());
        stats.visible+=result[3];
        if (!result[1]) break;
        first=int(result[1]-1);
        TORCH_CHECK(result[2]>unsigned(capacity_) && result[2]<=(1u<<28)-8192,
                    "Gaussian-tile list exceeds the supported capacity");
        capacity_=int(std::min<int64_t>((1<<28)-8192,result[2]+result[2]/4+4096));
        ++stats.retries;
    }
    if (probes_.defined() && opt.minProbeViews>1) {
        // Discard unconfirmed evidence entirely, so one dissenting view
        // cannot veto otherwise valid DAEP insertion as a duplicate.
        auto votes=at::bitwise_right_shift(probes_,28);
        probes_.masked_fill_((votes>0)&(votes<opt.minProbeViews),0);
        probes_.bitwise_and_((1<<28)-1);
    }
    if (rest && phase!=Phase::Positions)
        for (int j=0; j<3; ++j) originals[j].copy_(transposed[j].t());
    stats.updates=(count+opt.batch-1)/opt.batch;
    stats.bytes=storage_.numel();
    for (int k=0; k<6; ++k) {
        if ((phase==Phase::Positions && k!=0) || (phase==Phase::Attributes && k==0)) continue;
        auto& x=optimizer.param_groups()[k].params()[0];
        optimizer.get_state().at(x.unsafeGetTensorImpl()).step+=stats.updates;
    }
    return stats;
}

void Trainer::remapProbes(const torch::Tensor& ids) {
    if (probes_.defined()) probes_=probes_.index_select(0,ids);
}
torch::Tensor Trainer::consumeProbes(SparseGaussianAdam& optimizer, const torch::Tensor& view) {
    if (!probes_.defined() || probes_.numel()==0) return {};
    auto matrix=view.to(valid_.device(),true).contiguous();
    TORCH_CHECK(matrix.sizes()==torch::IntArrayRef({4,4}));
    Step s{};
    s.n=probes_.numel();
    s.height=valid_.size(0);
    s.width=valid_.size(1);
    s.mask=valid_.data_ptr<bool>();
    s.probes=reinterpret_cast<unsigned*>(probes_.data_ptr<int>());
    s.view[0].matrix=matrix.data_ptr<float>();
    for (int k : {0,3,4,5}) {
        const auto& p=optimizer.param_groups()[k].params().at(0);
        TORCH_CHECK(p.is_contiguous() && p.size(0)==s.n && p.device()==valid_.device());
        s.param[k].value=p.data_ptr<float>();
    }
    auto maps=torch::full({2,s.height,s.width},INFINITY,matrix.options());
    reprojectProbes(s,maps.data_ptr<float>(),c10::cuda::getCurrentCUDAStream());
    probes_=torch::Tensor();
    return maps;
}

torch::Tensor nearestMask(const torch::Tensor& pixels, const torch::Tensor& depth,
                          int w, int h, int patch, torch::Tensor eligible) {
    const int64_t n=depth.numel();
    TORCH_CHECK(patch>0 && w>0 && h>0 && depth.dim()==1 && depth.is_cuda() &&
                pixels.device()==depth.device() && pixels.sizes()==torch::IntArrayRef({n,2}));
    if (eligible.defined()) {
        TORCH_CHECK(eligible.sizes()==depth.sizes() && eligible.device()==depth.device());
        eligible=eligible.contiguous();
    }
    auto selected=torch::empty_like(depth,depth.options().dtype(torch::kBool));
    auto scratch=torch::empty({(w+patch-1)/patch,(h+patch-1)/patch},depth.options().dtype(torch::kLong));
    nearestGPU(n,w,h,patch,pixels.contiguous().data_ptr<int>(),depth.contiguous().data_ptr<float>(),
               eligible.defined()?eligible.data_ptr<bool>():nullptr,
               scratch.data_ptr(),selected.data_ptr<bool>(),c10::cuda::getCurrentCUDAStream());
    return selected;
}
torch::Tensor neighborhoods(const torch::Tensor& depth, const torch::Tensor& valid) {
    TORCH_CHECK(depth.is_cuda() && depth.dim()==2 && depth.size(1)>=2 &&
                valid.device()==depth.device() && valid.sizes()==depth.sizes());
    auto stats=torch::empty({3,depth.size(0),depth.size(1)},depth.options());
    neighborhoodGPU(depth.size(1),depth.size(0),depth.contiguous().data_ptr<float>(),
                    valid.contiguous().data_ptr<bool>(),stats.data_ptr<float>(),c10::cuda::getCurrentCUDAStream());
    return stats;
}
} // namespace gold_batch
