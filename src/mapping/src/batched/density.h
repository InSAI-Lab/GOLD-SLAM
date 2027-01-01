// Copyright (C) 2026 Weicong Zhang.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <torch/torch.h>
#include <limits>
#include <algorithm>

namespace gold_batch {
// Compact into the final destination. No intermediate survivor tensor,
// including for the two Adam states. New rows receive zero moments.
inline torch::Tensor appendRows(const torch::Tensor& old, const torch::Tensor& ids,
                                const torch::Tensor& incoming, bool moments=false) {
    if (!ids.defined()) {
        if (!incoming.size(0)) return old;
        return torch::cat({old,moments ? torch::zeros_like(incoming) : incoming},0);
    }
    auto shape=old.sizes().vec();
    shape[0]=ids.numel()+incoming.size(0);
    auto next=torch::empty(shape,old.options());
    auto head=next.narrow(0,0,ids.numel());
    at::index_select_out(head,old,0,ids);
    auto tail=next.narrow(0,ids.numel(),incoming.size(0));
    if (moments) tail.zero_();
    else tail.copy_(incoming);
    return next;
}

// The ERP trainer rejects any Gaussian below 1/255 before projection.
// Leave a small margin for different sigmoid implementations and protect
// both the sky and the last append. This is separate from score ranking.
inline torch::Tensor inactiveRows(const torch::Tensor& opacity, const torch::Tensor& removed,
                                  int64_t sky, int64_t mature) {
    auto inactive=(opacity < .999f/255.f) & (~removed);
    inactive.slice(0,0,sky).fill_(false);
    inactive.slice(0,mature).fill_(false);
    return inactive;
}

// The optimizer stores the second moment of the opacity *logit* gradient.
// The factor 1/2 in InstantGS Eq. 2 is constant across the ranking.
inline torch::Tensor lowImpact(const torch::Tensor& opacity, const torch::Tensor& second,
                               const torch::Tensor& removed, int64_t sky, int64_t mature,
                               int64_t budget, bool adaptive=false) {
    const int64_t n=opacity.numel();
    TORCH_CHECK(opacity.dim()==1 && second.sizes()==opacity.sizes() &&
                removed.sizes()==opacity.sizes() && sky>=0 && mature>=0 && mature<=n);
    auto chosen=torch::zeros_like(removed);
    budget=std::min({budget,mature-sky,n-1});
    if(budget<=0) return chosen;
    // The most recent append, unobserved points and geometry conflicts
    // never spend the extra budget. Do not remove opaque surfaces on a quota.
    auto score=second / (1-opacity).square().clamp_min(1e-6);
    auto valid=(opacity<.15)&(second>0)&torch::isfinite(score)&(~removed);
    valid.slice(0,0,sky).fill_(false);
    valid.slice(0,mature,n).fill_(false);
    score.masked_fill_(~valid,std::numeric_limits<float>::infinity());
    auto ranked=score.topk(budget,0,false,adaptive);
    const auto& ids=std::get<1>(ranked);
    if (adaptive) {
        // Restrict cumulative estimated damage to 20% of the cost of
        // removing an equally sized set at the marginal (last) score.
        // Keep the nominal count as a hard upper bound, never a quota.
        auto scores=std::get<0>(ranked);
        auto finite=torch::isfinite(scores);
        auto safe=torch::where(finite,scores,torch::zeros_like(scores));
        auto allowed=safe.max()*(.2f*finite.sum());
        chosen.index_copy_(0,ids,finite & (safe.cumsum(0)<=allowed));
    } else chosen.index_fill_(0,ids,true);
    return chosen & valid;
}
} // namespace gold_batch
