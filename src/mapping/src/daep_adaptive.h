#pragma once

#include <torch/torch.h>
#include <cmath>
#include <stdexcept>

namespace daep_adaptive {
struct Options {
    bool enabled = false;
    double initial_opacity = 0.12;
    double initial_scale_multiplier = 1.1;
    double max_update_multiplier = 1.2;
    double ema_decay = 0.9;

    void validate() const {
        if (!std::isfinite(initial_opacity) || initial_opacity < 0.1 || initial_opacity >= 1.0)
            throw std::invalid_argument("daep_adaptive.initial_opacity must be in [0.1,1)");
        if (!std::isfinite(initial_scale_multiplier) || initial_scale_multiplier < 1.0)
            throw std::invalid_argument("daep_adaptive.initial_scale_multiplier must be finite and >= 1");
        if (!std::isfinite(max_update_multiplier) || max_update_multiplier < 1.0)
            throw std::invalid_argument("daep_adaptive.max_update_multiplier must be finite and >= 1");
        if (!std::isfinite(ema_decay) || ema_decay < 0.0 || ema_decay >= 1.0)
            throw std::invalid_argument("daep_adaptive.ema_decay must be in [0,1)");
    }
};

struct State {
    Options options;
    torch::Tensor birth_frame;
    torch::Tensor residual_ema;

    void initialize(int64_t n, const torch::TensorOptions& tensor_options) {
        if (!options.enabled) return;
        birth_frame = torch::full({n}, -1, tensor_options.dtype(torch::kInt64).requires_grad(false));
        residual_ema = torch::zeros({n}, tensor_options.dtype(torch::kFloat32).requires_grad(false));
    }

    void append(const torch::Tensor& rescued, int64_t frame, int64_t previous_count) {
        if (!options.enabled) return;
        torch::NoGradGuard guard;
        TORCH_CHECK(birth_frame.defined() && birth_frame.numel() == previous_count,
                    "DAEP adaptive append metadata mismatch");
        auto births = torch::where(rescued, torch::full_like(rescued, frame, torch::kInt64),
                                   torch::full_like(rescued, -1, torch::kInt64));
        birth_frame = torch::cat({birth_frame, births});
        residual_ema = torch::cat({residual_ema, rescued.to(torch::kFloat32)});
    }

    void prune(const torch::Tensor& keep) {
        if (!options.enabled) return;
        TORCH_CHECK(birth_frame.defined() && birth_frame.numel() == keep.numel(),
                    "DAEP adaptive prune metadata mismatch");
        birth_frame = birth_frame.index({keep}).contiguous();
        residual_ema = residual_ema.index({keep}).contiguous();
    }

    torch::Tensor updateWeights(const torch::Tensor& xyz, const torch::Tensor& world_view,
        const torch::Tensor& observed_depth, const torch::Tensor& rendered_depth,
        const torch::Tensor& image_mask, const torch::Tensor& visible, int64_t frame,
        double absolute_gap, double relative_gap) {
        if (!options.enabled) return {};
        torch::NoGradGuard guard;
        TORCH_CHECK(birth_frame.defined() && birth_frame.numel() == xyz.size(0),
                    "DAEP adaptive optimization metadata mismatch");
        auto weights = torch::ones_like(residual_ema);
        auto ids = torch::nonzero(visible & (birth_frame >= 0) & (birth_frame <= frame)).squeeze(1);
        if (ids.numel() == 0) return weights;
        const auto H = observed_depth.size(-2), W = observed_depth.size(-1);
        auto points = xyz.detach().index_select(0, ids);
        auto hom = torch::cat({points, torch::ones({ids.numel(), 1}, points.options())}, 1);
        auto camera = hom.matmul(world_view).slice(1, 0, 3);
        auto finite = torch::isfinite(camera).all(1);
        camera = torch::where(torch::isfinite(camera), camera, torch::zeros_like(camera));
        auto x = camera.select(1, 0), y = camera.select(1, 1), z = camera.select(1, 2);
        auto radius = camera.norm(2, 1);
        auto u = torch::remainder((torch::atan2(x, z) / (2 * M_PI) + 0.5) * W, W)
                     .to(torch::kInt64).clamp(0, W - 1);
        auto v = ((torch::atan2(y, torch::sqrt(x*x + z*z)) / M_PI + 0.5) * H)
                     .to(torch::kInt64).clamp(0, H - 1);
        auto pixels = v * W + u;
        auto reference = observed_depth.detach().flatten().index_select(0, pixels);
        auto rendered = rendered_depth.detach().flatten().index_select(0, pixels);
        auto tolerance = torch::maximum(torch::full_like(reference, absolute_gap),
                                        relative_gap * reference).clamp_min(1e-6);
        auto valid = finite & (radius > 0) & torch::isfinite(reference) & (reference > 0)
                   & torch::isfinite(rendered) & (rendered > 0)
                   & ((radius - reference).abs() <= tolerance);
        if (image_mask.defined())
            valid &= image_mask.flatten().index_select(0, pixels).to(torch::kBool);
        auto residual = torch::where(valid, ((rendered - reference) / tolerance).clamp(0, 1),
                                      torch::zeros_like(reference));
        auto previous = residual_ema.index_select(0, ids);
        auto next = torch::where(valid, options.ema_decay * previous
                              + (1 - options.ema_decay) * residual, previous);
        residual_ema.index_copy_(0, ids, next);
        auto priority = torch::where(valid, 1 + (options.max_update_multiplier - 1) * next,
                                     torch::ones_like(next));
        weights.index_copy_(0, ids, priority);
        return weights;
    }
};
}
