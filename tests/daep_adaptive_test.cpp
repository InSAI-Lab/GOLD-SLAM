#include "daep_adaptive.h"
#include "optim_utils.h"
#include <iostream>
#include <limits>

void checkState(torch::Device device) {
    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);
    daep_adaptive::State disabled;
    disabled.initialize(1, opts);
    TORCH_CHECK(!disabled.birth_frame.defined() && !disabled.residual_ema.defined(), "Disabled state allocated tensors");
    TORCH_CHECK(!disabled.updateWeights({}, {}, {}, {}, {}, {}, 0, .25, .1).defined(), "Disabled weighting is not a no-op");

    daep_adaptive::State state;
    state.options.enabled = true;
    state.initialize(1, opts);
    state.append(torch::tensor({true, true, true}, opts.dtype(torch::kBool)), 10, 1);
    auto xyz = torch::tensor({{0.f,0.f,2.f}, {0.f,0.f,2.f}, {0.f,0.f,4.f}, {0.f,0.f,2.f}}, opts);
    auto view = torch::eye(4, opts);
    auto observed = torch::full({4,8}, 2.f, opts), rendered = torch::full({4,8}, 4.f, opts);
    auto mask = torch::ones({4,8}, opts.dtype(torch::kBool));
    auto visible = torch::tensor({true, true, true, false}, opts.dtype(torch::kBool));
    auto weights = state.updateWeights(xyz, view, observed, rendered, mask, visible, 10, .25, .1);
    TORCH_CHECK(torch::allclose(weights, torch::tensor({1.f,1.2f,1.f,1.f}, opts)),
                "Ordinary, depth-inconsistent or invisible Gaussians were boosted");
    weights = state.updateWeights(xyz, view, observed, observed, mask, visible, 10, .25, .1);
    TORCH_CHECK(std::abs(weights[1].item<float>() - 1.18f) < 1e-6, "Priority did not decrease as the depth conflict disappeared");
    auto ema = state.residual_ema.clone();
    auto masked = torch::zeros_like(mask);
    weights = state.updateWeights(xyz, view, observed, rendered, masked, visible, 10, .25, .1);
    TORCH_CHECK(torch::equal(weights, torch::ones_like(weights)) && torch::equal(ema, state.residual_ema), "Invalid mask affected adaptation");
    weights = state.updateWeights(xyz, view, observed, rendered, mask, visible, 9, .25, .1);
    TORCH_CHECK(torch::equal(weights, torch::ones_like(weights)), "A view preceding birth received boosted updates");
    auto nan_depth = torch::full_like(observed, std::numeric_limits<float>::quiet_NaN());
    weights = state.updateWeights(xyz, view, nan_depth, rendered, mask, visible, 10, .25, .1);
    TORCH_CHECK(torch::equal(weights, torch::ones_like(weights)) && torch::equal(ema, state.residual_ema), "Invalid depth contaminated state");
    xyz[1][0] = std::numeric_limits<float>::quiet_NaN();
    weights = state.updateWeights(xyz, view, observed, rendered, mask, visible, 10, .25, .1);
    TORCH_CHECK(torch::isfinite(weights).all().item<bool>() && weights[1].item<float>() == 1.f, "Nonfinite center was boosted");
    auto keep = torch::tensor({true, false, true, false}, opts.dtype(torch::kBool));
    state.prune(keep);
    TORCH_CHECK(torch::equal(state.birth_frame, torch::tensor({-1,10}, opts.dtype(torch::kInt64))), "Prune lost provenance alignment");
    state.append(torch::tensor({false,true}, opts.dtype(torch::kBool)), 15, 2);
    TORCH_CHECK(torch::equal(state.birth_frame, torch::tensor({-1,10,-1,15}, opts.dtype(torch::kInt64))), "Append lost provenance alignment");
    TORCH_CHECK(state.residual_ema.numel() == 4, "EMA shape mismatch");
    state.prune(torch::zeros({4}, opts.dtype(torch::kBool)));
    state.append(torch::empty({0}, opts.dtype(torch::kBool)), 20, 0);
    TORCH_CHECK(state.birth_frame.numel() == 0, "Empty append/prune failed");
}

void checkOptimizer() {
    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    auto initial = torch::tensor({{.2f,.3f}, {.4f,.5f}, {.6f,.7f}}, opts);
    auto grad = torch::tensor({{1.f,-2.f}, {.3f,4.f}, {-5.f,.6f}}, opts);
    auto visible = torch::tensor({true,true,false}, opts.dtype(torch::kBool));
    auto raw = initial.clone(), raw_m = torch::zeros_like(raw), raw_v = torch::zeros_like(raw);
    auto off = initial.clone().requires_grad_(), identity = initial.clone().requires_grad_(), boosted = initial.clone().requires_grad_();
    SparseGaussianAdam off_opt({off}, .01, 1e-15), identity_opt({identity}, .01, 1e-15), boosted_opt({boosted}, .01, 1e-15);
    for (auto* optimizer : {&off_opt, &identity_opt, &boosted_opt}) optimizer->set_visibility_and_N(visible, 3);
    identity_opt.set_update_weights(torch::ones({3}, opts));
    boosted_opt.set_update_weights(torch::tensor({1.f,1.2f,1.2f}, opts));
    for (int step = 0; step < 3; ++step) {
        auto previous_raw = raw.clone(), previous_boosted = boosted.detach().clone();
        adamUpdate(raw, grad, raw_m, raw_v, visible, .01, .9, .999, 1e-15, 3, 2);
        for (auto* optimizer : {&off_opt, &identity_opt, &boosted_opt}) {
            optimizer->param_groups()[0].params()[0].mutable_grad() = grad.clone();
            optimizer->step();
            optimizer->zero_grad(true);
        }
        TORCH_CHECK(torch::equal(off, raw) && torch::equal(identity, raw), "Disabled or unit weighting changed original Adam updates");
        auto expected = previous_boosted + torch::tensor({1.f,1.2f,1.f}, opts).unsqueeze(1) * (raw - previous_raw);
        TORCH_CHECK(torch::allclose(boosted, expected, 1e-6, 1e-7), "Adaptive multiplier did not scale actual Adam displacement");
        auto& state = boosted_opt.get_state().at(boosted.unsafeGetTensorImpl());
        TORCH_CHECK(torch::equal(state.exp_avg, raw_m) && torch::equal(state.exp_avg_sq, raw_v), "Weighting changed Adam moments");
        TORCH_CHECK(torch::equal(boosted[2], initial[2]), "Invisible Gaussian changed");
    }
}

int main() {
    try {
        checkState(torch::kCPU);
        TORCH_CHECK(torch::cuda::is_available(), "CUDA is required to validate native sparse Adam");
        checkState(torch::kCUDA);
        checkOptimizer();
        std::cout << "DAEP adaptive CPU/CUDA behavior and original Adam equivalence passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
