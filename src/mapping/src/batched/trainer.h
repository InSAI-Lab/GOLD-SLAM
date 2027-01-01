// Copyright (C) 2026 Weicong Zhang.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "kernels.h"
#include "../optim_utils.h"
#include <functional>

namespace gold_batch {
struct Input {
    torch::Tensor rgb, depth, matrix;
};
struct Options {
    int degree, batch;
    bool white, latitude;
    float dssim, depthWeight;
    int64_t deadlineNs = 0;
    bool collectProbes = false;
    int minProbeViews = 1;
    float entropy = 0, coarseFraction = 0;
    int mature = 0;
};
struct Stats {
    bool cancelled = false;
    int updates = 0, retries = 0;
    int64_t visible = 0;
    size_t bytes = 0;
};

int batchSize(int width, int height);

// One trainer per append-only set of keyframes. Old slots are evictable,
// since CPU observations are authoritative throughout online training.
class Trainer {
public:
    explicit Trainer(int initialCapacity=65536) : capacity_(initialCapacity) {}
    Stats train(SparseGaussianAdam& optimizer, Options options, Phase phase,
                const torch::Tensor& mask, const std::vector<int>& schedule,
                const std::function<Input(int)>& fetch);
    // Evidence belongs to exactly one map generation. Prune with the same
    // permutation as the optimizer and consume it before the next append.
    void remapProbes(const torch::Tensor& ids);
    torch::Tensor consumeProbes(SparseGaussianAdam& optimizer, const torch::Tensor& view);
private:
    torch::Tensor probes_;
    struct Slot { int id = -1; Input data; };
    std::vector<Slot> cache_;
    torch::Tensor storage_, valid_, coarseMask_;
    float coarseInvValid_ = 0;
    int capacity_;
    float invValid_ = 0;
};
torch::Tensor nearestMask(const torch::Tensor& pixels, const torch::Tensor& depth,
                          int w, int h, int patch, torch::Tensor eligible={});
torch::Tensor neighborhoods(const torch::Tensor& depth, const torch::Tensor& valid);
} // namespace gold_batch
