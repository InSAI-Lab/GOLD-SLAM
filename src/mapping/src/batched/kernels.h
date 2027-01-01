// Copyright (C) 2026 Weicong Zhang.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>

namespace gold_batch {
constexpr int maxViews = 4;
enum class Phase { Joint, Attributes, Positions };
struct Group {
    float *value, *first, *second;
    float lr, eps;
};
struct View {
    const uint8_t *rgb;
    const float *depth, *matrix;
};
struct Step {
    int n, degree, width, height, views, capacity, index;
    float background, dssim, depthWeight, invValid;
    bool latitude, coarse;
    float entropy;
    int mature, minProbeViews;
    Phase phase;
    Group param[6]; // xyz, DC, higher SH, opacity logit, log scales, quaternion
    View view[maxViews];
    const bool *mask;
    unsigned *probes; // optional, one 27-bit lattice and a coverage bit per Gaussian
    unsigned *status; // pair count, first failed batch+1, required capacity, visible, depth counts, entropy counts
};

void reprojectProbes(Step s, float *out, cudaStream_t stream);
size_t workspaceBytes(Step step);
void launch(Step step, void *storage, cudaStream_t stream);

// Nearest sample per pixel or per LiDAR patch, stable by source index.
void nearestGPU(int n, int w, int h, int patch, const int *pixels, const float *depth,
                const bool *eligible, void *scratch, bool *selected, cudaStream_t stream);
void neighborhoodGPU(int w, int h, const float *depth, const bool *valid,
                     float *statistics, cudaStream_t stream);
} // namespace gold_batch
