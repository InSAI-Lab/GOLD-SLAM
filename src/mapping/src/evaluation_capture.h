// Copyright (C) 2026 Weicong Zhang.
// Developer: Weicong Zhang <2012303830@qq.com>
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "evaluation_options.h"
#include <torch/serialize.h>
#include <opencv2/imgcodecs.hpp>
#include <filesystem>
#include <fstream>
#include <iomanip>

namespace gold_evaluation {
// Only selected observations are retained. RGB is lossless PNG; LiDAR depth is sparse float32.
inline void capture(const std::shared_ptr<Dataset>& dataset, const std::shared_ptr<Camera>& camera,
                    const Params& parameters) {
    const Options options;
    if(!options.enabled() || camera->frame_index_%options.stride!=0)return;
    torch::NoGradGuard guard;
    TORCH_CHECK(dataset->equirectangular_ && !parameters.apply_exposure,"Evaluation requires ERP without exposure transforms");
    const auto folder=std::filesystem::path(std::getenv("COST_OUTPUT"))/"evaluation_inputs";
    if(!std::filesystem::exists(folder)) {
        std::filesystem::create_directories(folder);
        torch::save(std::vector<torch::Tensor>{dataset->metric_mask_.cpu(),
            torch::tensor({double(camera->image_height_),double(camera->image_width_),double(parameters.sh_degree),
                double(parameters.white_background),double(parameters.normalize_depth_gradient)},torch::kFloat64)},
            (folder/"settings.pt").string());
        std::ofstream manifest(folder/"frames.csv");manifest<<"frame_index,split,file\n";
    }
    auto png=torch::empty({0},torch::kUInt8);
    if(options.rgb()) {
        auto bytes=camera->original_image_.detach().cpu().permute({1,2,0}).mul(255).round().clamp(0,255).to(torch::kUInt8).contiguous();
        cv::Mat rgb(camera->image_height_,camera->image_width_,CV_8UC3,bytes.data_ptr<uint8_t>()),bgr;
        cv::cvtColor(rgb,bgr,cv::COLOR_RGB2BGR);
        std::vector<uint8_t> encoded;
        TORCH_CHECK(cv::imencode(".png",bgr,encoded,{cv::IMWRITE_PNG_COMPRESSION,1}),"Evaluation RGB encoding failed");
        png=torch::from_blob(encoded.data(),{int64_t(encoded.size())},torch::kUInt8).clone();
    }
    auto indices=torch::empty({0},torch::kInt64), depths=torch::empty({0},torch::kFloat32);
    if(options.depth) {
        auto depth=camera->diagnostic_depth_.detach().cpu().flatten();
        auto valid=camera->lidar_valid_mask_.cpu().flatten().to(torch::kBool)&torch::isfinite(depth)&(depth>0);
        indices=torch::nonzero(valid).flatten();depths=depth.index_select(0,indices);
    }
    std::vector<torch::Tensor> sample{png,indices,depths,camera->world_view_transform_.cpu(),
        camera->full_proj_transform_.cpu(),camera->camera_center_.cpu(),
        torch::tensor({double(std::tan(camera->FoVx_*.5f)),double(std::tan(camera->FoVy_*.5f)),
            double(camera->limx_neg_),double(camera->limx_pos_),double(camera->limy_neg_),double(camera->limy_pos_)},torch::kFloat64)};
    const auto name="frame_"+std::to_string(camera->frame_index_)+".pt";
    torch::save(sample,(folder/name).string());
    std::ofstream manifest(folder/"frames.csv",std::ios::app);
    manifest<<camera->frame_index_<<','<<(dataset->is_keyframe_current_?"train":"test")<<','<<name<<'\n';
    TORCH_CHECK(manifest,"Evaluation manifest write failed");
}

inline void saveOnlineMap(const std::shared_ptr<GaussianModel>& model) {
    const Options options;
    if(!options.enabled() || (!options.online && std::getenv("GOLD_FREEZE_CHECKPOINT")))return;
    torch::NoGradGuard guard;
    const auto file=std::filesystem::path(std::getenv("COST_OUTPUT"))/"evaluation_inputs/model.bin";
    std::ofstream stream(file,std::ios::binary);
    const int64_t count=model->xyz_.size(0);stream.write(reinterpret_cast<const char*>(&count),sizeof(count));
    for(auto parameter:{model->xyz_,model->features_dc_,model->features_rest_,model->opacity_,model->scaling_,model->rotation_}) {
        auto cpu=parameter.detach().cpu().contiguous();stream.write(static_cast<const char*>(cpu.data_ptr()),cpu.nbytes());
    }
    stream.close();TORCH_CHECK(stream,"Evaluation model snapshot failed");
}
}
