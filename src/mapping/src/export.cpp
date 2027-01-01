// SPDX-License-Identifier: GPL-3.0-or-later

// Final model, native camera and sparse preview export.
#include "gaussian.h"
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <cstdlib>

void qualityBudget603(const std::shared_ptr<Dataset>&, std::shared_ptr<GaussianModel>&);
namespace {
void rgb(const std::filesystem::path& p, const torch::Tensor& image) {
    auto t=image.detach().to(torch::kCPU).permute({1,2,0}).mul(255).clamp(0,255).to(torch::kUInt8).contiguous();
    cv::Mat m(t.size(0),t.size(1),CV_8UC3,t.data_ptr<uint8_t>()), b;
    cv::cvtColor(m,b,cv::COLOR_RGB2BGR);
    if(!cv::imwrite(p.string(),b)) throw std::runtime_error("Preview RGB write failed");
}
void gray(const std::filesystem::path& p, const torch::Tensor& image) {
    auto t=image.detach().to(torch::kCPU).squeeze().mul(255).clamp(0,255).to(torch::kUInt8).contiguous();
    cv::Mat m(t.size(0),t.size(1),CV_8UC1,t.data_ptr<uint8_t>());
    if(!cv::imwrite(p.string(),m)) throw std::runtime_error("Preview mask write failed");
}
}

void exportNativeCameras(const std::shared_ptr<Dataset>& ds, int completed_frames) {
        torch::NoGradGuard guard;
        const auto output=std::filesystem::path(std::getenv("COST_OUTPUT"));
        std::ofstream views(output/"native_views.bin",std::ios::binary);
        auto cameras=ds->train_cameras_; cameras.insert(cameras.end(),ds->test_cameras_.begin(),ds->test_cameras_.end());
        if(completed_frames>=0)cameras.erase(std::remove_if(cameras.begin(),cameras.end(),[&](const auto& c){return c->frame_index_>=completed_frames;}),cameras.end());
        std::sort(cameras.begin(),cameras.end(),[](const auto& a,const auto& b){return a->frame_index_<b->frame_index_;});
        const int32_t header[3]={static_cast<int32_t>(cameras.size()),static_cast<int32_t>(ds->metric_mask_.size(1)),static_cast<int32_t>(ds->metric_mask_.size(0))};
        views.write(reinterpret_cast<const char*>(header),sizeof(header));
        std::ofstream indices(output/"native_view_indices.csv");
        indices<<"index\n";
        for(const auto& c:cameras) {
            auto matrix=c->world_view_transform_.detach().to(torch::kCPU).contiguous();
            auto eye=c->camera_center_.detach().to(torch::kCPU).contiguous();
            views.write(reinterpret_cast<const char*>(matrix.data_ptr<float>()),16*sizeof(float));
            views.write(reinterpret_cast<const char*>(matrix.data_ptr<float>()),16*sizeof(float));
            views.write(reinterpret_cast<const char*>(eye.data_ptr<float>()),3*sizeof(float));
            const float tangent[2]={1,1};
            views.write(reinterpret_cast<const char*>(tangent),sizeof(tangent));
            indices<<c->frame_index_<<'\n';
        }
        if(!views || !indices)throw std::runtime_error("Final camera export failed");
}

void exportFinalMap(const std::shared_ptr<Dataset>& ds, std::shared_ptr<GaussianModel>& pc) {
    {
        torch::NoGradGuard guard;
        const auto output=std::filesystem::path(std::getenv("COST_OUTPUT"));
        pc->sparse_optimizer_.reset();
        pc->exposure_optimizer_.reset();
        if(!std::getenv("GOLD_FREEZE_CHECKPOINT") || std::getenv("GOLD_SAVE_INTERMEDIATES"))
            pc->saveMap((output/"raw").string());
        exportNativeCameras(ds,-1);
    }

    if(!std::getenv("ODGS_ABLATION_PREVIEWS")) return;
    if(std::getenv("GOLD_FREEZE_CHECKPOINT")) return; // Refiner exports the final previews.
    torch::NoGradGuard guard;
    const std::filesystem::path root=std::filesystem::path(std::getenv("COST_OUTPUT"))/"previews";
    std::filesystem::create_directories(root);
    auto bg=(pc->white_background_?torch::ones({3}):torch::zeros({3})).cuda();
    auto mask=ds->metric_mask_.to(torch::kCUDA).to(torch::kBool);
    gray(root/"valid_mask.png",mask.to(torch::kFloat32));
    std::ofstream records(root/"frames.csv");
    records<<"frame,frame_index,split,mean_alpha,alpha_lt_0_1_fraction,alpha_lt_0_5_fraction,lidar_support_fraction\n"<<std::setprecision(10);
    for(int split=0;split<2;++split) {
        const auto& cameras=split?ds->test_cameras_:ds->train_cameras_;
        for(auto c:cameras) {
            // A short online run still exports its last trained view.
            const bool last_train = !split && c==cameras.back();
            int stride=std::getenv("GOLD_PREVIEW_STRIDE")?std::stoi(std::getenv("GOLD_PREVIEW_STRIDE")):100;
            if(c->frame_index_<0 || (!last_train && (c->frame_index_+1)%stride!=0))continue;
            if(split)c->reloadObservations();
            auto pkg=render(c,pc,bg,pc->apply_exposure_,false,1.f,false);
            auto im=std::get<0>(pkg).clamp(0,1);
            auto alpha=(1-std::get<2>(pkg)).squeeze().clamp(0,1);
            auto gt=c->original_image_.cuda().clamp(0,1);
            auto lidar=(c->original_depth_.cuda().squeeze()>0)&mask;
            auto dir=root/std::filesystem::path(c->image_name_).stem();
            std::filesystem::create_directories(dir);
            rgb(dir/"render.png",im);rgb(dir/"gt.png",gt);
            gray(dir/"alpha.png",alpha);gray(dir/"lidar_support.png",lidar.to(torch::kFloat32));
            auto a=alpha.masked_select(mask);
            records<<c->image_name_<<','<<c->frame_index_<<','<<(split?"test":"train")<<','
                <<a.mean().item<double>()<<','<<(a<0.1).to(torch::kFloat32).mean().item<double>()<<','
                <<(a<0.5).to(torch::kFloat32).mean().item<double>()<<','
                <<lidar.masked_select(mask).to(torch::kFloat32).mean().item<double>()<<'\n';
            records.flush();
            if(split)c->releaseObservations();
        }
    }
    std::ofstream(root/"complete.txt")<<"Final map; original metrics completed before preview export.\n";
}
