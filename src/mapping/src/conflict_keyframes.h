// GOLD-SLAM integration (2026-10-24); original/derived portions retain their terms.

#pragma once
#include "conflict_keyframe_policy.h"
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <map>

namespace ckf {
inline std::string mode() {
    const char* p=std::getenv("GOLD_CKF_MODE");return p ? p : "off";
}
struct Tracker {
    Policy policy;
    std::vector<torch::Tensor> indices;
    std::ofstream observations, rounds;
    Tracker() : policy(std::getenv("EXPERIMENT_RANDOM_SEED") ? std::stoul(std::getenv("EXPERIMENT_RANDOM_SEED")) : 1) {
        if(const char* p=std::getenv("GOLD_CKF_THRESHOLD"))policy.threshold=std::stod(p);
        if(const char* p=std::getenv("GOLD_CKF_PERSISTENCE"))policy.persistence=std::stoi(p);
        if(const char* p=std::getenv("GOLD_CKF_MAX_EXTRA"))policy.max_extra=std::stoi(p);
        TORCH_CHECK(policy.threshold>0 && policy.threshold<1 && policy.persistence>=2 && policy.max_extra>=0 && policy.max_extra<=14,"Invalid CKF settings");
        if(const char* output=std::getenv("COST_OUTPUT")) {
            observations.open(std::string(output)+"/ckf_observations.csv");
            rounds.open(std::string(output)+"/ckf_rounds.csv");
            observations<<"round,view,frame,valid_lidar,far_fraction,near_fraction,low_alpha_fraction,rgb_l1,depth_l1,ema,hits\n"<<std::setprecision(8);
            rounds<<"round,mode,train_count,regular_steps,total_steps,eligible,selected_eligible\n";
        }
    }
};
inline Tracker& tracker(const Dataset* dataset) {
    static std::map<const Dataset*,Tracker> trackers;return trackers.try_emplace(dataset).first->second;
}
inline std::vector<int> schedule(const std::shared_ptr<Dataset>& ds,const std::shared_ptr<GaussianModel>& pc,const std::vector<int>& original) {
    const auto m=mode();if(m=="off")return original;
    auto& t=tracker(ds.get());const int round=ds->train_cameras_.size();
    auto selected=t.policy.select(original,round,pc->optimization_recent_keyframes_,round,m);
    int eligible=0,chosen=0;
    for(int i=0;i<round;++i)eligible+=t.policy.score(i,round)>0;
    for(int i:selected)chosen+=t.policy.score(i,round)>0;
    if(t.rounds)t.rounds<<round<<','<<m<<','<<round<<','<<original.size()<<','<<selected.size()<<','<<eligible<<','<<chosen<<'\n';
    return selected;
}
inline void observe(const std::shared_ptr<Dataset>& ds,const std::shared_ptr<GaussianModel>& pc,
                    int index,const torch::Tensor& depth,const torch::Tensor& gt,
                    const torch::Tensor& transmittance,const torch::Tensor& mask,
                    const torch::Tensor& rgb_loss,const torch::Tensor& depth_loss) {
    if(mode()=="off")return;
    torch::NoGradGuard guard;
    auto& t=tracker(ds.get());const int round=ds->train_cameras_.size();
    if(index<int(t.policy.evidence.size()) && t.policy.evidence[index].last_round==round)return;
    t.indices.resize(round);
    auto& indices=t.indices[index];
    const auto& camera=ds->train_cameras_[index];
    auto ref=gt.detach().squeeze();
    if(!indices.defined()) {
        auto valid=torch::isfinite(ref)&(ref>0);
        if(camera->lidar_valid_mask_.defined()) valid &= camera->lidar_valid_mask_.to(ref.device()).to(torch::kBool).squeeze();
        if(mask.defined())valid &= mask.squeeze();
        auto options=torch::nn::functional::MaxPool2dFuncOptions(3).stride(1).padding(1);
        auto hi=torch::nn::functional::max_pool2d(torch::where(valid,ref,torch::zeros_like(ref)).unsqueeze(0).unsqueeze(0),options).squeeze();
        auto lo=-torch::nn::functional::max_pool2d(-torch::where(valid,ref,torch::full_like(ref,1e6)).unsqueeze(0).unsqueeze(0),options).squeeze();
        auto tolerance=torch::maximum(torch::full_like(ref,pc->map_extension_min_depth_gap_m_),ref*pc->map_extension_relative_depth_gap_);
        // Avoid foreground/background depth edges; pixels outside the body mask never vote.
        valid &= (hi-lo)<=2*tolerance;
        indices=torch::nonzero(valid.flatten()).squeeze(1).to(torch::kCPU);
    }
    const int count=indices.numel();double far=0,near=0,missing=0;
    if(count) {
        auto ids=indices.to(depth.device());
        auto d=depth.detach().flatten().index_select(0,ids);
        auto reference=ref.flatten().index_select(0,ids);
        auto alpha=(1-transmittance.detach()).flatten().index_select(0,ids);
        auto tolerance=torch::maximum(torch::full_like(reference,pc->map_extension_min_depth_gap_m_),reference*pc->map_extension_relative_depth_gap_);
        auto covered=torch::isfinite(d)&(d>0)&(alpha>.25);
        auto values=torch::stack({(covered&(d-reference>tolerance)).to(torch::kFloat32).mean(),
                                 (covered&(reference-d>tolerance)).to(torch::kFloat32).mean(),
                                 (~covered).to(torch::kFloat32).mean()}).cpu();
        far=values[0].item<double>();near=values[1].item<double>();missing=values[2].item<double>();
    }
    t.policy.observe(index,round,far,near,count);
    const auto& e=t.policy.evidence[index];
    if(t.observations)t.observations<<round<<','<<index<<','<<camera->frame_index_<<','<<count<<','<<far<<','<<near<<','<<missing<<','
        <<rgb_loss.detach().item<double>()<<','<<depth_loss.detach().item<double>()<<','<<e.ema<<','<<e.hits<<'\n';
}
}
