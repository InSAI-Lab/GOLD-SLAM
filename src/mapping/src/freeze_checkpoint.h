// GOLD-SLAM integration (2026-10-24); original/derived portions retain their terms.

#pragma once
#include <torch/serialize.h>
#include "cost_timer.h"
namespace freeze_checkpoint {
inline void write(const std::shared_ptr<Dataset>& ds,const std::shared_ptr<GaussianModel>& pc) {
    const char* enabled=std::getenv("GOLD_FREEZE_CHECKPOINT");if(!enabled)return;
    torch::NoGradGuard guard;
    TORCH_CHECK(ds->equirectangular_ && !ds->dap_dense_depth_supervision_ && !pc->apply_exposure_ && pc->skybox_points_num_==0,"Unsupported checkpoint");
    TORCH_CHECK(pc->depth_visibility_lidar_strength_==0 && pc->depth_visibility_dap_strength_==0 && pc->lambda_erank_==0,"Unexpected renderer options");
    std::string dir=std::string(std::getenv("COST_OUTPUT"))+"/checkpoint";std::filesystem::create_directories(dir);
    auto begin=costNow();
    std::vector<torch::Tensor> params{pc->xyz_,pc->features_dc_,pc->features_rest_,pc->opacity_,pc->scaling_,pc->rotation_};
    torch::serialize::OutputArchive archive;
    for(int i=0;i<6;++i) {
        auto& t=params[i];TORCH_CHECK(!t.grad().defined(),"Pending gradient at checkpoint");
        auto& state=pc->sparse_optimizer_->get_state().at(t.unsafeGetTensorImpl());TORCH_CHECK(state.initialized,"Missing online Adam state");
        auto& opt=static_cast<SparseGaussianAdamOptions&>(pc->sparse_optimizer_->param_groups()[i].options());
        archive.write("p"+std::to_string(i),t.detach().cpu());
        archive.write("m"+std::to_string(i),state.exp_avg.cpu());archive.write("v"+std::to_string(i),state.exp_avg_sq.cpu());
        archive.write("step"+std::to_string(i),torch::tensor(state.step,torch::kInt64));
        archive.write("lr"+std::to_string(i),torch::tensor({opt.get_lr(),opt.get_eps()},torch::kFloat64));
    }
    auto c=ds->train_cameras_.front();
    archive.write("mask",ds->metric_mask_.cpu());
    archive.write("settings",torch::tensor({double(c->image_height_),double(c->image_width_),double(pc->sh_degree_),double(pc->white_background_),double(pc->normalize_depth_gradient_),double(pc->latitude_weighting_),pc->lambda_dssim_,pc->lambda_depth_,double(pc->optimize_depth_),double(ds->train_cameras_.size())},torch::kFloat64));
    archive.save_to(dir+"/state.pt");
    std::ofstream indices(dir+"/training_indices.csv");indices<<"view,frame\n";
    auto bg=(pc->white_background_?torch::ones({3}):torch::zeros({3})).cuda();
    int i=0;
    for(auto camera:ds->train_cameras_) {
        std::vector<torch::Tensor> data{camera->original_image_.cpu(),camera->original_depth_.cpu(),camera->world_view_transform_.cpu(),camera->full_proj_transform_.cpu(),camera->camera_center_.cpu(),torch::tensor({double(std::tan(camera->FoVx_*.5f)),double(std::tan(camera->FoVy_*.5f)),double(camera->limx_neg_),double(camera->limx_pos_),double(camera->limy_neg_),double(camera->limy_pos_)},torch::kFloat64)};
        torch::save(data,dir+"/view_"+std::to_string(i)+".pt");indices<<i<<','<<camera->frame_index_<<'\n';
        if(i==0 || i==int(ds->train_cameras_.size()/2) || i==int(ds->train_cameras_.size()-1)) {
            auto pkg=render(camera,pc,bg,false,false,1.f,true,true);
            torch::save(std::vector<torch::Tensor>{std::get<0>(pkg).cpu(),std::get<1>(pkg).cpu()},dir+"/reference_"+std::to_string(i)+".pt");
        }
        ++i;
    }
    auto end=costNow();costEvent("freeze_checkpoint_export",begin,end);
    std::ofstream meta(dir+"/manifest.json");meta<<"{\"status\":\"complete\",\"gaussians\":"<<pc->xyz_.size(0)<<",\"keyframes\":"<<i<<",\"wall_s\":"<<double(end-begin)/1e9<<",\"optimizer_state\":\"exact_online_moments_and_steps\"}\n";
    std::cout<<"[Freeze checkpoint] saved "<<i<<" KFs and exact online Adam state"<<std::endl;
}
}
