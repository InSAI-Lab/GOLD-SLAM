// Copyright (C) 2026 Weicong Zhang.
// SPDX-License-Identifier: GPL-3.0-or-later
#include "batched/trainer.h"
#include "batched/density.h"
#include "loss_utils.h"
#include "depth_loss.h"
#include <iostream>
#include <cmath>

namespace {
using torch::Tensor;
using namespace gold_batch;
auto gpu = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32);

void selection() {
    auto xy=torch::tensor({{0,0},{0,0},{1,1},{3,1},{0,0},{-1,0},{1,3},{4,0}},
                          gpu.dtype(torch::kInt));
    auto z=torch::tensor({2.f,1.f,.5f,.3f,1.f,.2f,-1.f,.2f},gpu);
    auto mask=nearestMask(xy,z,4,3,1);
    TORCH_CHECK(torch::equal(torch::nonzero(mask).flatten().cpu(),torch::tensor({1,2,3},torch::kLong)));
    auto patch=nearestMask(xy,z,4,3,2,mask);
    TORCH_CHECK(torch::equal(torch::nonzero(patch).flatten().cpu(),torch::tensor({2,3},torch::kLong)));
    mask[2]=false;
    TORCH_CHECK(nearestMask(xy,z,4,3,2,mask)[1].item<bool>());
    auto depth=torch::arange(63,gpu).reshape({7,9});
    auto valid=(depth.fmod(3)!=1);
    auto fields=neighborhoods(depth,valid).cpu();
    for(int y=0;y<7;++y) for(int x=0;x<9;++x) {
        float lo=1.e8f,hi=0,n=0;
        for(int dy=-2;dy<=2;++dy) for(int dx=-2;dx<=2;++dx) {
            if (y+dy<0 || y+dy>=7) continue;
            int j=(y+dy)*9+(x+dx+9)%9;
            if (j%3==1) continue;
            lo=std::min(lo,float(j));hi=std::max(hi,float(j));++n;
        }
        TORCH_CHECK(fields[0][y][x].item<float>()==lo && fields[1][y][x].item<float>()==hi &&
                    fields[2][y][x].item<float>()==n,"Invalid periodic support");
    }
}

// Two overlapping splats at the optical axis. An independent tensor
// implementation checks the masked photometric and radial-depth gradients.
std::vector<Tensor> scene(int degree) {
    int rest=(degree+1)*(degree+1)-1;
    return {torch::tensor({{0.f,0.f,2.f},{0.f,0.f,3.f}},gpu),
            torch::tensor({{.1f,.2f,-.2f},{.3f,-.1f,.2f}},gpu).view({2,1,3}),
            torch::zeros({2,rest,3},gpu),torch::tensor({-.3f,.4f},gpu).view({2,1}),
            torch::full({2,3},std::log(.37f),gpu),
            torch::tensor({{1.f,0.f,0.f,0.f},{1.f,0.f,0.f,0.f}},gpu)};
}
std::vector<Tensor> train(int cap,int degree,std::vector<int> order,int batch,
                          Phase phase=Phase::Joint, bool overflow=false) {
    auto p=scene(degree);
    SparseGaussianAdam adam({p[0]},.001,1.e-12);
    for(int i=1;i<6;++i) adam.add_param_group(torch::optim::OptimizerParamGroup({p[i]}));
    auto mask=torch::ones({32,64},gpu.dtype(torch::kBool));
    mask[14][30]=false;
    auto view=[](int id) {
        auto matrix=torch::eye(4,gpu);
        if(id==1) { matrix[0][0]=-1;matrix[2][2]=-1; } // ERP seam
        if(id==2) matrix[3][2]=-1.65f; // very close, spans more than eight tiles
        return Input{torch::full({3,32,64},(id==1?64.f:160.f)/255,gpu),
                     torch::full({32,64},1.2f,gpu),matrix};
    };
    Trainer runner(cap);
    auto s=runner.train(adam,{degree,batch,true,true,.2f,.015f},phase,mask,order,view);
    TORCH_CHECK(s.updates==(order.size()+batch-1)/batch && (s.retries>0)==overflow);
    std::vector<Tensor> result;
    for (int i=0; i<6; ++i) {
        auto& state=adam.get_state().at(p[i].unsafeGetTensorImpl());
        bool frozen=(phase==Phase::Attributes&&i==0)||(phase==Phase::Positions&&i!=0);
        TORCH_CHECK(state.step==(frozen?0:s.updates));
        if(frozen) TORCH_CHECK(torch::equal(p[i],scene(degree)[i]) && !state.exp_avg.count_nonzero().item<int>());
        result.push_back(state.exp_avg/(1.f-.9f));
    }
    return result;
}
void storage() {
    auto ids=torch::tensor({0,3,5},gpu.dtype(torch::kLong));
    for(int cols:{0,1,3,45}) {
        auto old=torch::rand({7,cols},gpu);
        for(int n:{0,3}) {
            auto seed=torch::rand({n,cols},gpu);
            for (bool moments:{false,true}) {
                auto expected=torch::cat({old.index_select(0,ids),moments?torch::zeros_like(seed):seed});
                auto out=appendRows(old,ids,seed,moments);
                TORCH_CHECK(torch::equal(expected,out) && out.is_contiguous());
                TORCH_CHECK(torch::equal(appendRows(old,{},seed,moments),
                            torch::cat({old,moments?torch::zeros_like(seed):seed})));
            }
        }
    }
    auto prob=torch::tensor({0.f,.002f,.003f,1.f/255,.1f,.001f},gpu);
    auto excluded=torch::zeros_like(prob,gpu.dtype(torch::kBool));
    excluded[2]=true;
    auto inactive=inactiveRows(prob,excluded,1,5);
    TORCH_CHECK(torch::equal(torch::nonzero(inactive).flatten().cpu(),torch::tensor({1},torch::kLong)));
    auto opacity=torch::full({6},.04f,gpu);
    auto score=torch::tensor({.01f,.02f,.2f,.9f,1.f,10.f},gpu);
    auto flagged=torch::zeros_like(opacity,gpu.dtype(torch::kBool));
    auto chosen=lowImpact(opacity,score,flagged,0,6,5,true);
    TORCH_CHECK(torch::equal(torch::nonzero(chosen).flatten().cpu(),
                             torch::tensor({0,1,2},torch::kLong)));
    flagged.fill_(true);
    TORCH_CHECK(!lowImpact(opacity,score,flagged,0,6,5,true).any().item<bool>());
}
void onlineOptions() {
    auto run=[](float weight,int mature,int cap,float coarse,int steps) {
        auto p=scene(0);
        SparseGaussianAdam adam({p[0]},.001,1.e-12);
        for(int i=1;i<6;++i) adam.add_param_group(torch::optim::OptimizerParamGroup({p[i]}));
        auto mask=torch::ones({32,64},gpu.dtype(torch::kBool));
        mask[14][30]=false;
        auto fetch=[](int) {
            auto depth=torch::zeros({32,64},gpu);
            depth[16][32]=2.f; depth[16][33]=20.f;
            return Input{torch::full({3,32,64},.4f,gpu),depth,torch::eye(4,gpu)};
        };
        Trainer runner(cap);
        auto s=runner.train(adam,{0,2,true,true,.2f,.015f,0,false,1,weight,coarse,mature},
                          Phase::Joint,mask,std::vector<int>(steps*2,0),fetch);
        TORCH_CHECK(s.updates==steps && (s.retries>0)==(cap==1));
        return std::vector<Tensor>{p[3].clone(),adam.get_state().at(p[3].unsafeGetTensorImpl()).exp_avg_sq.clone()};
    };
    auto base=run(0,2,512,0,1), reg=run(.03f,2,512,0,1), fresh=run(.03f,0,512,0,1);
    TORCH_CHECK(torch::equal(base[0],fresh[0]));
    TORCH_CHECK(reg[0][0].item<float>()<base[0][0].item<float>() &&
                reg[0][1].item<float>()>base[0][1].item<float>());
    TORCH_CHECK(torch::allclose(base[1],reg[1],1.e-4,1.e-10));
    auto retry=run(.03f,2,1,.5f,4), direct=run(.03f,2,512,.5f,4);
    TORCH_CHECK(torch::allclose(retry[0],direct[0],1.e-4,1.e-6));
}
void density() {
    auto alpha=torch::tensor({.02f,.01f,.14f,.04f,.05f,.9f,.05f,.01f},gpu);
    auto v=torch::tensor({.01f,0.f,.9f,1.f,.1f,.01f,NAN,.01f},gpu);
    auto removed=torch::zeros_like(alpha,gpu.dtype(torch::kBool));
    removed[4]=true;
    // The denominator makes #3 cheaper to remove than #2 despite higher v.
    auto ids=[&](int limit) {
        return torch::nonzero(lowImpact(alpha,v,removed,1,7,limit)).flatten().cpu();
    };
    TORCH_CHECK(torch::equal(ids(1),torch::tensor({3},torch::kLong)));
    TORCH_CHECK(torch::equal(ids(7),torch::tensor({2,3},torch::kLong)));
    TORCH_CHECK(!ids(0).numel());
}

void probeVotes(int required, int supporting) {
    auto p=scene(0);
    p[3].fill_(5.f);
    // A high-contrast edge on a thin, well covered surface.
    p[0][1][2]=2.04f;
    p[4].fill_(std::log(.44f));
    p[4].select(1,2).fill_(std::log(.02f));
    SparseGaussianAdam adam({p[0]},.001,1.e-12);
    for(int i=1;i<6;++i) adam.add_param_group(torch::optim::OptimizerParamGroup({p[i]}));
    auto mask=torch::ones({32,64},gpu.dtype(torch::kBool));
    mask[16][1]=false;
    auto matrix=torch::eye(4,gpu);
    Trainer runner(1);
    auto stats=runner.train(adam,{0,4,false,false,.2f,0.f,0,true,required},Phase::Joint,mask,{0,1,2,3,4},
        [&](int id) {
            auto rgb=torch::zeros({3,32,64},gpu);
            if (id<supporting) rgb.slice(2,33,64).fill_(1.f);
            return Input{rgb,torch::zeros({32,64},gpu),matrix};
        });
    TORCH_CHECK(stats.retries>0);
    auto keep=torch::zeros({1},gpu.dtype(torch::kLong));
    runner.remapProbes(keep);
    for(auto& group:adam.param_groups()) group.params()[0]=group.params()[0].index_select(0,keep);
    matrix[0][0]=-1; matrix[2][2]=-1;
    auto m=runner.consumeProbes(adam,matrix);
    if (supporting<required) {
        TORCH_CHECK(!torch::isfinite(m).any().item<bool>(),
                    "An unconfirmed parent must fall back to the original DAEP rule");
        return;
    }
    std::cout<<"Probe supports "<<torch::isfinite(m[0]).sum().item<int>()<<" "<<torch::isfinite(m[1]).sum().item<int>()<<std::endl;
    TORCH_CHECK(torch::isfinite(m[0]).any().item<bool>(),"No visible lattice");
    TORCH_CHECK(torch::isfinite(m[1]).any().item<bool>(),"High gradient failed to reopen detail");
    TORCH_CHECK(!torch::isfinite(m.select(1,16).select(1,1)).any().item<bool>());
    TORCH_CHECK(!runner.consumeProbes(adam,matrix).defined(),"Reused stale lattice");
}

void gradients() {
    auto g=train(512,0,{0},1);
    auto p=scene(0);
    for(auto& x:p) x.requires_grad_(true);
    auto mask=torch::ones({32,64},gpu.dtype(torch::kBool));
    mask[14][30]=false;
    auto lat=loss_utils::latitude_weights(32,64,gpu);
    auto x=torch::arange(64,gpu).view({1,64})-32;
    auto y=torch::arange(32,gpu).view({32,1})-16;
    auto tr=torch::ones({32,64},gpu), rgb=torch::zeros({3,32,64},gpu), d=torch::zeros_like(tr);
    for(int i=0;i<2;++i) {
        Tensor z=p[0][i][2], sigma=p[4][i].exp()*(32./M_PI)/z;
        auto variance=sigma.square()+.3;
        auto a=p[3][i].sigmoid()*torch::exp(-.5*(x.square()/variance[0]+y.square()/variance[1]));
        a=torch::where(a>=1.f/255,a,torch::zeros_like(a));
        auto w=tr*a;
        rgb=rgb+w*(.5+.282094791773878f*p[1][i].view({3,1,1}));
        d=d+w*z;
        tr=tr*(1-a);
    }
    d=d/(1-tr).clamp_min(1.e-6);
    auto target=torch::full_like(rgb,160.f/255);
    auto l1=loss_utils::weighted_l1_loss(rgb,target,lat,mask);
    auto padding=torch::ones_like(rgb);
    auto ssim=loss_utils::fused_ssim_erp(torch::where(mask,rgb,padding).unsqueeze(0),
                        torch::where(mask,target,padding).unsqueeze(0),mask,lat);
    auto loss=.8*l1+.2*(1-ssim)+.015*loss_utils::maskedDepthL1(d,torch::full_like(d,1.2),mask&(d>0),lat);
    loss.backward();
    for(int k:{0,1,3,4}) {
        Tensor actual=g[k], expected=p[k].grad();
        // This reference fixes each centre's direction, so only z is differentiated.
        if (k==0) { actual=actual.select(1,2);expected=expected.select(1,2); }
        double relative=(actual-expected).norm().item<double>()/expected.norm().item<double>();
        std::cout<<"gradient group "<<k<<" relative error "<<relative<<std::endl;
        TORCH_CHECK(std::isfinite(relative) && relative<.02);
    }
}
// Extreme axis ratios can lose the short axis in the projected FP32
// covariance. Neither masked lanes nor saturated pixels may poison Adam.
void elongatedSplats() {
    constexpr int n=512;
    auto p=scene(0);
    for(auto &t:p) t=t.repeat_interleave(n/2,0);
    auto idx=torch::arange(n,gpu);
    auto angle=torch::atan((idx.fmod(8)+1.f)/4.f)*.5f;
    p[5].select(1,0).copy_(torch::cos(angle));
    p[5].select(1,3).copy_(torch::sin(angle));
    p[4].select(1,0).copy_(6.3f+idx*.008f);
    p[3].fill_(-4.f);
    SparseGaussianAdam adam({p[0]},.001,1.e-12);
    for(int i=1;i<6;++i) adam.add_param_group(torch::optim::OptimizerParamGroup({p[i]}));
    auto mask=torch::ones({32,64},gpu.dtype(torch::kBool));
    mask.select(1,35).fill_(false);
    Trainer runner(32768);
    runner.train(adam,{0,1,true,true,.2f,.015f},Phase::Joint,mask,{0},[](int){
        return Input{torch::full({3,32,64},.75f,gpu),torch::full({32,64},2.f,gpu),torch::eye(4,gpu)};
    });
    for(int i=0;i<6;++i) {
        auto& state=adam.get_state().at(p[i].unsafeGetTensorImpl());
        TORCH_CHECK(p[i].isfinite().all().item<bool>() && state.exp_avg.isfinite().all().item<bool>()
                    && state.exp_avg_sq.isfinite().all().item<bool>(),"Nonfinite group ", i);
        if(i==3) TORCH_CHECK(state.exp_avg.count_nonzero().item<int>()>0);
    }
}

void batches() {
    for (int degree=0;degree<=3;++degree) {
        auto a=train(512,degree,{0},1),b=train(512,degree,{1},1);
        auto both=train(512,degree,{0,1},2);
        for (int k=0;k<6;++k)
            TORCH_CHECK(torch::allclose((a[k]+b[k])*.5,both[k],1.e-3,2.e-7),"Batch gradient ",k);
    }
    auto retry=train(1,3,{0,1,1,0,1},2,Phase::Joint,true);
    auto direct=train(512,3,{0,1,1,0,1},2);
    for(int k=0;k<6;++k) TORCH_CHECK(torch::allclose(retry[k],direct[k],1.e-3,2.e-7));
    // A capacity of eight fits the first view. The second must grow the
    // buffer without applying the successful first update a second time.
    train(8,3,{0},1);
    auto suffix=train(8,3,{0,2,1},1,Phase::Joint,true);
    auto reference=train(512,3,{0,2,1},1);
    for(int k=0;k<6;++k) TORCH_CHECK(torch::allclose(suffix[k],reference[k],1.e-3,2.e-7),
                                    "Repeated update after buffer growth, group ",k);
    train(512,3,{1,0,1},2,Phase::Attributes);
    train(512,3,{1,0,1},2,Phase::Positions);
}
}
int main(){
    if(!torch::cuda::is_available()) return 77;
    unsetenv("GOLD_BATCH_LR_SCALE");
    elongatedSplats(); selection(); gradients(); batches(); density(); storage(); onlineOptions();
    probeVotes(1,4); probeVotes(2,2); probeVotes(2,1);
    std::cout<<"GOLD batched checks passed"<<std::endl;
}
