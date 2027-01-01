// GOLD-SLAM extensions (2026-10-24).
// Developer: Weicong Zhang <2012303830@qq.com>

#include <torch/torch.h>
#include <torch/serialize.h>
#include "rasterizer/rasterizer.h"
#include "optim_utils.h"
#include "batched/trainer.h"
#include "loss_utils.h"
#include "depth_loss.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <numeric>
#include <random>
#include <chrono>
#include <sstream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
using Clock=std::chrono::steady_clock;
long long now(){return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();}
struct Frozen {int group;torch::Tensor p,m,v;int64_t step;};
int work(int argc,char** argv){
 TORCH_CHECK(argc==4,"checkpoint strategy output");torch::set_num_threads(1);
 std::string input=argv[1],mode=argv[2],out=argv[3];std::filesystem::create_directories(out);
 torch::serialize::InputArchive archive;archive.load_from(input+"/state.pt",torch::kCPU);
 torch::Tensor settings,mask;archive.read("settings",settings);archive.read("mask",mask);mask=mask.cuda().to(torch::kBool).contiguous();
 auto a=settings.accessor<double,1>();int H=a[0],W=a[1],degree=a[2],count=a[9];bool white=a[3],normalized=a[4],latitude_enabled=a[5],depth_enabled=a[8];double lambda_ssim=a[6],lambda_depth=a[7];
 std::vector<torch::Tensor> params;std::vector<std::array<double,2>> lrs;std::vector<State> states;
 for(int i=0;i<6;++i){torch::Tensor p,m,v,step,lr;archive.read("p"+std::to_string(i),p);archive.read("m"+std::to_string(i),m);archive.read("v"+std::to_string(i),v);archive.read("step"+std::to_string(i),step);archive.read("lr"+std::to_string(i),lr);params.push_back(p.cuda().detach().requires_grad_());lrs.push_back({lr[0].item<double>(),lr[1].item<double>()});states.push_back({step.item<int64_t>(),m.cuda(),v.cuda(),true});}
 int64_t n=params[0].size(0);SparseGaussianAdam optimizer({params[0]},lrs[0][0],lrs[0][1]);
 for(int i=1;i<6;++i){optimizer.add_param_group(torch::optim::OptimizerParamGroup({params[i]}));auto& op=static_cast<SparseGaussianAdamOptions&>(optimizer.param_groups()[i].options());op.set_lr(lrs[i][0]);op.set_eps(lrs[i][1]);}
 for(int i=0;i<6;++i)optimizer.get_state()[params[i].unsafeGetTensorImpl()]=states[i];states.clear();
 std::vector<std::vector<torch::Tensor>> views(count);
 for(int i=0;i<count;++i){torch::load(views[i],input+"/view_"+std::to_string(i)+".pt");TORCH_CHECK(views[i].size()==6,"Malformed view");for(int k=2;k<=4;++k)views[i][k]=views[i][k].cuda();}
 auto opts=params[0].options().requires_grad(false);auto bg=white?torch::ones({3},opts):torch::zeros({3},opts),empty=torch::empty({0},opts);
 auto latitude=latitude_enabled?loss_utils::latitude_weights(H,W,opts):torch::Tensor();
 auto render=[&](int i,bool full_frame=false){auto& v=views[i];auto f=v[5].accessor<double,1>();
  auto view=v[2].cuda(),projection=v[3].cuda(),camera=v[4].cuda();
  GaussianRasterizationSettings s(H,W,f[0],f[1],f[2],f[3],f[4],f[5],bg,1,view,projection,degree,camera,false,false,false,0,true);if(!full_frame)s.valid_mask_=mask;s.normalize_depth_gradient_=normalized;
  GaussianRasterizer rasterizer(s);return rasterizer.forward(params[0],torch::zeros_like(params[0]),params[3].sigmoid(),params[1],params[2],empty,params[4].exp(),torch::nn::functional::normalize(params[5]),empty);
 };
 auto save_model=[&](const std::string& path){torch::NoGradGuard guard;std::ofstream f(path+".tmp",std::ios::binary);f.write(reinterpret_cast<const char*>(&n),8);for(auto p:params){auto cpu=p.detach().contiguous().cpu();f.write(static_cast<char*>(cpu.data_ptr()),cpu.nbytes());}f.close();TORCH_CHECK(f,"Map write failed: ",path);std::filesystem::rename(path+".tmp",path);};
 // Check checkpoint reload against saved renders before updating parameters.
 double max_difference=0;
 {torch::NoGradGuard guard;for(int i:std::vector<int>{0,count/2,count-1}){std::vector<torch::Tensor> ref;torch::load(ref,input+"/reference_"+std::to_string(i)+".pt");auto pkg=render(i);max_difference=std::max(max_difference,(std::get<0>(pkg).cpu()-ref[0]).abs().max().item<double>());max_difference=std::max(max_difference,(std::get<2>(pkg).cpu()-ref[1]).abs().max().item<double>());}}
 TORCH_CHECK(max_difference<=1e-6,"Reload renderer mismatch: ",max_difference);
 std::vector<std::pair<std::string,int>> phases;
 if(mode=="freeze_xyz")phases={{"attributes",30}};else if(mode=="freeze_attributes")phases={{"xyz",30}};else if(mode=="joint")phases={{"joint",30}};else if(mode=="attributes_then_xyz")phases={{"attributes",std::getenv("GOLD_REFINE_ATTRIBUTES_EPOCHS")?std::stoi(std::getenv("GOLD_REFINE_ATTRIBUTES_EPOCHS")):25},{"xyz",std::getenv("GOLD_REFINE_XYZ_EPOCHS")?std::stoi(std::getenv("GOLD_REFINE_XYZ_EPOCHS")):5}};else if(mode=="xyz_then_attributes")phases={{"xyz",5},{"attributes",25}};else if(mode=="color")phases={{"color",30}};else TORCH_CHECK(false,"Unknown strategy");
 int total_epochs=0;for(const auto& p:phases){TORCH_CHECK(p.second>=0,"Negative refinement epochs");total_epochs+=p.second;}TORCH_CHECK(total_epochs>0,"Empty refinement schedule");
 const unsigned seed=std::getenv("EXPERIMENT_RANDOM_SEED")?std::stoul(std::getenv("EXPERIMENT_RANDOM_SEED")):1;
 std::vector<int> order(count);std::iota(order.begin(),order.end(),0);std::mt19937 gen(seed^0x52454649u);
 std::ofstream train(out+"/training.csv"),schedule(out+"/schedule.csv"),phase_csv(out+"/phases.csv"),checks(out+"/freeze_checks.csv");
 train<<"epoch,stage,rgb_l1,ssim,depth_l1_m\n"<<std::setprecision(12);schedule<<"epoch,step,view\n";phase_csv<<"stage,epochs,start_ns,end_ns,wall_s,steps\n"<<std::setprecision(12);checks<<"stage,group,parameters_equal,moments_equal,step_equal\n";
 int epoch=0,steps=0,updates=0,retries=0;double total=0;
 const int batch=normalized && mode!="color" ? gold_batch::batchSize(W,H) : 0;
 gold_batch::Trainer trainer;
 const gold_batch::Options options{degree,batch,white,latitude_enabled,float(lambda_ssim),
     depth_enabled ? float(lambda_depth) : 0.f};
 for(auto phase:phases){std::vector<Frozen> frozen;
  for(int i=0;i<6;++i){bool active=phase.first=="joint" || (phase.first=="attributes"&&i!=0) || (phase.first=="xyz"&&i==0) || (phase.first=="color"&&(i==1||i==2));TORCH_CHECK(!params[i].grad().defined(),"Pending gradient across phases");params[i].requires_grad_(active);if(!active){auto& st=optimizer.get_state().at(params[i].unsafeGetTensorImpl());frozen.push_back({i,params[i].detach().cpu(),st.exp_avg.cpu(),st.exp_avg_sq.cpu(),st.step});}}
  auto begin=now();
  for(int j=0;j<phase.second;++j,++epoch){std::shuffle(order.begin(),order.end(),gen);
   if(batch) {
    const auto active=phase.first=="attributes" ? gold_batch::Phase::Attributes :
                      phase.first=="xyz" ? gold_batch::Phase::Positions : gold_batch::Phase::Joint;
    auto stats=trainer.train(optimizer,options,active,mask,order,[&](int idx) {
        const auto& v=views.at(idx);
        return gold_batch::Input{v[0],v[1],v[2]};
    });
    updates+=stats.updates;
    retries+=stats.retries;
    for(int idx:order) schedule<<epoch<<','<<steps++<<','<<idx<<'\n';
    // The direct derivative kernels do not materialize scalar losses.
    train<<epoch<<','<<phase.first<<",,,\n";
    std::cout<<"epoch "<<epoch+1<<"/"<<total_epochs<<" "<<phase.first<<" steps "<<steps<<std::endl;
    continue;
   }
   updates+=count;
   auto sums=torch::zeros({3},opts);
   for(int idx:order){auto pkg=render(idx);auto rgb=std::get<0>(pkg),depth=std::get<2>(pkg),gt=views[idx][0].cuda(),ref=views[idx][1].cuda();
    auto l1=latitude.defined()?loss_utils::weighted_l1_loss(rgb,gt,latitude,mask):loss_utils::masked_l1_loss(rgb,gt,mask);
    auto valid_float=mask.to(rgb.scalar_type()).unsqueeze(0);auto masked_rgb=rgb*valid_float+bg.view({3,1,1})*(1-valid_float);auto masked_gt=gt*valid_float+bg.view({3,1,1})*(1-valid_float);
    auto ssim=loss_utils::fused_ssim_erp(masked_rgb.unsqueeze(0),masked_gt.unsqueeze(0),mask,latitude);
    auto dl=torch::zeros({},opts);if(depth_enabled)dl=loss_utils::maskedDepthL1(depth,ref,(ref>0)&(depth>0)&mask,latitude);
    auto loss=(1-lambda_ssim)*l1+lambda_ssim*(1-ssim)+lambda_depth*dl;
    sums+=torch::stack({l1.detach(),ssim.detach(),dl.detach()});loss.backward();optimizer.set_visibility_and_N(std::get<1>(pkg)>0,n);optimizer.step();optimizer.zero_grad(true);schedule<<epoch<<','<<steps++<<','<<idx<<'\n';
   }
   auto means=(sums/count).cpu();train<<epoch<<','<<phase.first<<','<<means[0].item<double>()<<','<<means[1].item<double>()<<','<<means[2].item<double>()<<'\n';train.flush();std::cout<<"epoch "<<epoch+1<<"/"<<total_epochs<<" "<<phase.first<<" steps "<<steps<<std::endl;
  }
  if(batch) torch::cuda::synchronize();
  auto end=now();double wall=double(end-begin)/1e9;total+=wall;phase_csv<<phase.first<<','<<phase.second<<','<<begin<<','<<end<<','<<wall<<','<<phase.second*count<<'\n';phase_csv.flush();
  for(auto& f:frozen){auto& st=optimizer.get_state().at(params[f.group].unsafeGetTensorImpl());bool p=torch::equal(params[f.group].cpu(),f.p),m=torch::equal(st.exp_avg.cpu(),f.m)&&torch::equal(st.exp_avg_sq.cpu(),f.v),s=st.step==f.step;TORCH_CHECK(p&&m&&s,"Frozen parameter or Adam state changed");checks<<phase.first<<','<<f.group<<",1,1,1\n";}checks.flush();
  if(epoch<total_epochs && std::getenv("GOLD_SAVE_INTERMEDIATES"))save_model(out+"/model_stage1.bin");
 }
 torch::NoGradGuard guard;for(auto p:params)TORCH_CHECK(torch::isfinite(p).all().item<bool>(),"Nonfinite refined map");
 save_model(out+"/model.bin");
 if(std::getenv("ODGS_ABLATION_PREVIEWS")) {
  const auto root=std::filesystem::path(out)/"previews";std::filesystem::create_directories(root);
  auto png=[&](const std::filesystem::path& path,torch::Tensor image){
   auto t=image.detach().cpu().permute({1,2,0}).mul(255).clamp(0,255).to(torch::kUInt8).contiguous();
   cv::Mat rgb(t.size(0),t.size(1),CV_8UC3,t.data_ptr<uint8_t>()),bgr;cv::cvtColor(rgb,bgr,cv::COLOR_RGB2BGR);
   TORCH_CHECK(cv::imwrite(path.string(),bgr),"Preview write failed");
  };
  auto valid=mask.cpu().to(torch::kUInt8).mul(255).contiguous();
  TORCH_CHECK(cv::imwrite((root/"valid_mask.png").string(),cv::Mat(H,W,CV_8UC1,valid.data_ptr<uint8_t>())),"Mask write failed");
  std::ifstream indices(input+"/training_indices.csv");std::string line;std::getline(indices,line);
  std::vector<int> frames(count,-1);
  while(std::getline(indices,line)){std::replace(line.begin(),line.end(),',',' ');std::istringstream row(line);int i,f;TORCH_CHECK(bool(row>>i>>f)&&i>=0&&i<count&&f>=0,"Malformed training frame index");frames[i]=f;}
  const int stride=std::getenv("GOLD_PREVIEW_STRIDE")?std::stoi(std::getenv("GOLD_PREVIEW_STRIDE")):100;
  std::ofstream records(root/"frames.csv");records<<"frame_index,view,split,map\n";
  for(int i=0;i<count;++i){TORCH_CHECK(frames[i]>=0,"Missing training frame index");if((frames[i]+1)%stride && i!=count-1)continue;
   std::ostringstream name;name<<"frame_"<<std::setfill('0')<<std::setw(6)<<frames[i];auto dir=root/name.str();std::filesystem::create_directories(dir);
   auto pkg=render(i,true);png(dir/"render.png",std::get<0>(pkg));png(dir/"gt.png",views[i][0]);records<<frames[i]<<','<<i<<",train,final\n";
  }
  records.close();TORCH_CHECK(records,"Preview manifest write failed");
 }
 std::ofstream result(out+"/refinement.json");result<<std::setprecision(12)<<"{\"status\":\"completed\",\"mode\":\""<<mode<<"\",\"epochs\":"<<total_epochs<<",\"steps\":"<<steps<<",\"optimizer_updates\":"<<updates<<",\"batch_views\":"<<batch<<",\"retries\":"<<retries<<",\"keyframes\":"<<count<<",\"gaussians\":"<<n<<",\"wall_s\":"<<total<<",\"initial_render_max_abs_difference\":"<<max_difference<<",\"frozen_parameters_and_moments_verified\":true,\"optimizer\":\"continued_online_state\"}\n";
 result.close();TORCH_CHECK(result,"Refinement summary write failed");
 return 0;
}
int main(int argc,char**argv){try{return work(argc,argv);}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}}
