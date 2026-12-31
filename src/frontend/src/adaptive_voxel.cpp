// GOLD-SLAM extensions (2026-10-24).
// Developer: Weicong Zhang <2012303830@qq.com>

/* 
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.

Developer: Chunran Zheng <zhengcr@connect.hku.hk>

For commercial use, please contact me at <zhengcr@connect.hku.hk> or
Prof. Fu Zhang at <fuzhang@hku.hk>.

This file is subject to the terms and conditions outlined in the 'LICENSE' file,
which is included as part of this source code package.
*/
#include "vio.h"
#include "voxel_map.h"
#include <Eigen/Eigenvalues>
#include <Eigen/Cholesky>

#include <array>
#include <deque>
#include <fstream>
#include <iomanip>
#include <cstdlib>
#include <stdexcept>
#include <chrono>
#include <memory>
#include <limits>
namespace {
using M6=Eigen::Matrix<double,6,6>;using V6=Eigen::Matrix<double,6,1>;
using Map=std::unordered_map<VOXEL_LOCATION,VoxelOctoTree*>;
double sizes[3]={.5,1.,2.};
std::array<Map,3> parked;
int selected=0,scan=0,last_change=0,pending=-1,confirmations=0;
bool scored=false,initialized=false;
std::string mode(){const char*p=std::getenv("GOLD_SCALE_MODE");return p?p:"observe";}
void native_build(VoxelMapManager* m){m->goldNativeBuildVoxelMap();}
void native_update(VoxelMapManager* m,const std::vector<pointWithVar>& p){m->goldNativeUpdateVoxelMap(p);}
void native_residual(VoxelMapManager* m,std::vector<pointWithVar>& p,std::vector<PointToPlane>& o){m->goldNativeBuildResidualListOMP(p,o);}
void native_state(VoxelMapManager* m,StatesGroup& p){m->goldNativeStateEstimation(p);}
void activate(VoxelMapManager*m,int target){
 if(target!=selected){m->voxel_map_.swap(parked[selected]);m->voxel_map_.swap(parked[target]);selected=target;}
 m->config_setting_.max_voxel_size_=sizes[target];
 // Base-map VIO lookup uses 0.5 m; other scales use their voxel size.
 std::string lookup=std::to_string(target==0?.5:sizes[target]);setenv("DIAG_REFERENCE_PLANE_SCALE",lookup.c_str(),1);
}
struct Score{double nll=0,coverage=0,eigmin=0,step=0;int count=0;M6 information=M6::Zero();};
struct Obs{V6 h;double r,v;int fold;};
std::array<std::deque<Score,Eigen::aligned_allocator<Score>>,3> history;
std::array<Score,3> recent;
void dump_sample(int scale,const M6& prior,const std::vector<Obs>& obs,size_t total,const Score& result){
 if(scan!=50)return;
 const char*path=std::getenv("GOLD_SCALE_TRACE");if(!path)return;
 std::ofstream f(std::string(path)+".math"+std::to_string(scale));f<<std::setprecision(17);
 f<<total<<' '<<obs.size()<<' '<<result.nll<<' '<<result.eigmin<<'\n';
 for(int i=0;i<6;i++){for(int j=0;j<6;j++)f<<prior(i,j)<<' ';f<<'\n';}
 for(const auto&o:obs){f<<o.fold<<' '<<o.r<<' '<<o.v;for(int j=0;j<6;j++)f<<' '<<o.h[j];f<<'\n';}
}
Score evaluate(VoxelMapManager*m,const std::vector<pointWithVar>& points,int k){
 std::vector<Obs> obs;obs.reserve(points.size());
 // Fix the cross-validation folds before candidate-specific association.
 for(int fold=0;fold<2;fold++){
  std::vector<pointWithVar> p;for(size_t i=fold;i<points.size();i+=2)p.push_back(points[i]);
  std::vector<PointToPlane> matches;native_residual(m,p,matches);
  for(const auto& a:matches){
   Obs o;V3D body=m->extR_*a.point_b_+m->extT_;o.h.head<3>()=body.cross(m->state_.rot_end.transpose()*a.normal_);o.h.tail<3>()=a.normal_;
   Eigen::Matrix<double,1,6> j;j.head<3>()=a.point_w_-a.center_;j.tail<3>()=-a.normal_;
   M3D rot=m->state_.rot_end*m->extR_;
   o.v=std::max(1e-8,double(j*a.plane_var_*j.transpose())+double(a.normal_.transpose()*rot*a.body_cov_*rot.transpose()*a.normal_));
   o.r=a.dis_to_plane_;o.fold=fold;obs.push_back(o);
  }
 }
 M6 prior=m->state_.cov.block<6,6>(0,0);prior=(.5*(prior+prior.transpose())).eval();
 Eigen::LLT<M6> ch(prior);if(ch.info()!=Eigen::Success)throw std::runtime_error("Non-positive pose prior");
 M6 precision=ch.solve(M6::Identity()),info=M6::Zero();
 std::array<M6,2> a={precision,precision};std::array<V6,2>b={V6::Zero(),V6::Zero()};
 for(const auto&o:obs){double w=1./o.v;a[o.fold].noalias()+=w*o.h*o.h.transpose();b[o.fold].noalias()-=w*o.h*o.r;info.noalias()+=w*o.h*o.h.transpose();}
 std::array<V6,2>x={a[0].ldlt().solve(b[0]),a[1].ldlt().solve(b[1])};
 // Gaussian + uniform outlier density in a fixed 1m range: same unmatched cost for all scales.
 double loss=(points.size()-obs.size())*(-std::log(.1));
 for(const auto&o:obs){double r=o.r+o.h.dot(x[1-o.fold]);double density=.9/std::sqrt(2*M_PI*o.v)*std::exp(-.5*r*r/o.v)+.1;loss-=std::log(density);}
 M6 l=ch.matrixL();Eigen::SelfAdjointEigenSolver<M6> eig(l.transpose()*info*l);
 Score s;s.nll=loss/std::max(size_t(1),points.size());s.count=obs.size();s.coverage=double(obs.size())/std::max(size_t(1),points.size());s.eigmin=eig.eigenvalues()[0];s.step=std::max(x[0].tail<3>().norm(),x[1].tail<3>().norm());
 if(!std::isfinite(s.nll)||!std::isfinite(s.eigmin))throw std::runtime_error("Nonfinite scale score");
 s.information=l.transpose()*info*l;dump_sample(k,prior,obs,points.size(),s);return s;
}
Score average(int k){Score s;for(const auto&a:history[k]){s.nll+=a.nll;s.coverage+=a.coverage;s.eigmin+=a.eigmin;s.step+=a.step;}double n=std::max(size_t(1),history[k].size());s.nll/=n;s.coverage/=n;s.eigmin/=n;s.step/=n;return s;}
void probe(VoxelMapManager*m,const std::vector<pointWithVar>& pv){
 int keep=selected;std::vector<pointWithVar> sample;
 const size_t stride=std::max(size_t(1),(pv.size()+999)/1000);for(size_t i=0;i<pv.size();i+=stride)sample.push_back(pv[i]);
 auto t=std::chrono::steady_clock::now();
 for(int k=0;k<3;k++){activate(m,k);recent[k]=evaluate(m,sample,k);history[k].push_back(recent[k]);if(history[k].size()>10)history[k].pop_front();}
 activate(m,keep);
 const char*ipath=std::getenv("GOLD_SCALE_TRACE");if(ipath){static std::ofstream f(std::string(ipath)+".information");static bool header=false;if(!header){f<<"scan,scale";for(int i=0;i<6;i++)for(int j=0;j<6;j++)f<<",i"<<i<<j;f<<'\n';header=true;}for(int k=0;k<3;k++){f<<std::setprecision(17)<<scan<<','<<sizes[k];for(int i=0;i<6;i++)for(int j=0;j<6;j++)f<<','<<recent[k].information(i,j);f<<'\n';}f.flush();}
 const char*path=std::getenv("GOLD_SCALE_TRACE");if(path){static std::ofstream f(path);static bool header=false;if(!header){f<<"scan,selected,scale,nll,coverage,eigmin,step,mean_nll,probe_ms\n";header=true;}double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();for(int k=0;k<3;k++)f<<std::setprecision(12)<<scan<<','<<sizes[selected]<<','<<sizes[k]<<','<<recent[k].nll<<','<<recent[k].coverage<<','<<recent[k].eigmin<<','<<recent[k].step<<','<<average(k).nll<<','<<ms<<'\n';f.flush();}
}
void decide(VoxelMapManager*m){
 const std::string md=mode();if(md=="fixed1"){activate(m,1);return;}if(md=="fixed2"){activate(m,2);return;}
 if(md=="observe"||scan<200||history[0].size()<10)return;
 if(md=="initial"&&scan!=200)return;
 if(md=="online"&&scan%10)return;
 int best=selected;Score current=average(selected);
 for(int k=0;k<3;k++){
  Score s=average(k);
  if(s.coverage<.8*current.coverage||s.eigmin<.5*current.eigmin||s.step>.2)continue;
  if(s.nll<average(best).nll-.05)best=k;
 }
 if(md=="initial"){activate(m,best);last_change=scan;return;}
 if(best==selected){pending=-1;confirmations=0;return;}
 if(pending==best)confirmations++;else{pending=best;confirmations=1;}
 if(confirmations>=3&&scan-last_change>=100){
  // Require information retention after the switch has passed confirmation.
  double retention=std::numeric_limits<double>::infinity();
  for(size_t i=0;i<history[selected].size();i++){
   M6 a=M6::Identity()+history[selected][i].information;
   M6 b=M6::Identity()+history[best][i].information;
   Eigen::GeneralizedSelfAdjointEigenSolver<M6> solver(b,a);
   if(solver.info()!=Eigen::Success)throw std::runtime_error("Information comparison failed");
   retention=std::min(retention,solver.eigenvalues()[0]);
  }
  const char*threshold=std::getenv("GOLD_INFORMATION_MIN");double limit=threshold?std::atof(threshold):.8;
  bool accept=retention>=limit;
  const char*path=std::getenv("GOLD_SCALE_TRACE");if(path){static std::ofstream f(std::string(path)+".proposals");static bool header=false;if(!header){f<<"scan,from,to,min_information_retention,limit,accepted\n";header=true;}f<<std::setprecision(17)<<scan<<','<<sizes[selected]<<','<<sizes[best]<<','<<retention<<','<<limit<<','<<accept<<'\n';f.flush();}
  if(accept){activate(m,best);last_change=scan;}pending=-1;confirmations=0;
 }
}
}
void VoxelMapManager::BuildVoxelMap(){
 if(initialized)throw std::runtime_error("Unexpected repeated initial map build");initialized=true;
 const double base=config_setting_.max_voxel_size_;for(int k=0;k<3;k++)sizes[k]=base*(1<<k);
 for(int k=0;k<3;k++){activate(this,k);native_build(this);}activate(this,0);decide(this);
}
void VoxelMapManager::UpdateVoxelMap(const std::vector<pointWithVar>& p){
 int keep=selected;for(int k=0;k<3;k++){activate(this,k);native_update(this,p);}activate(this,keep);
}
void VoxelMapManager::StateEstimation(StatesGroup& p){scan++;scored=false;decide(this);native_state(this,p);}
void VoxelMapManager::BuildResidualListOMP(std::vector<pointWithVar>& p,std::vector<PointToPlane>& out){
 if(!scored&&scan%10==0){probe(this,p);scored=true;}native_residual(this,p,out);
}

void VIOManager::updateReferencePatch(const unordered_map<VOXEL_LOCATION, VoxelOctoTree *> &plane_map)
{
  if (total_points == 0) return;

  for (int i = 0; i < visual_submap->voxel_points.size(); i++)
  {
    VisualPoint *pt = visual_submap->voxel_points[i];

    if (!pt->is_normal_initialized_) continue;
    if (pt->is_converged_) continue;
    if (pt->obs_.size() <= 5) continue;
    if (update_flag[i] == 0) continue;

    const V3D &p_w = pt->pos_;
    float loc_xyz[3];
    for (int j = 0; j < 3; j++)
    {
      loc_xyz[j] = p_w[j] / std::atof(std::getenv("DIAG_REFERENCE_PLANE_SCALE"));
      if (loc_xyz[j] < 0) { loc_xyz[j] -= 1.0; }
    }
    VOXEL_LOCATION position((int64_t)loc_xyz[0], (int64_t)loc_xyz[1], (int64_t)loc_xyz[2]);
    auto iter = plane_map.find(position);
    if (iter != plane_map.end())
    {
      VoxelOctoTree *current_octo;
      current_octo = iter->second->find_correspond(p_w);
      if (current_octo->plane_ptr_->is_plane_)
      {
        VoxelPlane &plane = *current_octo->plane_ptr_;
        float dis_to_plane = plane.normal_(0) * p_w(0) + plane.normal_(1) * p_w(1) + plane.normal_(2) * p_w(2) + plane.d_;
        float dis_to_plane_abs = fabs(dis_to_plane);
        float dis_to_center = (plane.center_(0) - p_w(0)) * (plane.center_(0) - p_w(0)) +
                              (plane.center_(1) - p_w(1)) * (plane.center_(1) - p_w(1)) + (plane.center_(2) - p_w(2)) * (plane.center_(2) - p_w(2));
        float range_dis = sqrt(dis_to_center - dis_to_plane * dis_to_plane);
        if (range_dis <= 3 * plane.radius_)
        {
          Eigen::Matrix<double, 1, 6> J_nq;
          J_nq.block<1, 3>(0, 0) = p_w - plane.center_;
          J_nq.block<1, 3>(0, 3) = -plane.normal_;
          double sigma_l = J_nq * plane.plane_var_ * J_nq.transpose();
          sigma_l += plane.normal_.transpose() * pt->covariance_ * plane.normal_;

          if (dis_to_plane_abs < 3 * sqrt(sigma_l))
          {
            
            if (pt->previous_normal_.dot(plane.normal_) < 0) { pt->normal_ = -plane.normal_; }
            else { pt->normal_ = plane.normal_; }

            double normal_update = (pt->normal_ - pt->previous_normal_).norm();

            pt->previous_normal_ = pt->normal_;

            if (normal_update < 0.0001 && pt->obs_.size() > 10)
            {
              pt->is_converged_ = true;
            }
          }
        }
      }
    }

    float score_max = -1000.;
    for (auto it = pt->obs_.begin(), ite = pt->obs_.end(); it != ite; ++it)
    {
      Feature *ref_patch_temp = *it;
      float *patch_temp = ref_patch_temp->patch_;
      float NCC_up = 0.0;
      float NCC_down1 = 0.0;
      float NCC_down2 = 0.0;
      float NCC = 0.0;
      float score = 0.0;
      int count = 0;

      V3D pf = ref_patch_temp->T_f_w_ * pt->pos_;
      V3D norm_vec = ref_patch_temp->T_f_w_.rotation_matrix() * pt->normal_;
      pf.normalize();
      double cos_angle = pf.dot(norm_vec);

      float ref_mean = ref_patch_temp->mean_;
      if (abs(ref_patch_temp->mean_) < 1e-6)
      {
        float ref_sum = std::accumulate(patch_temp, patch_temp + patch_size_total, 0.0);
        ref_mean = ref_sum / patch_size_total;
        ref_patch_temp->mean_ = ref_mean;
      }

      for (auto itm = pt->obs_.begin(), itme = pt->obs_.end(); itm != itme; ++itm)
      {
        if ((*itm)->id_ == ref_patch_temp->id_) continue;
        float *patch_cache = (*itm)->patch_;

        float other_mean = (*itm)->mean_;
        if (abs((*itm)->mean_) < 1e-6)
        {
          float other_sum = std::accumulate(patch_cache, patch_cache + patch_size_total, 0.0);
          other_mean = other_sum / patch_size_total;
          (*itm)->mean_ = other_mean;
        }

        for (int ind = 0; ind < patch_size_total; ind++)
        {
          NCC_up += (patch_temp[ind] - ref_mean) * (patch_cache[ind] - other_mean);
          NCC_down1 += (patch_temp[ind] - ref_mean) * (patch_temp[ind] - ref_mean);
          NCC_down2 += (patch_cache[ind] - other_mean) * (patch_cache[ind] - other_mean);
        }
        NCC += fabs(NCC_up / sqrt(NCC_down1 * NCC_down2));
        count++;
      }

      NCC = NCC / count;

      score = NCC + cos_angle;

      ref_patch_temp->score_ = score;

      if (score > score_max)
      {
        score_max = score;
        pt->ref_patch = ref_patch_temp;
        pt->has_ref_patch_ = true;
      }
    }

  }
}
