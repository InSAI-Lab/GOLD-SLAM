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
#include <fstream>
#include <iomanip>
#include <cstdlib>
#include "vio.h"
#include "supported_photometric.h"
void VIOManager::updateState(cv::Mat img, int level)
{
  if (total_points == 0) return;
  StatesGroup old_state = (*state);

  VectorXd z;
  MatrixXd H_sub;
  bool EKF_end = false;
  double last_error = std::numeric_limits<double>::max();
  const bool posterior_cost=std::getenv("GOLD_VISUAL_MAP_COST") && std::atoi(std::getenv("GOLD_VISUAL_MAP_COST"))!=0;
  static std::ofstream objective_trace;
  if(!objective_trace.is_open() && std::getenv("GOLD_VISUAL_OBJECTIVE_TRACE")) {
    objective_trace.open(std::getenv("GOLD_VISUAL_OBJECTIVE_TRACE"));
    objective_trace<<"frame,level,iteration,measurements,data_mean,data_chi2,prior_chi2,objective,last_objective,accepted\n"<<std::setprecision(17);
  }


  const int H_DIM = total_points * patch_size_total;
  z.resize(H_DIM);
  z.setZero();
  H_sub.resize(H_DIM, 7);
  H_sub.setZero();
  dap_weights.assign(total_points,0.0);
  VectorXd shared_jacobian=VectorXd::Zero(H_DIM);
  VectorXd raw_error=VectorXd::Zero(total_points),pose_energy_before=VectorXd::Zero(total_points);

  const bool verify_terminal=std::getenv("GOLD_VERIFY_TERMINAL") && std::atoi(std::getenv("GOLD_VERIFY_TERMINAL"))!=0;
  bool terminal_evaluation=false;
  for (int iteration = 0; iteration < max_iterations+(verify_terminal?1:0); iteration++)
  {
    double t1 = omp_get_wtime();
    H_sub.setZero(); z.setZero();shared_jacobian.setZero();raw_error.setZero();pose_energy_before.setZero();
    std::fill(dap_weights.begin(),dap_weights.end(),0.);

    M3D Rwi(state->rot_end);
    V3D Pwi(state->pos_end);
    Rcw = Rci * Rwi.transpose();
    Pcw = -Rci * Rwi.transpose() * Pwi + Pci;
    Jdp_dt = Rci * Rwi.transpose();
    
    double error = 0.0;
    VectorXd ordered_error=VectorXd::Zero(total_points);
    int n_meas = 0;
  
    #ifdef MP_EN
      omp_set_num_threads(MP_PROC_NUM);
      #pragma omp parallel for reduction(+:n_meas)
    #endif
    for (int i = 0; i < total_points; i++)
    {
      MD(1, 2) Jimg;
      MD(2, 3) Jdpi;
      MD(1, 3) Jdphi, Jdp, JdR, Jdt;

      float patch_error = 0.0;
      int search_level = visual_submap->search_levels[i];
      int pyramid_level = level + search_level;
      int scale = (1 << pyramid_level);
      float inv_scale = 1.0f / scale;

      VisualPoint *pt = visual_submap->voxel_points[i];

      if (pt == nullptr) continue;

      V3D pf = Rcw * pt->pos_ + Pcw;
      V2D pc = cam->world2cam(pf);
      if(!validPatch(pc,(patch_size_half+2)*scale)) continue;

      computeProjectionJacobian(pf, Jdpi);
      M3D p_hat;
      p_hat << SKEW_SYM_MATRX(pf);

      float u_ref = pc[0];
      float v_ref = pc[1];
      int u_ref_i = floorf(pc[0] / scale) * scale;
      int v_ref_i = floorf(pc[1] / scale) * scale;
      float subpix_u_ref = (u_ref - u_ref_i) / scale;
      float subpix_v_ref = (v_ref - v_ref_i) / scale;
      float w_ref_tl = (1.0 - subpix_u_ref) * (1.0 - subpix_v_ref);
      float w_ref_tr = subpix_u_ref * (1.0 - subpix_v_ref);
      float w_ref_bl = (1.0 - subpix_u_ref) * subpix_v_ref;
      float w_ref_br = subpix_u_ref * subpix_v_ref;

      const vector<float>& P = visual_submap->warp_patch[i];
      if(!std::all_of(P.begin()+patch_size_total*level,P.begin()+patch_size_total*(level+1),[](float v){return std::isfinite(v);})) continue;
      double inv_ref_expo = visual_submap->inv_expo_list[i];

      for (int x = 0; x < patch_size; x++)
      {
        const int py=v_ref_i+(x-patch_size_half)*scale;
        for (int y = 0; y < patch_size; ++y)
        {
        const int px=u_ref_i+(y-patch_size_half)*scale;
          float du =
              0.5f *
              ((w_ref_tl * odgs::pixel(img,px+(1)*scale,py+(0)*scale,erp!=nullptr) + w_ref_tr * odgs::pixel(img,px+(2)*scale,py+(0)*scale,erp!=nullptr) + w_ref_bl * odgs::pixel(img,px+(1)*scale,py+(1)*scale,erp!=nullptr) +
                w_ref_br * odgs::pixel(img,px+(2)*scale,py+(1)*scale,erp!=nullptr)) -
               (w_ref_tl * odgs::pixel(img,px+(-1)*scale,py+(0)*scale,erp!=nullptr) + w_ref_tr * odgs::pixel(img,px+(0)*scale,py+(0)*scale,erp!=nullptr) + w_ref_bl * odgs::pixel(img,px+(-1)*scale,py+(1)*scale,erp!=nullptr) + w_ref_br * odgs::pixel(img,px+(0)*scale,py+(1)*scale,erp!=nullptr)));
          float dv =
              0.5f *
              ((w_ref_tl * odgs::pixel(img,px+(0)*scale,py+(1)*scale,erp!=nullptr) + w_ref_tr * odgs::pixel(img,px+(1)*scale,py+(1)*scale,erp!=nullptr) + w_ref_bl * odgs::pixel(img,px+(0)*scale,py+(2)*scale,erp!=nullptr) +
                w_ref_br * odgs::pixel(img,px+(1)*scale,py+(2)*scale,erp!=nullptr)) -
               (w_ref_tl * odgs::pixel(img,px+(0)*scale,py+(-1)*scale,erp!=nullptr) + w_ref_tr * odgs::pixel(img,px+(1)*scale,py+(-1)*scale,erp!=nullptr) + w_ref_bl * odgs::pixel(img,px+(0)*scale,py+(0)*scale,erp!=nullptr) + w_ref_br * odgs::pixel(img,px+(1)*scale,py+(0)*scale,erp!=nullptr)));

          Jimg << du, dv;
          double exposure_scale=1.;
          if(exposure_mode==3)exposure_scale=std::sqrt(.5*(state->inv_expo_time*state->inv_expo_time+inv_ref_expo*inv_ref_expo));
          if(exposure_mode!=2)Jimg = Jimg * (state->inv_expo_time/exposure_scale);
          Jimg = Jimg * inv_scale;
          Jdphi = Jimg * Jdpi * p_hat;
          Jdp = -Jimg * Jdpi;
          JdR = Jdphi * Jdphi_dR + Jdp * Jdp_dR;
          Jdt = Jdp * Jdp_dt;

          double cur_value =
              w_ref_tl * odgs::pixel(img,px+(0)*scale,py+(0)*scale,erp!=nullptr) + w_ref_tr * odgs::pixel(img,px+(1)*scale,py+(0)*scale,erp!=nullptr) + w_ref_bl * odgs::pixel(img,px+(0)*scale,py+(1)*scale,erp!=nullptr) + w_ref_br * odgs::pixel(img,px+(1)*scale,py+(1)*scale,erp!=nullptr);
          double res = state->inv_expo_time * cur_value - inv_ref_expo * P[patch_size_total * level + x * patch_size + y];
          double exposure_jacobian=cur_value;
          if(exposure_mode==2) {
            double a=state->inv_expo_time;
            res/=a;
            exposure_jacobian=inv_ref_expo*P[patch_size_total*level+x*patch_size+y]/(a*a);
          }
          if(exposure_mode==3) {
            double numerator=res;
            res/=exposure_scale;
            exposure_jacobian=cur_value/exposure_scale-numerator*state->inv_expo_time/(2*exposure_scale*exposure_scale*exposure_scale);
          }
          raw_error(i)+=res*res/patch_size_total;

          z(i * patch_size_total + x * patch_size + y) = res;

          MD(1,3) depth_gradient=Jimg*Jdpi*Rcw;
          double depth_variance=pt->dap_source ? (depth_gradient*pt->covariance_*depth_gradient.transpose())(0,0) : 0.;
          double weight=pt->dap_source ? dap_weight_cap*img_point_cov/(img_point_cov+std::max(0.,depth_variance))*std::min(1.,30./std::max(1e-9,std::abs(res))) : 1.;
          double sqrt_weight=std::sqrt(weight);
          if(pt->dap_source && dap_correlation_mode!=0)
            shared_jacobian(i*patch_size_total+x*patch_size+y)=sqrt_weight*dap_shared_sigma*
              (depth_gradient*pt->dap_radial_world)(0,0)/std::sqrt(img_point_cov);
          patch_error += weight*res*res;
          if(pt->dap_source)dap_weights[i]+=weight/patch_size_total;
          if(weight>0)n_meas += 1;
          
          if (exposure_estimate_en) { H_sub.block<1, 7>(i * patch_size_total + x * patch_size + y, 0) << JdR, Jdt, exposure_jacobian; }
          else { H_sub.block<1, 6>(i * patch_size_total + x * patch_size + y, 0) << JdR, Jdt; }
          H_sub.row(i*patch_size_total+x*patch_size+y)*=sqrt_weight;
          z(i*patch_size_total+x*patch_size+y)*=sqrt_weight;
        }
      }
      visual_submap->errors[i] = patch_error;
      ordered_error(i) = patch_error;
    }

    const double gain_std=odgs::supportedGainStd();
    if(gain_std>0.) {
      if(!erp || exposure_mode!=1)
        throw std::invalid_argument("Supported gain prior requires ERP and fixed exposure_mode=1");
      for(int i=0;i<total_points;++i) {
        const auto* point=visual_submap->voxel_points[i];
        if(!point || point->dap_source) continue;
        const int row=i*patch_size_total;
        if(H_sub.block(row,0,patch_size_total,6).squaredNorm()==0.) continue;
        const auto& patch=visual_submap->warp_patch[i];
        Eigen::VectorXd reference(patch_size_total);
        for(int j=0;j<patch_size_total;++j)reference(j)=patch[level*patch_size_total+j];
        odgs::whitenSupportedGain(H_sub,z,row,reference,img_point_cov,gain_std);
        ordered_error(i)=z.segment(row,patch_size_total).squaredNorm();
        visual_submap->errors[i]=ordered_error(i);
      }
    }
    for(int i=0;i<total_points;++i)error+=ordered_error(i);

    // Marginalize one shared relative-depth error per birth image and angular region.
    // The diagonal option retains the same marginal residual variances.
    double dap_pose_before=0, lidar_pose=0;
    std::map<std::pair<int,int>,std::vector<int>> groups;
    for(int k=0;k<total_points;++k) {
      auto* point=visual_submap->voxel_points[k];
      if(!point)continue;
      double energy=H_sub.block(k*patch_size_total,0,patch_size_total,6).squaredNorm();
      pose_energy_before(k)=energy;
      if(point->dap_source) {
        dap_pose_before+=energy;
        if(energy>0)for(int j=0;j<patch_size_total;++j)
          groups[{point->dap_birth,point->dap_region}].push_back(k*patch_size_total+j);
      } else lidar_pose+=energy;
    }
    double residual_before=z.squaredNorm(), shared_norm=0;
    if(dap_correlation_mode!=0)for(const auto& group:groups) {
      const auto& rows=group.second;
      double norm=0, dot_z=0;
      Eigen::Matrix<double,1,7> dot_h=Eigen::Matrix<double,1,7>::Zero();
      for(int row:rows) {
        double v=shared_jacobian(row);norm+=v*v;
        dot_z+=v*z(row);dot_h+=v*H_sub.row(row);
      }
      shared_norm+=norm;
      if(dap_correlation_mode==1) {
        for(int row:rows) {
          double scale=1/std::sqrt(1+shared_jacobian(row)*shared_jacobian(row));
          H_sub.row(row)*=scale;z(row)*=scale;
        }
      } else if(norm>0) {
        double root=std::sqrt(1+norm);
        double coefficient=1/(root*(root+1));
        for(int row:rows) {
          double factor=coefficient*shared_jacobian(row);
          H_sub.row(row)-=factor*dot_h;z(row)-=factor*dot_z;
        }
      }
    }
    double dap_pose_after=0;
    for(int k=0;k<total_points;++k)if(visual_submap->voxel_points[k] && visual_submap->voxel_points[k]->dap_source)
      dap_pose_after+=H_sub.block(k*patch_size_total,0,patch_size_total,6).squaredNorm();
    if(dap_correlation_audit.is_open())dap_correlation_audit<<frame_count<<','<<level<<','<<iteration<<','
      <<groups.size()<<','<<dap_pose_before<<','<<dap_pose_after<<','<<lidar_pose<<','
      <<residual_before<<','<<z.squaredNorm()<<','<<shared_norm<<'\n';
    if(dap_correlation_mode!=0)error=z.squaredNorm();

    if(dap_enabled) {
      double d=0,l=0,sum=0;dap_matches=0;
      for(int k=0;k<total_points;++k) {
        double h=H_sub.block(k*patch_size_total,0,patch_size_total,7).squaredNorm();
        if(visual_submap->voxel_points[k]->dap_source){d+=h;sum+=dap_weights[k];if(h>0)++dap_matches;} else l+=h;
      }
      dap_info_fraction=d/std::max(1e-20,d+l);dap_weight_mean=sum/std::max(1,dap_matches);
    }
    if(n_meas==0) { if(verify_terminal && iteration>0)(*state)=old_state; break; }
    error = error / n_meas;
    // Accept the step using the prior-plus-photometric objective.
    Eigen::Matrix<double,DIM_STATE,1> prior_delta=(*state_propagat)-(*state);
    const double prior_cost=prior_delta.dot(state->cov.ldlt().solve(prior_delta));
    const double data_cost=z.squaredNorm()/img_point_cov;
    const double data_mean=error;
    if(posterior_cost)error=data_cost+prior_cost;
    if(objective_trace.is_open())objective_trace<<frame_count<<','<<level<<','<<iteration<<','<<n_meas<<','<<data_mean<<','<<data_cost<<','<<prior_cost<<','<<error<<','<<last_error<<','<<int(error<=last_error)<<'\n';

    
    compute_jacobian_time += omp_get_wtime() - t1;


    double t3 = omp_get_wtime();

    if (error <= last_error)
    {
      if(level==0)for(int k=0;k<total_points;++k) {
        auto* point=visual_submap->voxel_points[k];if(!point)continue;
        point->audit_rms=std::sqrt(raw_error(k));point->audit_before=pose_energy_before(k);
        point->audit_after=H_sub.block(k*patch_size_total,0,patch_size_total,6).squaredNorm();
        point->audit_weight=point->dap_source ? dap_weights[k] : 1.;
      }
      if(verify_terminal && (terminal_evaluation || iteration==max_iterations)) break;
      old_state = (*state);
      last_error = error;


      auto &&H_sub_T = H_sub.transpose();
      H_T_H.setZero();
      G.setZero();
      H_T_H.block<7, 7>(0, 0) = H_sub_T * H_sub;
      MD(DIM_STATE, DIM_STATE) &&K_1 = (H_T_H + (state->cov / img_point_cov).inverse()).inverse();
      auto &&HTz = H_sub_T * z;
      auto vec = (*state_propagat) - (*state);
      G.block<DIM_STATE, 7>(0, 0) = K_1.block<DIM_STATE, 7>(0, 0) * H_T_H.block<7, 7>(0, 0);
      MD(DIM_STATE, 1)
      solution = -K_1.block<DIM_STATE, 7>(0, 0) * HTz + vec - G.block<DIM_STATE, 7>(0, 0) * vec.block<7, 1>(0, 0);

      if(exposure_mode==1)solution(6)=0.;
      if((exposure_mode==2 || exposure_mode==3) && state->inv_expo_time+solution(6)<=0.) {
        (*state)=old_state;break;
      }
      (*state) += solution;
      auto &&rot_add = solution.block<3, 1>(0, 0);
      auto &&t_add = solution.block<3, 1>(3, 0);

      auto &&expo_add = solution.block<1, 1>(6, 0);
      if ((rot_add.norm() * 57.3f < 0.001f) && (t_add.norm() * 100.0f < 0.001f))  EKF_end = true;
    }
    else
    {
      (*state) = old_state;
      EKF_end = true;
    }

    update_ekf_time += omp_get_wtime() - t3;

    if(verify_terminal && EKF_end && error<=last_error) {
      // Evaluate the converged proposal before accepting it.
      terminal_evaluation=true; EKF_end=false;
    }
    if (iteration == max_iterations || EKF_end) break;
  }
  // Display positions use the final estimated pose; residuals use the last accepted fine-level linearization.
  if(level==0 && feature_audit.is_open()) {
    M3D audit_R=Rci*state->rot_end.transpose();V3D audit_t=-audit_R*state->pos_end+Pci;
    for(int k=0;k<total_points;++k) {
      auto* point=visual_submap->voxel_points[k];if(!point)continue;
      if(!point->audit_id)point->audit_id=++audit_next_id;
      if(point->audit_first<0)point->audit_first=frame_count;
      point->audit_streak=point->audit_last==frame_count-1 ? point->audit_streak+1 : 1;
      point->audit_last=frame_count;++point->audit_count;
      V3D pc=audit_R*point->pos_+audit_t;V2D uv=cam->world2cam(pc);
      bool valid=validPatch(uv,patch_size_half+2);
      feature_audit<<frame_count<<','<<point->audit_id<<','<<int(point->dap_source)<<','<<uv.x()<<','<<uv.y()<<','<<pc.norm()<<','
        <<point->audit_streak<<','<<point->audit_count<<','<<frame_count-point->audit_first<<','<<point->audit_rms<<','
        <<point->audit_weight<<','<<point->audit_before<<','<<point->audit_after<<','<<int(valid)<<','<<point->dap_birth<<','<<point->dap_region<<'\n';
    }
  }
}

void VIOManager::updateVisualMapPoints(cv::Mat img)
{
  if (total_points == 0) return;

  int update_num = 0;
  SE3 pose_cur = new_frame_->T_f_w_;
  for (int i = 0; i < total_points; i++)
  {
    VisualPoint *pt = visual_submap->voxel_points[i];
    if (pt == nullptr) continue;
    if (pt->is_converged_)
    { 
      pt->deleteNonRefPatchFeatures();
      continue;
    }

    V2D pc(new_frame_->w2c(pt->pos_));
    bool add_flag = false;
    
    Feature *last_feature = pt->obs_.back();

    SE3 pose_ref = last_feature->T_f_w_;
    SE3 delta_pose = pose_ref * pose_cur.inverse();
    double delta_p = delta_pose.translation().norm();
    double delta_theta = (delta_pose.rotation_matrix().trace() > 3.0 - 1e-6) ? 0.0 : std::acos(0.5 * (delta_pose.rotation_matrix().trace() - 1));
    if (delta_p > 0.5 || delta_theta > 0.3) add_flag = true; 

    Vector2d last_px = last_feature->px_;
    double pixel_dist = (pc - last_px).norm();
    if (pixel_dist > 40) add_flag = true;

    // Maintain the size of 3D point observation features.
    if (pt->obs_.size() >= 30)
    {
      Feature *ref_ftr;
      pt->findMinScoreFeature(new_frame_->pos(), ref_ftr);
      pt->deleteFeatureRef(ref_ftr);
    }
    if (add_flag)
    {
      float *patch_temp = new float[patch_size_total];
      getImagePatch(img, pc, patch_temp, 0);
      update_num += 1;
      update_flag[i] = 1;
      Vector3d f = cam->cam2world(pc);
      Feature *ftr_new = new Feature(pt, patch_temp, pc, f, new_frame_->T_f_w_, visual_submap->search_levels[i]);
      ftr_new->img_ = img;
      ftr_new->id_ = new_frame_->id_;
      ftr_new->inv_expo_time_ = state->inv_expo_time;
      pt->addFrameRef(ftr_new);
    }
  }
  printf("[ VIO ] Update %d points in visual submap\n", update_num);
}

void VIOManager::computeJacobianAndUpdateEKF(cv::Mat img)
{
  compute_jacobian_time = update_ekf_time = 0.0;
  if (total_points == 0) return;
  G.setZero();
  for (int level = patch_pyrimid_level - 1; level >= 0; level--)
  {
    if (inverse_composition_en)
    {
      has_ref_patch_cache = false;
      updateStateInverse(img, level);
    }
    else
      updateState(img, level);
  }
  state->cov -= G * state->cov;
  updateFrameState(*state);
}
