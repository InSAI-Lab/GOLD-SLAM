// Copyright (C) 2026 Weicong Zhang.
// Developer: Weicong Zhang <2012303830@qq.com>
// SPDX-License-Identifier: GPL-2.0-or-later

#include "blind_rgb.h"
#include <opencv2/video/tracking.hpp>
#include <Eigen/Eigenvalues>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include "blind_direct.h"
#include "lidar_support.h"
namespace odgs {
static bool blindDirectEnabled() {
  const char* name=std::getenv("ODGS_BLIND_METHOD");
  if(name && std::string(name)!="direct" && std::string(name)!="feature")throw std::runtime_error("ODGS_BLIND_METHOD must be direct or feature");
  return name && std::string(name)=="direct";
}
static double blindVisualWeight() {
  static const double value=[]() {
    const char* text=std::getenv("ODGS_BLIND_WEIGHT");
    const double weight=text?std::stod(text):1.4;
    if(!std::isfinite(weight) || weight<0)throw std::runtime_error("Invalid blind visual weight");
    return weight;
  }();
  return value;
}
static M3D skew(const V3D& x) {M3D m;m<<0,-x.z(),x.y(),x.z(),0,-x.x(),-x.y(),x.x(),0;return m;}
void BlindRgb::open(const std::string& out) {
  if(blindDirectEnabled())direct::engine().open(out);
  std::ofstream(out+"/weight.txt")<<std::setprecision(17)<<blindVisualWeight();
  summary.open(out+"/rgb.csv");
  summary<<"frame,tracked,blind,triangulated,accepted,update_m,update_deg,info_scale,elapsed_s\n";
  if(std::getenv("GOLD_OUTPUT_DIAGNOSTICS"))points.open(out+"/rgb_points.csv");
  points<<"frame,id,u,v,age,blind,depth,parallax_deg,residual_deg,accepted\n";
}
void BlindRgb::process(const cv::Mat& image,ErpCamera* cam,const M3D& Rci,const V3D& Pci,
                      StatesGroup& state,const std::vector<V3D>& lidar,int frame) {
  if(!cam)throw std::runtime_error("RGB blind prototype requires ERP");
  if(blindDirectEnabled()) {
    direct::engine().process(image,cam,Rci,Pci,state,lidar,frame,mode,blindVisualWeight(),summary);return;
  }
  auto start=std::chrono::steady_clock::now();int w=image.cols,h=image.rows;
  M3D Rcw=Rci*state.rot_end.transpose();V3D center=state.pos_end-Rcw.transpose()*Pci;
  cv::Mat tiled;cv::copyMakeBorder(image,tiled,0,0,w,w,cv::BORDER_WRAP);
  cv::Mat support=featureSupportMask(image.size(),cam,Rcw,center,lidar);
  std::vector<RgbTrack> kept;
  if(!previous.empty() && !tracks.empty()) {
    std::vector<cv::Point2f> a,b,back;std::vector<uchar> ok,okback;std::vector<float> err;
    for(const auto& t:tracks)a.emplace_back(t.pixel.x+w,t.pixel.y);
    cv::calcOpticalFlowPyrLK(previous,tiled,a,b,ok,err,cv::Size(21,21),3);
    cv::calcOpticalFlowPyrLK(tiled,previous,b,back,okback,err,cv::Size(21,21),3);
    for(size_t i=0;i<tracks.size();++i) {
      if(!ok[i] || !okback[i] || cv::norm(back[i]-a[i])>1.)continue;
      V2D uv(cam->wrapU(b[i].x),b[i].y);if(!cam->patch(uv,12))continue;
      auto t=tracks[i];t.pixel=cv::Point2f(uv.x(),uv.y());++t.age;if(t.age<=30)kept.push_back(t);
    }
  }
  tracks.swap(kept);
  int tracked_count=tracks.size();
  Eigen::Matrix<double,DIM_STATE,DIM_STATE> info=Eigen::Matrix<double,DIM_STATE,DIM_STATE>::Zero();
  Eigen::Matrix<double,DIM_STATE,1> rhs=Eigen::Matrix<double,DIM_STATE,1>::Zero();
  int blind=0,triangulated=0,accepted=0;
  // Initialize from three earlier observations; add the current image after
  // the pose update. Noise floors approximate landmark uncertainty.
  double angular_sigma=2.*M_PI/h;
  for(auto& t:tracks) {
    V2D uv(t.pixel.x,t.pixel.y);V3D measured=cam->cam2world(uv);
    bool isblind=support.at<uchar>(int(uv.y()),int(uv.x()))==0;blind+=isblind;
    double depth=-1,parallax=0,residual=-1;bool use=false;
    if(isblind && t.past.size()>=3) {
      M3D A=M3D::Zero();V3D b=V3D::Zero();
      for(const auto& o:t.past){M3D n=M3D::Identity()-o.ray*o.ray.transpose();A+=n;b+=n*o.center;}
      for(const auto& o:t.past)parallax=std::max(parallax,std::acos(std::clamp(o.ray.dot(t.past.front().ray),-1.,1.)));
      Eigen::SelfAdjointEigenSolver<M3D> eig(A);
      if(parallax>2*M_PI/180. && eig.eigenvalues()(0)>1e-4) {
        V3D p=A.ldlt().solve(b);bool valid=true;double var=0,shared_var=0;
        for(const auto& o:t.past) {
          V3D q=p-o.center;double d=q.dot(o.ray);
          if(d<.5 || d>40 || (q.normalized()-o.ray).norm()>1.5*M_PI/180.)valid=false;
          var=std::max(var,.05*.05+q.squaredNorm()*(angular_sigma*angular_sigma+std::pow(.5*M_PI/180.,2))+o.covariance.trace());
          shared_var=std::max(shared_var,.05*.05+q.squaredNorm()*std::pow(.5*M_PI/180.,2)+o.covariance.trace());
        }
        V3D pc=Rcw*(p-center);depth=pc.norm();
        if(valid && depth>.5 && depth<40) {
          ++triangulated;V3D bearing=pc/depth;residual=std::acos(std::clamp(bearing.dot(measured),-1.,1.));
          V3D e1=measured.unitOrthogonal(),e2=measured.cross(e1);
          Eigen::Matrix<double,2,3> B;B.row(0)=e1.transpose();B.row(1)=e2.transpose();
          Eigen::Matrix<double,2,3> J=B*(M3D::Identity()-bearing*bearing.transpose())/depth;
          Eigen::Vector2d r=B*(bearing-measured);
          Eigen::Matrix<double,2,DIM_STATE> H=Eigen::Matrix<double,2,DIM_STATE>::Zero();
          V3D body=state.rot_end.transpose()*(p-state.pos_end);
          H.block<2,3>(0,0)=J*Rci*skew(body);H.block<2,3>(0,3)=-J*Rcw;
          // Shared historical-pose uncertainty must not shrink with repeated observations.
          // Cross-track and current-state correlations are not represented here.
          const char* correlation=std::getenv("DIAG_HISTORY_CORRELATION");
          const bool protect=correlation && std::string(correlation)=="1";
          M3D point_cov=(var+(protect?(t.past.size()-1)*shared_var:0.))*A.inverse();
          Eigen::Matrix2d C=angular_sigma*angular_sigma*Eigen::Matrix2d::Identity()+J*Rcw*point_cov*Rcw.transpose()*J.transpose();
          Eigen::Matrix2d innovation=C+H*state.cov*H.transpose();
          if(residual<2*M_PI/180. && r.dot(innovation.ldlt().solve(r))<9.21) {
            use=true;++accepted;Eigen::Matrix2d W=C.inverse();info+=H.transpose()*W*H;rhs+=H.transpose()*W*r;
          }
        }
      }
    }
    points<<frame<<','<<t.id<<','<<uv.x()<<','<<uv.y()<<','<<t.age<<','<<isblind<<','<<depth<<','<<parallax*180/M_PI<<','<<residual*180/M_PI<<','<<use<<'\n';
  }
  double step=0,angle=0,scale=1;
  if(mode==2 && accepted>=6 && blindVisualWeight()>0) {
    Eigen::Matrix<double,DIM_STATE,DIM_STATE> P=.5*(state.cov+state.cov.transpose());
    Eigen::LLT<Eigen::Matrix<double,DIM_STATE,DIM_STATE>> chol(P);
    if(chol.info()!=Eigen::Success)throw std::runtime_error("Invalid prior covariance in RGB update");
    Eigen::Matrix<double,DIM_STATE,DIM_STATE> L=chol.matrixL();
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double,DIM_STATE,DIM_STATE>> e(L.transpose()*info*L);
    scale=blindVisualWeight()*std::min(1.,.2/std::max(1e-12,e.eigenvalues().maxCoeff()));
    auto post=(P.inverse()+scale*info).inverse().eval();
    Eigen::Matrix<double,DIM_STATE,1> dx=-post*(scale*rhs);
    state+=dx;state.cov=.5*(post+post.transpose());step=dx.segment<3>(3).norm();angle=dx.head<3>().norm()*180/M_PI;
    Rcw=Rci*state.rot_end.transpose();center=state.pos_end-Rcw.transpose()*Pci;
  }
  for(auto& t:tracks) {
    V3D ray=Rcw.transpose()*cam->cam2world(V2D(t.pixel.x,t.pixel.y));
    t.past.push_back({center,ray,state.cov.block<3,3>(3,3)});if(t.past.size()>10)t.past.pop_front();
  }
  cv::Mat mask=cam->valid.clone();mask.setTo(0,support);
  for(const auto& t:tracks)for(int k=-1;k<=1;++k)cv::circle(mask,{int(t.pixel.x)+k*w,int(t.pixel.y)},15,cv::Scalar(0),-1);
  std::vector<cv::Point2f> corners;int remaining=200-int(tracks.size());
  if(remaining>0)cv::goodFeaturesToTrack(image,corners,remaining,.01,15,mask);
  for(const auto& uv:corners)if(cam->patch(V2D(uv.x,uv.y),12)) {
    RgbTrack t;t.id=++next_id;t.age=1;t.pixel=uv;
    t.past.push_back({center,Rcw.transpose()*cam->cam2world(V2D(uv.x,uv.y)),state.cov.block<3,3>(3,3)});tracks.push_back(t);
  }
  previous=tiled;
  double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
  summary<<frame<<','<<tracked_count<<','<<blind<<','<<triangulated<<','<<accepted<<','<<step<<','<<angle<<','<<scale<<','<<elapsed<<'\n';
}
}
